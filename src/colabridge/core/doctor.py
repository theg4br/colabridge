"""Environment and configuration diagnostics for colabridge."""

from __future__ import annotations

import stat
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..auth.google_auth import ensure_google_auth, load_oauth_client_config, oauth_status
from ..cloud.colab_cloud import ColabCloudClient, eligible_gpu_specs
from ..tunnel.cloudflared import ensure_cloudflared, find_cloudflared
from .config import get_config_dir
from .errors import ColabridgeError
from .state import (
    CONNECTION_FILENAME,
    OAUTH_CLIENT_FILENAME,
    OAUTH_TOKEN_FILENAME,
    SESSION_FILENAME,
    TAILSCALE_FILENAME,
    load_session,
)

PRIVATE_FILENAMES = (
    SESSION_FILENAME,
    CONNECTION_FILENAME,
    OAUTH_CLIENT_FILENAME,
    OAUTH_TOKEN_FILENAME,
    TAILSCALE_FILENAME,
)

_STATUS_LABELS = {
    "ok": "OK",
    "warn": "WARN",
    "fail": "FAIL",
    "skip": "SKIP",
}


@dataclass(frozen=True)
class CheckResult:
    """Outcome of a single diagnostic check."""

    name: str
    status: str
    detail: str
    hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this result as a JSON-safe dictionary."""
        data: dict[str, Any] = {
            "name": self.name,
            "status": self.status,
            "detail": self.detail,
        }
        if self.hint:
            data["hint"] = self.hint
        return data


def check_python_version(
    version_info: tuple[int, int, int] | Any = None,
) -> CheckResult:
    """Verify the running Python version meets the minimum requirement (3.10+)."""
    info = sys.version_info if version_info is None else version_info
    major, minor, micro = info[0], info[1], info[2]
    version = f"{major}.{minor}.{micro}"
    if (major, minor) >= (3, 10):
        return CheckResult("python", "ok", f"Python {version}")
    return CheckResult(
        "python",
        "fail",
        f"Python {version} is unsupported (requires >=3.10)",
        hint="Install Python 3.10 or newer and reinstall colabridge.",
    )


def check_cloudflared(
    explicit: str | Path | None = None,
    *,
    fix: bool = False,
    find_fn: Callable[[str | Path | None], Path | None] = find_cloudflared,
    ensure_fn: Callable[..., Path] = ensure_cloudflared,
) -> CheckResult:
    """Check whether cloudflared is available (optionally downloading it)."""
    try:
        found = find_fn(explicit)
        if found is not None:
            return CheckResult("cloudflared", "ok", str(found))
        if fix:
            installed = ensure_fn(explicit, download=True)
            return CheckResult("cloudflared", "ok", f"Downloaded to {installed}")
        return CheckResult(
            "cloudflared",
            "warn",
            "Not installed yet",
            hint=(
                "Run 'colabridge doctor --fix' to download it now, or let "
                "'colabridge up' download it automatically."
            ),
        )
    except ColabridgeError as exc:
        return CheckResult("cloudflared", "fail", str(exc))


def check_config_permissions(
    config_dir: Path | None = None,
    *,
    fix: bool = False,
) -> CheckResult:
    """Ensure the config directory and secret files are owner-only."""
    target = get_config_dir() if config_dir is None else config_dir
    if not target.exists():
        return CheckResult("config-permissions", "ok", f"{target} not created yet")

    loose: list[str] = []
    dir_mode = stat.S_IMODE(target.stat().st_mode)
    if dir_mode & 0o077:
        if fix:
            target.chmod(0o700)
        else:
            loose.append(f"{target.name} ({oct(dir_mode)})")

    for filename in PRIVATE_FILENAMES:
        path = target / filename
        if not path.is_file():
            continue
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o077:
            if fix:
                path.chmod(0o600)
            else:
                loose.append(f"{filename} ({oct(mode)})")

    if loose:
        return CheckResult(
            "config-permissions",
            "warn",
            "Broad permissions on: " + ", ".join(loose),
            hint=(
                "Run 'colabridge doctor --fix' to restrict to owner-only "
                "(0700 dir / 0600 files)."
            ),
        )
    detail = f"Owner-only permissions verified in {target}"
    if fix:
        detail = f"Permissions verified/tightened in {target}"
    return CheckResult("config-permissions", "ok", detail)


def check_oauth_status(
    *,
    status_fn: Callable[[], dict[str, Any]] = oauth_status,
) -> CheckResult:
    """Report non-secret Google OAuth configuration and token state."""
    info = status_fn()
    if not info.get("configured"):
        return CheckResult(
            "google-oauth",
            "warn",
            "Not configured (manual notebook fallback still works)",
            hint="Run 'colabridge auth' to enable automatic Colab API provisioning.",
        )
    project = info.get("project_id") or "unknown"
    if not info.get("signed_in"):
        return CheckResult(
            "google-oauth",
            "warn",
            f"Configured (project {project}), not signed in",
            hint="Run 'colabridge auth' to sign in.",
        )
    has_refresh = bool(info.get("refresh_token"))
    expired = bool(info.get("expired"))
    if expired and not has_refresh:
        return CheckResult(
            "google-oauth",
            "warn",
            f"Signed in (project {project}), access token expired with no refresh token",
            hint="Run 'colabridge auth' to sign in again.",
        )
    if expired and has_refresh:
        return CheckResult(
            "google-oauth",
            "ok",
            f"Configured (project {project}); access token expired, refresh token saved",
        )
    refresh_note = "refresh token saved" if has_refresh else "no refresh token"
    return CheckResult(
        "google-oauth",
        "ok",
        f"Configured and signed in (project {project}; {refresh_note})",
    )


def check_session_status(
    *,
    load_fn: Callable[[], dict[str, Any] | None] = load_session,
) -> CheckResult:
    """Check whether a local forwarded session is currently active."""
    session = load_fn()
    if not session:
        return CheckResult("session", "ok", "No active session")
    base_url = session.get("base_url") or "unknown URL"
    model = session.get("model") or "unknown model"
    return CheckResult("session", "ok", f"Active: {model} at {base_url}")


def _default_cloud_client() -> ColabCloudClient:
    config = load_oauth_client_config()
    if config is None:
        raise ColabridgeError("Google OAuth is not configured.")
    token = ensure_google_auth(interactive=False, emit=lambda _: None)
    return ColabCloudClient(
        access_token=token,
        project_id=config.project_id,
    )


def check_colab_api_live(
    *,
    status_fn: Callable[[], dict[str, Any]] = oauth_status,
    client_factory: Callable[[], ColabCloudClient] = _default_cloud_client,
) -> CheckResult:
    """Optionally verify live Colab API connectivity using saved credentials."""
    info = status_fn()
    if not info.get("configured") or not info.get("signed_in"):
        return CheckResult(
            "colab-api",
            "skip",
            "Skipped (Google OAuth is not configured or signed in)",
            hint="Run 'colabridge auth' first, then retry 'colabridge doctor --live'.",
        )
    try:
        client = client_factory()
        try:
            specs = client.list_runtime_specs()
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                close()
        gpus = eligible_gpu_specs(specs)
        names = sorted({spec.accelerator for spec in gpus})
        if names:
            return CheckResult(
                "colab-api",
                "ok",
                f"Reachable ({len(gpus)} eligible GPU spec(s): {', '.join(names)})",
            )
        return CheckResult(
            "colab-api",
            "warn",
            f"Reachable ({len(specs)} spec(s), 0 eligible GPUs)",
        )
    except ColabridgeError as exc:
        return CheckResult("colab-api", "fail", str(exc))


def run_doctor(
    *,
    cloudflared: str | Path | None = None,
    fix: bool = False,
    live: bool = False,
    config_dir: Path | None = None,
) -> list[CheckResult]:
    """Run all local diagnostics (and optional live Colab API probe)."""
    results = [
        check_python_version(),
        check_cloudflared(cloudflared, fix=fix),
        check_config_permissions(config_dir=config_dir, fix=fix),
        check_oauth_status(),
        check_session_status(),
    ]
    if live:
        results.append(check_colab_api_live())
    return results


def has_failures(results: Sequence[CheckResult]) -> bool:
    """Return True when any diagnostic check failed."""
    return any(result.status == "fail" for result in results)


def format_doctor_report(results: Sequence[CheckResult]) -> str:
    """Format diagnostic checks for terminal display."""
    lines: list[str] = []
    for result in results:
        label = _STATUS_LABELS.get(result.status, result.status.upper())
        lines.append(f"[{label:<4}] {result.name}: {result.detail}")
        if result.hint:
            lines.append(f"       hint: {result.hint}")
    return "\n".join(lines)
