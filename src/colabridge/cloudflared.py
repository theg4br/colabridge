"""Locate or download the local cloudflared binary and build tunnel commands."""

from __future__ import annotations

import os
import platform
import re
import shlex
import shutil
from pathlib import Path

import httpx

from .config import get_data_dir
from .errors import ColabridgeError

HOSTNAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9.-]*[A-Za-z0-9])?$")
CLOUDFLARED_DOWNLOAD_URL = (
    "https://github.com/cloudflare/cloudflared/releases/latest/download/"
    "cloudflared-linux-{arch}"
)
INSTALL_HINT = (
    "Install cloudflared from "
    "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/ "
    "or pass --cloudflared PATH."
)


def normalize_tunnel_host(value: str) -> str:
    """Validate and normalize a cloudflared quick-tunnel hostname."""
    host = value.strip()
    for prefix in ("https://", "http://"):
        if host.startswith(prefix):
            host = host[len(prefix) :]
            break
    host = host.split("/", 1)[0]
    if not host or len(host) > 253 or ".." in host or not HOSTNAME_RE.match(host):
        raise ColabridgeError(f"Invalid tunnel host: {value!r}")
    return host


def _platform_arch() -> str:
    machine = platform.machine().lower()
    if machine in ("x86_64", "amd64"):
        return "amd64"
    if machine in ("aarch64", "arm64"):
        return "arm64"
    raise ColabridgeError(f"Unsupported platform architecture: {machine}")


def managed_cloudflared_path() -> Path:
    """Path of the cloudflared binary managed by colabridge."""
    return get_data_dir() / "bin" / "cloudflared"


def find_cloudflared(explicit: str | Path | None = None) -> Path | None:
    """Find an existing cloudflared binary, or return None if not installed."""
    if explicit is not None:
        path = Path(explicit).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return path
        raise ColabridgeError(f"cloudflared not found or not executable at {path}")
    which = shutil.which("cloudflared")
    if which:
        return Path(which)
    managed = managed_cloudflared_path()
    if managed.is_file() and os.access(managed, os.X_OK):
        return managed
    return None


def download_cloudflared(
    destination: Path | None = None,
    *,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Download the platform cloudflared binary to ``destination``."""
    dest = destination or managed_cloudflared_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = CLOUDFLARED_DOWNLOAD_URL.format(arch=_platform_arch())
    tmp = dest.with_name(dest.name + ".download")
    try:
        timeout = httpx.Timeout(30.0, read=300.0)
        with httpx.Client(
            follow_redirects=True, timeout=timeout, transport=transport
        ) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with open(tmp, "wb") as handle:
                    for chunk in response.iter_bytes():
                        if chunk:
                            handle.write(chunk)
        if tmp.stat().st_size == 0:
            raise ColabridgeError("Downloaded cloudflared binary is empty")
        tmp.chmod(0o755)
        os.replace(tmp, dest)
    except ColabridgeError:
        tmp.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001 - wrap network/FS errors for the CLI
        tmp.unlink(missing_ok=True)
        raise ColabridgeError(
            f"Failed to download cloudflared from {url}: {exc}. {INSTALL_HINT}"
        ) from exc
    return dest


def ensure_cloudflared(
    explicit: str | Path | None = None,
    *,
    download: bool = True,
    transport: httpx.BaseTransport | None = None,
) -> Path:
    """Return a usable cloudflared path, downloading it if necessary."""
    found = find_cloudflared(explicit)
    if found is not None:
        return found
    if not download:
        raise ColabridgeError(f"cloudflared is not installed. {INSTALL_HINT}")
    return download_cloudflared(transport=transport)


def build_ssh_proxy_command(cloudflared_path: str | Path, host: str) -> str:
    """Build the SSH ProxyCommand string for ``cloudflared access ssh``."""
    normalized = normalize_tunnel_host(host)
    return (
        f"{shlex.quote(str(cloudflared_path))} access ssh --hostname "
        f"{shlex.quote(normalized)}"
    )
