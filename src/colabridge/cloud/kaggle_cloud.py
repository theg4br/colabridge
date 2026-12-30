"""Kaggle GPU kernel provider using the official Kaggle REST API v1."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ..core.config import DEFAULT_SSH_PORT
from ..core.errors import ColabridgeError
from ..core.state import load_kaggle_config, save_kaggle_config
from .connection import ParsedConnection
from .notebook_template import (
    cloud_bootstrap_code,
    code_cell,
    tailscale_bootstrap_code,
)

KAGGLE_API_BASE = "https://www.kaggle.com/api/v1"
KAGGLE_SETTINGS_URL = "https://www.kaggle.com/settings/api"
DEFAULT_KAGGLE_SLUG = "colabridge-gpu-bridge"
CONNECTION_JSON_PREFIX = "COLABRIDGE_CONNECTION_JSON:"
Emit = Callable[[str], None]

_ACCELERATOR_MAP = {
    "T4": "nvidiaTeslaT4",
    "T4X2": "nvidiaTeslaT4",
    "P100": "nvidiaTeslaP100",
}


@dataclass(frozen=True)
class KaggleCredentials:
    """Kaggle API credentials (legacy username/key or modern KGAT_ Bearer token)."""

    username: str
    key: str = ""
    token: str | None = None

    @property
    def is_bearer(self) -> bool:
        return bool(self.token) or self.key.startswith("KGAT_")

    @property
    def bearer_token(self) -> str:
        return (self.token or self.key).strip()


@dataclass(frozen=True)
class KaggleConnection:
    """Active Kaggle kernel metadata plus parsed SSH connection details."""

    ref: str
    gpu: str
    connection: ParsedConnection


def read_kaggle_credentials_file(path: Path) -> KaggleCredentials:
    """Parse and validate a ``kaggle.json`` credentials file."""
    target = Path(path).expanduser()
    try:
        raw = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise ColabridgeError(f"Could not read Kaggle credentials file {target}: {exc}") from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ColabridgeError(f"Kaggle credentials file {target} is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ColabridgeError(f"Kaggle credentials file {target} must contain a JSON object.")
    username = str(payload.get("username") or "").strip()
    key = str(payload.get("key") or "").strip()
    if not username or not key:
        raise ColabridgeError(
            f"Kaggle credentials file {target} is missing 'username' or 'key'."
        )
    return KaggleCredentials(username=username, key=key)


def _default_kaggle_search_dirs() -> tuple[Path, ...]:
    home = Path.home()
    return (
        home / ".kaggle",
        home / "Downloads",
        home / "Desktop",
        home,
        Path.cwd(),
    )


def discover_kaggle_credentials_file(
    search_dirs: tuple[Path, ...] | list[Path] | None = None,
) -> Path | None:
    """Find the newest valid ``kaggle.json`` file in common locations."""
    dirs = tuple(search_dirs) if search_dirs is not None else _default_kaggle_search_dirs()
    candidates: list[tuple[float, Path]] = []
    seen: set[Path] = set()
    for directory in dirs:
        candidate = directory / "kaggle.json"
        try:
            if not candidate.is_file():
                continue
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            mtime = candidate.stat().st_mtime
        except OSError:
            continue
        try:
            read_kaggle_credentials_file(candidate)
        except ColabridgeError:
            continue
        candidates.append((mtime, candidate))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates[0][1]


def watch_for_kaggle_credentials(
    search_dirs: tuple[Path, ...] | list[Path] | None = None,
    *,
    timeout: float = 180.0,
    poll_interval: float = 1.5,
    emit: Emit = print,
    stop_event: Any | None = None,
) -> Path | None:
    """Wait for a newly downloaded ``kaggle.json`` to appear in common folders."""
    dirs = tuple(search_dirs) if search_dirs is not None else _default_kaggle_search_dirs()
    existing: dict[Path, float] = {}
    for directory in dirs:
        candidate = directory / "kaggle.json"
        try:
            if candidate.is_file():
                existing[candidate.resolve()] = candidate.stat().st_mtime
        except OSError:
            continue
    emit(f"Waiting for kaggle.json in ~/Downloads (up to {int(timeout)}s)...")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if stop_event is not None and stop_event.is_set():
            return None
        for directory in dirs:
            candidate = directory / "kaggle.json"
            try:
                if not candidate.is_file():
                    continue
                resolved = candidate.resolve()
                mtime = candidate.stat().st_mtime
            except OSError:
                continue
            prev_mtime = existing.get(resolved)
            if prev_mtime is not None and mtime <= prev_mtime:
                continue
            try:
                read_kaggle_credentials_file(candidate)
            except ColabridgeError:
                continue
            return candidate
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(poll_interval, remaining))
    return None


def save_kaggle_credentials(creds: KaggleCredentials) -> Path:
    """Persist Kaggle credentials with owner-only permissions."""
    payload: dict[str, Any] = {"username": creds.username}
    if creds.key:
        payload["key"] = creds.key
    if creds.token:
        payload["token"] = creds.token
    return save_kaggle_config(payload)


def load_kaggle_credentials() -> KaggleCredentials | None:
    """Load Kaggle creds from env vars, saved state, access_token, or kaggle.json."""
    env_token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    env_key = os.environ.get("KAGGLE_KEY", "").strip()
    if env_token:
        return KaggleCredentials(username=env_user, token=env_token)
    if env_user and env_key:
        return KaggleCredentials(username=env_user, key=env_key)
    saved = load_kaggle_config() or {}
    saved_token = str(saved.get("token") or "").strip()
    saved_user = str(saved.get("username") or "").strip()
    saved_key = str(saved.get("key") or "").strip()
    if saved_token:
        return KaggleCredentials(username=saved_user, token=saved_token)
    if saved_user and saved_key:
        return KaggleCredentials(username=saved_user, key=saved_key)
    token_file = Path.home() / ".kaggle" / "access_token"
    if token_file.is_file():
        try:
            raw_tok = token_file.read_text(encoding="utf-8").strip()
            if raw_tok:
                return KaggleCredentials(username=saved_user or env_user, token=raw_tok)
        except OSError:
            pass
    default_file = Path.home() / ".kaggle" / "kaggle.json"
    if default_file.is_file():
        try:
            return read_kaggle_credentials_file(default_file)
        except ColabridgeError:
            return None
    return None


def resolve_kaggle_accelerator(gpu: str) -> str:
    """Map a user-friendly GPU name (T4, P100) to Kaggle's accelerator identifier."""
    normalized = (gpu or "T4").strip().upper()
    if normalized in _ACCELERATOR_MAP:
        return _ACCELERATOR_MAP[normalized]
    supported = ", ".join(sorted(_ACCELERATOR_MAP))
    raise ColabridgeError(
        f"Unsupported Kaggle GPU {gpu!r}. Supported: {supported}."
    )


def build_kaggle_notebook(
    *,
    ssh_port: int = DEFAULT_SSH_PORT,
    transport: str = "tailscale",
    tailscale_authkey: str | None = None,
    tailscale_hostname: str | None = None,
    password: str | None = None,
    keep_alive_seconds: int = 3600 * 8,
) -> dict[str, Any]:
    """Build a Kaggle GPU notebook that starts SSH + tunnel and prints connection JSON."""
    session_password = password or secrets.token_urlsafe(12)
    mode = transport.strip().lower()
    if mode == "tailscale":
        if not tailscale_authkey:
            raise ColabridgeError(
                "Tailscale transport on Kaggle requires --tailscale-authkey "
                "(or a saved key from a previous run)."
            )
        bootstrap = tailscale_bootstrap_code(
            authkey=tailscale_authkey,
            ssh_port=ssh_port,
            hostname=tailscale_hostname or "colabridge-kaggle",
        )
        # Ensure sshd uses our exact deterministic session_password for fast-path Tailscale auth.
        bootstrap = bootstrap.replace(
            "SSH_PASSWORD = secrets.token_urlsafe(16)",
            f"SSH_PASSWORD = {session_password!r}",
        )
    else:
        bootstrap = cloud_bootstrap_code(ssh_port=ssh_port)
        bootstrap = bootstrap.replace(
            "SSH_PASSWORD = secrets.token_urlsafe(16)",
            f"SSH_PASSWORD = {session_password!r}",
        )

    runner_code = (
        "import json, os, time\n"
        f"{bootstrap}\n"
        f"_pwd = {session_password!r}\n"
        "os.environ['COLABRIDGE_PASSWORD'] = _pwd\n"
        "payload = {'host': globals().get('COLABRIDGE_HOST') or os.environ.get('COLABRIDGE_HOST'), "
        f"'password': _pwd, 'ssh_port': {int(ssh_port)}, 'transport': {mode!r}}}\n"
        f"print({CONNECTION_JSON_PREFIX!r} + json.dumps(payload), flush=True)\n"
        f"time.sleep({int(keep_alive_seconds)})\n"
    )
    return {
        "cells": [code_cell(runner_code)],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def build_kaggle_metadata(
    username: str,
    *,
    slug: str = DEFAULT_KAGGLE_SLUG,
    gpu: str = "T4",
    title: str = "colabridge GPU Bridge",
    is_private: bool = True,
) -> dict[str, Any]:
    """Build ``kernel-metadata.json`` payload for Kaggle's kernels/push API."""
    clean_slug = slug.strip().lower()
    return {
        "id": f"{username}/{clean_slug}",
        "title": title,
        "code_file": f"{clean_slug}.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": is_private,
        "enable_gpu": True,
        "enable_internet": True,
        "accelerator": resolve_kaggle_accelerator(gpu),
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }


def parse_connection_from_output(text: str) -> ParsedConnection | None:
    """Extract a ``ParsedConnection`` from Kaggle kernel stdout/log output."""
    for line in (text or "").splitlines():
        if CONNECTION_JSON_PREFIX not in line:
            continue
        raw = line.split(CONNECTION_JSON_PREFIX, 1)[1].strip()
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        host = str(payload.get("host") or "").strip()
        password = str(payload.get("password") or "").strip()
        if not host or not password:
            continue
        raw_port = payload.get("ssh_port")
        ssh_port = int(raw_port) if isinstance(raw_port, (int, float)) else DEFAULT_SSH_PORT
        transport = str(payload.get("transport") or "cloudflared").strip().lower()
        return ParsedConnection(
            host=host,
            password=password,
            ssh_port=ssh_port,
            transport=transport,
        )
    return None


class KaggleCloudClient:
    """Minimal httpx client for Kaggle REST API v1 kernel lifecycle."""

    def __init__(
        self,
        credentials: KaggleCredentials,
        *,
        base_url: str = KAGGLE_API_BASE,
        http_client: httpx.Client | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.credentials = credentials
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers: dict[str, str] = {}
        auth: tuple[str, str] | None = None
        if self.credentials.is_bearer:
            headers["Authorization"] = f"Bearer {self.credentials.bearer_token}"
        else:
            auth = (self.credentials.username, self.credentials.key)
        last_exc: httpx.HTTPError | None = None
        response: httpx.Response | None = None
        for attempt in range(3):
            try:
                response = self._client.request(
                    method,
                    url,
                    params=params,
                    json=json_body,
                    headers=headers or None,
                    auth=auth,
                    timeout=self.timeout,
                )
                break
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.8 * (attempt + 1))
        if response is None:
            raise ColabridgeError(f"Could not reach Kaggle API: {last_exc}") from last_exc
        if response.status_code >= 400:
            detail = response.text.strip()[:300]
            raise ColabridgeError(
                f"Kaggle API {method} {path} failed ({response.status_code}): {detail}"
            )
        if not response.text.strip():
            return {}
        try:
            data = response.json()
        except ValueError:
            return {"raw": response.text}
        return data if isinstance(data, dict) else {"data": data}

    def resolve_username(self) -> str:
        """Return the Kaggle username, inferring it from the API if only a Bearer token is set."""
        if self.credentials.username:
            return self.credentials.username
        try:
            data = self._request("GET", "/kernels/list", params={"group": "profile", "pageSize": 1})
            items = data.get("data") if isinstance(data, dict) else None
            if isinstance(items, list) and items and isinstance(items[0], dict):
                ref = str(items[0].get("ref") or "")
                if "/" in ref:
                    owner = ref.split("/", 1)[0].strip()
                    if owner:
                        self.credentials = KaggleCredentials(
                            username=owner,
                            key=self.credentials.key,
                            token=self.credentials.token,
                        )
                        return owner
        except ColabridgeError:
            pass
        try:
            data = self._request("GET", "/datasets/list", params={"group": "my", "pageSize": 1})
            items = data.get("data") if isinstance(data, dict) else None
            if isinstance(items, list) and items and isinstance(items[0], dict):
                owner = str(items[0].get("ownerRefNullable") or "").strip()
                if owner:
                    self.credentials = KaggleCredentials(
                        username=owner,
                        key=self.credentials.key,
                        token=self.credentials.token,
                    )
                    return owner
        except ColabridgeError:
            pass
        raise ColabridgeError(
            "Kaggle Bearer token loaded, but could not auto-detect your username. "
            "Run: colabridge kaggle auth --username <your-kaggle-username>"
        )

    def push_kernel(self, metadata: dict[str, Any], notebook: dict[str, Any]) -> str:
        """Push a GPU notebook kernel to Kaggle and return its ``user/slug`` ref."""
        payload = {
            "slug": metadata["id"],
            "newTitle": metadata.get("title", "colabridge GPU Bridge"),
            "text": json.dumps(notebook),
            "language": metadata.get("language", "python"),
            "kernelType": metadata.get("kernel_type", "notebook"),
            "isPrivate": bool(metadata.get("is_private", True)),
            "enableGpu": bool(metadata.get("enable_gpu", True)),
            "enableInternet": bool(metadata.get("enable_internet", True)),
            "datasetDataSources": list(metadata.get("dataset_sources") or []),
            "competitionDataSources": list(metadata.get("competition_sources") or []),
            "kernelDataSources": list(metadata.get("kernel_sources") or []),
            "categoryIds": [],
        }
        data = self._request("POST", "/kernels/push", json_body=payload)
        if data.get("error"):
            raise ColabridgeError(f"Kaggle kernel push failed: {data['error']}")
        raw_ref = str(data.get("ref") or metadata.get("id") or "").strip()
        if raw_ref.startswith("/code/"):
            raw_ref = raw_ref[len("/code/") :]
        ref = raw_ref.strip("/")
        if not ref:
            raise ColabridgeError("Kaggle kernel push did not return a kernel ref.")
        return ref

    def kernel_status(self, ref: str) -> dict[str, Any]:
        """Return status payload for ``username/slug``."""
        owner, slug = _split_ref(ref)
        return self._request(
            "GET",
            "/kernels/status",
            params={"userName": owner, "kernelSlug": slug},
        )

    def kernel_output(self, ref: str) -> dict[str, Any]:
        """Return output/log payload for ``username/slug``."""
        owner, slug = _split_ref(ref)
        return self._request(
            "GET",
            "/kernels/output",
            params={"userName": owner, "kernelSlug": slug},
        )


def _split_ref(ref: str) -> tuple[str, str]:
    cleaned = (ref or "").strip()
    if cleaned.startswith("/code/"):
        cleaned = cleaned[len("/code/") :]
    cleaned = cleaned.strip("/")
    parts = cleaned.split("/")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ColabridgeError(f"Invalid Kaggle kernel ref {ref!r}; expected 'username/slug'.")
    return parts[0], parts[1]


def discover_tailscale_peer_ip(hostname: str) -> str | None:
    """Return the IPv4 address of an online Tailscale peer matching ``hostname``."""
    if not hostname or not shutil.which("tailscale"):
        return None
    try:
        completed = subprocess.run(
            ["tailscale", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if completed.returncode != 0 or not completed.stdout.strip():
        return None
    try:
        data = json.loads(completed.stdout)
    except json.JSONDecodeError:
        return None
    peers = data.get("Peer") if isinstance(data, dict) else None
    if not isinstance(peers, dict):
        return None
    target = hostname.strip().lower()
    for peer in peers.values():
        if not isinstance(peer, dict) or not peer.get("Online"):
            continue
        name = str(peer.get("HostName") or "").strip().lower()
        dns = str(peer.get("DNSName") or "").split(".", 1)[0].strip().lower()
        if name == target or dns == target:
            ips = peer.get("TailscaleIPs")
            if isinstance(ips, list):
                for ip in ips:
                    if isinstance(ip, str) and "." in ip:
                        return ip
    return None


def wait_for_kaggle_connection(
    client: KaggleCloudClient,
    ref: str,
    *,
    timeout: float = 900.0,
    poll_interval: float = 5.0,
    emit: Emit = print,
    tailscale_hostname: str | None = None,
    session_password: str | None = None,
    ssh_port: int = DEFAULT_SSH_PORT,
    peer_lookup: Callable[[str], str | None] = discover_tailscale_peer_ip,
) -> ParsedConnection:
    """Wait for a Kaggle kernel to expose SSH via Tailscale peer detection or logs."""
    deadline = time.monotonic() + timeout
    last_status = ""
    while True:
        status_data = client.kernel_status(ref)
        status = str(status_data.get("status") or "").lower()
        if status and status != last_status:
            if "queued" in status:
                emit(f"Kaggle kernel {ref}: queued (waiting for a free GPU...)")
            else:
                emit(f"Kaggle kernel {ref}: {status}")
            last_status = status
        if "error" in status or "cancel" in status:
            msg = str(status_data.get("failureMessage") or status)
            raise ColabridgeError(f"Kaggle kernel {ref} failed: {msg}")
        if tailscale_hostname and session_password:
            peer_ip = peer_lookup(tailscale_hostname)
            if peer_ip:
                emit(f"Detected Kaggle node online on Tailscale: {peer_ip}")
                return ParsedConnection(
                    host=peer_ip,
                    password=session_password,
                    ssh_port=ssh_port,
                    transport="tailscale",
                )
        output_data = client.kernel_output(ref)
        log_text = str(output_data.get("log") or output_data.get("raw") or "")
        parsed = parse_connection_from_output(log_text)
        if parsed is not None:
            return parsed
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ColabridgeError(
                f"Timed out waiting for Kaggle kernel {ref} "
                f"(last status: {last_status or 'unknown'}). "
                f"Check https://www.kaggle.com/code/{ref}"
            )
        time.sleep(min(poll_interval, remaining))


def provision_kaggle_connection(
    client: KaggleCloudClient,
    *,
    gpu: str = "T4",
    slug: str = DEFAULT_KAGGLE_SLUG,
    transport: str = "tailscale",
    tailscale_authkey: str | None = None,
    ssh_port: int = DEFAULT_SSH_PORT,
    timeout: float = 900.0,
    poll_interval: float = 5.0,
    emit: Emit = print,
) -> KaggleConnection:
    """Push a Kaggle GPU bridge kernel and wait until its SSH tunnel is live."""
    username = client.resolve_username()
    session_password = secrets.token_urlsafe(12)
    ts_hostname = (
        f"colabridge-kaggle-{secrets.token_hex(4)}"
        if transport.strip().lower() == "tailscale"
        else None
    )
    metadata = build_kaggle_metadata(username, slug=slug, gpu=gpu)
    notebook = build_kaggle_notebook(
        ssh_port=ssh_port,
        transport=transport,
        tailscale_authkey=tailscale_authkey,
        tailscale_hostname=ts_hostname,
        password=session_password,
    )
    emit(f"Pushing Kaggle GPU kernel ({gpu}, transport={transport})...")
    ref = client.push_kernel(metadata, notebook)
    emit(f"Kaggle kernel started: https://www.kaggle.com/code/{ref}")
    conn = wait_for_kaggle_connection(
        client,
        ref,
        timeout=timeout,
        poll_interval=poll_interval,
        emit=emit,
        tailscale_hostname=ts_hostname,
        session_password=session_password,
        ssh_port=ssh_port,
    )
    return KaggleConnection(ref=ref, gpu=gpu.upper(), connection=conn)
