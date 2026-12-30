from __future__ import annotations

import os
import platform
import shutil
from pathlib import Path

import httpx
import pytest

from colabridge.core.errors import ColabridgeError
from colabridge.tunnel import cloudflared
from colabridge.tunnel.cloudflared import (
    build_ssh_proxy_command,
    download_cloudflared,
    ensure_cloudflared,
    find_cloudflared,
    normalize_tunnel_host,
)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("abc-def.trycloudflare.com", "abc-def.trycloudflare.com"),
        ("https://abc-def.trycloudflare.com", "abc-def.trycloudflare.com"),
        ("  http://abc-def.trycloudflare.com/  ", "abc-def.trycloudflare.com"),
        ("https://abc-def.trycloudflare.com/path", "abc-def.trycloudflare.com"),
        ("localhost", "localhost"),
    ],
)
def test_normalize_tunnel_host_valid(value: str, expected: str) -> None:
    assert normalize_tunnel_host(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "https://",
        "host;rm -rf /",
        "host name.trycloudflare.com",
        "$(whoami).trycloudflare.com",
        "bad..host",
        "-leading.trycloudflare.com",
        "a" * 254,
    ],
)
def test_normalize_tunnel_host_invalid(value: str) -> None:
    with pytest.raises(ColabridgeError, match="Invalid tunnel host"):
        normalize_tunnel_host(value)


def test_find_cloudflared_explicit_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(ColabridgeError, match="not found or not executable"):
        find_cloudflared(tmp_path / "missing")


def test_find_cloudflared_managed_binary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COLABRIDGE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert find_cloudflared() is None

    managed = cloudflared.managed_cloudflared_path()
    managed.parent.mkdir(parents=True)
    managed.write_bytes(b"#!/bin/sh\n")
    managed.chmod(0o755)
    assert find_cloudflared() == managed


def test_ensure_cloudflared_no_download(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COLABRIDGE_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(ColabridgeError, match="not installed"):
        ensure_cloudflared(download=False)


def test_download_cloudflared_success(tmp_path: Path) -> None:
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        return httpx.Response(200, content=b"fake-binary-content")

    dest = tmp_path / "bin" / "cloudflared"
    result = download_cloudflared(dest, transport=httpx.MockTransport(handler))
    assert result == dest
    assert dest.read_bytes() == b"fake-binary-content"
    assert os.access(dest, os.X_OK)
    assert not (tmp_path / "bin" / "cloudflared.download").exists()
    expected_arch = "arm64" if platform.machine().lower() in ("aarch64", "arm64") else "amd64"
    assert seen["url"].endswith(f"/cloudflared-linux-{expected_arch}")


def test_download_cloudflared_http_error(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(404))
    dest = tmp_path / "cloudflared"
    with pytest.raises(ColabridgeError, match="Failed to download cloudflared"):
        download_cloudflared(dest, transport=transport)
    assert not dest.exists()


def test_download_cloudflared_empty_body(tmp_path: Path) -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=b""))
    dest = tmp_path / "cloudflared"
    with pytest.raises(ColabridgeError, match="empty"):
        download_cloudflared(dest, transport=transport)
    assert not dest.exists()


def test_download_cloudflared_prefers_curl(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> object:
        calls.append(cmd)
        out_index = cmd.index("-o") + 1
        Path(cmd[out_index]).write_bytes(b"curl-binary")
        return type("Res", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/curl" if name == "curl" else None)
    monkeypatch.setattr(cloudflared.subprocess, "run", fake_run)

    dest = tmp_path / "cloudflared"
    result = download_cloudflared(dest)
    assert result == dest
    assert dest.read_bytes() == b"curl-binary"
    assert os.access(dest, os.X_OK)
    assert calls and "--retry" in calls[0]


def test_download_cloudflared_retries_on_httpx_timeout(tmp_path: Path) -> None:
    attempts = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise httpx.ReadTimeout("slow read")
        return httpx.Response(200, content=b"retried-binary")

    dest = tmp_path / "cloudflared"
    result = download_cloudflared(dest, transport=httpx.MockTransport(handler))
    assert result == dest
    assert dest.read_bytes() == b"retried-binary"
    assert attempts["count"] == 2


def test_ensure_cloudflared_uses_explicit(tmp_path: Path) -> None:
    binary = tmp_path / "cloudflared"
    binary.write_bytes(b"#!/bin/sh\n")
    binary.chmod(0o755)
    assert ensure_cloudflared(binary, download=False) == binary


def test_build_ssh_proxy_command() -> None:
    command = build_ssh_proxy_command(
        Path("/opt/cloud flared/cloudflared"), "abc.trycloudflare.com"
    )
    assert command == "'/opt/cloud flared/cloudflared' access ssh --hostname abc.trycloudflare.com"
    with pytest.raises(ColabridgeError):
        build_ssh_proxy_command("/usr/bin/cloudflared", "bad;host")
