from __future__ import annotations

import json
import os
import time
from pathlib import Path

import httpx
import pytest

from colabridge.cloud.kaggle_cloud import (
    CONNECTION_JSON_PREFIX,
    KaggleCloudClient,
    KaggleCredentials,
    build_kaggle_metadata,
    build_kaggle_notebook,
    discover_kaggle_credentials_file,
    load_kaggle_credentials,
    parse_connection_from_output,
    provision_kaggle_connection,
    read_kaggle_credentials_file,
    resolve_kaggle_accelerator,
    save_kaggle_credentials,
)
from colabridge.core.errors import ColabridgeError


def test_read_and_discover_kaggle_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("COLABRIDGE_CONFIG_DIR", str(tmp_path / "cfg"))
    bad = tmp_path / "kaggle.json"
    bad.write_text('{"username":"only-user"}', encoding="utf-8")
    with pytest.raises(ColabridgeError, match="missing 'username' or 'key'"):
        read_kaggle_credentials_file(bad)

    d1 = tmp_path / "old"
    d2 = tmp_path / "new"
    d1.mkdir()
    d2.mkdir()
    f1 = d1 / "kaggle.json"
    f2 = d2 / "kaggle.json"
    f1.write_text(json.dumps({"username": "u1", "key": "k1"}), encoding="utf-8")
    f2.write_text(json.dumps({"username": "u2", "key": "k2"}), encoding="utf-8")
    now = time.time()
    os.utime(f1, (now - 60, now - 60))
    os.utime(f2, (now, now))

    assert discover_kaggle_credentials_file([d1, d2]) == f2
    creds = read_kaggle_credentials_file(f2)
    save_kaggle_credentials(creds)
    loaded = load_kaggle_credentials()
    assert loaded == KaggleCredentials(username="u2", key="k2")


def test_kaggle_metadata_notebook_and_accelerator() -> None:
    assert resolve_kaggle_accelerator("T4") == "nvidiaTeslaT4"
    assert resolve_kaggle_accelerator("P100") == "nvidiaTeslaP100"
    with pytest.raises(ColabridgeError, match="Unsupported Kaggle GPU"):
        resolve_kaggle_accelerator("UNKNOWN")

    meta = build_kaggle_metadata("alice", gpu="T4")
    assert meta["id"] == "alice/colabridge-gpu-bridge"
    assert meta["enable_gpu"] is True
    assert meta["enable_internet"] is True
    assert meta["accelerator"] == "nvidiaTeslaT4"

    nb = build_kaggle_notebook(transport="cloudflared", ssh_port=2223, password="pw")
    assert nb["nbformat"] == 4
    source = "".join(nb["cells"][0]["source"])
    assert CONNECTION_JSON_PREFIX in source

    with pytest.raises(ColabridgeError, match="requires --tailscale-authkey"):
        build_kaggle_notebook(transport="tailscale", tailscale_authkey=None)


def test_parse_connection_from_output() -> None:
    log = (
        "booting...\n"
        f"{CONNECTION_JSON_PREFIX}"
        '{"host":"100.64.0.9","password":"secret","ssh_port":2223,"transport":"tailscale"}\n'
    )
    parsed = parse_connection_from_output(log)
    assert parsed is not None
    assert parsed.host == "100.64.0.9"
    assert parsed.password == "secret"
    assert parsed.ssh_port == 2223
    assert parsed.transport == "tailscale"
    assert parse_connection_from_output("no payload here") is None


def test_kaggle_client_push_and_provision() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path.endswith("/kernels/push"):
            return httpx.Response(200, json={"ref": "alice/colabridge-gpu-bridge"})
        if request.url.path.endswith("/kernels/status"):
            return httpx.Response(200, json={"status": "running"})
        if request.url.path.endswith("/kernels/output"):
            payload = {
                "log": (
                    f"{CONNECTION_JSON_PREFIX}"
                    '{"host":"100.99.1.2","password":"pw","ssh_port":2223,"transport":"tailscale"}'
                )
            }
            return httpx.Response(200, json=payload)
        return httpx.Response(404)

    creds = KaggleCredentials(username="alice", key="secret-key")
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = KaggleCloudClient(creds, http_client=http)
        kc = provision_kaggle_connection(
            client,
            gpu="T4",
            transport="tailscale",
            tailscale_authkey="tskey-auth-demo",
            poll_interval=0.01,
            timeout=5.0,
            emit=lambda _: None,
        )
    assert kc.ref == "alice/colabridge-gpu-bridge"
    assert kc.connection.host == "100.99.1.2"
    assert kc.connection.transport == "tailscale"
    assert [p for _, p in calls] == [
        "/api/v1/kernels/push",
        "/api/v1/kernels/status",
        "/api/v1/kernels/output",
    ]


def test_kaggle_bearer_token_auto_resolves_username() -> None:
    seen_auth: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append(request.headers.get("Authorization", ""))
        if request.url.path.endswith("/kernels/list"):
            assert request.url.params.get("group") == "profile"
            return httpx.Response(200, json=[{"ref": "theg4br/demo-nb"}])
        return httpx.Response(404)

    creds = KaggleCredentials(username="", token="KGAT_demo_token")
    assert creds.is_bearer is True
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = KaggleCloudClient(creds, http_client=http)
        assert client.resolve_username() == "theg4br"
    assert seen_auth == ["Bearer KGAT_demo_token"]


def test_wait_for_kaggle_connection_tailscale_fast_path() -> None:
    from colabridge.cloud.kaggle_cloud import wait_for_kaggle_connection

    logs: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/kernels/status"):
            return httpx.Response(200, json={"status": "queued"})
        if request.url.path.endswith("/kernels/output"):
            return httpx.Response(200, json={"log": ""})
        return httpx.Response(404)

    creds = KaggleCredentials(username="theg4br", token="KGAT_demo")
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        client = KaggleCloudClient(creds, http_client=http)
        conn = wait_for_kaggle_connection(
            client,
            "theg4br/colabridge-gpu-bridge",
            poll_interval=0.01,
            timeout=2.0,
            emit=logs.append,
            tailscale_hostname="colabridge-kaggle-abcd",
            session_password="pw-123",
            ssh_port=2223,
            peer_lookup=lambda h: "100.77.88.99" if h == "colabridge-kaggle-abcd" else None,
        )
    assert conn.host == "100.77.88.99"
    assert conn.password == "pw-123"
    assert conn.transport == "tailscale"
    assert any("queued (waiting for a free GPU...)" in line for line in logs)
    assert any("100.77.88.99" in line for line in logs)
