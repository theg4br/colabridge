from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from colabridge.core.state import (
    clear_connection,
    clear_oauth_client,
    clear_oauth_token,
    clear_session,
    connection_path,
    load_connection,
    load_oauth_client,
    load_oauth_token,
    load_session,
    oauth_client_path,
    oauth_token_path,
    save_connection,
    save_oauth_client,
    save_oauth_token,
    save_session,
    session_path,
)


@pytest.fixture(autouse=True)
def isolated_config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    config_dir = tmp_path / "config"
    monkeypatch.setenv("COLABRIDGE_CONFIG_DIR", str(config_dir))
    return config_dir


def test_session_path_uses_config_dir(isolated_config: Path) -> None:
    assert session_path() == isolated_config / "session.json"


def test_save_and_load_roundtrip_with_permissions(isolated_config: Path) -> None:
    data = {"host": "abc.trycloudflare.com", "base_url": "http://127.0.0.1:8000/v1"}
    path = save_session(data)
    assert path == isolated_config / "session.json"
    assert load_session() == data
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(isolated_config.stat().st_mode) == 0o700
    assert list(isolated_config.iterdir()) == [path]


def test_load_session_missing_returns_none() -> None:
    assert load_session() is None


def test_load_session_invalid_json_returns_none(isolated_config: Path) -> None:
    isolated_config.mkdir(parents=True)
    (isolated_config / "session.json").write_text("{not json", encoding="utf-8")
    assert load_session() is None
    (isolated_config / "session.json").write_text("[]", encoding="utf-8")
    assert load_session() is None


def test_clear_session_with_expected_base_url() -> None:
    save_session({"base_url": "http://127.0.0.1:8000/v1"})
    assert clear_session("http://127.0.0.1:9999/v1") is False
    assert load_session() is not None
    assert clear_session("http://127.0.0.1:8000/v1") is True
    assert load_session() is None
    assert clear_session("http://127.0.0.1:8000/v1") is False


def test_clear_session_without_expectation() -> None:
    save_session({"base_url": "http://127.0.0.1:8000/v1"})
    assert clear_session() is True
    assert clear_session() is False


def test_save_session_is_atomic_and_overwrites() -> None:
    save_session({"value": 1})
    save_session({"value": 2})
    assert load_session() == {"value": 2}
    assert os.listdir(session_path().parent) == ["session.json"]


def test_connection_profile_roundtrip_and_permissions(isolated_config: Path) -> None:
    assert connection_path() == isolated_config / "connection.json"
    assert load_connection() is None
    data = {"host": "abc.trycloudflare.com", "password": "pw", "preset": "qwen2.5-3b"}
    path = save_connection(data)
    assert path == connection_path()
    assert load_connection() == data
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(isolated_config.stat().st_mode) == 0o700
    assert clear_connection() is True
    assert load_connection() is None
    assert clear_connection() is False


def test_load_connection_invalid_json_returns_none(isolated_config: Path) -> None:
    isolated_config.mkdir(parents=True)
    (isolated_config / "connection.json").write_text("{broken", encoding="utf-8")
    assert load_connection() is None
    (isolated_config / "connection.json").write_text('"not an object"', encoding="utf-8")
    assert load_connection() is None


def test_oauth_state_roundtrip_and_permissions(isolated_config: Path) -> None:
    assert oauth_client_path() == isolated_config / "oauth_client.json"
    assert oauth_token_path() == isolated_config / "oauth_token.json"
    assert load_oauth_client() is None
    assert load_oauth_token() is None

    client_path = save_oauth_client(
        {"client_id": "cid", "client_secret": "secret", "project_id": "proj"}
    )
    token_path = save_oauth_token(
        {"access_token": "tok", "refresh_token": "ref", "expires_at": 123}
    )
    assert load_oauth_client() == {
        "client_id": "cid",
        "client_secret": "secret",
        "project_id": "proj",
    }
    assert load_oauth_token() == {
        "access_token": "tok",
        "refresh_token": "ref",
        "expires_at": 123,
    }
    assert stat.S_IMODE(client_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(token_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(isolated_config.stat().st_mode) == 0o700

    assert clear_oauth_token() is True
    assert clear_oauth_token() is False
    assert load_oauth_token() is None
    assert load_oauth_client() is not None
    assert clear_oauth_client() is True
    assert clear_oauth_client() is False
    assert load_oauth_client() is None


def test_load_oauth_files_invalid_returns_none(isolated_config: Path) -> None:
    isolated_config.mkdir(parents=True)
    (isolated_config / "oauth_client.json").write_text("{bad", encoding="utf-8")
    (isolated_config / "oauth_token.json").write_text("[]", encoding="utf-8")
    assert load_oauth_client() is None
    assert load_oauth_token() is None
