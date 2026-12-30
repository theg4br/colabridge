"""Local session state persisted between CLI invocations."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .config import get_config_dir

SESSION_FILENAME = "session.json"
CONNECTION_FILENAME = "connection.json"
OAUTH_CLIENT_FILENAME = "oauth_client.json"
OAUTH_TOKEN_FILENAME = "oauth_token.json"
TAILSCALE_FILENAME = "tailscale.json"
KAGGLE_FILENAME = "kaggle.json"


def session_path() -> Path:
    """Path of the active session file."""
    return get_config_dir() / SESSION_FILENAME


def connection_path() -> Path:
    """Path of the saved Colab connection profile."""
    return get_config_dir() / CONNECTION_FILENAME


def oauth_client_path() -> Path:
    """Path of the saved Google OAuth desktop-client configuration."""
    return get_config_dir() / OAUTH_CLIENT_FILENAME


def oauth_token_path() -> Path:
    """Path of the saved Google OAuth token."""
    return get_config_dir() / OAUTH_TOKEN_FILENAME


def tailscale_path() -> Path:
    """Path of the saved Tailscale configuration (e.g. auth key)."""
    return get_config_dir() / TAILSCALE_FILENAME


def kaggle_path() -> Path:
    """Path of the saved Kaggle API credentials."""
    return get_config_dir() / KAGGLE_FILENAME


def _write_private_json(path: Path, data: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.parent.chmod(0o700)
    except OSError:
        pass
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2)
            handle.write("\n")
        try:
            tmp.chmod(0o600)
        except OSError:
            pass
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def save_session(data: dict[str, Any]) -> Path:
    """Atomically write session state with owner-only permissions."""
    return _write_private_json(session_path(), data)


def load_session() -> dict[str, Any] | None:
    """Read session state, returning None when missing or invalid."""
    return _read_json(session_path())


def save_connection(data: dict[str, Any]) -> Path:
    """Persist the last Colab connection profile with owner-only permissions."""
    return _write_private_json(connection_path(), data)


def load_connection() -> dict[str, Any] | None:
    """Read the saved Colab connection profile, if any."""
    return _read_json(connection_path())


def save_oauth_client(data: dict[str, Any]) -> Path:
    """Persist the Google OAuth client configuration with owner-only permissions."""
    return _write_private_json(oauth_client_path(), data)


def load_oauth_client() -> dict[str, Any] | None:
    """Read the saved Google OAuth client configuration, if any."""
    return _read_json(oauth_client_path())


def save_oauth_token(data: dict[str, Any]) -> Path:
    """Persist the Google OAuth token with owner-only permissions."""
    return _write_private_json(oauth_token_path(), data)


def load_oauth_token() -> dict[str, Any] | None:
    """Read the saved Google OAuth token, if any."""
    return _read_json(oauth_token_path())


def save_tailscale_config(data: dict[str, Any]) -> Path:
    """Persist Tailscale settings with owner-only permissions."""
    return _write_private_json(tailscale_path(), data)


def load_tailscale_config() -> dict[str, Any] | None:
    """Read saved Tailscale settings, if any."""
    return _read_json(tailscale_path())


def save_kaggle_config(data: dict[str, Any]) -> Path:
    """Persist Kaggle API credentials with owner-only permissions."""
    return _write_private_json(kaggle_path(), data)


def load_kaggle_config() -> dict[str, Any] | None:
    """Read saved Kaggle API credentials, if any."""
    return _read_json(kaggle_path())


def clear_kaggle_config() -> bool:
    """Delete saved Kaggle API credentials."""
    path = kaggle_path()
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def clear_oauth_token() -> bool:
    """Delete the saved Google OAuth token."""
    path = oauth_token_path()
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def clear_oauth_client() -> bool:
    """Delete the saved Google OAuth client configuration."""
    path = oauth_client_path()
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def clear_connection() -> bool:
    """Delete the saved Colab connection profile."""
    path = connection_path()
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True


def clear_session(expected_base_url: str | None = None) -> bool:
    """Remove session state.

    When ``expected_base_url`` is given, only remove the file if it still describes that
    endpoint, so an exiting ``up`` process does not delete a newer session's state.
    """
    path = session_path()
    if not path.exists():
        return False
    if expected_base_url is not None:
        current = load_session()
        if current is None or current.get("base_url") != expected_base_url:
            return False
    try:
        path.unlink()
    except FileNotFoundError:
        return False
    return True
