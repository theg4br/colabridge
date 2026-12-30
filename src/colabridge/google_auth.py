"""Google OAuth 2.0 desktop-client authentication for the official Colab API."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from .errors import ColabridgeError
from .state import (
    clear_oauth_token,
    load_oauth_client,
    load_oauth_token,
    save_oauth_client,
    save_oauth_token,
)

COLAB_SCOPE = "https://www.googleapis.com/auth/colaboratory"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"

ENV_CLIENT_ID = "COLABRIDGE_GOOGLE_CLIENT_ID"
ENV_CLIENT_SECRET = "COLABRIDGE_GOOGLE_CLIENT_SECRET"
ENV_PROJECT_ID = "COLABRIDGE_GOOGLE_PROJECT_ID"

_FIELD_ENV_VARS = {
    "client_id": ENV_CLIENT_ID,
    "client_secret": ENV_CLIENT_SECRET,
    "project_id": ENV_PROJECT_ID,
}

Emit = Callable[[str], None]


@dataclass(frozen=True)
class OAuthClientConfig:
    """Google Cloud OAuth desktop-client settings used for the Colab API."""

    client_id: str
    client_secret: str
    project_id: str


def oauth_client_values() -> dict[str, str]:
    """Return saved OAuth client fields merged with environment overrides."""
    stored = load_oauth_client() or {}
    values: dict[str, str] = {}
    for field, env_var in _FIELD_ENV_VARS.items():
        saved_value = stored.get(field)
        if isinstance(saved_value, str) and saved_value.strip():
            values[field] = saved_value.strip()
        env_value = os.environ.get(env_var)
        if env_value and env_value.strip():
            values[field] = env_value.strip()
    return values


def load_oauth_client_config() -> OAuthClientConfig | None:
    """Return the complete OAuth client configuration, or None when incomplete."""
    values = oauth_client_values()
    if not all(values.get(field) for field in ("client_id", "client_secret", "project_id")):
        return None
    return OAuthClientConfig(
        client_id=values["client_id"],
        client_secret=values["client_secret"],
        project_id=values["project_id"],
    )


def save_oauth_client_config(values: Mapping[str, str]) -> None:
    """Persist OAuth client fields, preserving previously saved values."""
    stored = load_oauth_client() or {}
    merged = {
        field: str(stored[field]).strip()
        for field in ("client_id", "client_secret", "project_id")
        if isinstance(stored.get(field), str) and str(stored[field]).strip()
    }
    for field in ("client_id", "client_secret", "project_id"):
        value = values.get(field)
        if isinstance(value, str) and value.strip():
            merged[field] = value.strip()
    if not merged:
        return
    save_oauth_client(merged)


def read_client_secrets_file(path: Path) -> dict[str, str]:
    """Parse a downloaded Google OAuth desktop-client JSON file."""
    try:
        raw = Path(path).expanduser().read_text(encoding="utf-8")
    except OSError as exc:
        raise ColabridgeError(f"Could not read OAuth client secrets file {path}: {exc}") from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ColabridgeError(f"OAuth client secrets file {path} is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ColabridgeError(f"OAuth client secrets file {path} must contain a JSON object.")
    section = payload.get("installed") or payload.get("web") or payload
    if not isinstance(section, dict):
        raise ColabridgeError(f"OAuth client secrets file {path} has an unexpected format.")
    values: dict[str, str] = {}
    for field in ("client_id", "client_secret"):
        value = section.get(field)
        if isinstance(value, str) and value.strip():
            values[field] = value.strip()
    project_id = section.get("project_id") or payload.get("project_id")
    if isinstance(project_id, str) and project_id.strip():
        values["project_id"] = project_id.strip()
    if not values.get("client_id") or not values.get("client_secret"):
        raise ColabridgeError(
            f"OAuth client secrets file {path} is missing client_id or client_secret."
        )
    return values


def token_expired(
    token: Mapping[str, Any] | None, *, now: float | None = None, skew: float = 60.0
) -> bool:
    """Return True when the access token is missing or within ``skew`` seconds of expiry."""
    if not token or not isinstance(token.get("access_token"), str) or not token["access_token"]:
        return True
    try:
        expires_at = float(token.get("expires_at", 0))
    except (TypeError, ValueError):
        return True
    current = time.time() if now is None else now
    return current >= expires_at - skew


def _post_token(
    data: Mapping[str, str],
    *,
    http_client: httpx.Client | None,
    timeout: float = 30.0,
) -> dict[str, Any]:
    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=timeout)
    try:
        response = client.post(GOOGLE_TOKEN_URL, data=dict(data), timeout=timeout)
    except httpx.HTTPError as exc:
        raise ColabridgeError(f"Could not reach Google OAuth: {exc}") from exc
    finally:
        if owns_client:
            client.close()
    try:
        payload = response.json()
    except ValueError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    if response.status_code >= 400 or "error" in payload:
        error = str(payload.get("error") or f"HTTP {response.status_code}")
        description = str(payload.get("error_description") or "").strip()
        detail = f"{error}: {description}" if description else error
        raise ColabridgeError(f"Google OAuth token request failed ({detail}).")
    if not isinstance(payload.get("access_token"), str) or not payload["access_token"]:
        raise ColabridgeError("Google OAuth token response did not include an access token.")
    return payload


def _store_token(
    payload: Mapping[str, Any],
    *,
    previous: Mapping[str, Any] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    expires_in = payload.get("expires_in", 3600)
    try:
        expires_seconds = int(expires_in)
    except (TypeError, ValueError):
        expires_seconds = 3600
    current = time.time() if now is None else now
    token: dict[str, Any] = {
        "access_token": str(payload["access_token"]),
        "token_type": str(payload.get("token_type") or "Bearer"),
        "scope": str(payload.get("scope") or (previous or {}).get("scope") or COLAB_SCOPE),
        "expires_at": int(current + max(expires_seconds, 0)),
    }
    refresh_token = payload.get("refresh_token") or (previous or {}).get("refresh_token")
    if isinstance(refresh_token, str) and refresh_token:
        token["refresh_token"] = refresh_token
    save_oauth_token(token)
    return token


def refresh_access_token(
    client_config: OAuthClientConfig,
    token: Mapping[str, Any],
    *,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Use the saved refresh token to obtain a new access token and persist it."""
    refresh_token = token.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token:
        raise ColabridgeError(
            "No Google refresh token is saved. Run 'colabridge auth' to sign in again."
        )
    payload = _post_token(
        {
            "client_id": client_config.client_id,
            "client_secret": client_config.client_secret,
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
        http_client=http_client,
    )
    return _store_token(payload, previous=token)


class _OAuthCallbackHandler(BaseHTTPRequestHandler):
    """Receive the one-time OAuth redirect on localhost."""

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        parsed = urlparse(self.path)
        if parsed.path != "/":
            self.send_response(404)
            self.end_headers()
            return
        self.server.oauth_result = parse_qs(  # type: ignore[attr-defined]
            parsed.query, keep_blank_values=True
        )
        body = (
            "<!doctype html><html><body style=\"font-family: sans-serif; padding: 2rem;\">"
            "<h2>colabridge is signed in to Google</h2>"
            "<p>You can close this tab and return to your terminal.</p>"
            "</body></html>"
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        # Keep the terminal clean; OAuth query parameters must never be logged.
        return


def _first(params: Mapping[str, list[str]], key: str) -> str | None:
    values = params.get(key)
    if not values:
        return None
    return values[0]


def login_oauth(
    client_config: OAuthClientConfig,
    *,
    emit: Emit = print,
    open_browser: Callable[[str], Any] = webbrowser.open,
    http_client: httpx.Client | None = None,
    timeout: float = 180.0,
) -> dict[str, Any]:
    """Run the OAuth authorization-code + PKCE desktop flow and save the token."""
    verifier = secrets.token_urlsafe(64)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    state = secrets.token_urlsafe(24)

    server = HTTPServer(("127.0.0.1", 0), _OAuthCallbackHandler)
    server.oauth_result = None  # type: ignore[attr-defined]
    port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}/"
    auth_url = GOOGLE_AUTH_URL + "?" + urlencode(
        {
            "client_id": client_config.client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": COLAB_SCOPE,
            "access_type": "offline",
            "prompt": "consent",
            "include_granted_scopes": "true",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
    )
    try:
        emit("Open this URL in a browser to authorize colabridge for Google Colab:")
        emit(auth_url)
        try:
            open_browser(auth_url)
        except Exception:  # noqa: BLE001 - the printed URL is still usable
            pass
        emit("Waiting for Google sign-in in your browser...")

        deadline = time.monotonic() + timeout
        while getattr(server, "oauth_result", None) is None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            server.timeout = min(1.0, max(remaining, 0.01))
            server.handle_request()
        result = getattr(server, "oauth_result", None)
    finally:
        server.server_close()

    if not isinstance(result, dict):
        raise ColabridgeError(
            "Timed out waiting for Google sign-in. Run 'colabridge auth' and try again."
        )
    error = _first(result, "error")
    if error:
        description = _first(result, "error_description") or ""
        detail = f"{error}: {description}" if description else error
        raise ColabridgeError(f"Google authorization failed ({detail}).")
    received_state = _first(result, "state") or ""
    if not secrets.compare_digest(received_state, state):
        raise ColabridgeError("Google authorization failed: OAuth state mismatch.")
    code = _first(result, "code")
    if not code:
        raise ColabridgeError("Google authorization failed: no authorization code returned.")

    payload = _post_token(
        {
            "client_id": client_config.client_id,
            "client_secret": client_config.client_secret,
            "code": code,
            "code_verifier": verifier,
            "grant_type": "authorization_code",
            "redirect_uri": redirect_uri,
        },
        http_client=http_client,
    )
    token = _store_token(payload)
    if not token.get("refresh_token"):
        emit(
            "Warning: Google did not return a refresh token; you may need to sign in "
            "again after the access token expires."
        )
    return token


def ensure_google_auth(
    *,
    interactive: bool = True,
    emit: Emit = print,
    open_browser: Callable[[str], Any] = webbrowser.open,
    http_client: httpx.Client | None = None,
    timeout: float = 180.0,
) -> str:
    """Return a valid access token, refreshing or signing in when needed."""
    client_config = load_oauth_client_config()
    if client_config is None:
        raise ColabridgeError(
            "Google OAuth is not configured. Run 'colabridge auth' and provide an OAuth "
            "desktop client ID, client secret, and Google Cloud project ID with the "
            "Colab API enabled."
        )
    token = load_oauth_token()
    if token is not None and not token_expired(token):
        return str(token["access_token"])

    if token is not None and token.get("refresh_token"):
        try:
            refreshed = refresh_access_token(client_config, token, http_client=http_client)
            return str(refreshed["access_token"])
        except ColabridgeError as exc:
            if not interactive:
                raise ColabridgeError(
                    f"Saved Google sign-in could not be refreshed ({exc}). "
                    "Run 'colabridge auth' to sign in again."
                ) from exc
            emit(f"Saved Google sign-in could not be refreshed ({exc}); signing in again...")

    if not interactive:
        raise ColabridgeError("Not signed in to Google. Run 'colabridge auth' first.")
    token = login_oauth(
        client_config,
        emit=emit,
        open_browser=open_browser,
        http_client=http_client,
        timeout=timeout,
    )
    return str(token["access_token"])


def logout_google() -> bool:
    """Forget the saved Google token (client configuration is kept)."""
    return clear_oauth_token()


def oauth_status() -> dict[str, Any]:
    """Return a non-secret summary of OAuth configuration and token state."""
    values = oauth_client_values()
    token = load_oauth_token()
    complete = all(values.get(field) for field in ("client_id", "client_secret", "project_id"))
    return {
        "configured": complete,
        "project_id": values.get("project_id"),
        "signed_in": bool(token and token.get("access_token")),
        "refresh_token": bool(token and token.get("refresh_token")),
        "expired": token_expired(token) if token else True,
        "expires_at": token.get("expires_at") if token else None,
    }
