from __future__ import annotations

import base64
import hashlib
import json
import stat
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx
import pytest

from colabridge.auth import google_auth
from colabridge.auth.google_auth import (
    ENV_CLIENT_ID,
    ENV_CLIENT_SECRET,
    ENV_PROJECT_ID,
    GOOGLE_REVOKE_URL,
    GOOGLE_TOKEN_URL,
    OAuthClientConfig,
    discover_client_secrets_file,
    ensure_google_auth,
    load_oauth_client_config,
    login_oauth,
    logout_google,
    oauth_client_values,
    oauth_status,
    read_client_secrets_file,
    refresh_access_token,
    revoke_token,
    save_oauth_client_config,
    token_expired,
)
from colabridge.core.errors import ColabridgeError
from colabridge.core.state import (
    clear_oauth_token,
    load_oauth_client,
    load_oauth_token,
    oauth_client_path,
    oauth_token_path,
    save_oauth_token,
)


@pytest.fixture(autouse=True)
def isolated_oauth(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    config_dir = tmp_path / "config"
    monkeypatch.setenv("COLABRIDGE_CONFIG_DIR", str(config_dir))
    for name in (ENV_CLIENT_ID, ENV_CLIENT_SECRET, ENV_PROJECT_ID):
        monkeypatch.delenv(name, raising=False)
    return config_dir


def _client_config() -> OAuthClientConfig:
    return OAuthClientConfig(
        client_id="client-id", client_secret="client-secret", project_id="project-1"
    )


def _mock_client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_save_and_load_oauth_client_merges_and_restricts_permissions(
    isolated_oauth: Path,
) -> None:
    save_oauth_client_config(
        {"client_id": " cid ", "client_secret": "secret", "project_id": "proj"}
    )
    path = oauth_client_path()
    assert path == isolated_oauth / "oauth_client.json"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert load_oauth_client() == {
        "client_id": "cid",
        "client_secret": "secret",
        "project_id": "proj",
    }
    save_oauth_client_config({"project_id": "proj-2"})
    assert load_oauth_client() == {
        "client_id": "cid",
        "client_secret": "secret",
        "project_id": "proj-2",
    }
    config = load_oauth_client_config()
    assert config == OAuthClientConfig("cid", "secret", "proj-2")


def test_oauth_client_env_values_override_saved_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_oauth_client_config(
        {"client_id": "saved-cid", "client_secret": "saved-secret", "project_id": "saved"}
    )
    monkeypatch.setenv(ENV_CLIENT_ID, "env-cid")
    monkeypatch.setenv(ENV_PROJECT_ID, " env-proj ")
    values = oauth_client_values()
    assert values == {
        "client_id": "env-cid",
        "client_secret": "saved-secret",
        "project_id": "env-proj",
    }
    config = load_oauth_client_config()
    assert config is not None
    assert config.client_id == "env-cid"
    assert config.project_id == "env-proj"


def test_load_oauth_client_config_requires_all_fields() -> None:
    save_oauth_client_config({"client_id": "cid", "client_secret": "secret"})
    assert load_oauth_client_config() is None


def test_read_client_secrets_file_parses_installed_section(tmp_path: Path) -> None:
    path = tmp_path / "client.json"
    path.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "cid",
                    "client_secret": "secret",
                    "project_id": "proj",
                }
            }
        ),
        encoding="utf-8",
    )
    assert read_client_secrets_file(path) == {
        "client_id": "cid",
        "client_secret": "secret",
        "project_id": "proj",
    }


@pytest.mark.parametrize(
    ("content", "match"),
    [
        ("{not json", "not valid JSON"),
        ("[]", "must contain a JSON object"),
        ('{"installed": {"client_id": "cid"}}', "missing client_id or client_secret"),
    ],
)
def test_read_client_secrets_file_rejects_invalid_files(
    tmp_path: Path, content: str, match: str
) -> None:
    path = tmp_path / "client.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ColabridgeError, match=match):
        read_client_secrets_file(path)


def test_read_client_secrets_file_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ColabridgeError, match="Could not read OAuth client secrets"):
        read_client_secrets_file(tmp_path / "missing.json")


def test_token_expired_boundaries() -> None:
    assert token_expired(None)
    assert token_expired({"expires_at": 1000})
    assert token_expired({"access_token": "tok", "expires_at": 1000}, now=940)
    assert not token_expired({"access_token": "tok", "expires_at": 1000}, now=930)
    assert token_expired({"access_token": "tok", "expires_at": "bad"})
    assert token_expired({"access_token": "tok"})


def test_refresh_access_token_success_preserves_refresh_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(google_auth.time, "time", lambda: 1000.0)
    captured: dict[str, list[str]] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == GOOGLE_TOKEN_URL
        captured.update(parse_qs(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "access_token": "new-access",
                "expires_in": 3600,
                "scope": "https://www.googleapis.com/auth/colaboratory",
                "token_type": "Bearer",
            },
        )

    previous = {
        "access_token": "old-access",
        "refresh_token": "refresh-1",
        "expires_at": 10,
        "scope": "old-scope",
    }
    with _mock_client(handler) as client:
        token = refresh_access_token(_client_config(), previous, http_client=client)

    assert captured["grant_type"] == ["refresh_token"]
    assert captured["client_id"] == ["client-id"]
    assert captured["client_secret"] == ["client-secret"]
    assert captured["refresh_token"] == ["refresh-1"]
    assert token == {
        "access_token": "new-access",
        "token_type": "Bearer",
        "scope": "https://www.googleapis.com/auth/colaboratory",
        "expires_at": 4600,
        "refresh_token": "refresh-1",
    }
    assert load_oauth_token() == token


def test_refresh_access_token_requires_saved_refresh_token() -> None:
    with pytest.raises(ColabridgeError, match="No Google refresh token is saved"):
        refresh_access_token(
            _client_config(),
            {"access_token": "old", "expires_at": 0},
            http_client=_mock_client(lambda request: httpx.Response(500)),
        )


def test_refresh_access_token_reports_google_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": "invalid_grant",
                "error_description": "Token has been expired or revoked.",
            },
        )

    with _mock_client(handler) as client:
        with pytest.raises(
            ColabridgeError, match="invalid_grant: Token has been expired or revoked"
        ):
            refresh_access_token(
                _client_config(),
                {"access_token": "old", "refresh_token": "r", "expires_at": 0},
                http_client=client,
            )


def test_refresh_access_token_handles_network_and_missing_token() -> None:
    def failing(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route", request=request)

    with _mock_client(failing) as client:
        with pytest.raises(ColabridgeError, match="Could not reach Google OAuth"):
            refresh_access_token(
                _client_config(),
                {"access_token": "old", "refresh_token": "r", "expires_at": 0},
                http_client=client,
            )

    with _mock_client(lambda request: httpx.Response(200, json={"expires_in": 10})) as client:
        with pytest.raises(ColabridgeError, match="did not include an access token"):
            refresh_access_token(
                _client_config(),
                {"access_token": "old", "refresh_token": "r", "expires_at": 0},
                http_client=client,
            )


def _run_browser_callback(
    auth_url: str,
    *,
    query_override: dict[str, str] | None = None,
    page_sink: dict[str, Any] | None = None,
) -> list[threading.Thread]:
    parsed = urlparse(auth_url)
    query = parse_qs(parsed.query)
    redirect_uri = query["redirect_uri"][0]
    callback_query = {"code": "auth-code", "state": query["state"][0]}
    if query_override is not None:
        callback_query = query_override
    callback_url = redirect_uri + "?" + urlencode(callback_query)

    def fetch() -> None:
        time.sleep(0.05)
        with urllib.request.urlopen(callback_url, timeout=5) as response:
            body = response.read().decode("utf-8")
            if page_sink is not None:
                page_sink["status"] = response.status
                page_sink["body"] = body

    thread = threading.Thread(target=fetch, daemon=True)
    thread.start()
    return [thread]


def test_login_oauth_pkce_loopback_flow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(google_auth.time, "time", lambda: 2000.0)
    auth_query: dict[str, list[str]] = {}
    token_request: dict[str, list[str]] = {}
    page: dict[str, Any] = {}
    threads: list[threading.Thread] = []

    def fake_open_browser(url: str) -> bool:
        parsed = urlparse(url)
        assert parsed.scheme == "https"
        assert parsed.netloc == "accounts.google.com"
        auth_query.update(parse_qs(parsed.query))
        threads.extend(_run_browser_callback(url, page_sink=page))
        return True

    def handler(request: httpx.Request) -> httpx.Response:
        token_request.update(parse_qs(request.content.decode("utf-8")))
        return httpx.Response(
            201,
            json={
                "access_token": "access-1",
                "refresh_token": "refresh-1",
                "expires_in": 1800,
                "token_type": "Bearer",
            },
        )

    lines: list[str] = []
    with _mock_client(handler) as client:
        token = login_oauth(
            _client_config(),
            emit=lines.append,
            open_browser=fake_open_browser,
            http_client=client,
        )
    for thread in threads:
        thread.join(timeout=5)

    assert token["access_token"] == "access-1"
    assert token["refresh_token"] == "refresh-1"
    assert token["expires_at"] == 3800
    assert load_oauth_token() == token
    assert auth_query["client_id"] == ["client-id"]
    assert auth_query["scope"] == ["https://www.googleapis.com/auth/colaboratory"]
    assert auth_query["access_type"] == ["offline"]
    assert auth_query["prompt"] == ["consent"]
    assert auth_query["code_challenge_method"] == ["S256"]
    assert auth_query["redirect_uri"][0].startswith("http://127.0.0.1:")

    verifier = token_request["code_verifier"][0]
    expected_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )
    assert auth_query["code_challenge"] == [expected_challenge]
    assert token_request["grant_type"] == ["authorization_code"]
    assert token_request["code"] == ["auth-code"]
    assert token_request["redirect_uri"] == auth_query["redirect_uri"]
    assert token_request["client_id"] == ["client-id"]
    assert token_request["client_secret"] == ["client-secret"]
    assert page["status"] == 200
    assert "signed in" in page["body"]
    assert any("Open this URL" in line for line in lines)


def test_login_oauth_no_refresh_token_warns() -> None:
    threads: list[threading.Thread] = []
    lines: list[str] = []

    def fake_open_browser(url: str) -> bool:
        threads.extend(_run_browser_callback(url))
        return True

    with _mock_client(
        lambda request: httpx.Response(
            200, json={"access_token": "only-access", "expires_in": 3600}
        )
    ) as client:
        token = login_oauth(
            _client_config(),
            emit=lines.append,
            open_browser=fake_open_browser,
            http_client=client,
        )
    for thread in threads:
        thread.join(timeout=5)
    assert token["access_token"] == "only-access"
    assert "refresh_token" not in token
    assert any("did not return a refresh token" in line for line in lines)


def test_login_oauth_callback_error() -> None:
    threads: list[threading.Thread] = []

    def fake_open_browser(url: str) -> bool:
        state = parse_qs(urlparse(url).query)["state"][0]
        threads.extend(
            _run_browser_callback(
                url,
                query_override={
                    "error": "access_denied",
                    "error_description": "User denied",
                    "state": state,
                },
            )
        )
        return True

    with pytest.raises(ColabridgeError, match="access_denied: User denied"):
        login_oauth(
            _client_config(),
            emit=lambda line: None,
            open_browser=fake_open_browser,
            http_client=_mock_client(lambda request: httpx.Response(500)),
        )
    for thread in threads:
        thread.join(timeout=5)


def test_login_oauth_rejects_state_mismatch() -> None:
    threads: list[threading.Thread] = []

    def fake_open_browser(url: str) -> bool:
        threads.extend(
            _run_browser_callback(
                url, query_override={"code": "auth-code", "state": "wrong-state"}
            )
        )
        return True

    with pytest.raises(ColabridgeError, match="state mismatch"):
        login_oauth(
            _client_config(),
            emit=lambda line: None,
            open_browser=fake_open_browser,
            http_client=_mock_client(lambda request: httpx.Response(500)),
        )
    for thread in threads:
        thread.join(timeout=5)


def test_login_oauth_requires_code_and_times_out() -> None:
    threads: list[threading.Thread] = []

    def fake_open_browser(url: str) -> bool:
        state = parse_qs(urlparse(url).query)["state"][0]
        threads.extend(
            _run_browser_callback(url, query_override={"state": state})
        )
        return True

    with pytest.raises(ColabridgeError, match="no authorization code"):
        login_oauth(
            _client_config(),
            emit=lambda line: None,
            open_browser=fake_open_browser,
            http_client=_mock_client(lambda request: httpx.Response(500)),
        )
    for thread in threads:
        thread.join(timeout=5)

    with pytest.raises(ColabridgeError, match="Timed out waiting for Google sign-in"):
        login_oauth(
            _client_config(),
            emit=lambda line: None,
            open_browser=lambda url: False,
            http_client=_mock_client(lambda request: httpx.Response(500)),
            timeout=0.05,
        )


def test_ensure_google_auth_uses_valid_saved_token() -> None:
    save_oauth_client_config(
        {"client_id": "cid", "client_secret": "secret", "project_id": "proj"}
    )
    save_oauth_token(
        {
            "access_token": "cached",
            "expires_at": int(time.time()) + 3600,
            "refresh_token": "refresh-1",
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("no network call expected")

    with _mock_client(handler) as client:
        token = ensure_google_auth(interactive=False, http_client=client)
    assert token == "cached"


def test_ensure_google_auth_refreshes_expired_token() -> None:
    save_oauth_client_config(
        {"client_id": "cid", "client_secret": "secret", "project_id": "proj"}
    )
    save_oauth_token(
        {"access_token": "old", "expires_at": 0, "refresh_token": "refresh-1"}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"access_token": "refreshed", "expires_in": 3600}
        )

    with _mock_client(handler) as client:
        token = ensure_google_auth(interactive=False, http_client=client)
    assert token == "refreshed"
    saved = load_oauth_token()
    assert saved is not None
    assert saved["access_token"] == "refreshed"
    assert saved["refresh_token"] == "refresh-1"


def test_ensure_google_auth_requires_config_and_sign_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with pytest.raises(ColabridgeError, match="Google OAuth is not configured"):
        ensure_google_auth(interactive=False)

    save_oauth_client_config(
        {"client_id": "cid", "client_secret": "secret", "project_id": "proj"}
    )
    with pytest.raises(ColabridgeError, match="Not signed in to Google"):
        ensure_google_auth(interactive=False)

    monkeypatch.setattr(
        google_auth,
        "login_oauth",
        lambda config, **kwargs: {"access_token": "from-login"},
    )
    assert ensure_google_auth(interactive=True, emit=lambda line: None) == "from-login"


def test_ensure_google_auth_relogs_in_when_refresh_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_oauth_client_config(
        {"client_id": "cid", "client_secret": "secret", "project_id": "proj"}
    )
    save_oauth_token(
        {"access_token": "old", "expires_at": 0, "refresh_token": "refresh-1"}
    )
    lines: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400, json={"error": "invalid_grant", "error_description": "revoked"}
        )

    def fake_login(config: OAuthClientConfig, **kwargs: Any) -> dict[str, Any]:
        assert config.client_id == "cid"
        return {"access_token": "after-login"}

    monkeypatch.setattr(google_auth, "login_oauth", fake_login)
    with _mock_client(handler) as client:
        token = ensure_google_auth(interactive=True, emit=lines.append, http_client=client)
    assert token == "after-login"
    assert any("signing in again" in line for line in lines)


def test_ensure_google_auth_non_interactive_refresh_failure() -> None:
    save_oauth_client_config(
        {"client_id": "cid", "client_secret": "secret", "project_id": "proj"}
    )
    save_oauth_token(
        {"access_token": "old", "expires_at": 0, "refresh_token": "refresh-1"}
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400, json={"error": "invalid_grant", "error_description": "revoked"}
        )

    with _mock_client(handler) as client:
        with pytest.raises(ColabridgeError, match="could not be refreshed"):
            ensure_google_auth(interactive=False, http_client=client)


def test_oauth_status_and_logout() -> None:
    save_oauth_client_config(
        {"client_id": "cid", "client_secret": "secret", "project_id": "proj"}
    )
    save_oauth_token(
        {
            "access_token": "cached",
            "expires_at": int(time.time()) + 3600,
            "refresh_token": "refresh-1",
        }
    )
    info = oauth_status()
    assert info["configured"] is True
    assert info["project_id"] == "proj"
    assert info["signed_in"] is True
    assert info["refresh_token"] is True
    assert info["expired"] is False

    assert logout_google() is True
    assert logout_google() is False
    assert load_oauth_token() is None
    assert load_oauth_client() is not None
    assert oauth_status()["signed_in"] is False
    assert clear_oauth_token() is False
    assert oauth_token_path().name == "oauth_token.json"


def test_discover_client_secrets_file_picks_newest_valid(tmp_path: Path) -> None:
    bad = tmp_path / "client_secret_bad.json"
    bad.write_text("{not-json", encoding="utf-8")

    older = tmp_path / "client_secret_old.json"
    older.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "old-id",
                    "client_secret": "old-secret",
                    "project_id": "old-proj",
                }
            }
        ),
        encoding="utf-8",
    )
    newer = tmp_path / "client_secret_new.json"
    newer.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "new-id",
                    "client_secret": "new-secret",
                    "project_id": "new-proj",
                }
            }
        ),
        encoding="utf-8",
    )
    now = time.time()
    import os

    os.utime(older, (now - 100, now - 100))
    os.utime(newer, (now, now))

    assert discover_client_secrets_file([tmp_path]) == newer
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert discover_client_secrets_file([empty_dir]) is None


def test_revoke_token_and_logout_with_revoke_and_clear_client() -> None:
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.content.decode("utf-8")))
        return httpx.Response(200)

    save_oauth_client_config(
        {"client_id": "cid", "client_secret": "secret", "project_id": "proj"}
    )
    save_oauth_token(
        {
            "access_token": "acc-1",
            "expires_at": int(time.time()) + 3600,
            "refresh_token": "ref-1",
        }
    )
    with _mock_client(handler) as client:
        assert revoke_token({"refresh_token": "ref-1"}, http_client=client) is True
        assert logout_google(revoke=True, clear_client=True, http_client=client) is True

    assert len(seen) == 2
    assert seen[0][0] == GOOGLE_REVOKE_URL
    assert "token=ref-1" in seen[0][1]
    assert load_oauth_token() is None
    assert load_oauth_client() is None
