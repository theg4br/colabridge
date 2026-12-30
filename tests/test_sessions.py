from __future__ import annotations

import stat
from pathlib import Path

import pytest

from colabridge.harness.sessions import (
    auto_title,
    create_chat_session,
    delete_chat_session,
    estimate_tokens,
    format_tokens,
    list_chat_sessions,
    load_chat_session,
    load_workspace_context,
    save_chat_session,
)


def test_session_crud_permissions_and_auto_title(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("COLABRIDGE_CONFIG_DIR", str(tmp_path / "cfg"))
    session = create_chat_session(
        model="qwen2.5-3b",
        workspace=tmp_path,
        mode="ask",
        messages=[
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Inspect README.md and summarize the project"},
            {"role": "assistant", "content": "Done!"},
        ],
    )
    saved_path = save_chat_session(session)
    assert saved_path.is_file()
    assert stat.S_IMODE(saved_path.stat().st_mode) == 0o600
    assert session.title == "Inspect README.md and summarize the project"
    assert session.turns == 1

    loaded = load_chat_session(session.id)
    assert loaded is not None
    assert loaded.id == session.id
    assert loaded.title == session.title
    assert len(loaded.messages) == 3

    listed = list_chat_sessions()
    assert [s.id for s in listed] == [session.id]

    assert delete_chat_session(session.id) is True
    assert delete_chat_session(session.id) is False
    assert load_chat_session(session.id) is None
    assert load_chat_session("../../../etc/passwd") is None


def test_auto_title_and_token_formatting() -> None:
    assert auto_title("") == "New chat"
    assert auto_title("  hi   there  ") == "hi there"
    long_title = auto_title("word " * 30, max_len=20)
    assert len(long_title) <= 20
    assert long_title.endswith("…")

    assert format_tokens(estimate_tokens([{"role": "user", "content": "a" * 400}])) == "100"
    assert format_tokens(1500) == "1.5k"


def test_load_workspace_context_reads_docs_and_skips_ignored(tmp_path: Path) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / "src").mkdir()
    (tmp_path / "AGENTS.md").write_text("# Rules\nAlways test.\n", encoding="utf-8")
    (tmp_path / "README.md").write_text("# Demo\nHello.\n", encoding="utf-8")

    text, loaded = load_workspace_context(tmp_path)
    assert loaded == ["AGENTS.md", "README.md"]
    assert "Top-level layout:" in text
    assert ".git" not in text
    assert "Always test." in text
    assert "Hello." in text
