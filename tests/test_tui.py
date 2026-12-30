from __future__ import annotations

from pathlib import Path

from colabridge.harness.agent import ToolCall
from colabridge.harness.tools import ToolResult
from colabridge.ui.tui import _short_path, _TUIState


def test_tui_state_phases_and_commands(tmp_path: Path) -> None:
    state = _TUIState(
        base_url="",
        api_key="",
        model="not connected",
        mode="ask",
        workspace=tmp_path,
        system=None,
        session=None,
    )
    assert state.phase == "welcome"
    assert state.connected is False
    rendered = "".join(text for _, text in state.render_body())
    assert "No GPU connected yet." in rendered
    assert "Connect to Colab" in rendered
    assert "Connect to Kaggle" in rendered
    assert "Connect to Colab" in rendered
    assert "rust" not in rendered.lower()

    assert state.handle_command("/connect") == "pick_model"
    assert state.phase == "pick_model"
    first = state.current_preset()
    state.move_picker(1)
    assert state.current_preset() != first
    picker_view = "".join(text for _, text in state.render_body())
    assert "Choose a model" in picker_view

    state.phase = "connecting"
    state.push_log("Bootstrapping SSH + Tailscale...")
    connecting_view = "".join(text for _, text in state.render_body())
    assert "Bootstrapping SSH + Tailscale..." in connecting_view

    state.mark_connected(
        {
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key": "sk-live",
            "model": "Qwen/Qwen2.5-3B-Instruct",
        }
    )
    assert state.phase == "chat"
    assert state.connected is True

    assert state.handle_command("/tools") == ""
    assert "read_file" in "".join(text for _, text in state.render_body())
    assert state.handle_command("/mode auto") == ""
    assert state.mode == "auto"
    assert state.handle_command("/mode invalid") == ""
    assert state.mode == "auto"
    assert state.handle_command("/status") == ""
    assert state.handle_command("/help") == ""
    assert state.handle_command("/compact") == ""
    assert state.handle_command("/reset") == ""
    assert state.handle_command("/exit") == "exit"


def test_tui_state_tool_card_diff_and_cwd(tmp_path: Path) -> None:
    sub = tmp_path / "sub"
    sub.mkdir()
    state = _TUIState(
        base_url="http://127.0.0.1:8000/v1",
        api_key="sk-test",
        model="qwen2.5-3b",
        mode="ask",
        workspace=tmp_path,
        system=None,
        session={"gpu": "Tesla T4"},
    )
    call = ToolCall(id="c1", name="edit_file", arguments={"path": "a.py"})
    result = ToolResult(
        ok=True,
        output="Edited a.py (+1 -1)",
        summary="a.py (+1 -1)",
        diff="--- a/a.py\n+++ b/a.py\n@@ -1,1 +1,1 @@\n-old\n+new\n",
        elapsed_ms=1.2,
        backend="rust",
    )
    state.append_tool_card(call, result)
    rendered = "".join(text for _, text in state.render_body())
    assert "edit_file" in rendered
    assert "1.2ms" in rendered
    assert "+new" in rendered

    assert state.handle_command(f"/cwd {sub}") == ""
    assert state.context.root == sub.resolve()
    assert _short_path(Path.home() / "demo").startswith("~/")


def test_tui_persistent_sessions_and_context_commands(
    monkeypatch: object, tmp_path: Path
) -> None:
    monkeypatch.setenv("COLABRIDGE_CONFIG_DIR", str(tmp_path / "cfg"))  # type: ignore[attr-defined]
    (tmp_path / "README.md").write_text("# Hello\n", encoding="utf-8")
    state = _TUIState(
        base_url="http://127.0.0.1:8000/v1",
        api_key="sk-test",
        model="qwen2.5-3b",
        mode="ask",
        workspace=tmp_path,
        system=None,
        session=None,
    )
    state.messages.append({"role": "user", "content": "First saved task"})
    state.messages.append({"role": "assistant", "content": "Completed first task."})
    state.persist_session()
    first_id = state.chat_session.id

    assert state.handle_command("/context") == ""
    ctx_view = "".join(text for _, text in state.render_body())
    assert "README.md" in ctx_view
    assert "tokens" in ctx_view

    assert state.handle_command("/new") == ""
    assert state.chat_session.id != first_id

    assert state.handle_command("/sessions") == ""
    assert "First saved task" in "".join(text for _, text in state.render_body())

    assert state.handle_command("/load 1") == ""
    assert state.chat_session.id == first_id
    assert "resumed: First saved task" in "".join(text for _, text in state.render_body())

    assert state.handle_command("/delete 1") == ""
    assert "deleted session: First saved task" in "".join(text for _, text in state.render_body())


def test_pick_local_port_falls_back_when_busy() -> None:
    import socket

    from colabridge.ui.tui import _pick_local_port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen(1)
        busy_port = busy.getsockname()[1]
        chosen = _pick_local_port(busy_port)
        assert chosen != busy_port
        assert chosen > 0


def test_tui_no_dir_and_cwd_none_toggle(tmp_path: Path) -> None:
    state = _TUIState(
        base_url="http://127.0.0.1:18742/v1",
        api_key="sk-test",
        model="qwen2.5-3b",
        mode="ask",
        workspace=None,
        system=None,
        session=None,
    )
    assert state.no_dir is True
    assert state.mode == "chat"
    assert "no directory" in "".join(text for _, text in state.render_body())

    # Re-attach a real directory.
    assert state.handle_command(f"/cwd {tmp_path}") == ""
    assert state.no_dir is False
    assert state.mode == "ask"
    assert state.context.root == tmp_path.resolve()

    # Detach again with /cwd none and /nodir.
    assert state.handle_command("/cwd none") == ""
    assert state.no_dir is True
    assert state.mode == "chat"

    state.no_dir = False
    state.mode = "ask"
    assert state.handle_command("/nodir") == ""
    assert state.no_dir is True
    assert state.mode == "chat"
