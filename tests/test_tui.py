from __future__ import annotations

from pathlib import Path

from colabridge.agent import ToolCall
from colabridge.tools import ToolResult
from colabridge.tui import _short_path, _TUIState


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
    assert "No Colab GPU connected yet." in rendered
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
