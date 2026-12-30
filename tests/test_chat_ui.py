from __future__ import annotations

import io
import json
from collections import deque
from typing import Any, Callable

import httpx
import pytest
from helpers import FakeOpenAIServer
from rich.console import Console

from colabridge.core.errors import ColabridgeError
from colabridge.harness import chat
from colabridge.ui import chat_ui


class FakePromptSession:
    def __init__(
        self,
        lines: list[Any],
        on_prompt: Callable[[int], None] | None = None,
    ) -> None:
        self.lines = deque(lines)
        self.on_prompt = on_prompt
        self.prompts: list[tuple[Any, ...]] = []

    def prompt(self, *args: Any, **kwargs: Any) -> str:
        self.prompts.append((args, kwargs))
        if self.on_prompt is not None:
            self.on_prompt(len(self.prompts))
        if not self.lines:
            raise EOFError
        item = self.lines.popleft()
        if isinstance(item, BaseException):
            raise item
        return str(item)


def _console() -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    console = Console(
        file=buffer,
        force_terminal=False,
        color_system=None,
        width=100,
        markup=True,
        highlight=False,
    )
    return console, buffer


def test_terminal_chat_streams_handles_commands_and_history() -> None:
    with FakeOpenAIServer(chat_chunks=["Hi", " there"]) as server:
        prompt = FakePromptSession(
            ["first", "/status", "/reset", "/help", "/nope", "second", "/quit"]
        )
        console, buffer = _console()
        chat_ui.run_terminal_chat(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "my-model",
            session={
                "local_port": 8000,
                "remote_port": 8000,
                "gpu": "Tesla T4",
            },
            console=console,
            prompt_session_factory=lambda: prompt,
            mode="chat",
        )
        output = buffer.getvalue()

        assert "colabridge" in output
        assert "my-model" in output
        assert f"http://127.0.0.1:{server.port}/v1" in output
        assert "Tesla T4" in output
        assert output.count("Hi there") == 2
        assert "Conversation reset." in output
        assert "1 user turn(s) in history" in output
        assert "Commands" in output
        assert "Unknown command /nope." in output
        assert "/status" in output

        posts = [r for r in server.requests if r["method"] == "POST"]
        assert len(posts) == 2
        first_body = json.loads(posts[0]["body"])
        second_body = json.loads(posts[1]["body"])
        assert first_body["messages"] == [{"role": "user", "content": "first"}]
        assert second_body["messages"] == [{"role": "user", "content": "second"}]
        assert second_body["model"] == "my-model"


def test_terminal_chat_error_drops_pending_message_and_recovers() -> None:
    with FakeOpenAIServer(chat_chunks=["ok"], chat_status=500) as server:
        def on_prompt(count: int) -> None:
            if count == 2:
                server.chat_status = 200

        prompt = FakePromptSession(["first", "second", "/exit"], on_prompt=on_prompt)
        console, buffer = _console()
        chat_ui.run_terminal_chat(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            console=console,
            prompt_session_factory=lambda: prompt,
            mode="chat",
        )
        output = buffer.getvalue()
        assert "error:" in output
        assert "HTTP 500" in output
        assert "ok" in output
        posts = [r for r in server.requests if r["method"] == "POST"]
        second_body = json.loads(posts[1]["body"])
        assert second_body["messages"] == [{"role": "user", "content": "second"}]


def test_terminal_chat_handles_cancel_during_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[list[dict[str, str]]] = []

    def fake_stream_chat(
        client: Any,
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, str]],
    ) -> Any:
        calls.append([dict(message) for message in messages])
        if len(calls) == 1:
            yield "partial"
            raise KeyboardInterrupt
        yield "done"

    monkeypatch.setattr(chat_ui, "stream_chat", fake_stream_chat)
    prompt = FakePromptSession(["first", "second", "/exit"])
    console, buffer = _console()
    chat_ui.run_terminal_chat(
        "http://127.0.0.1:8000/v1",
        "key",
        "model",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))),
        console=console,
        prompt_session_factory=lambda: prompt,
        mode="chat",
    )
    output = buffer.getvalue()
    assert "partial" in output
    assert "cancelled" in output
    assert "done" in output
    assert calls[1] == [{"role": "user", "content": "second"}]


def test_terminal_chat_handles_prompt_interrupt_eof_and_multiline() -> None:
    with FakeOpenAIServer(chat_chunks=["ok"]) as server:
        prompt = FakePromptSession(
            [KeyboardInterrupt(), "line1\nline2", "/exit"]
        )
        console, buffer = _console()
        chat_ui.run_terminal_chat(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            console=console,
            prompt_session_factory=lambda: prompt,
            mode="chat",
        )
        output = buffer.getvalue()
        assert "Use /exit or Ctrl+D to leave." in output
        body = json.loads(server.requests[0]["body"])
        assert body["messages"] == [{"role": "user", "content": "line1\nline2"}]

        prompt2 = FakePromptSession([EOFError()])
        console2, buffer2 = _console()
        chat_ui.run_terminal_chat(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500))),
            console=console2,
            prompt_session_factory=lambda: prompt2,
        )
        assert "colabridge" in buffer2.getvalue()


def test_terminal_chat_ignores_blank_input() -> None:
    with FakeOpenAIServer(chat_chunks=["ok"]) as server:
        prompt = FakePromptSession(["  ", "/exit"])
        console, _ = _console()
        chat_ui.run_terminal_chat(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            console=console,
            prompt_session_factory=lambda: prompt,
            mode="chat",
        )
        assert server.requests == []


def test_terminal_chat_system_prompt_and_status() -> None:
    with FakeOpenAIServer(chat_chunks=["ok"]) as server:
        prompt = FakePromptSession(["/status", "hi", "/exit"])
        console, buffer = _console()
        chat_ui.run_terminal_chat(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            system="be brief",
            console=console,
            prompt_session_factory=lambda: prompt,
            mode="chat",
        )
        body = json.loads(server.requests[0]["body"])
        assert body["messages"] == [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ]
        assert "0 user turn(s)" in buffer.getvalue()


def test_run_chat_selects_terminal_ui_or_plain_repl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terminal_calls: list[dict[str, Any]] = []
    repl_calls: list[dict[str, Any]] = []

    def fake_terminal(base_url: str, api_key: str, model: str, **kwargs: Any) -> None:
        terminal_calls.append(
            {"args": (base_url, api_key, model), "kwargs": kwargs}
        )

    def fake_repl(base_url: str, api_key: str, model: str, **kwargs: Any) -> None:
        repl_calls.append({"args": (base_url, api_key, model), "kwargs": kwargs})

    monkeypatch.setattr(chat_ui, "run_terminal_chat", fake_terminal)
    monkeypatch.setattr(chat, "run_repl", fake_repl)

    session = {"local_port": 8000}
    chat.run_chat(
        "http://x/v1",
        "key",
        "model",
        system="sys",
        session=session,
        interactive=True,
    )
    assert terminal_calls == [
        {
            "args": ("http://x/v1", "key", "model"),
            "kwargs": {"system": "sys", "session": session, "client": None},
        }
    ]
    assert repl_calls == []

    chat.run_chat(
        "http://x/v1",
        "key",
        "model",
        system="sys",
        interactive=False,
        emit=lambda *a, **k: None,
    )
    assert len(repl_calls) == 1
    assert repl_calls[0]["args"] == ("http://x/v1", "key", "model")
    assert repl_calls[0]["kwargs"]["system"] == "sys"
    assert callable(repl_calls[0]["kwargs"]["input_fn"])
    assert callable(repl_calls[0]["kwargs"]["emit"])


def test_build_prompt_session_has_ui_features() -> None:
    session = chat_ui._build_prompt_session("model", "http://127.0.0.1:8000/v1")
    assert session.completer is not None
    assert session.history is not None
    assert session.bottom_toolbar is not None


def test_stream_response_handles_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    console, _ = _console()
    client = httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)
    with pytest.raises(ColabridgeError, match="HTTP 401"):
        chat_ui.stream_response(
            console,
            client,
            "http://127.0.0.1:8000/v1",
            "key",
            "model",
            [{"role": "user", "content": "hi"}],
        )


def test_terminal_chat_agent_commands_and_tool_cards(tmp_path: Any) -> None:
    (tmp_path / "demo.txt").write_text("hello world\n", encoding="utf-8")
    step = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        step["count"] += 1
        if step["count"] == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "tc1",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": "demo.txt"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "It says hello world."}}]},
        )

    prompt = FakePromptSession(["/tools", "/mode", "/mode auto", "read demo.txt", "/exit"])
    console, buffer = _console()
    chat_ui.run_terminal_chat(
        "http://127.0.0.1:8000/v1",
        "key",
        "qwen-coder",
        workspace=tmp_path,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        console=console,
        prompt_session_factory=lambda: prompt,
    )
    output = buffer.getvalue()
    assert "Available tools" in output
    assert "read_file" in output
    assert "Current mode: ask" in output
    assert "Switched to mode: auto" in output
    assert "demo.txt" in output
    assert "It says hello world." in output


def test_compact_messages_trims_older_tool_outputs() -> None:
    long_output = "line\n" * 100
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "tool", "tool_call_id": "1", "content": long_output},
        {"role": "tool", "tool_call_id": "2", "content": long_output},
        {"role": "tool", "tool_call_id": "3", "content": long_output},
    ]
    saved = chat_ui.compact_messages(messages, keep_last_tools=2)
    assert saved > 0
    assert "[compacted by /compact]" in messages[1]["content"]
    assert messages[2]["content"] == long_output
    assert messages[3]["content"] == long_output
    assert chat_ui.compact_messages(messages, keep_last_tools=2) == 0


def test_terminal_chat_offline_mode_and_connect_callback(tmp_path: Any) -> None:
    called = {"connect": 0}
    prompt = FakePromptSession(["hello", "/tools", "/connect"])
    console, buffer = _console()
    chat_ui.run_terminal_chat(
        "",
        "",
        "not connected",
        workspace=tmp_path,
        console=console,
        prompt_session_factory=lambda: prompt,
        on_connect=lambda: called.__setitem__("connect", called["connect"] + 1),
    )
    output = buffer.getvalue()
    assert "offline" in output
    assert "Not connected to a Colab model yet." in output
    assert "Available tools" in output
    assert called["connect"] == 1
