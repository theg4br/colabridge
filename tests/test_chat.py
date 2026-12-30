from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from helpers import FakeOpenAIServer
from typer.testing import CliRunner

from colabridge import cli
from colabridge.core.errors import ColabridgeError
from colabridge.core.state import load_session, save_session
from colabridge.harness.chat import run_prompt, run_repl, stream_chat

runner = CliRunner()
BASH = shutil.which("bash")


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("COLABRIDGE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("COLABRIDGE_DATA_DIR", str(tmp_path / "data"))
    for name in (
        "COLABRIDGE_HOST",
        "COLABRIDGE_PASSWORD",
        "COLABRIDGE_API_KEY",
        "HF_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def _out(result: Any) -> str:
    return result.output + getattr(result, "stderr", "")


def _mock_client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)


def _session(port: int, model: str = "served-model", api_key: str = "session-key") -> dict:
    return {
        "host": "abc.trycloudflare.com",
        "password": "pw",
        "api_key": api_key,
        "base_url": f"http://127.0.0.1:{port}/v1",
        "model": "org/model",
        "served_model_name": model,
        "local_port": port,
        "remote_port": 8000,
    }


def test_stream_chat_sends_expected_request_and_yields_deltas() -> None:
    with FakeOpenAIServer(chat_chunks=["Hi", " there"]) as server:
        with httpx.Client(trust_env=False, timeout=5) as client:
            chunks = list(
                stream_chat(
                    client,
                    f"http://127.0.0.1:{server.port}/v1/",
                    "secret-key",
                    "my-model",
                    [{"role": "user", "content": "hello"}],
                )
            )
        assert chunks == ["Hi", " there"]
        request = server.requests[0]
        assert request["path"] == "/v1/chat/completions"
        headers = {key.lower(): value for key, value in request["headers"].items()}
        assert headers["authorization"] == "Bearer secret-key"
        assert json.loads(request["body"]) == {
            "model": "my-model",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": True,
        }


def test_stream_chat_non_streaming_json_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "choices": [
                    {"message": {"role": "assistant", "content": "full answer"}}
                ]
            },
        )

    with _mock_client(handler) as client:
        chunks = list(stream_chat(client, "http://127.0.0.1:8000/v1", "k", "m", []))
    assert chunks == ["full answer"]


def test_stream_chat_handles_content_list_fallback() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "part1"},
                                {"type": "text", "text": "part2"},
                            ]
                        }
                    }
                ]
            },
        )

    with _mock_client(handler) as client:
        chunks = list(stream_chat(client, "http://127.0.0.1:8000/v1", "k", "m", []))
    assert chunks == ["part1part2"]


def test_stream_chat_http_error_includes_server_message() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "invalid api key"}})

    with _mock_client(handler) as client:
        with pytest.raises(ColabridgeError, match="HTTP 401.*invalid api key"):
            list(stream_chat(client, "http://127.0.0.1:8000/v1", "k", "m", []))


def test_stream_chat_http_error_plain_body() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, text="bad gateway")

    with _mock_client(handler) as client:
        with pytest.raises(ColabridgeError, match="HTTP 502.*bad gateway"):
            list(stream_chat(client, "http://127.0.0.1:8000/v1", "k", "m", []))


def test_stream_chat_invalid_sse_payload() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="data: {not json}\n\n",
        )

    with _mock_client(handler) as client:
        with pytest.raises(ColabridgeError, match="Invalid streamed payload"):
            list(stream_chat(client, "http://127.0.0.1:8000/v1", "k", "m", []))


def test_stream_chat_connection_failure() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with _mock_client(handler) as client:
        with pytest.raises(ColabridgeError, match="Could not reach the OpenAI endpoint"):
            list(stream_chat(client, "http://127.0.0.1:8000/v1", "k", "m", []))


def test_stream_chat_missing_choices_in_json_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "application/json"}, json={"choices": []}
        )

    with _mock_client(handler) as client:
        with pytest.raises(ColabridgeError, match="missing choices"):
            list(stream_chat(client, "http://127.0.0.1:8000/v1", "k", "m", []))


def test_run_prompt_streams_and_builds_messages() -> None:
    with FakeOpenAIServer(chat_chunks=["A", "B"]) as server:
        emitted: list[tuple[str, str]] = []

        def emit(text: str = "", end: str = "\n") -> None:
            emitted.append((text, end))

        text = run_prompt(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            "question",
            system="sys",
            emit=emit,
        )
        assert text == "AB"
        assert "".join(part for part, _ in emitted[:-1]) == "AB"
        assert emitted[-1] == ("", "\n")
        body = json.loads(server.requests[0]["body"])
        assert body["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "question"},
        ]


def test_repl_streams_reset_and_exit() -> None:
    with FakeOpenAIServer(chat_chunks=["Hello", "!"]) as server:
        scripted = iter(["hi", "/reset", "again", "/exit"])
        prompts: list[str] = []

        def input_fn(prompt: str) -> str:
            prompts.append(prompt)
            return next(scripted)

        emitted: list[tuple[str, str]] = []

        def emit(text: str = "", end: str = "\n") -> None:
            emitted.append((text, end))

        run_repl(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            system="sys",
            input_fn=input_fn,
            emit=emit,
        )
        text = "".join(part + end for part, end in emitted)
        assert text.count("Hello!") == 2
        assert "(conversation reset)" in text
        assert prompts == ["you> "] * 4
        posts = [r for r in server.requests if r["method"] == "POST"]
        assert len(posts) == 2
        first = json.loads(posts[0]["body"])
        second = json.loads(posts[1]["body"])
        assert first["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]
        assert second["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "again"},
        ]


def test_repl_keeps_assistant_history() -> None:
    with FakeOpenAIServer(chat_chunks=["ok"]) as server:
        scripted = iter(["first", "second", "/exit"])
        run_repl(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            input_fn=lambda prompt: next(scripted),
            emit=lambda text="", end="\n": None,
        )
        posts = [r for r in server.requests if r["method"] == "POST"]
        second = json.loads(posts[1]["body"])
        assert second["messages"] == [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "second"},
        ]


def test_repl_handles_eof_and_help() -> None:
    with FakeOpenAIServer(chat_chunks=["ok"]) as server:
        emitted: list[tuple[str, str]] = []

        def emit(text: str = "", end: str = "\n") -> None:
            emitted.append((text, end))

        def eof_input(prompt: str) -> str:
            raise EOFError

        run_repl(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            input_fn=eof_input,
            emit=emit,
        )
        assert ("", "\n") in emitted

        scripted = iter(["/help", "/quit"])
        emitted2: list[tuple[str, str]] = []
        run_repl(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            input_fn=lambda prompt: next(scripted),
            emit=lambda text="", end="\n": emitted2.append((text, end)),
        )
        help_text = "".join(part + end for part, end in emitted2)
        assert "Commands:" in help_text
        assert server.requests == []  # /help and /quit never call the API


def test_repl_recovers_from_request_error_without_poisoning_history() -> None:
    with FakeOpenAIServer(chat_chunks=["Hello!"], chat_status=500) as server:
        scripted = iter(["first", "second", "/exit"])
        emitted: list[tuple[str, str]] = []

        def emit(text: str = "", end: str = "\n") -> None:
            emitted.append((text, end))
            if "[error]" in text:
                server.chat_status = 200

        run_repl(
            f"http://127.0.0.1:{server.port}/v1",
            "key",
            "model",
            input_fn=lambda prompt: next(scripted),
            emit=emit,
        )
        text = "".join(part + end for part, end in emitted)
        assert "[error]" in text
        assert "HTTP 500" in text
        assert "Hello!" in text
        posts = [r for r in server.requests if r["method"] == "POST"]
        assert len(posts) == 2
        second = json.loads(posts[1]["body"])
        assert second["messages"] == [{"role": "user", "content": "second"}]


def test_cli_chat_one_shot_uses_session() -> None:
    with FakeOpenAIServer(chat_chunks=["Hi", "!"]) as server:
        save_session(_session(server.port))
        result = runner.invoke(
            cli.app, ["chat", "--prompt", "hello", "--system", "sys"]
        )
        assert result.exit_code == 0, _out(result)
        assert "Hi!" in result.output
        request = server.requests[0]
        headers = {key.lower(): value for key, value in request["headers"].items()}
        assert headers["authorization"] == "Bearer session-key"
        body = json.loads(request["body"])
        assert body["model"] == "served-model"
        assert body["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hello"},
        ]


def test_cli_chat_repl_with_runner_input() -> None:
    with FakeOpenAIServer(chat_chunks=["Hello", "!"]) as server:
        save_session(_session(server.port))
        result = runner.invoke(cli.app, ["chat"], input="hello\n/exit\n")
        assert result.exit_code == 0, _out(result)
        assert "Chatting with served-model" in result.output
        assert "assistant> Hello!" in result.output


def test_cli_chat_overrides_without_session() -> None:
    with FakeOpenAIServer(chat_chunks=["Yo"]) as server:
        result = runner.invoke(
            cli.app,
            [
                "chat",
                "--base-url",
                f"http://127.0.0.1:{server.port}/v1",
                "--api-key",
                "flag-key",
                "--model",
                "flag-model",
                "--prompt",
                "hi",
            ],
        )
        assert result.exit_code == 0, _out(result)
        assert "Yo" in result.output
        body = json.loads(server.requests[0]["body"])
        assert body["model"] == "flag-model"


def test_cli_chat_requires_settings() -> None:
    result = runner.invoke(cli.app, ["chat", "--prompt", "hi"])
    assert result.exit_code == 1
    assert "No active session" in _out(result)

    save_session({"base_url": "http://127.0.0.1:8000/v1", "model": "m"})
    result2 = runner.invoke(cli.app, ["chat", "--prompt", "hi"])
    assert result2.exit_code == 1
    assert "Missing API key" in _out(result2)

    save_session({"base_url": "http://127.0.0.1:8000/v1", "api_key": "k"})
    result3 = runner.invoke(cli.app, ["chat", "--prompt", "hi"])
    assert result3.exit_code == 1
    assert "Missing model name" in _out(result3)


def test_cli_chat_error_from_endpoint() -> None:
    with FakeOpenAIServer(chat_status=401) as server:
        save_session(_session(server.port))
        result = runner.invoke(cli.app, ["chat", "--prompt", "hi"])
        assert result.exit_code == 1
        assert "Error: Chat request failed with HTTP 401" in _out(result)


def test_cli_env_exports_active_session() -> None:
    result = runner.invoke(cli.app, ["env"])
    assert result.exit_code == 1
    assert "No active session" in _out(result)

    api_key = "key with space'quote"
    save_session(_session(8000, model="org/model", api_key=api_key))
    result2 = runner.invoke(cli.app, ["env"])
    assert result2.exit_code == 0, _out(result2)
    lines = result2.output.strip().splitlines()
    assert lines[0].startswith("export OPENAI_BASE_URL=")
    assert lines[1].startswith("export OPENAI_API_KEY=")
    assert lines[2].startswith("export COLABRIDGE_MODEL=")
    if BASH is not None:
        script = (
            result2.output
            + '\nprintf "%s|%s|%s" "$OPENAI_BASE_URL" "$OPENAI_API_KEY" "$COLABRIDGE_MODEL"'
        )
        evaluated = subprocess.run(
            [BASH, "-c", script], capture_output=True, text=True, check=True
        )
        assert evaluated.stdout == f"http://127.0.0.1:8000/v1|{api_key}|org/model"


def test_env_does_not_mutate_state() -> None:
    session = _session(8000)
    save_session(session)
    result = runner.invoke(cli.app, ["env"])
    assert result.exit_code == 0, _out(result)
    assert load_session() == session
