from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from colabridge.harness.agent import (
    build_agent_system_prompt,
    complete_with_tools,
    parse_text_tool_calls,
    run_agent_turn,
    strip_text_tool_calls,
)
from colabridge.harness.tools import WorkspaceContext


def _sse(events: list[dict[str, Any]]) -> httpx.Response:
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
    return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})


def test_parse_and_strip_text_tool_calls() -> None:
    text = (
        "Let me check.\n"
        '<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>\n'
        '<tool_call>{"name": "bad_tool", "arguments": {}}</tool_call>'
    )
    calls = parse_text_tool_calls(text)
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "a.py"}
    assert strip_text_tool_calls(text) == "Let me check."


def test_complete_with_tools_streams_native_tool_calls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return _sse(
            [
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "tc_1",
                                        "function": {"name": "read_file", "arguments": '{"path":'},
                                    }
                                ]
                            }
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "function": {"arguments": ' "hi.txt"}'}}
                                ]
                            }
                        }
                    ]
                },
            ]
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        turn = complete_with_tools(
            http,
            "http://127.0.0.1:8000/v1",
            "key",
            "model",
            [{"role": "user", "content": "read hi.txt"}],
            tools=[{"type": "function", "function": {"name": "read_file"}}],
        )
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].id == "tc_1"
    assert turn.tool_calls[0].name == "read_file"
    assert turn.tool_calls[0].arguments == {"path": "hi.txt"}


def test_run_agent_turn_executes_read_and_write_with_approvals(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("alpha", encoding="utf-8")
    ctx = WorkspaceContext(tmp_path)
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
                                        "id": "c1",
                                        "function": {
                                            "name": "read_file",
                                            "arguments": json.dumps({"path": "note.txt"}),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        if step["count"] == 2:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": '<tool_call>{"name": "write_file", '
                                '"arguments": {"path": "out.txt", "content": "beta"}}</tool_call>'
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Done! Wrote out.txt."}}]},
        )

    results: list[tuple[str, bool, str]] = []
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": build_agent_system_prompt(ctx)},
        {"role": "user", "content": "read note and write out"},
    ]
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        reply, mode = run_agent_turn(
            http,
            "http://127.0.0.1:8000/v1",
            "key",
            "model",
            messages,
            ctx,
            mode="ask",
            approve_fn=lambda call, spec: "allow_all",
            on_tool_result=lambda call, res: results.append((call.name, res.ok, res.summary)),
        )

    assert reply == "Done! Wrote out.txt."
    assert mode == "auto"
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "beta"
    assert results[0][0] == "read_file" and results[0][1] is True
    assert results[1][0] == "write_file" and results[1][1] is True


def test_run_agent_turn_respects_deny(tmp_path: Path) -> None:
    ctx = WorkspaceContext(tmp_path)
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
                                        "id": "c1",
                                        "function": {
                                            "name": "write_file",
                                            "arguments": json.dumps(
                                                {"path": "nope.txt", "content": "x"}
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Cancelled."}}]}
        )

    seen: list[str] = []
    messages: list[dict[str, Any]] = [{"role": "user", "content": "write"}]
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        reply, mode = run_agent_turn(
            http,
            "http://127.0.0.1:8000/v1",
            "key",
            "model",
            messages,
            ctx,
            mode="ask",
            approve_fn=lambda call, spec: "deny",
            on_tool_result=lambda call, res: seen.append(res.summary),
        )
    assert reply == "Cancelled."
    assert mode == "ask"
    assert seen == ["denied"]
    assert not (tmp_path / "nope.txt").exists()
