"""Tool-calling agent loop for OpenAI-compatible endpoints (vLLM, etc.)."""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx

from ..core.errors import ColabridgeError
from .chat import _extract_error_message
from .sessions import load_workspace_context
from .tools import (
    DEFAULT_TOOLS,
    TOOL_MAP,
    ToolResult,
    ToolSpec,
    WorkspaceContext,
    execute_tool,
    tool_schemas,
)

DEFAULT_MAX_STEPS = 12
DEFAULT_TEMPERATURE = 0.2
MAX_LOOP_TOOL_CHARS = 6_000

_XML_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


@dataclass(frozen=True)
class ToolCall:
    """Normalized tool invocation emitted by the model."""

    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass(frozen=True)
class TurnResult:
    """Result of one assistant completion call."""

    text: str
    tool_calls: tuple[ToolCall, ...]


def build_agent_system_prompt(context: WorkspaceContext, extra_system: str | None = None) -> str:
    """Build the system prompt teaching the model how to act inside the workspace."""
    lines = [
        "You are colabridge, a fast, decisive coding agent running in the user's terminal.",
        f"Workspace root: {context.root}",
        "",
        "Rules:",
        "- ACT directly using tools instead of describing steps or asking unnecessary questions.",
        "- Prefer edit_file for small changes to existing files and write_file for new files.",
        "- Never repeat an identical read_file/list_dir/search_text call; reuse earlier results.",
        "- Keep outputs concise. After executing tools, ALWAYS finish with a brief 1-2 line summary of what you did (and verify with run_command when appropriate).",
        "- If your endpoint does not emit native tool calls, emit:",
        '  <tool_call>{"name": "tool_name", "arguments": {...}}</tool_call>',
        "",
        "Available tools:",
    ]
    for tool in DEFAULT_TOOLS:
        flag = " [approval]" if tool.requires_approval else ""
        lines.append(f"- {tool.name}{flag}: {tool.description}")
    ws_ctx, _loaded = load_workspace_context(context.root)
    if ws_ctx:
        lines.extend(["", "Project context:", ws_ctx])
    if extra_system and extra_system.strip():
        lines.extend(["", "Additional instructions:", extra_system.strip()])
    return "\n".join(lines)


def _safe_parse_args(raw: str) -> dict[str, Any]:
    text = (raw or "").strip()
    if not text:
        return {}
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def parse_text_tool_calls(text: str) -> list[ToolCall]:
    """Extract ``<tool_call>{...}</tool_call>`` blocks emitted inside assistant text."""
    calls: list[ToolCall] = []
    for match in _XML_TOOL_CALL_RE.finditer(text or ""):
        raw = match.group(1)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        name = payload.get("name")
        if not isinstance(name, str) or name not in TOOL_MAP:
            continue
        args = payload.get("arguments")
        if args is None:
            args = payload.get("args")
        if args is None:
            args = payload.get("parameters")
        if isinstance(args, str):
            parsed_args = _safe_parse_args(args)
        elif isinstance(args, dict):
            parsed_args = args
        else:
            parsed_args = {}
        calls.append(
            ToolCall(
                id=f"call_{uuid.uuid4().hex[:12]}",
                name=name,
                arguments=parsed_args,
                raw_arguments=json.dumps(parsed_args),
            )
        )
    return calls


def strip_text_tool_calls(text: str) -> str:
    """Remove raw ``<tool_call>`` blocks from display text."""
    return _XML_TOOL_CALL_RE.sub("", text or "").strip()


def complete_with_tools(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    on_text_delta: Callable[[str], None] | None = None,
) -> TurnResult:
    """Stream one chat completion, collecting both text deltas and tool calls."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "temperature": DEFAULT_TEMPERATURE,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    text_parts: list[str] = []
    partial_calls: dict[int, dict[str, str]] = {}

    try:
        with client.stream("POST", url, headers=headers, json=payload) as response:
            if response.status_code >= 400:
                body = response.read().decode("utf-8", errors="replace")
                raise ColabridgeError(
                    f"Chat request failed with HTTP {response.status_code}: "
                    f"{_extract_error_message(body)}"
                )
            content_type = response.headers.get("content-type", "")
            if "text/event-stream" in content_type:
                for line in response.iter_lines():
                    stripped = line.strip()
                    if not stripped or not stripped.startswith("data:"):
                        continue
                    data = stripped[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise ColabridgeError(
                            f"Invalid streamed payload from the chat endpoint: {data[:200]}"
                        ) from exc
                    choices = chunk.get("choices") if isinstance(chunk, dict) else None
                    if not isinstance(choices, list) or not choices:
                        continue
                    first = choices[0]
                    delta = first.get("delta") if isinstance(first, dict) else None
                    if not isinstance(delta, dict):
                        continue
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        text_parts.append(content)
                        if on_text_delta is not None:
                            on_text_delta(content)
                    raw_tcs = delta.get("tool_calls")
                    if isinstance(raw_tcs, list):
                        for tc in raw_tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index", 0))
                            slot = partial_calls.setdefault(
                                idx, {"id": "", "name": "", "arguments": ""}
                            )
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            func = tc.get("function")
                            if isinstance(func, dict):
                                if func.get("name"):
                                    slot["name"] += str(func["name"])
                                if func.get("arguments"):
                                    slot["arguments"] += str(func["arguments"])
            else:
                body = response.read().decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError as exc:
                    raise ColabridgeError(
                        "Unexpected non-JSON response from the chat endpoint."
                    ) from exc
                choices = parsed.get("choices") if isinstance(parsed, dict) else None
                if isinstance(choices, list) and choices:
                    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
                    if isinstance(msg, dict):
                        content = msg.get("content")
                        if isinstance(content, str) and content:
                            text_parts.append(content)
                            if on_text_delta is not None:
                                on_text_delta(content)
                        raw_tcs = msg.get("tool_calls")
                        if isinstance(raw_tcs, list):
                            for idx, tc in enumerate(raw_tcs):
                                if not isinstance(tc, dict):
                                    continue
                                func = tc.get("function") or {}
                                raw_args = func.get("arguments")
                                args_str = (
                                    raw_args
                                    if isinstance(raw_args, str)
                                    else json.dumps(raw_args or {})
                                )
                                partial_calls[idx] = {
                                    "id": str(tc.get("id") or ""),
                                    "name": str(func.get("name") or ""),
                                    "arguments": args_str,
                                }
    except ColabridgeError:
        raise
    except httpx.HTTPError as exc:
        raise ColabridgeError(
            f"Could not reach the OpenAI endpoint at {base_url}: {exc}. "
            "Is 'colabridge up' still running?"
        ) from exc

    full_text = "".join(text_parts)
    calls: list[ToolCall] = []
    for idx in sorted(partial_calls):
        slot = partial_calls[idx]
        if not slot["name"]:
            continue
        raw_args = slot["arguments"]
        calls.append(
            ToolCall(
                id=slot["id"] or f"call_{uuid.uuid4().hex[:12]}",
                name=slot["name"],
                arguments=_safe_parse_args(raw_args),
                raw_arguments=raw_args,
            )
        )
    if not calls and tools:
        calls = parse_text_tool_calls(full_text)
    return TurnResult(text=full_text, tool_calls=tuple(calls))


def run_agent_turn(
    http: Any,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    context: WorkspaceContext,
    *,
    mode: str = "ask",
    max_steps: int = DEFAULT_MAX_STEPS,
    registry: dict[str, ToolSpec] = TOOL_MAP,
    on_text_start: Callable[[], None] | None = None,
    on_text_delta: Callable[[str], None] | None = None,
    on_text_end: Callable[[str], None] | None = None,
    on_tool_call: Callable[[ToolCall, ToolSpec | None], None] | None = None,
    on_tool_result: Callable[[ToolCall, ToolResult], None] | None = None,
    approve_fn: Callable[[ToolCall, ToolSpec], str] | None = None,
) -> tuple[str, str]:
    """Run one user turn with multi-step tool execution.

    Returns ``(final_text, updated_mode)`` where ``updated_mode`` may become ``"auto"``
    if the user approved all actions for the session.
    """
    current_mode = mode
    schemas = tool_schemas(tuple(registry.values()))
    final_text = ""
    seen_readonly: set[tuple[str, str]] = set()
    executed_summaries: list[str] = []

    def _cap_tool_output(text: str) -> str:
        if len(text) <= MAX_LOOP_TOOL_CHARS:
            return text
        omitted = len(text) - MAX_LOOP_TOOL_CHARS
        return f"{text[:MAX_LOOP_TOOL_CHARS]}\n... [trimmed {omitted} chars for faster context]"

    for _step in range(max_steps):
        started_text = False

        def _delta(chunk: str) -> None:
            nonlocal started_text
            if not started_text:
                started_text = True
                if on_text_start is not None:
                    on_text_start()
            if on_text_delta is not None:
                on_text_delta(chunk)

        turn = complete_with_tools(
            http,
            base_url,
            api_key,
            model,
            messages,
            tools=schemas,
            on_text_delta=_delta,
        )
        if started_text and on_text_end is not None:
            on_text_end(turn.text)

        if not turn.tool_calls:
            final_text = turn.text
            messages.append({"role": "assistant", "content": turn.text})
            return final_text, current_mode

        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": strip_text_tool_calls(turn.text) or None,
            "tool_calls": [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments),
                    },
                }
                for call in turn.tool_calls
            ],
        }
        messages.append(assistant_msg)

        for call in turn.tool_calls:
            spec = registry.get(call.name)
            if on_tool_call is not None:
                on_tool_call(call, spec)

            is_readonly = spec is not None and not spec.requires_approval
            call_key = (call.name, json.dumps(call.arguments, sort_keys=True))
            if is_readonly and call_key in seen_readonly:
                dup = ToolResult(
                    True,
                    f"Already executed {call.name} with identical arguments. "
                    "Use the previous result and continue.",
                    "cached/duplicate skipped",
                )
                if on_tool_result is not None:
                    on_tool_result(call, dup)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": dup.output,
                    }
                )
                continue

            if spec is not None and spec.requires_approval and current_mode == "ask":
                decision = "deny" if approve_fn is None else approve_fn(call, spec)
                if decision == "allow_all":
                    current_mode = "auto"
                elif decision != "allow":
                    denied = ToolResult(
                        False,
                        f"User denied execution of {call.name}.",
                        "denied",
                    )
                    if on_tool_result is not None:
                        on_tool_result(call, denied)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": denied.output,
                        }
                    )
                    continue

            result = execute_tool(call.name, call.arguments, context, registry=registry)
            if is_readonly:
                seen_readonly.add(call_key)
            else:
                seen_readonly.clear()
            executed_summaries.append(f"{call.name}: {result.summary}")
            if on_tool_result is not None:
                on_tool_result(call, result)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": _cap_tool_output(result.output),
                }
            )

    if not final_text and executed_summaries:
        final_text = "Completed: " + "; ".join(executed_summaries[-5:])
    return final_text, current_mode
