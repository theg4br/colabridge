"""OpenAI-compatible streaming chat client and terminal REPL."""

from __future__ import annotations

import json
import sys
from typing import Any, Callable, Iterator

import httpx

from ..core.errors import ColabridgeError

CHAT_TIMEOUT = httpx.Timeout(connect=10.0, read=600.0, write=30.0, pool=10.0)
EmitFn = Callable[..., None]


def _print_emit(text: str = "", end: str = "\n") -> None:
    print(text, end=end, flush=True)


def create_http_client() -> httpx.Client:
    """Create an HTTP client that always bypasses environment proxies."""
    return httpx.Client(trust_env=False, timeout=CHAT_TIMEOUT)


def _extract_error_message(body: str) -> str:
    raw = (body or "").strip()
    if not raw:
        return "(empty response)"
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return raw[:300]
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if isinstance(error, str):
            return error
        if payload.get("message"):
            return str(payload["message"])
    return raw[:300]


def _extract_json_content(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise ColabridgeError("Unexpected response from the chat endpoint (not a JSON object).")
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ColabridgeError("Unexpected response from the chat endpoint (missing choices).")
    first = choices[0]
    message = first.get("message") if isinstance(first, dict) else None
    content = message.get("content") if isinstance(message, dict) else None
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def stream_chat(
    client: httpx.Client,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
) -> Iterator[str]:
    """Stream assistant content deltas from an OpenAI-compatible endpoint."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {"model": model, "messages": messages, "stream": True}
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
                    content = delta.get("content") if isinstance(delta, dict) else None
                    if isinstance(content, str) and content:
                        yield content
            else:
                body = response.read().decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError as exc:
                    raise ColabridgeError(
                        "Unexpected non-JSON response from the chat endpoint."
                    ) from exc
                content = _extract_json_content(parsed)
                if content:
                    yield content
    except ColabridgeError:
        raise
    except httpx.HTTPError as exc:
        raise ColabridgeError(
            f"Could not reach the OpenAI endpoint at {base_url}: {exc}. "
            "Is 'colabridge up' still running?"
        ) from exc


def run_prompt(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    *,
    system: str | None = None,
    client: httpx.Client | None = None,
    emit: EmitFn = _print_emit,
) -> str:
    """Send a single prompt, stream the reply through ``emit``, and return the text."""
    owns_client = client is None
    http = client or create_http_client()
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    chunks: list[str] = []
    try:
        for chunk in stream_chat(http, base_url, api_key, model, messages):
            chunks.append(chunk)
            emit(chunk, end="")
        emit("")
        return "".join(chunks)
    finally:
        if owns_client:
            http.close()


def run_repl(
    base_url: str,
    api_key: str,
    model: str,
    *,
    system: str | None = None,
    client: httpx.Client | None = None,
    input_fn: Callable[[str], str] = input,
    emit: EmitFn = _print_emit,
) -> None:
    """Interactive chat REPL. Commands: /reset, /exit, /quit, /help."""
    owns_client = client is None
    http = client or create_http_client()
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})

    def reset() -> None:
        messages.clear()
        if system:
            messages.append({"role": "system", "content": system})

    try:
        while True:
            try:
                user_text = input_fn("you> ")
            except EOFError:
                emit("")
                break
            stripped = user_text.strip()
            if not stripped:
                continue
            if stripped in ("/exit", "/quit"):
                break
            if stripped == "/reset":
                reset()
                emit("(conversation reset)")
                continue
            if stripped == "/help":
                emit("Commands: /reset (clear history), /exit or /quit (leave), /help")
                continue
            messages.append({"role": "user", "content": user_text})
            emit("assistant> ", end="")
            chunks: list[str] = []
            try:
                for chunk in stream_chat(http, base_url, api_key, model, messages):
                    chunks.append(chunk)
                    emit(chunk, end="")
            except ColabridgeError as exc:
                emit("")
                emit(f"[error] {exc}")
                messages.pop()
                continue
            emit("")
            messages.append({"role": "assistant", "content": "".join(chunks)})
    finally:
        if owns_client:
            http.close()


def run_chat(
    base_url: str,
    api_key: str,
    model: str,
    *,
    system: str | None = None,
    session: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
    interactive: bool | None = None,
    input_fn: Callable[[str], str] = input,
    emit: EmitFn = _print_emit,
) -> None:
    """Run the rich terminal chat UI when interactive, else the plain REPL."""
    if interactive is None:
        interactive = sys.stdin.isatty() and sys.stdout.isatty()
    if interactive:
        from ..ui.chat_ui import run_terminal_chat

        run_terminal_chat(
            base_url,
            api_key,
            model,
            system=system,
            session=session,
            client=client,
        )
        return
    run_repl(
        base_url,
        api_key,
        model,
        system=system,
        client=client,
        input_fn=input_fn,
        emit=emit,
    )
