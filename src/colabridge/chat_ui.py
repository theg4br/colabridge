"""Colabridge interactive terminal agent UI (distinct identity, Rust-backed harness)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from .agent import ToolCall, build_agent_system_prompt, run_agent_turn
from .chat import create_http_client, stream_chat
from .errors import ColabridgeError
from .tools import (
    DEFAULT_TOOLS,
    TOOL_MAP,
    ToolResult,
    ToolSpec,
    WorkspaceContext,
    active_backend,
    close_rust_daemon,
)

VALID_MODES = ("ask", "auto", "chat")

COMMANDS = (
    "/help",
    "/connect",
    "/mode",
    "/tools",
    "/cwd",
    "/compact",
    "/reset",
    "/clear",
    "/status",
    "/exit",
    "/quit",
)

HELP_LINES = [
    ("/help", "Show this help"),
    ("/connect", "Connect to a Colab GPU model (wizard / active session)"),
    ("/mode [ask|auto|chat]", "Switch mode (ask=confirm writes, auto=run all, chat=no tools)"),
    ("/tools", "List available workspace tools & active engine"),
    ("/cwd [path]", "Show or change the workspace directory"),
    ("/compact", "Trim older tool outputs to free GPU context window"),
    ("/reset, /clear", "Clear the conversation history"),
    ("/status", "Show model, endpoint, workspace, mode, engine and session"),
    ("/exit, /quit", "Leave the UI (closes the local tunnel)"),
]
HELP_FOOTER = "Esc+Enter or Ctrl+J inserts a newline · Ctrl+D exits."

_WORDMARK = (
    "  █▀▀ █▀█ █   ▄▀█ █▄▄ █▀█ █ █▀▄ █▀▀ █▀▀\n"
    "  █▄▄ █▄█ █▄▄ █▀█ █▄█ █▀▄ █ █▄▀ █▄█ ██▄"
)

_TOOL_ICONS = {
    "read_file": "▸",
    "write_file": "◆",
    "edit_file": "✎",
    "list_dir": "▤",
    "glob_files": "⌕",
    "search_text": "⌕",
    "run_command": "⚡",
}


def _build_prompt_session(
    model: str,
    base_url: str,
    *,
    state: dict[str, Any] | None = None,
) -> Any:
    """Create the prompt_toolkit session with amber/slate colabridge styling."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.styles import Style

    style = Style.from_dict(
        {
            "prompt": "bold #f59e0b",
            "bottom-toolbar": "bg:#0f172a #94a3b8",
            "toolbar-brand": "bg:#f59e0b bold #0f172a",
            "toolbar-model": "bg:#0f172a bold #fbbf24",
            "toolbar-mode": "bg:#0f172a bold #10b981",
        }
    )

    bindings = KeyBindings()

    @bindings.add("escape", "enter")
    def _insert_newline(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    @bindings.add("c-j")
    def _insert_newline_ctrl_j(event: Any) -> None:
        event.current_buffer.insert_text("\n")

    def toolbar() -> list[tuple[str, str]]:
        mode = state["mode"] if state else "chat"
        cwd_name = state["context"].root.name if state and state.get("context") else ""
        engine = active_backend()
        tool_count = len(DEFAULT_TOOLS) if mode != "chat" else 0
        parts: list[tuple[str, str]] = [
            ("class:toolbar-brand", " COLABRIDGE "),
            ("class:toolbar-model", f" {model if base_url else 'offline'} "),
            ("class:bottom-toolbar", "│"),
            ("class:toolbar-mode", f" {mode} "),
            ("class:bottom-toolbar", f"│ {tool_count} tools · {engine} "),
        ]
        if cwd_name:
            parts.append(("class:bottom-toolbar", f"│ {cwd_name} "))
        hint = "/connect" if not base_url else "/help"
        parts.append(("class:bottom-toolbar", f"│ {hint} "))
        return parts

    return PromptSession(
        message=[("class:prompt", "◆ ")],
        completer=WordCompleter(COMMANDS, ignore_case=True),
        complete_while_typing=True,
        history=InMemoryHistory(),
        auto_suggest=AutoSuggestFromHistory(),
        key_bindings=bindings,
        bottom_toolbar=toolbar,
        style=style,
    )


def print_banner(
    console: Console,
    model: str,
    base_url: str,
    session: dict[str, Any] | None = None,
    *,
    mode: str = "ask",
    workspace: Path | None = None,
) -> None:
    """Print the distinct COLABRIDGE startup banner."""
    engine = active_backend()
    header = Text(_WORDMARK, style="bold #f59e0b")
    meta = [
        f"[bold #f59e0b]Model[/bold #f59e0b]     {escape(model if base_url else 'not connected')}",
        (
            f"[bold #f59e0b]Endpoint[/bold #f59e0b]  {escape(base_url)}"
            if base_url
            else "[bold #f59e0b]Status[/bold #f59e0b]    "
            "[#f59e0b]offline[/#f59e0b] · run /connect or 'colabridge up'"
        ),
    ]
    if session:
        ports = []
        if session.get("local_port"):
            ports.append(f"local :{session['local_port']}")
        if session.get("remote_port"):
            ports.append(f"Colab :{session['remote_port']}")
        if ports:
            meta.append(f"[bold #f59e0b]Tunnel[/bold #f59e0b]    {' -> '.join(ports)}")
        if session.get("gpu"):
            meta.append(f"[bold #f59e0b]GPU[/bold #f59e0b]       {escape(str(session['gpu']))}")
    if workspace is not None:
        meta.append(f"[bold #f59e0b]Workspace[/bold #f59e0b] {escape(str(workspace))}")
    if mode != "chat":
        meta.append(
            f"[bold #f59e0b]Harness[/bold #f59e0b]   "
            f"[bold #10b981]{escape(mode)}[/bold #10b981] "
            f"({len(DEFAULT_TOOLS)} tools · engine:{engine})"
        )
    else:
        meta.append("[bold #f59e0b]Harness[/bold #f59e0b]   [dim]chat (tools disabled)[/dim]")
    meta.append(
        "[dim]/help · /mode ask|auto|chat · /tools · /compact · /reset · /exit[/dim]"
    )

    body = Text()
    body.append_text(header)
    body.append("\n\n")
    body.append_text(Text.from_markup("\n".join(meta)))

    panel = Panel(
        body,
        title="[bold #f59e0b]colabridge[/bold #f59e0b] [dim]· colab gpu harness[/dim]",
        border_style="#f59e0b",
        padding=(0, 2),
        expand=False,
    )
    console.print(panel)


def _format_args(arguments: dict[str, Any]) -> str:
    if not arguments:
        return ""
    parts: list[str] = []
    for key, value in arguments.items():
        if key == "content" and isinstance(value, str):
            parts.append(f"{key}=<{len(value)} chars>")
        elif isinstance(value, str):
            short = value if len(value) <= 60 else value[:57] + "..."
            parts.append(f"{key}={short!r}")
        else:
            parts.append(f"{key}={value!r}")
    return ", ".join(parts)


def _format_ms(elapsed_ms: float) -> str:
    if elapsed_ms <= 0:
        return ""
    if elapsed_ms < 10.0:
        return f" · {elapsed_ms:.1f}ms"
    if elapsed_ms < 1000.0:
        return f" · {elapsed_ms:.0f}ms"
    return f" · {elapsed_ms / 1000.0:.2f}s"


def _render_diff(diff: str, max_lines: int = 18) -> Text:
    text = Text()
    lines = diff.splitlines()
    for line in lines[:max_lines]:
        if line.startswith("+") and not line.startswith("+++"):
            text.append(line + "\n", style="#10b981")
        elif line.startswith("-") and not line.startswith("---"):
            text.append(line + "\n", style="#f43f5e")
        elif line.startswith("@@"):
            text.append(line + "\n", style="#f59e0b")
        else:
            text.append(line + "\n", style="dim")
    if len(lines) > max_lines:
        text.append(f"... ({len(lines) - max_lines} more diff lines)\n", style="dim")
    return text


def render_tool_result(console: Console, call: ToolCall, result: ToolResult) -> None:
    """Display a sharp colabridge tool execution card with timing and diffs."""
    icon = _TOOL_ICONS.get(call.name, "▸")
    timing = _format_ms(result.elapsed_ms)
    if result.summary == "denied":
        status_markup = "[#f59e0b]⊘ denied[/#f59e0b]"
        border = "#f59e0b"
    elif result.ok:
        status_markup = f"[#10b981]✓ {escape(result.summary)}{timing}[/#10b981]"
        border = "#10b981"
    else:
        status_markup = f"[#f43f5e]✗ {escape(result.summary)}{timing}[/#f43f5e]"
        border = "#f43f5e"

    header = (
        f"[#f59e0b]{icon}[/#f59e0b] "
        f"[bold]{escape(call.name)}[/bold]({escape(_format_args(call.arguments))})"
    )
    body: Any
    if result.diff:
        group = Text.from_markup(f"{header}\n")
        group.append_text(_render_diff(result.diff))
        body = group
    else:
        lines = [line for line in result.output.splitlines() if line.strip()]
        preview_lines = lines[:6]
        preview = "\n".join(preview_lines)
        if len(lines) > 6:
            preview += f"\n... ({len(lines) - 6} more lines)"
        body = f"{header}\n[dim]{escape(preview)}[/dim]" if preview else header

    console.print(
        Panel(
            body,
            title=status_markup,
            title_align="left",
            border_style=border,
            padding=(0, 1),
            expand=False,
        )
    )


def _prompt_approval(
    console: Console,
    call: ToolCall,
    spec: ToolSpec,
    *,
    input_fn: Callable[[str], str] | None = None,
) -> str:
    """Ask the user to approve a mutating tool call."""
    icon = _TOOL_ICONS.get(call.name, "▸")
    console.print(
        Panel(
            f"[#f59e0b]{icon}[/#f59e0b] "
            f"[bold]{escape(call.name)}[/bold]({escape(_format_args(call.arguments))})",
            title="[bold #f59e0b]approval required[/bold #f59e0b]",
            title_align="left",
            border_style="#f59e0b",
            padding=(0, 1),
            expand=False,
        )
    )
    prompt = "Allow? [y] yes / [a] always this session / [n] no: "
    try:
        raw = input_fn(prompt) if input_fn is not None else input(prompt)
    except (EOFError, KeyboardInterrupt):
        return "deny"
    choice = raw.strip().lower()
    if choice in ("a", "all", "always"):
        return "allow_all"
    if choice in ("y", "yes"):
        return "allow"
    return "deny"


def compact_messages(messages: list[dict[str, Any]], *, keep_last_tools: int = 2) -> int:
    """Shorten older tool outputs in history to preserve Colab GPU context window."""
    tool_indices = [i for i, msg in enumerate(messages) if msg.get("role") == "tool"]
    if len(tool_indices) <= keep_last_tools:
        return 0
    saved_chars = 0
    for idx in tool_indices[:-keep_last_tools]:
        content = messages[idx].get("content")
        if isinstance(content, str) and len(content) > 160:
            saved_chars += len(content) - 120
            messages[idx]["content"] = (
                content[:120].rstrip() + "\n... [compacted by /compact]"
            )
    return saved_chars


def _print_help(console: Console) -> None:
    console.print("[bold #f59e0b]Commands[/bold #f59e0b]")
    for command, description in HELP_LINES:
        console.print(
            f"  [#f59e0b]{escape(command):<24}[/#f59e0b] {escape(description)}"
        )
    console.print(f"[dim]{escape(HELP_FOOTER)}[/dim]")


def _print_tools(console: Console) -> None:
    console.print(
        f"[bold #f59e0b]Available tools[/bold #f59e0b] "
        f"[dim](engine:{active_backend()})[/dim]"
    )
    for tool in DEFAULT_TOOLS:
        icon = _TOOL_ICONS.get(tool.name, "▸")
        badge = (
            "[#f59e0b]approval[/#f59e0b]"
            if tool.requires_approval
            else "[#10b981]auto[/#10b981]"
        )
        console.print(
            f"  [#f59e0b]{icon}[/#f59e0b] [bold]{tool.name:<13}[/bold] "
            f"{badge}  {escape(tool.description)}"
        )


def _print_status(
    console: Console,
    *,
    model: str,
    base_url: str,
    messages: Sequence[dict[str, Any]],
    session: dict[str, Any] | None,
    mode: str,
    context: WorkspaceContext,
) -> None:
    turns = sum(1 for message in messages if message.get("role") == "user")
    console.print(f"[bold]Model[/bold]     {escape(model)}")
    console.print(f"[bold]Endpoint[/bold]  {escape(base_url)}")
    console.print(f"[bold]Workspace[/bold] {escape(str(context.root))}")
    console.print(f"[bold]Mode[/bold]      {escape(mode)} (engine:{active_backend()})")
    console.print(f"[bold]Messages[/bold]  {turns} user turn(s) in history")
    if session:
        if session.get("local_port") or session.get("remote_port"):
            console.print(
                f"[bold]Tunnel[/bold]    local :{session.get('local_port', '?')} "
                f"-> Colab :{session.get('remote_port', '?')}"
            )
        if session.get("gpu"):
            console.print(f"[bold]GPU[/bold]       {escape(str(session['gpu']))}")


def _initial_messages(
    mode: str, context: WorkspaceContext, system: str | None
) -> list[dict[str, Any]]:
    if mode == "chat":
        return [{"role": "system", "content": system}] if system else []
    return [{"role": "system", "content": build_agent_system_prompt(context, system)}]


def _handle_command(
    stripped: str,
    *,
    console: Console,
    model: str,
    base_url: str,
    messages: list[dict[str, Any]],
    system: str | None,
    session: dict[str, Any] | None,
    state: dict[str, Any],
) -> bool:
    """Handle a slash command. Returns True when the UI should exit."""
    parts = stripped.split(maxsplit=1)
    command = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if command in ("/exit", "/quit"):
        return True
    if command in ("/reset", "/clear"):
        messages[:] = _initial_messages(state["mode"], state["context"], system)
        console.print("[dim]Conversation reset.[/dim]")
        return False
    if command == "/compact":
        saved = compact_messages(messages)
        if saved > 0:
            console.print(f"[#10b981]Compacted[/#10b981] ~{saved} chars from older tool outputs.")
        else:
            console.print("[dim]Nothing to compact yet.[/dim]")
        return False
    if command == "/help":
        _print_help(console)
        return False
    if command == "/connect":
        callback = state.get("on_connect")
        if callable(callback):
            callback()
            return True
        console.print(
            "[#f59e0b]Connect with:[/#f59e0b] colabridge up --gpu T4 --transport tailscale "
            "--preset qwen2.5-3b --chat"
        )
        return False
    if command == "/tools":
        _print_tools(console)
        return False
    if command == "/mode":
        if not arg:
            console.print(
                f"Current mode: [bold #f59e0b]{escape(state['mode'])}[/bold #f59e0b] "
                f"(options: {', '.join(VALID_MODES)})"
            )
            return False
        new_mode = arg.lower()
        if new_mode not in VALID_MODES:
            console.print(
                f"[#f59e0b]Unknown mode {escape(arg)}.[/#f59e0b] "
                f"Choose: {', '.join(VALID_MODES)}"
            )
            return False
        state["mode"] = new_mode
        messages[:] = _initial_messages(new_mode, state["context"], system)
        console.print(
            f"[#10b981]Switched to mode:[/#10b981] [bold]{new_mode}[/bold] (history reset)"
        )
        return False
    if command == "/cwd":
        if not arg:
            console.print(f"Workspace: [bold]{escape(str(state['context'].root))}[/bold]")
            return False
        candidate = Path(arg).expanduser().resolve()
        if not candidate.is_dir():
            console.print(f"[#f43f5e]Not a directory:[/#f43f5e] {escape(str(candidate))}")
            return False
        state["context"] = WorkspaceContext(candidate)
        if state["mode"] != "chat":
            messages[0:1] = _initial_messages(state["mode"], state["context"], system)
        console.print(f"[#10b981]Workspace updated:[/#10b981] {escape(str(candidate))}")
        return False
    if command == "/status":
        _print_status(
            console,
            model=model,
            base_url=base_url,
            messages=messages,
            session=session,
            mode=state["mode"],
            context=state["context"],
        )
        return False
    console.print(
        f"[#f59e0b]Unknown command {escape(command)}.[/#f59e0b] Type /help for commands."
    )
    return False


def stream_response(
    console: Console,
    http: Any,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
) -> str:
    """Stream one plain assistant reply to the console and return the full text."""
    chunks: list[str] = []
    status: Any = None
    status_started = False
    generator = stream_chat(http, base_url, api_key, model, messages)
    if console.is_terminal:
        status = console.status("[#f59e0b]Thinking...[/#f59e0b]", spinner="dots")
        status.start()
        status_started = True
    try:
        for chunk in generator:
            if status_started:
                status.stop()
                status_started = False
            chunks.append(chunk)
            console.print(chunk, end="", markup=False, highlight=False, soft_wrap=True)
        if status_started:
            status.stop()
            status_started = False
        console.print("")
        return "".join(chunks)
    finally:
        if status_started:
            status.stop()
        generator.close()


def run_terminal_chat(
    base_url: str,
    api_key: str,
    model: str,
    *,
    system: str | None = None,
    session: dict[str, Any] | None = None,
    client: Any = None,
    console: Console | None = None,
    prompt_session_factory: Callable[[], Any] | None = None,
    mode: str = "ask",
    workspace: Path | None = None,
    approve_fn: Callable[[ToolCall, ToolSpec], str] | None = None,
    registry: dict[str, ToolSpec] = TOOL_MAP,
    on_connect: Callable[[], None] | None = None,
) -> None:
    """Run the interactive colabridge terminal agent UI until the user exits."""
    if mode not in VALID_MODES:
        raise ColabridgeError(f"Unsupported mode {mode!r}. Choose: {', '.join(VALID_MODES)}")
    owns_client = client is None
    http = client or create_http_client()
    console = console or Console()
    context = WorkspaceContext(workspace or Path.cwd())
    state: dict[str, Any] = {
        "mode": mode,
        "context": context,
        "on_connect": on_connect,
    }
    messages: list[dict[str, Any]] = _initial_messages(mode, context, system)

    print_banner(
        console,
        model,
        base_url,
        session,
        mode=mode,
        workspace=context.root if mode != "chat" else None,
    )
    prompt_session = (
        prompt_session_factory()
        if prompt_session_factory is not None
        else _build_prompt_session(model, base_url, state=state)
    )
    try:
        while True:
            try:
                user_text = prompt_session.prompt()
            except KeyboardInterrupt:
                console.print("[dim]Use /exit or Ctrl+D to leave.[/dim]")
                continue
            except EOFError:
                console.print("")
                break
            stripped = user_text.strip()
            if not stripped:
                continue
            if stripped.startswith("/"):
                if _handle_command(
                    stripped,
                    console=console,
                    model=model,
                    base_url=base_url,
                    messages=messages,
                    system=system,
                    session=session,
                    state=state,
                ):
                    break
                continue

            if not base_url:
                console.print(
                    "[#f59e0b]Not connected to a Colab model yet.[/#f59e0b] "
                    "Type [bold]/connect[/bold] to connect a GPU, or use "
                    "/tools, /status, /cwd."
                )
                continue

            snapshot_len = len(messages)
            messages.append({"role": "user", "content": user_text})
            if state["mode"] == "chat":
                console.print("[bold #f59e0b]▸ colabridge[/bold #f59e0b]")
                try:
                    reply = stream_response(
                        console, http, base_url, api_key, model, messages
                    )
                except ColabridgeError as exc:
                    console.print(f"[#f43f5e]error:[/#f43f5e] {escape(str(exc))}")
                    del messages[snapshot_len:]
                    continue
                except KeyboardInterrupt:
                    console.print("[#f59e0b]cancelled[/#f59e0b]")
                    del messages[snapshot_len:]
                    continue
                messages.append({"role": "assistant", "content": reply})
                continue

            turn_start = time.perf_counter()
            tool_count = 0

            def _on_text_start() -> None:
                console.print("[bold #f59e0b]▸ colabridge[/bold #f59e0b]")

            def _on_text_delta(chunk: str) -> None:
                console.print(chunk, end="", markup=False, highlight=False, soft_wrap=True)

            def _on_text_end(_full: str) -> None:
                console.print("")

            def _on_result(call: ToolCall, result: ToolResult) -> None:
                nonlocal tool_count
                tool_count += 1
                render_tool_result(console, call, result)

            def _approve(call: ToolCall, spec: ToolSpec) -> str:
                if approve_fn is not None:
                    return approve_fn(call, spec)
                return _prompt_approval(console, call, spec)

            try:
                _reply, new_mode = run_agent_turn(
                    http,
                    base_url,
                    api_key,
                    model,
                    messages,
                    state["context"],
                    mode=state["mode"],
                    registry=registry,
                    on_text_start=_on_text_start,
                    on_text_delta=_on_text_delta,
                    on_text_end=_on_text_end,
                    on_tool_result=_on_result,
                    approve_fn=_approve,
                )
                state["mode"] = new_mode
                elapsed = time.perf_counter() - turn_start
                if tool_count > 0:
                    console.print(
                        f"[dim]done in {elapsed:.2f}s · {tool_count} tool call(s) "
                        f"· engine:{active_backend()}[/dim]"
                    )
            except ColabridgeError as exc:
                console.print(f"[#f43f5e]error:[/#f43f5e] {escape(str(exc))}")
                del messages[snapshot_len:]
                continue
            except KeyboardInterrupt:
                console.print("[#f59e0b]cancelled[/#f59e0b]")
                del messages[snapshot_len:]
                continue
    finally:
        close_rust_daemon()
        if owns_client:
            http.close()
