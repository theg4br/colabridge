"""OpenCode-style interactive terminal agent & chat UI for colabridge."""

from __future__ import annotations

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
from .tools import DEFAULT_TOOLS, TOOL_MAP, ToolResult, ToolSpec, WorkspaceContext, active_backend

VALID_MODES = ("ask", "auto", "chat")

COMMANDS = (
    "/help",
    "/mode",
    "/tools",
    "/cwd",
    "/reset",
    "/clear",
    "/status",
    "/exit",
    "/quit",
)

HELP_LINES = [
    ("/help", "Show this help"),
    ("/mode [ask|auto|chat]", "Switch mode (ask=confirm writes, auto=run all, chat=no tools)"),
    ("/tools", "List available workspace tools"),
    ("/cwd [path]", "Show or change the workspace directory"),
    ("/reset, /clear", "Clear the conversation history"),
    ("/status", "Show model, endpoint, workspace, mode and session"),
    ("/exit, /quit", "Leave chat (closes the local tunnel)"),
]
HELP_FOOTER = "Press Esc+Enter or Ctrl+J for a new line. Ctrl+D exits."

_TOOL_ICONS = {
    "read_file": "📄",
    "write_file": "📝",
    "edit_file": "✏️ ",
    "list_dir": "📁",
    "glob_files": "🔎",
    "search_text": "🔍",
    "run_command": "⚡",
}


def _build_prompt_session(
    model: str,
    base_url: str,
    *,
    state: dict[str, Any] | None = None,
) -> Any:
    """Create the prompt_toolkit session with completions, history and toolbar."""
    from prompt_toolkit import PromptSession
    from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
    from prompt_toolkit.completion import WordCompleter
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.styles import Style

    style = Style.from_dict(
        {
            "prompt": "bold #22d3ee",
            "bottom-toolbar": "bg:#111827 #9ca3af",
            "toolbar-mode": "bg:#111827 bold #34d399",
            "toolbar-model": "bg:#111827 bold #22d3ee",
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
        tool_count = len(DEFAULT_TOOLS) if mode != "chat" else 0
        parts: list[tuple[str, str]] = [
            ("class:toolbar-model", f" {model} "),
            ("class:bottom-toolbar", "·"),
            ("class:toolbar-mode", f" mode:{mode} "),
            ("class:bottom-toolbar", f"· tools:{tool_count} "),
        ]
        if cwd_name:
            parts.append(("class:bottom-toolbar", f"· {cwd_name} "))
        parts.append(("class:bottom-toolbar", "· /help · Esc+Enter newline "))
        return parts

    return PromptSession(
        message=[("class:prompt", "❯ ")],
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
    """Print the startup banner above the prompt."""
    lines = [
        f"[bold]Model[/bold]     {escape(model)}",
        f"[bold]Endpoint[/bold]  {escape(base_url)}",
    ]
    if session:
        ports = []
        if session.get("local_port"):
            ports.append(f"local :{session['local_port']}")
        if session.get("remote_port"):
            ports.append(f"Colab :{session['remote_port']}")
        if ports:
            lines.append(f"[bold]Forward[/bold]   {' -> '.join(ports)}")
        if session.get("gpu"):
            lines.append(f"[bold]GPU[/bold]       {escape(str(session['gpu']))}")
    if workspace is not None:
        lines.append(f"[bold]Workspace[/bold] {escape(str(workspace))}")
    mode_desc = (
        f"[green]{escape(mode)}[/green] ({len(DEFAULT_TOOLS)} tools · engine:{active_backend()})"
        if mode != "chat"
        else "[dim]chat (tools disabled)[/dim]"
    )
    lines.append(f"[bold]Mode[/bold]      {mode_desc}")
    lines.append(
        "[dim]/help commands · /mode ask|auto|chat · /tools · /reset · /exit[/dim]"
    )
    panel = Panel(
        "\n".join(lines),
        title="[bold cyan]colabridge[/bold cyan]",
        border_style="cyan",
        padding=(0, 1),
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


def _render_diff(diff: str, max_lines: int = 18) -> Text:
    text = Text()
    lines = diff.splitlines()
    for line in lines[:max_lines]:
        if line.startswith("+") and not line.startswith("+++"):
            text.append(line + "\n", style="green")
        elif line.startswith("-") and not line.startswith("---"):
            text.append(line + "\n", style="red")
        elif line.startswith("@@"):
            text.append(line + "\n", style="cyan")
        else:
            text.append(line + "\n", style="dim")
    if len(lines) > max_lines:
        text.append(f"... ({len(lines) - max_lines} more diff lines)\n", style="dim")
    return text


def render_tool_result(console: Console, call: ToolCall, result: ToolResult) -> None:
    """Display a compact OpenCode-style card for a completed tool call."""
    icon = _TOOL_ICONS.get(call.name, "🔧")
    if result.summary == "denied":
        status_markup = "[yellow]⊘ denied[/yellow]"
        border = "yellow"
    elif result.ok:
        status_markup = f"[green]✓ {escape(result.summary)}[/green]"
        border = "green"
    else:
        status_markup = f"[red]✗ {escape(result.summary)}[/red]"
        border = "red"

    header = f"{icon} [bold]{escape(call.name)}[/bold]({escape(_format_args(call.arguments))})"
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
        if preview:
            body = f"{header}\n[dim]{escape(preview)}[/dim]"
        else:
            body = header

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
    icon = _TOOL_ICONS.get(call.name, "🔧")
    console.print(
        Panel(
            f"{icon} [bold]{escape(call.name)}[/bold]({escape(_format_args(call.arguments))})",
            title="[bold yellow]Approval required[/bold yellow]",
            title_align="left",
            border_style="yellow",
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


def _print_help(console: Console) -> None:
    console.print("[bold cyan]Commands[/bold cyan]")
    for command, description in HELP_LINES:
        console.print(f"  [cyan]{escape(command):<24}[/cyan] {escape(description)}")
    console.print(f"[dim]{escape(HELP_FOOTER)}[/dim]")


def _print_tools(console: Console) -> None:
    console.print("[bold cyan]Available tools[/bold cyan]")
    for tool in DEFAULT_TOOLS:
        icon = _TOOL_ICONS.get(tool.name, "🔧")
        badge = "[yellow]approval[/yellow]" if tool.requires_approval else "[green]auto[/green]"
        console.print(f"  {icon} [bold]{tool.name:<13}[/bold] {badge}  {escape(tool.description)}")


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
    console.print(f"[bold]Mode[/bold]      {escape(mode)}")
    console.print(f"[bold]Messages[/bold]  {turns} user turn(s) in history")
    if session:
        if session.get("local_port") or session.get("remote_port"):
            console.print(
                f"[bold]Forward[/bold]   local :{session.get('local_port', '?')} "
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
    """Handle a slash command. Returns True when the chat should exit."""
    parts = stripped.split(maxsplit=1)
    command = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if command in ("/exit", "/quit"):
        return True
    if command in ("/reset", "/clear"):
        messages[:] = _initial_messages(state["mode"], state["context"], system)
        console.print("[dim]Conversation reset.[/dim]")
        return False
    if command == "/help":
        _print_help(console)
        return False
    if command == "/tools":
        _print_tools(console)
        return False
    if command == "/mode":
        if not arg:
            console.print(
                f"Current mode: [bold cyan]{escape(state['mode'])}[/bold cyan] "
                f"(options: {', '.join(VALID_MODES)})"
            )
            return False
        new_mode = arg.lower()
        if new_mode not in VALID_MODES:
            console.print(
                f"[yellow]Unknown mode {escape(arg)}.[/yellow] Choose: {', '.join(VALID_MODES)}"
            )
            return False
        state["mode"] = new_mode
        messages[:] = _initial_messages(new_mode, state["context"], system)
        console.print(f"[green]Switched to mode:[/green] [bold]{new_mode}[/bold] (history reset)")
        return False
    if command == "/cwd":
        if not arg:
            console.print(f"Workspace: [bold]{escape(str(state['context'].root))}[/bold]")
            return False
        candidate = Path(arg).expanduser().resolve()
        if not candidate.is_dir():
            console.print(f"[red]Not a directory:[/red] {escape(str(candidate))}")
            return False
        state["context"] = WorkspaceContext(candidate)
        if state["mode"] != "chat":
            messages[0:1] = _initial_messages(state["mode"], state["context"], system)
        console.print(f"[green]Workspace updated:[/green] {escape(str(candidate))}")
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
        f"[yellow]Unknown command {escape(command)}.[/yellow] Type /help for commands."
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
        status = console.status("[cyan]Thinking...[/cyan]", spinner="dots")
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
) -> None:
    """Run the interactive OpenCode-style agent & chat UI until the user exits."""
    if mode not in VALID_MODES:
        raise ColabridgeError(f"Unsupported mode {mode!r}. Choose: {', '.join(VALID_MODES)}")
    owns_client = client is None
    http = client or create_http_client()
    console = console or Console()
    context = WorkspaceContext(workspace or Path.cwd())
    state: dict[str, Any] = {"mode": mode, "context": context}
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

            snapshot_len = len(messages)
            messages.append({"role": "user", "content": user_text})
            if state["mode"] == "chat":
                console.print("[bold cyan]● assistant[/bold cyan]")
                try:
                    reply = stream_response(
                        console, http, base_url, api_key, model, messages
                    )
                except ColabridgeError as exc:
                    console.print(f"[red]error:[/red] {escape(str(exc))}")
                    del messages[snapshot_len:]
                    continue
                except KeyboardInterrupt:
                    console.print("[yellow]cancelled[/yellow]")
                    del messages[snapshot_len:]
                    continue
                messages.append({"role": "assistant", "content": reply})
                continue

            def _on_text_start() -> None:
                console.print("[bold cyan]● assistant[/bold cyan]")

            def _on_text_delta(chunk: str) -> None:
                console.print(chunk, end="", markup=False, highlight=False, soft_wrap=True)

            def _on_text_end(_full: str) -> None:
                console.print("")

            def _on_result(call: ToolCall, result: ToolResult) -> None:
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
            except ColabridgeError as exc:
                console.print(f"[red]error:[/red] {escape(str(exc))}")
                del messages[snapshot_len:]
                continue
            except KeyboardInterrupt:
                console.print("[yellow]cancelled[/yellow]")
                del messages[snapshot_len:]
                continue
    finally:
        if owns_client:
            http.close()
