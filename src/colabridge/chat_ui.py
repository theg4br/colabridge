"""OpenCode-style interactive terminal chat UI for colabridge."""

from __future__ import annotations

from typing import Any, Callable, Sequence

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel

from .chat import create_http_client, stream_chat
from .errors import ColabridgeError

COMMANDS = ("/help", "/reset", "/clear", "/status", "/exit", "/quit")

HELP_LINES = [
    ("/help", "Show this help"),
    ("/reset, /clear", "Clear the conversation history"),
    ("/status", "Show the current model, endpoint and session"),
    ("/exit, /quit", "Leave chat (closes the local tunnel)"),
]
HELP_FOOTER = "Press Esc+Enter or Ctrl+J for a new line. Ctrl+D exits."


def _build_prompt_session(model: str, base_url: str) -> Any:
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
            "bottom-toolbar": "bg:#1f2937 #9ca3af",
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
        return [
            (
                "class:bottom-toolbar",
                f" {model} · {base_url} · /help · Esc+Enter newline ",
            )
        ]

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
) -> None:
    """Print the startup banner above the chat prompt."""
    lines = [
        f"[bold]Model[/bold]    {escape(model)}",
        f"[bold]Endpoint[/bold] {escape(base_url)}",
    ]
    if session:
        ports = []
        if session.get("local_port"):
            ports.append(f"local :{session['local_port']}")
        if session.get("remote_port"):
            ports.append(f"Colab :{session['remote_port']}")
        if ports:
            lines.append(f"[bold]Forward[/bold]  {' -> '.join(ports)}")
        if session.get("gpu"):
            lines.append(f"[bold]GPU[/bold]      {escape(str(session['gpu']))}")
    lines.append(
        "[dim]/help for commands · /reset to clear · /exit to quit · "
        "Esc+Enter for a new line[/dim]"
    )
    panel = Panel(
        "\n".join(lines),
        title="[bold cyan]colabridge[/bold cyan]",
        border_style="cyan",
        padding=(0, 1),
        expand=False,
    )
    console.print(panel)


def _print_help(console: Console) -> None:
    console.print("[bold cyan]Commands[/bold cyan]")
    for command, description in HELP_LINES:
        console.print(f"  [cyan]{escape(command):<16}[/cyan] {escape(description)}")
    console.print(f"[dim]{escape(HELP_FOOTER)}[/dim]")


def _print_status(
    console: Console,
    *,
    model: str,
    base_url: str,
    messages: Sequence[dict[str, str]],
    session: dict[str, Any] | None,
) -> None:
    turns = sum(1 for message in messages if message.get("role") == "user")
    console.print(f"[bold]Model[/bold]    {escape(model)}")
    console.print(f"[bold]Endpoint[/bold] {escape(base_url)}")
    console.print(f"[bold]Messages[/bold] {turns} user turn(s) in history")
    if session:
        if session.get("local_port") or session.get("remote_port"):
            console.print(
                f"[bold]Forward[/bold]  local :{session.get('local_port', '?')} "
                f"-> Colab :{session.get('remote_port', '?')}"
            )
        if session.get("gpu"):
            console.print(f"[bold]GPU[/bold]      {escape(str(session['gpu']))}")


def _handle_command(
    stripped: str,
    *,
    console: Console,
    model: str,
    base_url: str,
    messages: list[dict[str, str]],
    system: str | None,
    session: dict[str, Any] | None,
) -> bool:
    """Handle a slash command. Returns True when the chat should exit."""
    command = stripped.split()[0].lower()
    if command in ("/exit", "/quit"):
        return True
    if command in ("/reset", "/clear"):
        messages.clear()
        if system:
            messages.append({"role": "system", "content": system})
        console.print("[dim]Conversation reset.[/dim]")
        return False
    if command == "/help":
        _print_help(console)
        return False
    if command == "/status":
        _print_status(
            console,
            model=model,
            base_url=base_url,
            messages=messages,
            session=session,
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
    """Stream one assistant reply to the console and return the full text."""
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
) -> None:
    """Run the interactive terminal chat UI until the user exits."""
    owns_client = client is None
    http = client or create_http_client()
    console = console or Console()
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})

    print_banner(console, model, base_url, session)
    prompt_session = (
        prompt_session_factory()
        if prompt_session_factory is not None
        else _build_prompt_session(model, base_url)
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
                ):
                    break
                continue
            messages.append({"role": "user", "content": user_text})
            console.print("[bold cyan]● assistant[/bold cyan]")
            try:
                reply = stream_response(
                    console, http, base_url, api_key, model, messages
                )
            except ColabridgeError as exc:
                console.print(f"[red]error:[/red] {escape(str(exc))}")
                messages.pop()
                continue
            except KeyboardInterrupt:
                console.print("[yellow]cancelled[/yellow]")
                messages.pop()
                continue
            messages.append({"role": "assistant", "content": reply})
    finally:
        if owns_client:
            http.close()
