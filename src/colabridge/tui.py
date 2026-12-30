"""Full-screen pure-black interactive TUI for colabridge (distinct identity)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .agent import ToolCall, build_agent_system_prompt, run_agent_turn
from .chat import create_http_client, stream_chat
from .chat_ui import VALID_MODES, _format_args, _format_ms, compact_messages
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

_WORDMARK = (
    "  █▀▀ █▀█ █   ▄▀█ █▄▄ █▀█ █ █▀▄ █▀▀ █▀▀\n"
    "  █▄▄ █▄█ █▄▄ █▀█ █▄█ █▀▄ █ █▄▀ █▄█ ██▄"
)


class _TUIState:
    """Mutable session state backing the full-screen TUI."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        mode: str,
        workspace: Path,
        system: str | None,
        session: dict[str, Any] | None,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.mode = mode
        self.system = system
        self.session = session
        self.context = WorkspaceContext(workspace)
        self.messages: list[dict[str, Any]] = self._initial_messages()
        self.entries: list[list[tuple[str, str]]] = []
        self.streaming_text: str = ""
        self.busy: bool = False
        self.scroll_offset: int = 0
        self.status_hint: str = ""
        self.pending_approval: tuple[ToolCall, ToolSpec] | None = None
        self.approval_event = threading.Event()
        self.approval_decision: str = "deny"
        self.connect_requested: bool = False
        self.lock = threading.Lock()
        self._add_welcome()

    def _initial_messages(self) -> list[dict[str, Any]]:
        if self.mode == "chat":
            return [{"role": "system", "content": self.system}] if self.system else []
        return [
            {
                "role": "system",
                "content": build_agent_system_prompt(self.context, self.system),
            }
        ]

    def _add_welcome(self) -> None:
        self.entries.append([("class:brand", _WORDMARK + "\n")])
        engine = active_backend()
        if self.base_url:
            conn_style = "class:ok"
            conn_text = f"connected · {self.model} · {self.base_url}"
        else:
            conn_style = "class:amber"
            conn_text = "offline · run /connect to attach a Colab GPU"
        self.entries.append(
            [
                ("class:dim", "  "),
                (conn_style, conn_text + "\n"),
                ("class:dim", f"  workspace  {self.context.root}\n"),
                (
                    "class:dim",
                    f"  harness    {self.mode} · {len(DEFAULT_TOOLS)} tools · engine:{engine}\n",
                ),
                (
                    "class:muted",
                    "  commands   /connect · /mode ask|auto|chat · /tools · /compact · /reset\n",
                ),
            ]
        )

    def append_entry(self, fragments: list[tuple[str, str]]) -> None:
        with self.lock:
            self.entries.append(fragments)
            self.scroll_offset = 0

    def append_note(self, text: str, style: str = "class:dim") -> None:
        self.append_entry([(style, f"  {text}\n")])

    def append_tool_card(self, call: ToolCall, result: ToolResult) -> None:
        timing = _format_ms(result.elapsed_ms)
        if result.summary == "denied":
            badge_style = "class:amber"
            badge = f"⊘ denied  {call.name}"
        elif result.ok:
            badge_style = "class:ok"
            badge = f"✓ {call.name} · {result.summary}{timing}"
        else:
            badge_style = "class:err"
            badge = f"✗ {call.name} · {result.summary}{timing}"
        frags: list[tuple[str, str]] = [
            ("class:dim", "  "),
            (badge_style, badge + "\n"),
            ("class:muted", f"    {_format_args(call.arguments)}\n"),
        ]
        if result.diff:
            lines = result.diff.splitlines()[:10]
            for line in lines:
                if line.startswith("+") and not line.startswith("+++"):
                    frags.append(("class:ok", f"    {line}\n"))
                elif line.startswith("-") and not line.startswith("---"):
                    frags.append(("class:err", f"    {line}\n"))
                elif line.startswith("@@"):
                    frags.append(("class:amber", f"    {line}\n"))
        else:
            preview = [ln for ln in result.output.splitlines() if ln.strip()][:4]
            for line in preview:
                frags.append(("class:muted", f"    {line[:110]}\n"))
        self.append_entry(frags)

    def handle_command(self, stripped: str) -> str:
        """Execute a slash command. Returns '', 'exit', or 'connect'."""
        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/exit", "/quit"):
            return "exit"
        if cmd == "/connect":
            self.connect_requested = True
            return "connect"
        if cmd in ("/reset", "/clear"):
            with self.lock:
                self.messages = self._initial_messages()
                self.entries.clear()
                self.scroll_offset = 0
                self._add_welcome()
            return ""
        if cmd == "/compact":
            with self.lock:
                saved = compact_messages(self.messages)
            if saved > 0:
                self.append_note(f"compacted ~{saved} chars from older tool outputs.", "class:ok")
            else:
                self.append_note("nothing to compact yet.")
            return ""
        if cmd == "/tools":
            frags: list[tuple[str, str]] = [
                ("class:brand", f"  tools (engine:{active_backend()})\n")
            ]
            for tool in DEFAULT_TOOLS:
                policy = "approval" if tool.requires_approval else "auto"
                p_style = "class:amber" if tool.requires_approval else "class:ok"
                frags.append(("class:fg", f"    {tool.name:<13}"))
                frags.append((p_style, f" {policy:<9}"))
                frags.append(("class:muted", f" {tool.description}\n"))
            self.append_entry(frags)
            return ""
        if cmd == "/mode":
            if not arg:
                self.append_note(
                    f"mode: {self.mode} (choose: {', '.join(VALID_MODES)})", "class:amber"
                )
                return ""
            new_mode = arg.lower()
            if new_mode not in VALID_MODES:
                self.append_note(
                    f"unknown mode '{arg}'. choose: {', '.join(VALID_MODES)}", "class:err"
                )
                return ""
            with self.lock:
                self.mode = new_mode
                self.messages = self._initial_messages()
            self.append_note(f"switched to mode:{new_mode} (history reset)", "class:ok")
            return ""
        if cmd == "/cwd":
            if not arg:
                self.append_note(f"workspace: {self.context.root}", "class:fg")
                return ""
            candidate = Path(arg).expanduser().resolve()
            if not candidate.is_dir():
                self.append_note(f"not a directory: {candidate}", "class:err")
                return ""
            with self.lock:
                self.context = WorkspaceContext(candidate)
                if self.mode != "chat":
                    self.messages[0:1] = self._initial_messages()
            self.append_note(f"workspace updated: {candidate}", "class:ok")
            return ""
        if cmd == "/status":
            turns = sum(1 for m in self.messages if m.get("role") == "user")
            lines = [
                f"model     {self.model if self.base_url else 'offline'}",
                f"workspace {self.context.root}",
                f"mode      {self.mode} · engine:{active_backend()}",
                f"turns     {turns}",
            ]
            if self.session and self.session.get("gpu"):
                lines.append(f"gpu       {self.session['gpu']}")
            self.append_entry([("class:fg", "  " + "\n  ".join(lines) + "\n")])
            return ""
        if cmd == "/help":
            frags = [
                ("class:brand", "  commands\n"),
                ("class:muted", "    /connect              attach a Colab GPU model\n"),
                ("class:muted", "    /mode ask|auto|chat   switch harness permission mode\n"),
                ("class:muted", "    /tools                list workspace tools & engine\n"),
                ("class:muted", "    /cwd [path]           show or change workspace\n"),
                ("class:muted", "    /compact              trim older tool outputs\n"),
                ("class:muted", "    /status               show session & engine status\n"),
                ("class:muted", "    /reset                clear history\n"),
                ("class:muted", "    /exit                 quit (Ctrl+D)\n"),
            ]
            self.append_entry(frags)
            return ""
        self.append_note(f"unknown command '{cmd}'. type /help", "class:amber")
        return ""

    def render_transcript(self) -> list[tuple[str, str]]:
        with self.lock:
            out: list[tuple[str, str]] = []
            for idx, entry in enumerate(self.entries):
                if idx > 0:
                    out.append(("class:bg", "\n"))
                out.extend(entry)
            if self.streaming_text:
                out.append(("class:bg", "\n"))
                out.append(("class:brand", "  ▸ colabridge\n"))
                for line in self.streaming_text.splitlines() or [""]:
                    out.append(("class:fg", f"    {line}\n"))
            elif self.busy and self.pending_approval is None:
                out.append(("class:bg", "\n"))
                out.append(("class:amber", "  ▸ thinking...\n"))
            return out


def _short_path(path: Path) -> str:
    home = Path.home()
    try:
        return "~/" + str(path.resolve().relative_to(home))
    except ValueError:
        return str(path)


def run_fullscreen_tui(
    base_url: str,
    api_key: str,
    model: str,
    *,
    system: str | None = None,
    session: dict[str, Any] | None = None,
    client: Any = None,
    mode: str = "ask",
    workspace: Path | None = None,
    registry: dict[str, ToolSpec] = TOOL_MAP,
    on_connect: Callable[[], None] | None = None,
) -> None:
    """Launch the full-screen pure-black COLABRIDGE terminal UI."""
    from prompt_toolkit import Application
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import (
        FormattedTextControl,
        HSplit,
        VSplit,
        Window,
        WindowAlign,
    )
    from prompt_toolkit.layout.layout import Layout
    from prompt_toolkit.styles import Style
    from prompt_toolkit.widgets import TextArea

    if mode not in VALID_MODES:
        raise ColabridgeError(f"Unsupported mode {mode!r}. Choose: {', '.join(VALID_MODES)}")

    owns_client = client is None
    http = client or create_http_client()
    state = _TUIState(
        base_url=base_url,
        api_key=api_key,
        model=model,
        mode=mode,
        workspace=workspace or Path.cwd(),
        system=system,
        session=session,
    )

    style = Style.from_dict(
        {
            "": "bg:#050505 #e5e7eb",
            "bg": "bg:#050505 #e5e7eb",
            "fg": "bg:#050505 #f3f4f6",
            "dim": "bg:#050505 #9ca3af",
            "muted": "bg:#050505 #6b7280",
            "brand": "bg:#050505 bold #f59e0b",
            "amber": "bg:#050505 #f59e0b",
            "ok": "bg:#050505 #10b981",
            "err": "bg:#050505 #f43f5e",
            "header": "bg:#0d0d0d #e5e7eb",
            "header-brand": "bg:#f59e0b bold #050505",
            "header-dim": "bg:#0d0d0d #9ca3af",
            "header-ok": "bg:#0d0d0d bold #10b981",
            "header-amber": "bg:#0d0d0d bold #f59e0b",
            "composer": "bg:#141414 #f9fafb",
            "composer-bar": "bg:#141414 bold #f59e0b",
            "composer-meta": "bg:#141414 #9ca3af",
            "composer-mode": "bg:#141414 bold #f59e0b",
            "composer-engine": "bg:#141414 #10b981",
            "statusbar": "bg:#050505 #6b7280",
            "statusbar-path": "bg:#050505 #9ca3af",
            "approval": "bg:#1a1508 bold #f59e0b",
        }
    )

    def _header_left() -> list[tuple[str, str]]:
        name = state.context.root.name or "workspace"
        return [
            ("class:header-brand", " COLABRIDGE "),
            ("class:header-dim", f"  {name}"),
        ]

    def _header_right() -> list[tuple[str, str]]:
        if state.base_url:
            return [("class:header-ok", f"● {state.model} ")]
        return [("class:header-amber", "○ offline ")]

    def _composer_meta() -> list[tuple[str, str]]:
        with state.lock:
            pending = state.pending_approval
        if pending is not None:
            call, _spec = pending
            return [
                (
                    "class:approval",
                    f" approval required: {call.name}({_format_args(call.arguments)})  "
                    "[y] allow  [a] always  [n] deny ",
                )
            ]
        engine = active_backend()
        model_label = state.model if state.base_url else "not connected"
        tool_count = len(DEFAULT_TOOLS) if state.mode != "chat" else 0
        return [
            ("class:composer-mode", f" {state.mode.capitalize()} "),
            ("class:composer-meta", f"· {model_label} · {tool_count} tools · "),
            ("class:composer-engine", f"{engine} "),
        ]

    def _status_left() -> list[tuple[str, str]]:
        return [("class:statusbar-path", f" {_short_path(state.context.root)}")]

    def _status_right() -> list[tuple[str, str]]:
        turns = sum(1 for m in state.messages if m.get("role") == "user")
        hint = "/connect  /mode  /tools  ctrl+d exit"
        return [("class:statusbar", f"{turns} turns  ·  {hint} ")]

    def _submit_worker(user_text: str, app: Application[Any]) -> None:
        snapshot_len = len(state.messages)
        with state.lock:
            state.messages.append({"role": "user", "content": user_text})
        turn_start = time.perf_counter()
        tool_count = 0

        try:
            if state.mode == "chat":
                chunks: list[str] = []
                for delta in stream_chat(
                    http, state.base_url, state.api_key, state.model, state.messages
                ):
                    chunks.append(delta)
                    with state.lock:
                        state.streaming_text = "".join(chunks)
                    app.invalidate()
                reply = "".join(chunks)
                with state.lock:
                    state.streaming_text = ""
                    state.messages.append({"role": "assistant", "content": reply})
                state.append_entry(
                    [
                        ("class:brand", "  ▸ colabridge\n"),
                        ("class:fg", "    " + reply.replace("\n", "\n    ") + "\n"),
                    ]
                )
            else:
                def _on_delta(chunk: str) -> None:
                    with state.lock:
                        state.streaming_text += chunk
                    app.invalidate()

                def _on_text_end(full: str) -> None:
                    if full.strip():
                        state.append_entry(
                            [
                                ("class:brand", "  ▸ colabridge\n"),
                                ("class:fg", "    " + full.replace("\n", "\n    ") + "\n"),
                            ]
                        )
                    with state.lock:
                        state.streaming_text = ""
                    app.invalidate()

                def _on_tool_result(call: ToolCall, result: ToolResult) -> None:
                    nonlocal tool_count
                    tool_count += 1
                    state.append_tool_card(call, result)
                    app.invalidate()

                def _approve(call: ToolCall, spec: ToolSpec) -> str:
                    state.approval_event.clear()
                    state.approval_decision = "deny"
                    with state.lock:
                        state.pending_approval = (call, spec)
                    app.invalidate()
                    state.approval_event.wait()
                    with state.lock:
                        state.pending_approval = None
                    app.invalidate()
                    return state.approval_decision

                _reply, new_mode = run_agent_turn(
                    http,
                    state.base_url,
                    state.api_key,
                    state.model,
                    state.messages,
                    state.context,
                    mode=state.mode,
                    registry=registry,
                    on_text_delta=_on_delta,
                    on_text_end=_on_text_end,
                    on_tool_result=_on_tool_result,
                    approve_fn=_approve,
                )
                state.mode = new_mode
                elapsed = time.perf_counter() - turn_start
                if tool_count > 0:
                    state.append_note(
                        f"done in {elapsed:.2f}s · {tool_count} tool call(s) "
                        f"· engine:{active_backend()}"
                    )
        except ColabridgeError as exc:
            with state.lock:
                state.streaming_text = ""
                del state.messages[snapshot_len:]
            state.append_note(f"error: {exc}", "class:err")
        except Exception as exc:  # noqa: BLE001
            with state.lock:
                state.streaming_text = ""
                del state.messages[snapshot_len:]
            state.append_note(f"error: {exc}", "class:err")
        finally:
            with state.lock:
                state.busy = False
                state.pending_approval = None
            app.invalidate()

    def _on_accept(buff: Buffer) -> bool:
        app = application
        text = buff.text
        buff.reset()
        stripped = text.strip()
        if not stripped:
            return False

        if state.pending_approval is not None:
            choice = stripped.lower()
            if choice in ("a", "all", "always"):
                state.approval_decision = "allow_all"
            elif choice in ("y", "yes"):
                state.approval_decision = "allow"
            else:
                state.approval_decision = "deny"
            state.approval_event.set()
            return False

        if stripped.startswith("/"):
            action = state.handle_command(stripped)
            if action in ("exit", "connect"):
                app.exit()
            app.invalidate()
            return False

        if state.busy:
            state.append_note("still running previous turn...", "class:amber")
            app.invalidate()
            return False

        if not state.base_url:
            state.append_entry(
                [
                    ("class:brand", "  ┃ "),
                    ("class:fg", stripped + "\n"),
                ]
            )
            state.append_note(
                "not connected yet — type /connect to attach a Colab GPU, "
                "or use /tools, /cwd, /status.",
                "class:amber",
            )
            app.invalidate()
            return False

        state.append_entry(
            [
                ("class:brand", "  ┃ "),
                ("class:fg", stripped.replace("\n", "\n    ") + "\n"),
            ]
        )
        with state.lock:
            state.busy = True
            state.streaming_text = ""
        app.invalidate()
        threading.Thread(
            target=_submit_worker, args=(text, app), daemon=True
        ).start()
        return False

    input_area = TextArea(
        height=3,
        prompt="",
        style="class:composer",
        multiline=True,
        wrap_lines=True,
        focus_on_click=True,
    )
    input_area.accept_handler = _on_accept

    kb = KeyBindings()

    @kb.add("enter")
    def _handle_enter(event: Any) -> None:
        _on_accept(input_area.buffer)

    @kb.add("escape", "enter")
    def _handle_newline(event: Any) -> None:
        input_area.buffer.insert_text("\n")

    @kb.add("c-j")
    def _handle_ctrl_j(event: Any) -> None:
        input_area.buffer.insert_text("\n")

    @kb.add("c-d")
    def _handle_exit(event: Any) -> None:
        if state.pending_approval is not None:
            state.approval_decision = "deny"
            state.approval_event.set()
        event.app.exit()

    @kb.add("c-c")
    def _handle_ctrl_c(event: Any) -> None:
        if state.pending_approval is not None:
            state.approval_decision = "deny"
            state.approval_event.set()
        elif input_area.buffer.text:
            input_area.buffer.reset()
        else:
            event.app.exit()

    header = VSplit(
        [
            Window(
                content=FormattedTextControl(_header_left),
                height=1,
                style="class:header",
            ),
            Window(
                content=FormattedTextControl(_header_right),
                height=1,
                align=WindowAlign.RIGHT,
                style="class:header",
            ),
        ],
        height=1,
    )

    transcript = Window(
        content=FormattedTextControl(
            lambda: state.render_transcript(),
            focusable=False,
        ),
        wrap_lines=True,
        style="class:bg",
        always_hide_cursor=True,
    )

    composer_box = VSplit(
        [
            Window(
                width=2,
                content=FormattedTextControl([("class:composer-bar", "┃ ")]),
                style="class:composer",
            ),
            HSplit(
                [
                    input_area,
                    Window(
                        content=FormattedTextControl(_composer_meta),
                        height=1,
                        style="class:composer-meta",
                    ),
                ]
            ),
        ],
        height=4,
        style="class:composer",
    )

    status_bar = VSplit(
        [
            Window(
                content=FormattedTextControl(_status_left),
                height=1,
                style="class:statusbar",
            ),
            Window(
                content=FormattedTextControl(_status_right),
                height=1,
                align=WindowAlign.RIGHT,
                style="class:statusbar",
            ),
        ],
        height=1,
    )

    root = HSplit(
        [
            header,
            Window(height=1, char=" ", style="class:bg"),
            transcript,
            Window(height=1, char=" ", style="class:bg"),
            composer_box,
            status_bar,
        ],
        style="class:bg",
    )

    application: Application[Any] = Application(
        layout=Layout(root, focused_element=input_area),
        key_bindings=kb,
        style=style,
        full_screen=True,
        mouse_support=True,
    )
    try:
        application.run()
    finally:
        close_rust_daemon()
        if owns_client:
            http.close()

    if state.connect_requested and on_connect is not None:
        on_connect()
