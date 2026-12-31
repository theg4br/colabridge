"""Full-screen pure-black interactive TUI for colabridge (never leaves the screen)."""

from __future__ import annotations

import atexit
import logging
import os
import signal
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..auth.google_auth import (
    discover_client_secrets_file,
    ensure_google_auth,
    load_oauth_client_config,
    logout_google,
    read_client_secrets_file,
    save_oauth_client_config,
)
from ..core.config import DEFAULT_PRESET, PRESETS, preset_fits_gpu
from ..core.errors import ColabridgeError
from ..core.state import clear_session
from ..harness.agent import ToolCall, build_agent_system_prompt, run_agent_turn
from ..harness.chat import create_http_client, stream_chat
from ..harness.sessions import (
    ChatSession,
    create_chat_session,
    delete_chat_session,
    estimate_tokens,
    format_tokens,
    list_chat_sessions,
    load_chat_session,
    load_workspace_context,
    save_chat_session,
)
from ..harness.tools import (
    DEFAULT_TOOLS,
    TOOL_MAP,
    ToolResult,
    ToolSpec,
    WorkspaceContext,
    close_rust_daemon,
)
from .chat_ui import VALID_MODES, _format_args, _format_ms, compact_messages
from .tui_connect import auto_connect_worker as _auto_connect_worker
from .tui_connect import pick_local_port as _pick_local_port  # noqa: F401

_WORDMARK = (
    "  █▀▀ █▀█ █   ▄▀█ █▄▄ █▀█ █ █▀▄ █▀▀ █▀▀\n"
    "  █▄▄ █▄█ █▄▄ █▀█ █▄█ █▀▄ █ █▄▀ █▄█ ██▄"
)

_PRESET_LIST = list(PRESETS.keys())
_CUSTOM_MODEL_KEY = "__custom__"
_PICKER_ITEMS = [*_PRESET_LIST, _CUSTOM_MODEL_KEY]


class _TUIState:
    """Mutable session state backing the full-screen TUI."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        mode: str,
        workspace: Path | None,
        system: str | None,
        session: dict[str, Any] | None,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.no_dir: bool = workspace is None
        self.mode = "chat" if self.no_dir else mode
        self.system = system
        self.session = session
        self.context = WorkspaceContext(workspace or Path.cwd())
        self.messages: list[dict[str, Any]] = self._initial_messages()
        self.entries: list[list[tuple[str, str]]] = []
        self.streaming_text: str = ""
        self.busy: bool = False
        self.pending_approval: tuple[ToolCall, ToolSpec] | None = None
        self.approval_event = threading.Event()
        self.approval_decision: str = "deny"
        self.lock = threading.Lock()

        # In-TUI phases: "welcome" | "pick_model" | "connecting" | "error" | "chat"
        self.phase: str = "chat" if base_url else "welcome"
        self.picker_index: int = (
            _PRESET_LIST.index(DEFAULT_PRESET) if DEFAULT_PRESET in _PRESET_LIST else 0
        )
        self.connect_logs: list[str] = []
        self.connect_error: str = ""
        self.selected_preset: str = DEFAULT_PRESET
        self.provider: str = "colab"
        self.shutdown_event = threading.Event()
        self.active_colab_client: Any = None
        self.active_colab_runtime: str | None = None
        self.chat_session: ChatSession = create_chat_session(
            model=model,
            workspace=self.context.root,
            mode=mode,
            messages=self.messages,
        )

        if self.phase == "chat":
            self._add_chat_welcome()

    def persist_session(self) -> None:
        """Save the active chat session when it has at least one user turn."""
        if not any(m.get("role") == "user" for m in self.messages):
            return
        self.chat_session.model = self.model
        self.chat_session.workspace = str(self.context.root)
        self.chat_session.mode = self.mode
        self.chat_session.messages = list(self.messages)
        try:
            save_chat_session(self.chat_session)
        except OSError:
            pass

    def _start_new_session(self) -> None:
        with self.lock:
            self.messages = self._initial_messages()
            self.chat_session = create_chat_session(
                model=self.model,
                workspace=self.context.root,
                mode=self.mode,
                messages=self.messages,
            )
            self._add_chat_welcome()

    def _resolve_session_ref(self, ref: str) -> ChatSession | None:
        sessions = list_chat_sessions(limit=50)
        if ref.isdigit():
            idx = int(ref) - 1
            if 0 <= idx < len(sessions):
                return sessions[idx]
            return None
        direct = load_chat_session(ref)
        if direct is not None:
            return direct
        for item in sessions:
            if item.id.startswith(ref) or ref.lower() in item.title.lower():
                return item
        return None

    @property
    def connected(self) -> bool:
        return self.phase == "chat" and bool(self.base_url)

    def _initial_messages(self) -> list[dict[str, Any]]:
        if self.mode == "chat":
            return [{"role": "system", "content": self.system}] if self.system else []
        return [
            {
                "role": "system",
                "content": build_agent_system_prompt(self.context, self.system),
            }
        ]

    def _add_chat_welcome(self) -> None:
        self.entries.clear()
        self.entries.append([("class:brand", _WORDMARK + "\n")])
        loc = "no directory (chat only)" if self.no_dir else str(self.context.root)
        self.entries.append(
            [
                ("class:ok", f"  ● {self.model}\n"),
                ("class:muted", f"  {loc}\n"),
            ]
        )

    def move_picker(self, delta: int) -> None:
        count = len(_PICKER_ITEMS)
        if count:
            self.picker_index = (self.picker_index + delta) % count

    def current_preset(self) -> str:
        return _PICKER_ITEMS[self.picker_index]

    def push_log(self, line: str) -> None:
        clean = line.strip()
        if not clean:
            return
        with self.lock:
            self.connect_logs.append(clean[:120])
            if len(self.connect_logs) > 12:
                self.connect_logs = self.connect_logs[-12:]

    def mark_connected(self, session: dict[str, Any]) -> None:
        with self.lock:
            self.session = session
            self.base_url = str(session["base_url"])
            self.api_key = str(session["api_key"])
            self.model = str(session.get("served_model_name") or session.get("model") or "")
            self.phase = "chat"
            self.connect_error = ""
            self.messages = self._initial_messages()
            self._add_chat_welcome()

    def append_entry(self, fragments: list[tuple[str, str]]) -> None:
        with self.lock:
            self.entries.append(fragments)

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
            for line in result.diff.splitlines()[:10]:
                if line.startswith("+") and not line.startswith("+++"):
                    frags.append(("class:ok", f"    {line}\n"))
                elif line.startswith("-") and not line.startswith("---"):
                    frags.append(("class:err", f"    {line}\n"))
                elif line.startswith("@@"):
                    frags.append(("class:amber", f"    {line}\n"))
        else:
            for line in [ln for ln in result.output.splitlines() if ln.strip()][:4]:
                frags.append(("class:muted", f"    {line[:110]}\n"))
        self.append_entry(frags)

    def handle_command(self, stripped: str) -> str:
        """Execute a slash command. Returns '', 'exit', or 'pick_model'."""
        parts = stripped.split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in ("/exit", "/quit"):
            return "exit"
        if cmd == "/login":
            cfg = load_oauth_client_config()
            if cfg is None:
                found = discover_client_secrets_file()
                if found is not None:
                    parsed = read_client_secrets_file(found)
                    save_oauth_client_config(parsed)
                    self.append_note(f"auto-imported OAuth client from {found}", "class:ok")
                    cfg = load_oauth_client_config()
            if cfg is None:
                self.append_note(
                    "no client_secret_*.json found — run 'colabridge login' once",
                    "class:amber",
                )
                return ""
            self.append_note("starting Google sign-in in your browser...", "class:muted")
            try:
                ensure_google_auth(
                    interactive=True,
                    emit=lambda line: self.append_note(line, "class:muted"),
                )
                self.append_note(f"signed in to Google (project {cfg.project_id})", "class:ok")
            except ColabridgeError as exc:
                self.append_note(str(exc), "class:err")
            return ""
        if cmd == "/logout":
            removed = logout_google(revoke=True)
            if removed:
                self.append_note("signed out of Google (token revoked & cleared)", "class:ok")
            else:
                self.append_note("no saved Google sign-in to remove", "class:muted")
            return ""
        if cmd == "/connect":
            self.phase = "pick_model"
            return "pick_model"
        if cmd in ("/reset", "/clear", "/new"):
            self._start_new_session()
            return ""
        if cmd == "/sessions":
            saved = list_chat_sessions(limit=15)
            if not saved:
                self.append_note("no saved sessions yet.")
                return ""
            frags = [("class:brand", "  saved sessions\n")]
            for idx, item in enumerate(saved, start=1):
                mark = "●" if item.id == self.chat_session.id else " "
                frags.append(("class:amber", f"  {mark} {idx:>2}. "))
                frags.append(("class:fg", f"{item.title:<34}"))
                frags.append(
                    ("class:muted", f" {item.turns} turns · {item.model or 'offline'}\n")
                )
            frags.append(("class:muted", "  use /load <number> or /delete <number>\n"))
            self.append_entry(frags)
            return ""
        if cmd == "/load":
            if not arg:
                self.append_note("usage: /load <number or session-id>", "class:amber")
                return ""
            target = self._resolve_session_ref(arg)
            if target is None:
                self.append_note(f"session not found: {arg}", "class:err")
                return ""
            with self.lock:
                self.chat_session = target
                self.messages = list(target.messages)
                self.mode = target.mode if target.mode in VALID_MODES else self.mode
                self.entries.clear()
                self.entries.append([("class:brand", _WORDMARK + "\n")])
                self.entries.append(
                    [("class:ok", f"  resumed: {target.title} ({target.turns} turns)\n")]
                )
                for msg in self.messages:
                    role = msg.get("role")
                    content = msg.get("content")
                    if role == "user" and isinstance(content, str):
                        self.entries.append(
                            [("class:brand", "  ┃ "), ("class:fg", content + "\n")]
                        )
                    elif role == "assistant" and isinstance(content, str) and content.strip():
                        self.entries.append(
                            [
                                ("class:brand", "  ▸ colabridge\n"),
                                ("class:fg", "    " + content.replace("\n", "\n    ") + "\n"),
                            ]
                        )
            return ""
        if cmd == "/delete":
            if not arg:
                self.append_note("usage: /delete <number or session-id>", "class:amber")
                return ""
            target = self._resolve_session_ref(arg)
            if target is None:
                self.append_note(f"session not found: {arg}", "class:err")
                return ""
            delete_chat_session(target.id)
            self.append_note(f"deleted session: {target.title}", "class:ok")
            return ""
        if cmd == "/context":
            _ctx_text, loaded_files = load_workspace_context(self.context.root)
            toks = format_tokens(estimate_tokens(self.messages))
            files_label = ", ".join(loaded_files) if loaded_files else "none"
            self.append_entry(
                [
                    ("class:brand", "  context\n"),
                    ("class:fg", f"    session   {self.chat_session.title}\n"),
                    ("class:fg", f"    files     {files_label}\n"),
                    ("class:fg", f"    messages  {len(self.messages)} (~{toks} tokens)\n"),
                    ("class:fg", f"    workspace {self.context.root}\n"),
                ]
            )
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
            frags: list[tuple[str, str]] = [("class:brand", "  tools\n")]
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
            self.append_note(f"switched to {new_mode}", "class:ok")
            return ""
        if cmd == "/nodir":
            with self.lock:
                self.no_dir = True
                self.mode = "chat"
                self.messages = self._initial_messages()
            self.append_note("detached workspace (chat only)", "class:ok")
            return ""
        if cmd == "/cwd":
            if not arg:
                loc = "none (no directory)" if self.no_dir else str(self.context.root)
                self.append_note(f"workspace: {loc}", "class:fg")
                return ""
            if arg.lower() in ("none", "off", "-"):
                with self.lock:
                    self.no_dir = True
                    self.mode = "chat"
                    self.messages = self._initial_messages()
                self.append_note("detached workspace (chat only)", "class:ok")
                return ""
            candidate = Path(arg).expanduser().resolve()
            if not candidate.is_dir():
                self.append_note(f"not a directory: {candidate}", "class:err")
                return ""
            with self.lock:
                self.no_dir = False
                self.context = WorkspaceContext(candidate)
                if self.mode == "chat":
                    self.mode = "ask"
                self.messages[0:1] = self._initial_messages()
            self.append_note(f"workspace updated: {candidate}", "class:ok")
            return ""
        if cmd == "/status":
            turns = sum(1 for m in self.messages if m.get("role") == "user")
            lines = [
                f"model     {self.model if self.connected else 'not connected'}",
                f"workspace {'none (no directory)' if self.no_dir else self.context.root}",
                f"mode      {self.mode}",
                f"turns     {turns}",
            ]
            if self.session and self.session.get("gpu"):
                lines.append(f"gpu       {self.session['gpu']}")
            self.append_entry([("class:fg", "  " + "\n  ".join(lines) + "\n")])
            return ""
        if cmd == "/help":
            self.append_entry(
                [
                    ("class:brand", "  commands\n"),
                    ("class:muted", "    /new                  start a new chat session\n"),
                    ("class:muted", "    /sessions             list saved chat sessions\n"),
                    ("class:muted", "    /load <n>             resume a saved session\n"),
                    ("class:muted", "    /delete <n>           delete a saved session\n"),
                    ("class:muted", "    /context              show loaded context & tokens\n"),
                    ("class:muted", "    /mode ask|auto|chat   switch permission mode\n"),
                    ("class:muted", "    /tools                list workspace tools\n"),
                    ("class:muted", "    /cwd [path|none]      change or detach workspace\n"),
                    ("class:muted", "    /nodir                work without a directory\n"),
                    ("class:muted", "    /compact              trim older tool outputs\n"),
                    ("class:muted", "    /status               show session status\n"),
                    ("class:muted", "    /reset                clear history\n"),
                    ("class:muted", "    /connect              switch / reconnect Colab GPU\n"),
                    (
                        "class:muted",
                        "    /login                sign in to Google (auto-detects JSON)\n",
                    ),
                    (
                        "class:muted",
                        "    /logout               revoke token & sign out of Google\n",
                    ),
                    ("class:muted", "    /exit                 quit (Ctrl+D)\n"),
                ]
            )
            return ""
        self.append_note(f"unknown command '{cmd}'. type /help", "class:amber")
        return ""

    def render_body(self) -> list[tuple[str, str]]:
        with self.lock:
            if self.phase == "welcome":
                return [
                    ("class:brand", _WORDMARK + "\n\n"),
                    ("class:dim", "  No GPU connected yet.\n\n"),
                    ("class:brand", "  [Enter]"),
                    ("class:fg", "  Connect to Colab\n"),
                    ("class:ok", "  [k]    "),
                    ("class:fg", "  Connect to Kaggle (2x T4 / P100 free)\n"),
                    ("class:muted", "  [q]      Quit\n"),
                ]
            if self.phase == "pick_model":
                provider_label = "Kaggle" if self.provider == "kaggle" else "Colab"
                avail_vram = 30.0 if self.provider == "kaggle" else 15.0
                out: list[tuple[str, str]] = [
                    ("class:brand", _WORDMARK + "\n"),
                    (
                        "class:fg",
                        f"  Choose a model for {provider_label} (or press ",
                    ),
                    ("class:brand", "[c]"),
                    ("class:fg", " for custom):\n\n"),
                    (
                        "class:dim",
                        f"    {'MODEL':<22} {'CATEGORY':<11} {'VRAM':<6} {'TIER':<7} {'GPU':<15} NOTES\n",
                    ),
                ]
                total_items = len(_PICKER_ITEMS)
                max_visible = 12
                start = max(0, min(self.picker_index - max_visible // 2, total_items - max_visible))
                end = min(total_items, start + max_visible)
                for idx in range(start, end):
                    name = _PICKER_ITEMS[idx]
                    selected = idx == self.picker_index
                    marker = "▸ " if selected else "  "
                    row_style = "class:brand" if selected else "class:fg"
                    if name == _CUSTOM_MODEL_KEY:
                        out.append((row_style, f"  {marker}{'custom model...':<22}"))
                        out.append(
                            (
                                "class:muted",
                                f" {'Custom':<11} {'any':<6} {'[Any]':<7} {'User-defined':<15} "
                                "Any Ollama tag / HF model\n",
                            )
                        )
                        continue
                    info = PRESETS[name]
                    fits = preset_fits_gpu(info, avail_vram)
                    vram_label = f"~{info.vram_gb}GB"
                    tier = "[Free]" if fits else "[Pro]"
                    tier_style = "class:ok" if fits else "class:amber"
                    note = info.notes[:34]
                    out.append((row_style, f"  {marker}{name:<22}"))
                    out.append(("class:muted", f" {info.category:<11} {vram_label:<6} "))
                    out.append((tier_style, f"{tier:<7}"))
                    out.append(("class:muted", f" {info.gpu:<15} {note}\n"))
                out.append(
                    (
                        "class:dim",
                        f"\n  Showing {start + 1}-{end} of {total_items}  ·  "
                        "↑/↓ scroll  ·  [c] custom model\n",
                    )
                )
                return out
            if self.phase == "custom_model":
                provider_label = "Kaggle" if self.provider == "kaggle" else "Colab"
                return [
                    ("class:brand", _WORDMARK + "\n\n"),
                    ("class:fg", f"  Enter a custom model to run on {provider_label}:\n\n"),
                    ("class:muted", "  Examples:\n"),
                    ("class:dim", "    qwen2.5-coder:7b\n"),
                    ("class:dim", "    llama3.2:3b\n"),
                    ("class:dim", "    huihui_ai/llama3.2-abliterate:3b\n"),
                    ("class:dim", "    dolphin3:8b\n\n"),
                    ("class:muted", "  Type the model name below and press Enter  ·  Esc back\n"),
                ]
            if self.phase == "connecting":
                out = [
                    ("class:brand", _WORDMARK + "\n\n"),
                    ("class:amber", f"  ● Connecting & starting {self.selected_preset}...\n\n"),
                ]
                for line in self.connect_logs:
                    out.append(("class:muted", f"  {line}\n"))
                out.append(("class:bg", "\n"))
                out.append(
                    ("class:dim", "  First-time vLLM install takes a few minutes. Please wait.\n")
                )
                return out
            if self.phase == "error":
                err_lines = self.connect_error.splitlines()
                shown = err_lines[:10]
                if len(err_lines) > 10:
                    shown.append(f"... ({len(err_lines) - 10} more lines)")
                out = [
                    ("class:brand", _WORDMARK + "\n\n"),
                    ("class:err", "  ✗ Connection failed\n\n"),
                ]
                for ln in shown:
                    out.append(("class:fg", f"  {ln[:110]}\n"))
                out.extend(
                    [
                        ("class:bg", "\n"),
                        ("class:brand", "  [Enter]"),
                        ("class:fg", "  Try again\n"),
                        ("class:muted", "  [q]      Quit\n"),
                    ]
                )
                return out

            out = []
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
    no_dir: bool = False,
    registry: dict[str, ToolSpec] = TOOL_MAP,
    connect_worker: Callable[[_TUIState, str, Any], None] = _auto_connect_worker,
) -> None:
    """Launch the full-screen pure-black COLABRIDGE TUI (never leaves the screen)."""
    from prompt_toolkit import Application
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.filters import Condition
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import (
        ConditionalContainer,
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
        workspace=None if no_dir else (workspace or Path.cwd()),
        system=system,
        session=session,
    )

    style = Style.from_dict(
        {
            "": "bg:#000000 #e5e7eb",
            "bg": "bg:#000000 #e5e7eb",
            "fg": "bg:#000000 #f3f4f6",
            "dim": "bg:#000000 #9ca3af",
            "muted": "bg:#000000 #6b7280",
            "brand": "bg:#000000 bold #f59e0b",
            "amber": "bg:#000000 #f59e0b",
            "ok": "bg:#000000 #10b981",
            "err": "bg:#000000 #f43f5e",
            "header": "bg:#0a0a0a #e5e7eb",
            "header-brand": "bg:#f59e0b bold #000000",
            "header-ok": "bg:#0a0a0a bold #10b981",
            "composer": "bg:#121212 #f9fafb",
            "composer-bar": "bg:#121212 bold #f59e0b",
            "composer-meta": "bg:#121212 #9ca3af",
            "composer-mode": "bg:#121212 bold #f59e0b",
            "statusbar": "bg:#000000 #6b7280",
            "statusbar-path": "bg:#000000 #9ca3af",
            "approval": "bg:#1a1508 bold #f59e0b",
        }
    )

    def _header_left() -> list[tuple[str, str]]:
        return [("class:header-brand", " COLABRIDGE ")]

    def _header_right() -> list[tuple[str, str]]:
        if state.connected:
            return [("class:header-ok", f"● {state.model} ")]
        if state.phase == "connecting":
            return [("class:amber", "● connecting... ")]
        return []

    def _composer_meta() -> list[tuple[str, str]]:
        with state.lock:
            pending = state.pending_approval
        if pending is not None:
            call, _spec = pending
            return [
                (
                    "class:approval",
                    f" allow {call.name}({_format_args(call.arguments)})?  "
                    "[y] yes  [a] always  [n] no ",
                )
            ]
        return [
            ("class:composer-mode", f" {state.mode.capitalize()} "),
            ("class:composer-meta", f"· {state.model} "),
        ]

    def _status_left() -> list[tuple[str, str]]:
        if state.no_dir:
            return [("class:statusbar-path", " no directory")]
        return [("class:statusbar-path", f" {_short_path(state.context.root)}")]

    def _status_right() -> list[tuple[str, str]]:
        if state.phase == "welcome":
            return [("class:statusbar", "Enter colab  ·  k kaggle  ·  q quit ")]
        if state.phase == "pick_model":
            return [("class:statusbar", "↑/↓ scroll  ·  Enter start  ·  c custom  ·  Esc back ")]
        if state.phase == "connecting":
            return [("class:statusbar", "ctrl+d quit ")]
        if state.phase == "error":
            return [("class:statusbar", "Enter retry  ·  q quit ")]
        turns = sum(1 for m in state.messages if m.get("role") == "user")
        toks = format_tokens(estimate_tokens(state.messages))
        return [("class:statusbar", f"~{toks} tok  ·  {turns} turns  ·  /sessions  ·  /help ")]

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
                state.persist_session()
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
                state.persist_session()
                elapsed = time.perf_counter() - turn_start
                if tool_count > 0:
                    state.append_note(f"done in {elapsed:.2f}s · {tool_count} tool call(s)")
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

        if state.phase == "custom_model":
            _start_connect(app, custom_model=stripped)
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
            if action == "exit":
                app.exit()
            elif action == "pick_model":
                app.layout.focus(body)
            app.invalidate()
            return False

        if state.busy:
            state.append_note("still running previous turn...", "class:amber")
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

    is_chat = Condition(lambda: state.phase == "chat")
    is_welcome = Condition(lambda: state.phase in ("welcome", "error"))
    is_picker = Condition(lambda: state.phase == "pick_model")
    is_custom = Condition(lambda: state.phase == "custom_model")
    is_non_chat = Condition(lambda: state.phase not in ("chat", "custom_model"))

    def _start_connect(app: Application[Any], custom_model: str | None = None) -> None:
        preset = custom_model if custom_model else state.current_preset()
        if preset == _CUSTOM_MODEL_KEY:
            state.phase = "custom_model"
            app.layout.focus(input_area)
            app.invalidate()
            return
        with state.lock:
            state.selected_preset = preset
            state.connect_logs = []
            state.connect_error = ""
            state.phase = "connecting"
        app.layout.focus(body)
        app.invalidate()
        threading.Thread(
            target=connect_worker, args=(state, preset, app), daemon=True
        ).start()

    kb = KeyBindings()

    @kb.add("enter", filter=is_chat)
    @kb.add("enter", filter=is_custom)
    def _handle_chat_enter(event: Any) -> None:
        _on_accept(input_area.buffer)

    @kb.add("c", filter=is_picker)
    def _handle_picker_custom(event: Any) -> None:
        state.phase = "custom_model"
        event.app.layout.focus(input_area)
        event.app.invalidate()

    @kb.add("escape", filter=is_custom)
    def _handle_custom_esc(event: Any) -> None:
        input_area.buffer.reset()
        state.phase = "pick_model"
        event.app.layout.focus(body)
        event.app.invalidate()

    @kb.add("enter", filter=is_welcome)
    def _handle_welcome_enter(event: Any) -> None:
        state.provider = "colab"
        state.phase = "pick_model"
        event.app.invalidate()

    @kb.add("k", filter=is_welcome)
    def _handle_welcome_kaggle(event: Any) -> None:
        state.provider = "kaggle"
        state.phase = "pick_model"
        event.app.invalidate()

    @kb.add("up", filter=is_picker)
    @kb.add("k", filter=is_picker)
    def _handle_picker_up(event: Any) -> None:
        state.move_picker(-1)
        event.app.invalidate()

    @kb.add("down", filter=is_picker)
    @kb.add("j", filter=is_picker)
    def _handle_picker_down(event: Any) -> None:
        state.move_picker(1)
        event.app.invalidate()

    @kb.add("enter", filter=is_picker)
    def _handle_picker_enter(event: Any) -> None:
        _start_connect(event.app)

    @kb.add("escape", filter=is_picker)
    def _handle_picker_esc(event: Any) -> None:
        state.phase = "chat" if state.base_url else "welcome"
        if state.phase == "chat":
            event.app.layout.focus(input_area)
        event.app.invalidate()

    @kb.add("q", filter=is_non_chat)
    def _handle_quit_key(event: Any) -> None:
        event.app.exit()

    @kb.add("escape", "enter", filter=is_chat)
    def _handle_newline(event: Any) -> None:
        input_area.buffer.insert_text("\n")

    @kb.add("c-j", filter=is_chat)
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
        elif state.phase == "chat" and input_area.buffer.text:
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

    body = Window(
        content=FormattedTextControl(
            lambda: state.render_body(),
            focusable=True,
        ),
        wrap_lines=True,
        style="class:bg",
        always_hide_cursor=True,
    )

    composer_box = ConditionalContainer(
        content=VSplit(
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
        ),
        filter=is_chat,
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
            body,
            Window(height=1, char=" ", style="class:bg"),
            composer_box,
            status_bar,
        ],
        style="class:bg",
    )

    focused = input_area if state.connected else body
    application: Application[Any] = Application(
        layout=Layout(root, focused_element=focused),
        key_bindings=kb,
        style=style,
        full_screen=True,
        mouse_support=True,
    )
    paramiko_logger = logging.getLogger("paramiko.transport")
    prev_level = paramiko_logger.level
    paramiko_logger.setLevel(logging.CRITICAL)
    cleaned_up = False

    def _cleanup_runtime() -> None:
        nonlocal cleaned_up
        if cleaned_up:
            return
        cleaned_up = True
        state.shutdown_event.set()
        if (
            state.active_colab_client is not None
            and state.active_colab_runtime
            and os.environ.get("COLABRIDGE_KEEP_RUNTIME", "").strip() != "1"
        ):
            runtime_name = state.active_colab_runtime
            state.active_colab_runtime = None
            try:
                state.active_colab_client.delete_runtime(
                    runtime_name, allow_missing=True
                )
            except Exception:  # noqa: BLE001 - best-effort cleanup on exit
                pass
        try:
            if state.base_url:
                clear_session(expected_base_url=state.base_url)
        except Exception:  # noqa: BLE001
            pass

    atexit.register(_cleanup_runtime)
    prev_sigterm = None
    prev_sighup = None

    def _handle_signal(_signum: int, _frame: Any) -> None:
        _cleanup_runtime()
        raise SystemExit(0)

    try:
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_signal)
        if hasattr(signal, "SIGHUP"):
            prev_sighup = signal.signal(signal.SIGHUP, _handle_signal)
    except (OSError, ValueError):
        pass

    try:
        application.run()
    finally:
        paramiko_logger.setLevel(prev_level)
        _cleanup_runtime()
        try:
            atexit.unregister(_cleanup_runtime)
        except Exception:  # noqa: BLE001
            pass
        try:
            if prev_sigterm is not None:
                signal.signal(signal.SIGTERM, prev_sigterm)
            if prev_sighup is not None and hasattr(signal, "SIGHUP"):
                signal.signal(signal.SIGHUP, prev_sighup)
        except (OSError, ValueError):
            pass
        close_rust_daemon()
        if owns_client:
            http.close()
