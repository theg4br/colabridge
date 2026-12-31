"""Headless JSON-lines backend process driven by the Rust ``colabridge-tui`` binary.

All terminal rendering, input, and key handling live in Rust. This process owns
OAuth, Colab/Kaggle cloud provisioning, Ollama/vLLM tunneling, and the agent loop,
and guarantees the active Colab GPU runtime is deleted whenever stdin closes.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import signal
import sys
import threading
from pathlib import Path
from typing import Any

from ..auth.google_auth import (
    discover_client_secrets_file,
    ensure_google_auth,
    load_oauth_client_config,
    read_client_secrets_file,
    save_oauth_client_config,
)
from ..cloud.colab_cloud import (
    ColabCloudClient,
    eligible_gpu_specs,
    ensure_cloud_connection,
)
from ..cloud.kaggle_cloud import (
    KaggleCloudClient,
    discover_kaggle_credentials_file,
    load_kaggle_credentials,
    provision_kaggle_connection,
    read_kaggle_credentials_file,
    save_kaggle_credentials,
)
from ..core.config import DEFAULT_LOCAL_PORT, DEFAULT_PRESET, DEFAULT_SSH_PORT, PRESETS
from ..core.errors import ColabridgeError
from ..core.state import (
    clear_session,
    kaggle_path,
    load_connection,
    load_tailscale_config,
    oauth_client_path,
    save_connection,
)
from ..harness.agent import ToolCall, build_agent_system_prompt, run_agent_turn
from ..harness.chat import create_http_client, stream_chat
from ..harness.tools import DEFAULT_TOOLS, ToolResult, ToolSpec, WorkspaceContext, close_rust_daemon
from ..tunnel.serve import UpOptions, run_up
from .tui_connect import format_connect_error, pick_local_port


class _BackendState:
    def __init__(self, workspace: Path, mode: str = "ask") -> None:
        self.out_lock = threading.Lock()
        self.state_lock = threading.Lock()
        self.workspace = workspace.expanduser().resolve()
        self.context = WorkspaceContext(self.workspace)
        self.mode = mode if mode in ("ask", "auto", "chat") else "ask"
        self.base_url: str = ""
        self.api_key: str = ""
        self.model: str = ""
        self.session: dict[str, Any] | None = None
        self.messages: list[dict[str, Any]] = []
        self.turns = 0
        self.busy = False
        self.shutdown_event = threading.Event()
        self.active_colab_client: ColabCloudClient | None = None
        self.active_colab_runtime: str | None = None
        self.approval_event = threading.Event()
        self.approval_decision = "deny"
        self._cleaned = False

    def emit(self, event: dict[str, Any]) -> None:
        line = json.dumps(event, ensure_ascii=False)
        with self.out_lock:
            try:
                sys.stdout.write(line + "\n")
                sys.stdout.flush()
            except BrokenPipeError:
                self.shutdown_event.set()

    def cleanup_runtime(self) -> None:
        with self.state_lock:
            if self._cleaned:
                return
            self._cleaned = True
            client = self.active_colab_client
            runtime = self.active_colab_runtime
            base_url = self.base_url
            self.active_colab_client = None
            self.active_colab_runtime = None
        self.shutdown_event.set()
        self.approval_decision = "deny"
        self.approval_event.set()
        if (
            client is not None
            and runtime
            and os.environ.get("COLABRIDGE_KEEP_RUNTIME", "").strip() != "1"
        ):
            try:
                client.delete_runtime(runtime, allow_missing=True)
            except Exception:  # noqa: BLE001 - best-effort cleanup on exit
                pass
        if base_url:
            try:
                clear_session(expected_base_url=base_url)
            except Exception:  # noqa: BLE001
                pass
        close_rust_daemon()

    def presets_payload(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for p in PRESETS.values():
            items.append(
                {
                    "name": p.name,
                    "category": p.category,
                    "vram_gb": p.vram_gb,
                    "gpu": p.gpu,
                    "notes": p.notes,
                    "ollama_model": p.ollama_model or p.model,
                }
            )
        return items


def _resolve_tailscale_key() -> tuple[bool, str | None]:
    env_transport = os.environ.get("COLABRIDGE_TRANSPORT", "").strip().lower()
    env_ts_key = os.environ.get("COLABRIDGE_TAILSCALE_AUTHKEY", "").strip()
    saved_ts = load_tailscale_config() or {}
    raw_ts = saved_ts.get("authkey")
    ts_key = env_ts_key or (
        raw_ts.strip() if isinstance(raw_ts, str) and raw_ts.strip() else None
    )
    use_tailscale = env_transport == "tailscale" or (not env_transport and bool(ts_key))
    return use_tailscale, ts_key


_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def _connect_worker(state: _BackendState, provider: str, preset_or_model: str) -> None:
    def log(line: str) -> None:
        clean = _ANSI_ESCAPE_RE.sub("", line or "").replace("\r", "").strip()
        if clean:
            state.emit({"type": "log", "text": clean[:180]})

    try:
        backend = os.environ.get("COLABRIDGE_BACKEND", "ollama").strip().lower() or "ollama"
        model_kwargs = (
            {"preset": preset_or_model}
            if preset_or_model in PRESETS
            else {"model": preset_or_model}
        )
        use_tailscale, ts_key = _resolve_tailscale_key()

        if provider == "kaggle":
            creds = load_kaggle_credentials()
            if creds is None:
                found = discover_kaggle_credentials_file()
                if found is not None:
                    creds = read_kaggle_credentials_file(found)
                    save_kaggle_credentials(creds)
                    log(f"Imported Kaggle credentials -> {kaggle_path()} (0600)")
            if creds is None:
                raise ColabridgeError(
                    "No kaggle.json found. Download it from Kaggle Settings into ~/Downloads/kaggle.json."
                )
            transport = "tailscale" if (use_tailscale and ts_key) else "cloudflared"
            kclient = KaggleCloudClient(creds)
            try:
                kc = provision_kaggle_connection(
                    kclient,
                    gpu="T4",
                    transport=transport,
                    tailscale_authkey=ts_key,
                    emit=log,
                )
            finally:
                kclient.close()
            options = UpOptions(
                host=kc.connection.host,
                password=kc.connection.password,
                local_port=pick_local_port(DEFAULT_LOCAL_PORT),
                transport=kc.connection.transport or transport,
                ssh_port=kc.connection.ssh_port or DEFAULT_SSH_PORT,
                backend=backend,
                **model_kwargs,
            )
        else:
            config = load_oauth_client_config()
            if config is None:
                found = discover_client_secrets_file()
                if found is not None:
                    parsed = read_client_secrets_file(found)
                    save_oauth_client_config(parsed)
                    log(f"Saved OAuth client -> {oauth_client_path()} (0600)")
                    config = load_oauth_client_config()
            if config is None:
                raise ColabridgeError(
                    "No client_secret_*.json found. Run 'colabridge login' once to set up Google OAuth."
                )
            token = ensure_google_auth(interactive=True, emit=log)
            client = ColabCloudClient(token, config.project_id)
            specs = client.list_runtime_specs()
            eligible = eligible_gpu_specs(specs)
            if not eligible:
                raise ColabridgeError("No eligible Colab GPU specs available for your account.")
            spec = next((s for s in eligible if s.accelerator.upper() == "T4"), eligible[0])
            if use_tailscale and ts_key:
                cloud = ensure_cloud_connection(
                    client,
                    spec=spec,
                    transport="tailscale",
                    tailscale_authkey=ts_key,
                    emit=log,
                )
            else:
                cloud = ensure_cloud_connection(client, spec=spec, emit=log)

            with state.state_lock:
                state.active_colab_client = client
                state.active_colab_runtime = cloud.runtime.name
            if state.shutdown_event.is_set():
                state.cleanup_runtime()
                return

            mode = cloud.connection.transport or (
                "tailscale" if use_tailscale and ts_key else "cloudflared"
            )
            ssh_port = cloud.connection.ssh_port or DEFAULT_SSH_PORT
            profile = load_connection() or {}
            profile.update(
                {
                    "host": cloud.connection.host,
                    "password": cloud.connection.password,
                    "mode": "cloud",
                    "gpu": cloud.spec.accelerator,
                    "runtime": cloud.runtime.name,
                    "transport": mode,
                    "ssh_port": ssh_port,
                }
            )
            save_connection(profile)
            options = UpOptions(
                host=cloud.connection.host,
                password=cloud.connection.password,
                local_port=pick_local_port(DEFAULT_LOCAL_PORT),
                transport=mode,
                ssh_port=ssh_port,
                backend=backend,
                **model_kwargs,
            )

        def on_ready(session: dict[str, Any]) -> None:
            with state.state_lock:
                state.session = session
                state.base_url = str(session["base_url"])
                state.api_key = str(session["api_key"])
                state.model = str(session.get("served_model_name") or session.get("model") or "")
                state.messages = []
                state.turns = 0
            state.emit(
                {
                    "type": "connected",
                    "model": state.model,
                    "base_url": state.base_url,
                    "gpu": session.get("gpu") or "",
                    "workspace": str(state.workspace),
                    "mode": state.mode,
                }
            )
            state.shutdown_event.wait()

        run_up(
            options,
            emit=log,
            on_ready=on_ready,
            wait_forever=lambda: state.shutdown_event.wait(),
        )
    except Exception as exc:  # noqa: BLE001
        if state.shutdown_event.is_set():
            return
        state.emit({"type": "error", "message": format_connect_error(exc)})


def _chat_worker(state: _BackendState, text: str) -> None:
    try:
        with state.state_lock:
            base_url = state.base_url
            api_key = state.api_key
            model = state.model
            mode = state.mode
            context = state.context
            if not base_url:
                state.busy = False
                state.emit({"type": "turn_error", "message": "Not connected to a GPU yet."})
                return
            if not state.messages or state.messages[0].get("role") != "system":
                sys_prompt = build_agent_system_prompt(context)
                state.messages.insert(0, {"role": "system", "content": sys_prompt})
            state.messages.append({"role": "user", "content": text})
            messages = list(state.messages)

        http = create_http_client()
        try:
            if mode == "chat":
                state.emit({"type": "assistant_start"})
                reply = stream_chat(
                    http,
                    base_url,
                    api_key,
                    model,
                    messages,
                    on_delta=lambda d: state.emit({"type": "assistant_delta", "text": d}),
                )
                state.emit({"type": "assistant_end"})
                with state.state_lock:
                    state.messages.append({"role": "assistant", "content": reply})
                    state.turns += 1
                    turns = state.turns
                state.emit({"type": "turn_done", "turns": turns, "mode": mode})
                return

            def on_text_start() -> None:
                state.emit({"type": "assistant_start"})

            def on_text_delta(chunk: str) -> None:
                state.emit({"type": "assistant_delta", "text": chunk})

            def on_text_end(_full: str) -> None:
                state.emit({"type": "assistant_end"})

            def on_tool_call(call: ToolCall, _spec: ToolSpec | None) -> None:
                args_preview = ", ".join(f"{k}={str(v)[:40]!r}" for k, v in call.arguments.items())
                state.emit({"type": "tool_call", "name": call.name, "args": args_preview})

            def on_tool_result(call: ToolCall, result: ToolResult) -> None:
                state.emit(
                    {
                        "type": "tool_result",
                        "name": call.name,
                        "ok": result.ok,
                        "summary": result.summary,
                        "elapsed_ms": round(result.elapsed_ms, 1),
                    }
                )

            def approve_fn(call: ToolCall, _spec: ToolSpec) -> str:
                state.approval_event.clear()
                state.approval_decision = "deny"
                args_preview = ", ".join(f"{k}={str(v)[:40]!r}" for k, v in call.arguments.items())
                state.emit(
                    {
                        "type": "approval_request",
                        "name": call.name,
                        "args": args_preview,
                    }
                )
                state.approval_event.wait()
                return state.approval_decision

            final_text, updated_mode = run_agent_turn(
                http,
                base_url,
                api_key,
                model,
                messages,
                context,
                mode=mode,
                on_text_start=on_text_start,
                on_text_delta=on_text_delta,
                on_text_end=on_text_end,
                on_tool_call=on_tool_call,
                on_tool_result=on_tool_result,
                approve_fn=approve_fn,
            )
            with state.state_lock:
                state.messages = messages
                state.mode = updated_mode
                state.turns += 1
                turns = state.turns
            state.emit(
                {
                    "type": "turn_done",
                    "turns": turns,
                    "mode": updated_mode,
                    "final_text": final_text,
                }
            )
        finally:
            http.close()
    except Exception as exc:  # noqa: BLE001
        state.emit({"type": "turn_error", "message": str(exc)})
    finally:
        with state.state_lock:
            state.busy = False


def run_backend(workspace: Path | None = None, mode: str = "ask") -> int:
    """Run the headless JSON-lines backend loop until EOF or quit."""
    root = (workspace or Path.cwd()).expanduser().resolve()
    state = _BackendState(root, mode=mode)
    atexit.register(state.cleanup_runtime)

    def _sig_handler(_signum: int, _frame: Any) -> None:
        state.cleanup_runtime()
        raise SystemExit(0)

    try:
        signal.signal(signal.SIGTERM, _sig_handler)
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, _sig_handler)
    except (OSError, ValueError):
        pass

    state.emit(
        {
            "type": "hello",
            "workspace": str(root),
            "mode": state.mode,
            "default_preset": DEFAULT_PRESET,
            "presets": state.presets_payload(),
            "tools": [t.name for t in DEFAULT_TOOLS],
        }
    )

    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                cmd = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(cmd, dict):
                continue
            ctype = str(cmd.get("cmd") or "")
            if ctype == "quit":
                break
            elif ctype == "connect":
                provider = str(cmd.get("provider") or "colab")
                preset = str(cmd.get("model") or DEFAULT_PRESET).strip()
                if not preset:
                    continue
                threading.Thread(
                    target=_connect_worker,
                    args=(state, provider, preset),
                    daemon=True,
                ).start()
            elif ctype == "chat":
                text = str(cmd.get("text") or "").strip()
                if not text:
                    continue
                with state.state_lock:
                    if state.busy:
                        state.emit({"type": "note", "text": "still running previous turn..."})
                        continue
                    state.busy = True
                threading.Thread(
                    target=_chat_worker,
                    args=(state, text),
                    daemon=True,
                ).start()
            elif ctype == "approval":
                decision = str(cmd.get("decision") or "deny").lower()
                if decision not in ("allow", "allow_all", "deny"):
                    decision = "deny"
                state.approval_decision = decision
                state.approval_event.set()
            elif ctype == "set_mode":
                new_mode = str(cmd.get("mode") or "").lower()
                if new_mode in ("ask", "auto", "chat"):
                    with state.state_lock:
                        state.mode = new_mode
                    state.emit({"type": "mode_changed", "mode": new_mode})
            elif ctype == "reset":
                with state.state_lock:
                    state.messages = []
                    state.turns = 0
                state.emit({"type": "note", "text": "Conversation cleared."})
            elif ctype == "set_cwd":
                raw_dir = str(cmd.get("path") or "").strip()
                target = Path(raw_dir).expanduser() if raw_dir else state.workspace
                if not target.is_absolute():
                    target = (state.workspace / target)
                target = target.resolve()
                if target.is_dir():
                    with state.state_lock:
                        state.workspace = target
                        state.context = WorkspaceContext(target)
                        state.messages = []
                    state.emit({"type": "cwd_changed", "workspace": str(target)})
                else:
                    state.emit({"type": "note", "text": f"Directory not found: {target}"})
    finally:
        state.cleanup_runtime()
        try:
            atexit.unregister(state.cleanup_runtime)
        except Exception:  # noqa: BLE001
            pass
    return 0
