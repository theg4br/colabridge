"""Interactive one-command setup wizard for colabridge."""

from __future__ import annotations

import os
import shlex
import sys
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from .cloudflared import normalize_tunnel_host
from .config import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_LOCAL_PORT,
    DEFAULT_PRESET,
    DEFAULT_REMOTE_PORT,
    DEFAULT_STARTUP_TIMEOUT,
    PRESETS,
    resolve_model,
)
from .connection import ParsedConnection, parse_connection_text
from .errors import ColabridgeError
from .serve import UpOptions, run_up
from .state import load_connection, save_connection

Emit = Callable[[str], None]


class Prompter(Protocol):
    """Terminal prompt interface used by the wizard (injectable for tests)."""

    def text(
        self, message: str, *, default: str = "", password: bool = False
    ) -> str: ...

    def select(
        self,
        message: str,
        choices: list[tuple[str, str]],
        *,
        default: str | None = None,
    ) -> str: ...

    def confirm(self, message: str, *, default: bool = True) -> bool: ...


class QuestionaryPrompter:
    """Prompt implementation backed by questionary/prompt-toolkit."""

    def __init__(self) -> None:
        from prompt_toolkit.styles import Style

        self._style = Style(
            [
                ("qmark", "fg:#22d3ee bold"),
                ("question", "bold"),
                ("answer", "fg:#22d3ee"),
                ("pointer", "fg:#22d3ee bold"),
                ("highlighted", "fg:#22d3ee bold"),
                ("selected", "fg:#22d3ee"),
                ("separator", "fg:#6b7280"),
                ("instruction", "fg:#6b7280"),
            ]
        )

    def text(
        self, message: str, *, default: str = "", password: bool = False
    ) -> str:
        import questionary

        if password:
            question = questionary.password(
                message, default=default, style=self._style
            )
        else:
            question = questionary.text(message, default=default, style=self._style)
        answer = question.ask()
        if answer is None:
            raise KeyboardInterrupt
        return str(answer)

    def select(
        self,
        message: str,
        choices: list[tuple[str, str]],
        *,
        default: str | None = None,
    ) -> str:
        import questionary

        if not choices:
            raise ColabridgeError(f"No choices available for: {message}")
        q_choices = [
            questionary.Choice(title=label, value=value) for value, label in choices
        ]
        answer = questionary.select(
            message,
            choices=q_choices,
            default=default,
            style=self._style,
        ).ask()
        if answer is None:
            raise KeyboardInterrupt
        return str(answer)

    def confirm(self, message: str, *, default: bool = True) -> bool:
        import questionary

        answer = questionary.confirm(message, default=default, style=self._style).ask()
        if answer is None:
            raise KeyboardInterrupt
        return bool(answer)


@dataclass(frozen=True)
class ModelChoice:
    """Selected model and its preset (when applicable)."""

    model: str
    preset: str | None
    max_model_len: int
    hf_token: str | None = None


@dataclass(frozen=True)
class RuntimeChoice:
    """Selected runtime configuration and execution mode."""

    mode: str
    max_model_len: int
    gpu_memory_utilization: float
    dtype: str | None = None
    extra_args: tuple[str, ...] = ()
    stop_on_exit: bool = False


def _ask(
    prompter: Prompter,
    message: str,
    *,
    default: str = "",
    password: bool = False,
    parser: Callable[[str], Any],
    emit: Emit,
) -> Any:
    while True:
        raw = prompter.text(message, default=default, password=password)
        try:
            return parser(raw)
        except ColabridgeError as exc:
            emit(f"  {exc}")


def _parse_required_text(value: str, label: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ColabridgeError(f"{label} cannot be empty.")
    return stripped


def _parse_positive_int(value: str, label: str) -> int:
    try:
        parsed = int(value.strip())
    except ValueError as exc:
        raise ColabridgeError(f"{label} must be a whole number.") from exc
    if parsed <= 0:
        raise ColabridgeError(f"{label} must be greater than zero.")
    return parsed


def _parse_memory_utilization(value: str) -> float:
    try:
        parsed = float(value.strip())
    except ValueError as exc:
        raise ColabridgeError("GPU memory utilization must be a number between 0 and 1.") from exc
    if not 0 < parsed <= 1:
        raise ColabridgeError("GPU memory utilization must be between 0 and 1.")
    return parsed


def _parse_extra_args(value: str) -> tuple[str, ...]:
    stripped = value.strip()
    if not stripped:
        return ()
    try:
        return tuple(shlex.split(stripped))
    except ValueError as exc:
        raise ColabridgeError(f"Could not parse extra vLLM arguments: {exc}") from exc


def collect_connection(
    prompter: Prompter,
    *,
    host: str | None = None,
    password: str | None = None,
    saved: dict[str, Any] | None = None,
    emit: Emit = print,
) -> ParsedConnection:
    """Obtain Colab connection details from flags, saved profile, or prompts."""
    saved = saved or {}
    if host and password:
        return ParsedConnection(
            host=normalize_tunnel_host(host),
            password=password,
        )
    if host:
        normalized = normalize_tunnel_host(host)
        resolved_password = password or ""
        if not resolved_password:
            resolved_password = _ask(
                prompter,
                "SSH password:",
                password=True,
                parser=lambda raw: _parse_required_text(raw, "Password"),
                emit=emit,
            )
        return ParsedConnection(host=normalized, password=resolved_password)

    if saved.get("host") and saved.get("password"):
        try:
            saved_host = normalize_tunnel_host(str(saved["host"]))
        except ColabridgeError:
            saved_host = ""
        if saved_host and prompter.confirm(
            f"Use saved Colab connection {saved_host}?", default=True
        ):
            return ParsedConnection(
                host=saved_host,
                password=str(saved["password"]),
            )

    while True:
        pasted = prompter.text(
            "Paste the Connection JSON or 'colabridge up ...' line from Colab "
            "(leave blank to enter host/password):",
            default="",
        )
        if pasted.strip():
            try:
                return parse_connection_text(pasted)
            except ColabridgeError as exc:
                emit(f"  {exc}")
                continue
        break

    default_host = str(saved.get("host") or "")
    host_input = _ask(
        prompter,
        "Colab tunnel host:",
        default=default_host,
        parser=lambda raw: normalize_tunnel_host(_parse_required_text(raw, "Host")),
        emit=emit,
    )
    password_input = _ask(
        prompter,
        "SSH password:",
        password=True,
        parser=lambda raw: _parse_required_text(raw, "Password"),
        emit=emit,
    )
    return ParsedConnection(host=host_input, password=password_input)


def choose_model(
    prompter: Prompter,
    *,
    forced_model: str | None = None,
    forced_preset: str | None = None,
    saved: dict[str, Any] | None = None,
    emit: Emit = print,
) -> ModelChoice:
    """Let the user choose a curated preset or a custom HuggingFace model."""
    saved = saved or {}
    if forced_model or forced_preset:
        model, preset = resolve_model(forced_model, forced_preset)
        return ModelChoice(
            model=model,
            preset=preset.name if preset is not None else None,
            max_model_len=preset.max_model_len if preset else 4096,
        )

    choices: list[tuple[str, str]] = []
    for name, preset in PRESETS.items():
        marker = " (default)" if name == DEFAULT_PRESET else ""
        label = (
            f"{name:<16} {preset.model}  "
            f"[{preset.max_model_len} tok · {preset.gpu}] — {preset.notes}{marker}"
        )
        choices.append((f"preset:{name}", label))
    choices.append(("custom", "Custom HuggingFace model ID..."))

    saved_preset = saved.get("preset")
    default = (
        f"preset:{saved_preset}"
        if isinstance(saved_preset, str) and saved_preset in PRESETS
        else f"preset:{DEFAULT_PRESET}"
    )
    selected = prompter.select("Choose a model:", choices, default=default)
    if selected.startswith("preset:"):
        name = selected.split(":", 1)[1]
        preset = PRESETS.get(name)
        if preset is None:
            raise ColabridgeError(f"Unknown preset {name!r}.")
        return ModelChoice(
            model=preset.model,
            preset=name,
            max_model_len=preset.max_model_len,
        )

    default_model = saved.get("model") if isinstance(saved.get("model"), str) else ""
    model_id = _ask(
        prompter,
        "HuggingFace model ID:",
        default=default_model,
        parser=lambda raw: _parse_required_text(raw, "Model ID"),
        emit=emit,
    )
    max_model_len = _ask(
        prompter,
        "Max context length (tokens):",
        default="4096",
        parser=lambda raw: _parse_positive_int(raw, "Max context length"),
        emit=emit,
    )
    hf_token: str | None = None
    if not os.environ.get("HF_TOKEN"):
        token = prompter.text(
            "HuggingFace token (optional, for gated models):",
            default="",
            password=True,
        ).strip()
        hf_token = token or None
    return ModelChoice(
        model=model_id,
        preset=None,
        max_model_len=max_model_len,
        hf_token=hf_token,
    )


def choose_runtime(
    prompter: Prompter,
    model_choice: ModelChoice,
    *,
    emit: Emit = print,
) -> RuntimeChoice:
    """Let the user choose how to run the model and optionally tune engine flags."""
    choices = [
        ("chat", "Quick start — chat in this terminal (recommended)"),
        ("custom", "Customize runtime — context, GPU memory, dtype, extra flags"),
        ("server", "Serve API only — keep the tunnel open until Ctrl+C"),
    ]
    mode = prompter.select("Choose a runtime:", choices, default="chat")

    if mode == "custom":
        max_model_len = _ask(
            prompter,
            "Max context length (tokens):",
            default=str(model_choice.max_model_len),
            parser=lambda raw: _parse_positive_int(raw, "Max context length"),
            emit=emit,
        )
        gpu_memory_utilization = _ask(
            prompter,
            "GPU memory utilization (0-1):",
            default=str(DEFAULT_GPU_MEMORY_UTILIZATION),
            parser=_parse_memory_utilization,
            emit=emit,
        )
        dtype = prompter.text(
            "Dtype (leave blank for vLLM default, e.g. float16, bfloat16):",
            default="",
        ).strip() or None
        extra_args = _ask(
            prompter,
            "Extra vLLM arguments (optional, e.g. --enforce-eager):",
            default="",
            parser=_parse_extra_args,
            emit=emit,
        )
        stop_on_exit = prompter.confirm(
            "Stop the remote vLLM server when this session ends?", default=False
        )
        return RuntimeChoice(
            mode="chat",
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            dtype=dtype,
            extra_args=extra_args,
            stop_on_exit=stop_on_exit,
        )

    return RuntimeChoice(
        mode="server" if mode == "server" else "chat",
        max_model_len=model_choice.max_model_len,
        gpu_memory_utilization=DEFAULT_GPU_MEMORY_UTILIZATION,
    )


def _default_chat_launcher(session: dict[str, Any]) -> None:
    from .chat import run_chat

    run_chat(
        session["base_url"],
        session["api_key"],
        session.get("served_model_name") or session["model"],
        session=session,
    )


def _build_options(
    connection: ParsedConnection,
    model_choice: ModelChoice,
    runtime: RuntimeChoice,
    *,
    cloudflared: str | None,
    env_api_key: str | None,
    env_hf_token: str | None,
) -> UpOptions:
    return UpOptions(
        host=connection.host,
        password=connection.password,
        model=model_choice.model if model_choice.preset is None else None,
        preset=model_choice.preset,
        api_key=connection.api_key or env_api_key,
        local_port=(
            connection.local_port
            if connection.local_port is not None
            else DEFAULT_LOCAL_PORT
        ),
        remote_port=(
            connection.remote_port
            if connection.remote_port is not None
            else DEFAULT_REMOTE_PORT
        ),
        max_model_len=runtime.max_model_len,
        gpu_memory_utilization=runtime.gpu_memory_utilization,
        dtype=runtime.dtype,
        extra_args=runtime.extra_args,
        hf_token=connection.hf_token or model_choice.hf_token or env_hf_token,
        startup_timeout=DEFAULT_STARTUP_TIMEOUT,
        restart=connection.restart,
        upgrade_vllm=connection.upgrade_vllm,
        stop_on_exit=runtime.stop_on_exit,
        served_model_name=connection.served_model_name,
        cloudflared=cloudflared,
    )


def run_wizard(
    *,
    host: str | None = None,
    password: str | None = None,
    preset: str | None = None,
    model: str | None = None,
    cloudflared: str | None = None,
    prompter: Prompter | None = None,
    emit: Emit = print,
    run_up_fn: Callable[..., None] = run_up,
    chat_launcher: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Run the one-command interactive setup and chat experience."""
    if prompter is None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ColabridgeError(
                "Interactive setup needs a terminal. Run 'colabridge' in a terminal, "
                "or use 'colabridge up' for non-interactive use."
            )
        prompter = QuestionaryPrompter()
    chat_launcher = chat_launcher or _default_chat_launcher
    saved = load_connection() or {}

    connection = collect_connection(
        prompter,
        host=host,
        password=password,
        saved=saved,
        emit=emit,
    )

    emit("")
    emit("Connect, pick a model, and start chatting.")
    emit("")

    while True:
        model_choice = choose_model(
            prompter,
            forced_model=model,
            forced_preset=preset,
            saved=saved,
            emit=emit,
        )
        runtime = choose_runtime(prompter, model_choice, emit=emit)
        emit("")
        emit(f"  Colab:   {connection.host}")
        emit(f"  Model:   {model_choice.model}")
        emit(f"  Context: {runtime.max_model_len} tokens")
        emit(
            "  Mode:    "
            + ("chat in this terminal" if runtime.mode == "chat" else "API server only")
        )
        emit("")
        if prompter.confirm("Start colabridge?", default=True):
            break

    profile: dict[str, Any] = {
        "host": connection.host,
        "password": connection.password,
    }
    if model_choice.preset:
        profile["preset"] = model_choice.preset
    else:
        profile["model"] = model_choice.model
    save_connection(profile)

    options = _build_options(
        connection,
        model_choice,
        runtime,
        cloudflared=cloudflared,
        env_api_key=os.environ.get("COLABRIDGE_API_KEY"),
        env_hf_token=os.environ.get("HF_TOKEN"),
    )

    def on_ready(session: dict[str, Any]) -> None:
        if runtime.mode == "chat":
            chat_launcher(session)

    run_up_fn(
        options,
        emit=emit,
        on_ready=on_ready if runtime.mode == "chat" else None,
    )
