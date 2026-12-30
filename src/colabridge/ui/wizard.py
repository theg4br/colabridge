"""Interactive one-command setup wizard for colabridge."""

from __future__ import annotations

import os
import shlex
import sys
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from ..auth.google_auth import (
    OAuthClientConfig,
    ensure_google_auth,
    load_oauth_client_config,
    oauth_client_values,
    save_oauth_client_config,
)
from ..cloud.colab_cloud import (
    ColabCloudClient,
    eligible_gpu_specs,
    ensure_cloud_connection,
    resolve_runtime_spec,
)
from ..cloud.connection import ParsedConnection, parse_connection_text
from ..core.config import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_LOCAL_PORT,
    DEFAULT_PRESET,
    DEFAULT_REMOTE_PORT,
    DEFAULT_SSH_PORT,
    DEFAULT_STARTUP_TIMEOUT,
    PRESETS,
    resolve_model,
)
from ..core.errors import ColabridgeError
from ..core.state import load_connection, load_tailscale_config, save_connection
from ..tunnel.cloudflared import normalize_tunnel_host
from ..tunnel.serve import UpOptions, run_up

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


def ensure_oauth_client(
    prompter: Prompter,
    *,
    emit: Emit = print,
) -> OAuthClientConfig:
    """Load saved OAuth client settings, prompting once for any missing fields."""
    existing = load_oauth_client_config()
    if existing is not None:
        return existing
    values = oauth_client_values()
    missing = [
        field
        for field in ("client_id", "client_secret", "project_id")
        if not values.get(field)
    ]
    emit("")
    emit("Automatic Colab access uses Google's official Colab API (one-time setup).")
    emit("Enable the Colab API in a Google Cloud project and create a Desktop OAuth client:")
    emit("  https://console.cloud.google.com/apis/api/colaboratory.googleapis.com")
    emit("  https://console.cloud.google.com/auth/clients/create")
    emit("You can also run 'colabridge auth' separately before using the wizard.")
    emit("")
    if "client_id" in missing:
        values["client_id"] = _ask(
            prompter,
            "Google OAuth client ID:",
            parser=lambda raw: _parse_required_text(raw, "OAuth client ID"),
            emit=emit,
        )
    if "client_secret" in missing:
        values["client_secret"] = _ask(
            prompter,
            "Google OAuth client secret:",
            password=True,
            parser=lambda raw: _parse_required_text(raw, "OAuth client secret"),
            emit=emit,
        )
    if "project_id" in missing:
        values["project_id"] = _ask(
            prompter,
            "Google Cloud project ID (with the Colab API enabled):",
            default=str(values.get("project_id") or ""),
            parser=lambda raw: _parse_required_text(raw, "Google Cloud project ID"),
            emit=emit,
        )
    save_oauth_client_config(values)
    config = load_oauth_client_config()
    if config is None:
        raise ColabridgeError("Google OAuth client configuration is incomplete.")
    return config


def _has_saved_credentials(saved: dict[str, Any]) -> bool:
    if not saved.get("host") or not saved.get("password"):
        return False
    try:
        normalize_tunnel_host(str(saved["host"]))
    except ColabridgeError:
        return False
    return True


def _provision_cloud(
    prompter: Prompter,
    *,
    gpu: str | None,
    saved: dict[str, Any],
    emit: Emit,
) -> tuple[ParsedConnection, dict[str, Any]]:
    """Authenticate with Google, pick a GPU spec, and bootstrap the runtime."""
    oauth_client = ensure_oauth_client(prompter, emit=emit)
    emit("Signing in to Google for Colab API access...")
    access_token = ensure_google_auth(interactive=True, emit=emit)
    client = ColabCloudClient(access_token, oauth_client.project_id)
    all_specs = client.list_runtime_specs()
    eligible = eligible_gpu_specs(all_specs)
    if gpu:
        spec = resolve_runtime_spec(all_specs, gpu)
    elif len(eligible) <= 1:
        spec = resolve_runtime_spec(all_specs, None)
    else:
        default_spec = resolve_runtime_spec(all_specs, None)
        saved_gpu = saved.get("gpu")
        default_value = f"{default_spec.variant}|{default_spec.accelerator}|{default_spec.shape}"
        if isinstance(saved_gpu, str) and saved_gpu.strip():
            try:
                saved_choice = resolve_runtime_spec(all_specs, saved_gpu)
            except ColabridgeError:
                pass
            else:
                default_value = (
                    f"{saved_choice.variant}|{saved_choice.accelerator}|"
                    f"{saved_choice.shape}"
                )
        choices = [
            (
                f"{candidate.variant}|{candidate.accelerator}|{candidate.shape}",
                candidate.describe(),
            )
            for candidate in eligible
        ]
        selected = prompter.select("Choose a Colab GPU:", choices, default=default_value)
        spec = next(
            (
                candidate
                for candidate in eligible
                if f"{candidate.variant}|{candidate.accelerator}|{candidate.shape}"
                == selected
            ),
            None,
        )
        if spec is None:
            raise ColabridgeError(f"Unknown Colab runtime selection {selected!r}.")
    env_transport = os.environ.get("COLABRIDGE_TRANSPORT", "").strip().lower()
    env_ts_key = os.environ.get("COLABRIDGE_TAILSCALE_AUTHKEY", "").strip()
    saved_ts = load_tailscale_config() or {}
    saved_ts_key = saved_ts.get("authkey")
    ts_key = (
        env_ts_key
        if env_ts_key
        else (
            saved_ts_key.strip()
            if isinstance(saved_ts_key, str) and saved_ts_key.strip()
            else None
        )
    )
    use_tailscale = env_transport == "tailscale" or (not env_transport and bool(ts_key))
    if use_tailscale and ts_key:
        result = ensure_cloud_connection(
            client,
            spec=spec,
            transport="tailscale",
            tailscale_authkey=ts_key,
            emit=emit,
        )
    else:
        result = ensure_cloud_connection(client, spec=spec, emit=emit)
    meta = {
        "mode": "cloud",
        "gpu": result.spec.accelerator,
        "runtime": result.runtime.name,
        "transport": result.connection.transport
        or ("tailscale" if use_tailscale and ts_key else "cloudflared"),
        "ssh_port": result.connection.ssh_port or DEFAULT_SSH_PORT,
    }
    return result.connection, meta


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
    from ..harness.chat import run_chat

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
        ssh_port=connection.ssh_port or DEFAULT_SSH_PORT,
        transport=connection.transport or "cloudflared",
    )


def run_wizard(
    *,
    host: str | None = None,
    password: str | None = None,
    gpu: str | None = None,
    preset: str | None = None,
    model: str | None = None,
    cloudflared: str | None = None,
    prompter: Prompter | None = None,
    emit: Emit = print,
    run_up_fn: Callable[..., None] = run_up,
    chat_launcher: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    """Run the one-command interactive setup and chat experience."""
    if gpu and (host or password):
        raise ColabridgeError("Use either --gpu or --host/--password, not both.")
    if prompter is None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ColabridgeError(
                "Interactive setup needs a terminal. Run 'colabridge' in a terminal, "
                "or use 'colabridge up' for non-interactive use."
            )
        prompter = QuestionaryPrompter()
    chat_launcher = chat_launcher or _default_chat_launcher
    saved = load_connection() or {}

    cloud_meta: dict[str, Any] = {}
    if host or password:
        connection = collect_connection(
            prompter,
            host=host,
            password=password,
            saved=saved,
            emit=emit,
        )
    elif gpu:
        connection, cloud_meta = _provision_cloud(
            prompter, gpu=gpu, saved=saved, emit=emit
        )
    else:
        choices: list[tuple[str, str]] = [
            (
                "cloud",
                "Automatic — create/reuse a Colab GPU via the official Colab API (recommended)",
            )
        ]
        if _has_saved_credentials(saved):
            normalized_saved = normalize_tunnel_host(str(saved["host"]))
            choices.append(("saved", f"Use saved Colab connection — {normalized_saved}"))
        choices.append(
            ("manual", "Manual — paste Connection JSON or enter host/password")
        )
        method = prompter.select(
            "How should colabridge connect to Colab?",
            choices,
            default="cloud",
        )
        if method == "cloud":
            connection, cloud_meta = _provision_cloud(
                prompter, gpu=None, saved=saved, emit=emit
            )
        elif method == "saved" and _has_saved_credentials(saved):
            connection = ParsedConnection(
                host=normalize_tunnel_host(str(saved["host"])),
                password=str(saved["password"]),
            )
        else:
            connection = collect_connection(
                prompter,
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
        colab_line = f"  Colab:   {connection.host}"
        if cloud_meta.get("gpu"):
            colab_line += f" (cloud {cloud_meta['gpu']})"
        emit(colab_line)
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
        **cloud_meta,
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
