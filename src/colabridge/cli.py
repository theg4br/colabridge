"""Command-line interface for colabridge."""

from __future__ import annotations

import functools
import json
import os
import shlex
import sys
import webbrowser
from pathlib import Path
from typing import Any, Callable, List, Optional

import typer

from . import __version__
from .auth.google_auth import (
    COLAB_API_CONSOLE_URL,
    OAUTH_CLIENTS_CONSOLE_URL,
    discover_client_secrets_file,
    ensure_google_auth,
    load_oauth_client_config,
    login_oauth,
    logout_google,
    oauth_client_values,
    oauth_status,
    read_client_secrets_file,
    save_oauth_client_config,
    watch_for_client_secrets,
)
from .cloud.colab_cloud import (
    CloudConnection,
    ColabCloudClient,
    eligible_gpu_specs,
    ensure_cloud_connection,
)
from .cloud.kaggle_cloud import (
    DEFAULT_KAGGLE_SLUG,
    KaggleCloudClient,
    discover_kaggle_credentials_file,
    load_kaggle_credentials,
    provision_kaggle_connection,
    read_kaggle_credentials_file,
    save_kaggle_credentials,
)
from .cloud.notebook import write_notebook
from .cloud.remote import logs_command
from .core.config import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_LOCAL_PORT,
    DEFAULT_PRESET,
    DEFAULT_REMOTE_DIR,
    DEFAULT_REMOTE_PORT,
    DEFAULT_SSH_PORT,
    DEFAULT_STARTUP_TIMEOUT,
    PRESETS,
)
from .core.doctor import format_doctor_report, has_failures, run_doctor
from .core.errors import ColabridgeError
from .core.state import (
    clear_session,
    load_connection,
    load_session,
    load_tailscale_config,
    oauth_token_path,
    save_connection,
    save_tailscale_config,
)
from .harness.chat import run_prompt, run_repl
from .tunnel.cloudflared import ensure_cloudflared, normalize_tunnel_host
from .tunnel.serve import (
    UpOptions,
    get_status,
    install_only,
    run_up,
    stop_remote_server,
)
from .tunnel.ssh import ParamikoSSH, SSHBackend
from .ui.chat_ui import run_terminal_chat
from .ui.tui import run_fullscreen_tui
from .ui.wizard import QuestionaryPrompter, ensure_oauth_client, run_wizard

app = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    help="Run models on Google Colab GPUs and reach them locally over an SSH tunnel.",
)
cloud_app = typer.Typer(
    help="Manage Colab runtimes through the official Google Colab API."
)
app.add_typer(cloud_app, name="cloud")
kaggle_app = typer.Typer(
    help="Provision GPU bridge kernels on Kaggle (2x T4 / P100 free tier)."
)
app.add_typer(kaggle_app, name="kaggle")


def handle_errors(func: Callable[..., Any]) -> Callable[..., Any]:
    """Convert domain errors and Ctrl+C into clean CLI exits."""

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except ColabridgeError as exc:
            typer.echo(f"Error: {exc}", err=True)
            raise typer.Exit(code=1) from exc
        except KeyboardInterrupt as exc:
            typer.echo("\nInterrupted.", err=True)
            raise typer.Exit(code=130) from exc

    return wrapper


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"colabridge {__version__}")
        raise typer.Exit()


@app.callback(invoke_without_command=True)
def _main_callback(
    ctx: typer.Context,
    version: bool = typer.Option(
        False,
        "--version",
        callback=_version_callback,
        is_eager=True,
        help="Show the version and exit.",
    ),
    workspace_dir: Optional[Path] = typer.Option(
        None,
        "--dir",
        "-C",
        help="Start the colabridge UI in a specific workspace directory.",
    ),
    no_dir: bool = typer.Option(
        False,
        "--no-dir",
        help="Start without a workspace directory (pure chat mode, no file tools).",
    ),
    base_url: Optional[str] = typer.Option(
        None,
        "--base-url",
        envvar="COLABRIDGE_BASE_URL",
        help="Connect directly to any OpenAI-compatible endpoint (fallback if Colab quota ends).",
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="COLABRIDGE_API_KEY",
        help="API key for --base-url (defaults to 'local' for Ollama/vLLM).",
    ),
    model: Optional[str] = typer.Option(
        None,
        "--model",
        envvar="COLABRIDGE_MODEL",
        help="Model ID to use with --base-url.",
    ),
) -> None:
    """colabridge: Colab GPU models behind a local OpenAI-compatible endpoint."""
    if ctx.invoked_subcommand is None:
        if workspace_dir is not None and not workspace_dir.expanduser().is_dir():
            typer.echo(f"Error: Not a directory: {workspace_dir}", err=True)
            raise typer.Exit(code=1)
        if base_url and base_url.strip():
            resolved_ws = (
                None
                if no_dir
                else (workspace_dir.expanduser() if workspace_dir else None)
            )
            run_fullscreen_tui(
                base_url.strip(),
                (api_key or "local").strip(),
                (model or "default").strip(),
                workspace=resolved_ws,
                no_dir=no_dir,
            )
            return
        env_host = os.environ.get("COLABRIDGE_HOST")
        env_password = os.environ.get("COLABRIDGE_PASSWORD")
        env_gpu = os.environ.get("COLABRIDGE_GPU")
        if not (env_host or env_password or env_gpu):
            if sys.stdin.isatty() and sys.stdout.isatty():
                resolved_ws = (
                    None
                    if no_dir
                    else (workspace_dir.expanduser() if workspace_dir else None)
                )
                active = load_session()
                if active and active.get("base_url") and active.get("api_key"):
                    run_fullscreen_tui(
                        str(active["base_url"]),
                        str(active["api_key"]),
                        str(
                            active.get("served_model_name")
                            or active.get("model")
                            or ""
                        ),
                        session=active,
                        workspace=resolved_ws,
                        no_dir=no_dir,
                    )
                    return
                rust_tui = _find_rust_tui_binary()
                if rust_tui is not None and os.environ.get("COLABRIDGE_PYTHON_TUI") != "1":
                    import subprocess as _sp

                    cmd = [str(rust_tui), "--python", sys.executable]
                    if resolved_ws is not None:
                        cmd.extend(["--dir", str(resolved_ws)])
                    raise typer.Exit(code=_sp.call(cmd))
                run_fullscreen_tui(
                    "",
                    "",
                    "not connected",
                    workspace=resolved_ws,
                    no_dir=no_dir,
                )
                return
        _run_start(
            host=env_host,
            password=env_password,
            gpu=env_gpu,
        )


@handle_errors
def _run_start(
    *,
    host: Optional[str] = None,
    password: Optional[str] = None,
    gpu: Optional[str] = None,
    preset: Optional[str] = None,
    model: Optional[str] = None,
    cloudflared: Optional[str] = None,
) -> None:
    run_wizard(
        host=host,
        password=password,
        gpu=gpu,
        preset=preset,
        model=model,
        cloudflared=cloudflared,
        emit=typer.echo,
    )


def resolve_credentials(
    host: Optional[str], password: Optional[str]
) -> tuple[str, str]:
    """Resolve SSH credentials from flags/env with session and profile fallback."""
    session = load_session() or {}
    profile = load_connection() or {}
    resolved_host = host or session.get("host") or profile.get("host")
    if not resolved_host:
        raise ColabridgeError(
            "Missing --host (or COLABRIDGE_HOST, or an active saved connection from "
            "'colabridge')."
        )
    normalized_host = normalize_tunnel_host(str(resolved_host))
    resolved_password = password
    if not resolved_password:
        if session.get("host") == normalized_host:
            resolved_password = session.get("password")
        elif profile.get("host") == normalized_host:
            resolved_password = profile.get("password")
    if not resolved_password:
        raise ColabridgeError(
            "Missing --password (or COLABRIDGE_PASSWORD, or an active saved connection "
            "from 'colabridge')."
        )
    return normalized_host, str(resolved_password)


def _start_chat(
    base_url: str,
    api_key: str,
    model: str,
    *,
    system: Optional[str] = None,
    session: Optional[dict[str, Any]] = None,
) -> None:
    """Open the rich terminal UI when interactive, else the line-based REPL."""
    if sys.stdin.isatty() and sys.stdout.isatty():
        run_terminal_chat(
            base_url,
            api_key,
            model,
            system=system,
            session=session,
        )
    else:
        run_repl(base_url, api_key, model, system=system)


def _connect_backend(
    host: str,
    password: str,
    cloudflared: Optional[str] = None,
    *,
    ssh_port: Optional[int] = None,
    transport: Optional[str] = None,
) -> SSHBackend:
    session = load_session() or {}
    saved = load_connection() or {}
    mode = (transport or session.get("transport") or saved.get("transport") or "cloudflared")
    mode = str(mode).strip().lower()
    port = int(ssh_port or session.get("ssh_port") or saved.get("ssh_port") or DEFAULT_SSH_PORT)
    if mode == "tailscale":
        ssh = ParamikoSSH(host, password, None, port=port)
    else:
        binary = ensure_cloudflared(cloudflared)
        ssh = ParamikoSSH(host, password, binary)
    ssh.connect()
    return ssh


def _find_rust_tui_binary() -> Optional[Path]:
    """Locate the compiled zero-dependency Rust ``colabridge-tui`` binary."""
    import shutil

    env_bin = os.environ.get("COLABRIDGE_TUI_BIN")
    if env_bin:
        p = Path(env_bin).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return p
    which_bin = shutil.which("colabridge-tui")
    if which_bin:
        return Path(which_bin)
    repo_root = Path(__file__).resolve().parents[2]
    local_release = repo_root / "crates" / "colabridge-tui-rs" / "target" / "release" / "colabridge-tui"
    if local_release.is_file() and os.access(local_release, os.X_OK):
        return local_release
    return None


def _cloud_client_from_saved_auth(emit: Callable[[str], None] = typer.echo) -> ColabCloudClient:
    """Build a Colab API client from saved OAuth configuration (non-interactive)."""
    config = load_oauth_client_config()
    if config is None:
        raise ColabridgeError(
            "Google OAuth is not configured. Run 'colabridge auth' first to enable the "
            "official Colab API."
        )
    access_token = ensure_google_auth(interactive=False, emit=emit)
    return ColabCloudClient(access_token, config.project_id)


def _resolve_tailscale_authkey(explicit: Optional[str]) -> Optional[str]:
    if explicit and explicit.strip():
        key = explicit.strip()
        save_tailscale_config({"authkey": key})
        return key
    env_key = os.environ.get("COLABRIDGE_TAILSCALE_AUTHKEY")
    if env_key and env_key.strip():
        return env_key.strip()
    saved = load_tailscale_config() or {}
    value = saved.get("authkey")
    return value.strip() if isinstance(value, str) and value.strip() else None


def _provision_cloud_for_up(
    gpu: str,
    *,
    transport: str = "cloudflared",
    tailscale_authkey: Optional[str] = None,
    emit: Callable[[str], None] = typer.echo,
) -> CloudConnection:
    client = _cloud_client_from_saved_auth(emit)
    return ensure_cloud_connection(
        client,
        accelerator=gpu,
        transport=transport,
        tailscale_authkey=tailscale_authkey,
        emit=emit,
    )


def _gpu_option() -> Any:
    return typer.Option(
        None,
        "--gpu",
        envvar="COLABRIDGE_GPU",
        help=(
            "Provision/reuse a Colab GPU via the official Colab API (e.g. T4, L4, A100) "
            "instead of --host/--password."
        ),
    )


def _host_option() -> Any:
    return typer.Option(
        None,
        "--host",
        envvar="COLABRIDGE_HOST",
        help="cloudflared tunnel hostname printed by the Colab notebook.",
    )


def _password_option() -> Any:
    return typer.Option(
        None,
        "--password",
        envvar="COLABRIDGE_PASSWORD",
        help="SSH password printed by the Colab notebook.",
    )


def _cloudflared_option() -> Any:
    return typer.Option(
        None,
        "--cloudflared",
        help="Path to the cloudflared binary (default: find on PATH or auto-download).",
    )


@app.command()
@handle_errors
def up(
    host: Optional[str] = _host_option(),
    password: Optional[str] = _password_option(),
    gpu: Optional[str] = _gpu_option(),
    model: Optional[str] = typer.Option(
        None, "--model", help="HuggingFace model ID, e.g. Qwen/Qwen2.5-3B-Instruct."
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset", help="Curated model preset (see 'colabridge presets')."
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        envvar="COLABRIDGE_API_KEY",
        help="API key for the vLLM endpoint (default: generated, or reused).",
    ),
    local_port: int = typer.Option(
        DEFAULT_LOCAL_PORT, "--local-port", help="Local port for the forwarded endpoint."
    ),
    remote_port: int = typer.Option(
        DEFAULT_REMOTE_PORT, "--remote-port", help="Port vLLM listens on inside Colab."
    ),
    max_model_len: Optional[int] = typer.Option(
        None, "--max-model-len", help="Override the served context length."
    ),
    gpu_memory_utilization: float = typer.Option(
        DEFAULT_GPU_MEMORY_UTILIZATION,
        "--gpu-memory-utilization",
        help="vLLM GPU memory utilization fraction.",
    ),
    dtype: Optional[str] = typer.Option(
        None, "--dtype", help="vLLM dtype (e.g. float16, bfloat16, auto)."
    ),
    vllm_arg: Optional[List[str]] = typer.Option(
        None,
        "--vllm-arg",
        help="Extra argument passed to 'vllm serve' (repeatable).",
    ),
    hf_token: Optional[str] = typer.Option(
        None, "--hf-token", envvar="HF_TOKEN", help="HuggingFace token for gated models."
    ),
    startup_timeout: float = typer.Option(
        DEFAULT_STARTUP_TIMEOUT,
        "--startup-timeout",
        help="Seconds to wait for vLLM to become ready.",
    ),
    restart: bool = typer.Option(
        False, "--restart", help="Restart the remote vLLM server even if it is reusable."
    ),
    upgrade_vllm: bool = typer.Option(
        False, "--upgrade-vllm", help="Upgrade vLLM before starting the server."
    ),
    stop_on_exit: bool = typer.Option(
        False, "--stop-on-exit", help="Stop the remote vLLM server when this command exits."
    ),
    served_model_name: Optional[str] = typer.Option(
        None, "--served-model-name", help="Optional vLLM served model name."
    ),
    chat: bool = typer.Option(
        False, "--chat", help="Open the chat REPL once the model is ready."
    ),
    system_prompt: Optional[str] = typer.Option(
        None, "--system", help="System prompt used with --chat."
    ),
    cloudflared: Optional[str] = _cloudflared_option(),
    transport: str = typer.Option(
        "cloudflared",
        "--transport",
        envvar="COLABRIDGE_TRANSPORT",
        help="SSH transport for Colab: 'cloudflared' (default) or 'tailscale'.",
    ),
    tailscale_authkey: Optional[str] = typer.Option(
        None,
        "--tailscale-authkey",
        envvar="COLABRIDGE_TAILSCALE_AUTHKEY",
        help="Tailscale auth key for --transport tailscale (saved with mode 0600).",
    ),
    backend: str = typer.Option(
        "ollama",
        "--backend",
        envvar="COLABRIDGE_BACKEND",
        help="Model server backend on Colab: 'ollama' (default, fast) or 'vllm'.",
    ),
    hf_cache_dir: Optional[str] = typer.Option(
        None,
        "--hf-cache-dir",
        envvar="COLABRIDGE_HF_CACHE_DIR",
        help=(
            "Remote HuggingFace/vLLM cache directory (default: auto-use "
            "/content/drive/MyDrive/colabridge/cache when Google Drive is mounted)."
        ),
    ),
) -> None:
    """Connect to Colab, install vLLM if needed, start a model, and forward the API."""
    mode = transport.strip().lower()
    if mode not in ("cloudflared", "tailscale"):
        raise ColabridgeError(
            f"Unsupported transport {transport!r}. Choose 'cloudflared' or 'tailscale'."
        )
    if gpu and (host or password):
        raise ColabridgeError("Use either --gpu or --host/--password, not both.")
    resolved_ssh_port = DEFAULT_SSH_PORT
    if gpu:
        if mode == "tailscale":
            ts_key = _resolve_tailscale_authkey(tailscale_authkey)
            cloud_result = _provision_cloud_for_up(
                gpu, transport=mode, tailscale_authkey=ts_key, emit=typer.echo
            )
        else:
            cloud_result = _provision_cloud_for_up(gpu, emit=typer.echo)
        resolved_host = cloud_result.connection.host
        resolved_password = cloud_result.connection.password
        resolved_ssh_port = cloud_result.connection.ssh_port or DEFAULT_SSH_PORT
        mode = cloud_result.connection.transport or mode
        profile = load_connection() or {}
        profile.update(
            {
                "host": resolved_host,
                "password": resolved_password,
                "mode": "cloud",
                "gpu": cloud_result.spec.accelerator,
                "runtime": cloud_result.runtime.name,
                "transport": mode,
                "ssh_port": resolved_ssh_port,
            }
        )
        if preset:
            profile["preset"] = preset
            profile.pop("model", None)
        elif model:
            profile["model"] = model
            profile.pop("preset", None)
        save_connection(profile)
    else:
        resolved_host, resolved_password = resolve_credentials(host, password)
    options = UpOptions(
        host=resolved_host,
        password=resolved_password,
        model=model,
        preset=preset,
        api_key=api_key,
        local_port=local_port,
        remote_port=remote_port,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        dtype=dtype,
        extra_args=tuple(vllm_arg or ()),
        hf_token=hf_token,
        startup_timeout=startup_timeout,
        restart=restart,
        upgrade_vllm=upgrade_vllm,
        stop_on_exit=stop_on_exit,
        served_model_name=served_model_name,
        cloudflared=cloudflared,
        ssh_port=resolved_ssh_port,
        transport=mode,
        hf_cache_dir=hf_cache_dir,
        backend=backend,
    )
    on_ready: Optional[Callable[[dict[str, Any]], None]] = None
    if chat:
        system = system_prompt

        def on_ready(session: dict[str, Any]) -> None:
            typer.echo("Starting chat. Type /exit to leave and close the tunnel.")
            _start_chat(
                session["base_url"],
                session["api_key"],
                session.get("served_model_name") or session["model"],
                system=system,
                session=session,
            )

    run_up(options, emit=typer.echo, on_ready=on_ready)


@app.command()
@handle_errors
def start(
    host: Optional[str] = _host_option(),
    password: Optional[str] = _password_option(),
    gpu: Optional[str] = _gpu_option(),
    preset: Optional[str] = typer.Option(
        None, "--preset", help="Preset to use (skips the model picker)."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="HuggingFace model ID (skips the model picker)."
    ),
    cloudflared: Optional[str] = _cloudflared_option(),
) -> None:
    """One-command guided setup: connect, choose a model/runtime, and chat."""
    _run_start(
        host=host,
        password=password,
        gpu=gpu,
        preset=preset,
        model=model,
        cloudflared=cloudflared,
    )


def _auto_import_client_secrets(emit: Callable[[str], None]) -> bool:
    """Auto-discover and save a Google OAuth client JSON from common folders."""
    found = discover_client_secrets_file()
    if found is None:
        return False
    parsed = read_client_secrets_file(found)
    save_oauth_client_config(parsed)
    emit(f"Auto-imported Google OAuth client from {found} (project {parsed.get('project_id')}).")
    return True


@app.command()
@handle_errors
def login(
    force: bool = typer.Option(
        False, "--force", help="Force a fresh browser sign-in even if already signed in."
    ),
    no_browser: bool = typer.Option(
        False,
        "--no-browser",
        help="Print URLs instead of opening a browser automatically.",
    ),
) -> None:
    """One-step Google sign-in (auto-detects OAuth JSON and refreshes silently)."""
    open_browser = (lambda url: False) if no_browser else webbrowser.open
    config = load_oauth_client_config()
    if config is None:
        _auto_import_client_secrets(typer.echo)
        config = load_oauth_client_config()
    if config is None:
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ColabridgeError(
                "No Google OAuth client configured and no client_secret_*.json found. "
                "Place client_secret_*.json in ~/Downloads or run 'colabridge auth'."
            )
        typer.echo("One-time Google Cloud setup needed (no client_secret_*.json found):")
        typer.echo(f"  1. Enable Colab API:   {COLAB_API_CONSOLE_URL}")
        typer.echo(f"  2. Create Desktop app: {OAUTH_CLIENTS_CONSOLE_URL}")
        typer.echo("     Download the JSON file to ~/Downloads — colabridge will detect it.")
        if not no_browser:
            try:
                open_browser(COLAB_API_CONSOLE_URL)
                open_browser(OAUTH_CLIENTS_CONSOLE_URL)
            except Exception:  # noqa: BLE001 - printed URLs remain usable
                pass
        watched = watch_for_client_secrets(timeout=120.0, emit=typer.echo)
        if watched is not None:
            parsed = read_client_secrets_file(watched)
            save_oauth_client_config(parsed)
            typer.echo(f"Detected and imported {watched}.")
            config = load_oauth_client_config()
        else:
            config = ensure_oauth_client(QuestionaryPrompter(), emit=typer.echo)

    assert config is not None
    if force:
        login_oauth(config, emit=typer.echo, open_browser=open_browser)
    else:
        ensure_google_auth(interactive=True, emit=typer.echo, open_browser=open_browser)
    typer.echo(
        f"Signed in to Google (project {config.project_id}). "
        f"Token saved to {oauth_token_path()}."
    )


@app.command()
@handle_errors
def logout(
    all_config: bool = typer.Option(
        False,
        "--all",
        help="Also remove saved OAuth client configuration and active session state.",
    ),
    no_revoke: bool = typer.Option(
        False,
        "--no-revoke",
        help="Only remove local credentials without revoking the token with Google.",
    ),
) -> None:
    """Sign out of Google (revokes token and clears local credentials)."""
    removed = logout_google(revoke=not no_revoke, clear_client=all_config)
    if all_config:
        clear_session()
    if removed:
        if all_config:
            typer.echo("Signed out and removed saved Google OAuth client configuration.")
        else:
            typer.echo("Signed out of Google (saved OAuth client configuration kept).")
    else:
        typer.echo("No saved Google sign-in to remove.")


@app.command()
@handle_errors
def auth(
    client_id: Optional[str] = typer.Option(
        None,
        "--client-id",
        envvar="COLABRIDGE_GOOGLE_CLIENT_ID",
        help="Google OAuth desktop client ID.",
    ),
    client_secret: Optional[str] = typer.Option(
        None,
        "--client-secret",
        envvar="COLABRIDGE_GOOGLE_CLIENT_SECRET",
        help="Google OAuth desktop client secret.",
    ),
    project_id: Optional[str] = typer.Option(
        None,
        "--project-id",
        envvar="COLABRIDGE_GOOGLE_PROJECT_ID",
        help="Google Cloud project ID with the Colab API enabled.",
    ),
    client_secrets: Optional[Path] = typer.Option(
        None,
        "--client-secrets",
        help="Path to a downloaded Google OAuth desktop-client JSON file.",
    ),
    status: bool = typer.Option(
        False, "--status", help="Show OAuth configuration and sign-in status."
    ),
    logout: bool = typer.Option(
        False, "--logout", help="Forget the saved Google token (keeps client config)."
    ),
    no_browser: bool = typer.Option(
        False,
        "--no-browser",
        help="Print the Google sign-in URL instead of opening a browser automatically.",
    ),
) -> None:
    """Configure and sign in to Google for the official Colab API."""
    if status and logout:
        raise ColabridgeError("Use either --status or --logout, not both.")
    if logout:
        removed = logout_google(revoke=True)
        if removed:
            typer.echo("Signed out of Google (saved OAuth client configuration kept).")
        else:
            typer.echo("No saved Google sign-in to remove.")
        return
    if status:
        info = oauth_status()
        if info["configured"]:
            typer.echo(
                f"Google OAuth client: configured (project {info['project_id']})"
            )
        else:
            typer.echo("Google OAuth client: not configured")
        if info["signed_in"]:
            refresh = "refresh token saved" if info["refresh_token"] else "no refresh token"
            validity = "expired" if info["expired"] else "access token valid"
            typer.echo(f"Google sign-in: signed in ({refresh}; {validity})")
        else:
            typer.echo("Google sign-in: not signed in")
        return

    values = oauth_client_values()
    if client_secrets is not None:
        values.update(read_client_secrets_file(client_secrets))
    if client_id and client_id.strip():
        values["client_id"] = client_id.strip()
    if client_secret and client_secret.strip():
        values["client_secret"] = client_secret.strip()
    if project_id and project_id.strip():
        values["project_id"] = project_id.strip()
    if values:
        save_oauth_client_config(values)

    config = load_oauth_client_config()
    if config is None and client_secrets is None and not (client_id or client_secret or project_id):
        if _auto_import_client_secrets(typer.echo):
            config = load_oauth_client_config()
    if config is None:
        missing = [
            field
            for field in ("client_id", "client_secret", "project_id")
            if not values.get(field)
        ]
        if not (sys.stdin.isatty() and sys.stdout.isatty()):
            raise ColabridgeError(
                "Missing Google OAuth setup: "
                + ", ".join(missing)
                + ". Pass --client-id/--client-secret/--project-id, set "
                "COLABRIDGE_GOOGLE_CLIENT_ID/COLABRIDGE_GOOGLE_CLIENT_SECRET/"
                "COLABRIDGE_GOOGLE_PROJECT_ID, or use --client-secrets FILE."
            )
        config = ensure_oauth_client(QuestionaryPrompter(), emit=typer.echo)

    open_browser = (lambda url: False) if no_browser else webbrowser.open
    login_oauth(config, emit=typer.echo, open_browser=open_browser)
    typer.echo(f"Signed in to Google. Token saved to {oauth_token_path()}.")


@cloud_app.command("specs")
@handle_errors
def cloud_specs() -> None:
    """List Colab runtime specs and whether this account is eligible."""
    client = _cloud_client_from_saved_auth()
    specs = client.list_runtime_specs()
    if not specs:
        typer.echo("No Colab runtime specs returned.")
        return
    typer.echo(
        f"{'ACCELERATOR':<14} {'VARIANT':<10} {'SHAPE':<12} {'ELIGIBLE':<8} GPU"
    )
    gpu_specs = {id(spec) for spec in eligible_gpu_specs(specs)}
    for spec in specs:
        variant = spec.variant.removeprefix("VARIANT_").lower()
        shape = spec.shape.removeprefix("SHAPE_").lower()
        marker = " yes" if id(spec) in gpu_specs else ""
        typer.echo(
            f"{spec.accelerator:<14} {variant:<10} {shape:<12} "
            f"{str(spec.eligible):<8}{marker}"
        )


@cloud_app.command("list")
@handle_errors
def cloud_list() -> None:
    """List Colab runtimes assigned to the signed-in Google account."""
    client = _cloud_client_from_saved_auth()
    runtimes = client.list_runtimes()
    if not runtimes:
        typer.echo("No Colab runtimes assigned to this account.")
        return
    typer.echo(f"{'RUNTIME':<36} {'ACCELERATOR':<14} {'VARIANT':<10} SHAPE")
    for runtime in runtimes:
        variant = runtime.spec.variant.removeprefix("VARIANT_").lower()
        shape = runtime.spec.shape.removeprefix("SHAPE_").lower()
        typer.echo(
            f"{runtime.name:<36} {runtime.spec.accelerator:<14} {variant:<10} {shape}"
        )


@cloud_app.command("delete")
@handle_errors
def cloud_delete(
    runtime: Optional[str] = typer.Argument(
        None, help="Runtime name to delete (e.g. runtimes/colabridge-abc123)."
    ),
    all_runtimes: bool = typer.Option(
        False, "--all", help="Delete all Colab runtimes assigned to this account."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation."),
) -> None:
    """Delete Colab runtime(s), freeing their GPU and disk."""
    if runtime and all_runtimes:
        raise ColabridgeError("Pass either a runtime name or --all, not both.")
    if not runtime and not all_runtimes:
        raise ColabridgeError(
            "Pass a runtime name (runtimes/...) or --all. Use 'colabridge cloud list' "
            "to see active runtimes."
        )
    client = _cloud_client_from_saved_auth()
    if all_runtimes:
        names = [item.name for item in client.list_runtimes()]
        if not names:
            typer.echo("No Colab runtimes to delete.")
            return
        if not yes and not typer.confirm(
            f"Delete {len(names)} Colab runtime(s) and all their files/sessions?"
        ):
            typer.echo("Cancelled.")
            return
        for name in names:
            client.delete_runtime(name)
            typer.echo(f"Deleted {name}")
        return
    name = runtime if runtime.startswith("runtimes/") else f"runtimes/{runtime}"
    if not yes and not typer.confirm(f"Delete {name} and all its files/sessions?"):
        typer.echo("Cancelled.")
        return
    client.delete_runtime(name)
    typer.echo(f"Deleted {name}")


@app.command()
@handle_errors
def notebook(
    output: Path = typer.Option(
        Path("colabridge.ipynb"), "--output", "-o", help="Where to write the notebook."
    ),
    password: Optional[str] = typer.Option(
        None,
        "--password",
        help="Embed an SSH password in the notebook config (default: generate at runtime).",
    ),
    ssh_port: int = typer.Option(
        DEFAULT_SSH_PORT, "--ssh-port", help="SSH port sshd listens on inside Colab."
    ),
) -> None:
    """Generate a Colab notebook that boots SSH access through cloudflared."""
    target = write_notebook(output, password=password, ssh_port=ssh_port)
    typer.echo(f"Wrote {target}")
    if password is None:
        typer.echo(
            "The notebook will generate a random SSH password when the bootstrap cell runs."
        )
    else:
        typer.echo("The SSH password is embedded in the notebook's config cell.")
    typer.echo(
        "Open it in Google Colab with a GPU runtime, run the cells, then run "
        "'colabridge' locally and paste the printed Connection JSON."
    )


@app.command()
@handle_errors
def install(
    host: Optional[str] = _host_option(),
    password: Optional[str] = _password_option(),
    upgrade: bool = typer.Option(
        False, "--upgrade", help="Upgrade vLLM even if it is already installed."
    ),
    cloudflared: Optional[str] = _cloudflared_option(),
) -> None:
    """Install or upgrade vLLM on the Colab VM over SSH."""
    resolved_host, resolved_password = resolve_credentials(host, password)
    install_only(
        resolved_host,
        resolved_password,
        cloudflared=cloudflared,
        upgrade=upgrade,
        emit=typer.echo,
    )


@app.command()
@handle_errors
def status(
    host: Optional[str] = _host_option(),
    password: Optional[str] = _password_option(),
    cloudflared: Optional[str] = _cloudflared_option(),
) -> None:
    """Show the remote vLLM server status, model and GPU."""
    resolved_host, resolved_password = resolve_credentials(host, password)
    ssh = _connect_backend(resolved_host, resolved_password, cloudflared)
    try:
        info = get_status(ssh, DEFAULT_REMOTE_DIR)
    finally:
        ssh.close()
    typer.echo(f"GPU: {info.gpu or 'unknown'}")
    if info.running:
        typer.echo(f"Server: running (pid {info.pid})")
    else:
        typer.echo("Server: stopped")
    if info.info is not None:
        typer.echo(f"Model: {info.info.model}")
        if info.info.served_name != info.info.model:
            typer.echo(f"Served name: {info.info.served_name}")
        typer.echo(f"Remote port: {info.info.port}")
    else:
        typer.echo("Model: (none)")


@app.command()
@handle_errors
def stop(
    host: Optional[str] = _host_option(),
    password: Optional[str] = _password_option(),
    cloudflared: Optional[str] = _cloudflared_option(),
) -> None:
    """Stop the remote vLLM server and clear the local session state."""
    resolved_host, resolved_password = resolve_credentials(host, password)
    ssh = _connect_backend(resolved_host, resolved_password, cloudflared)
    try:
        stop_remote_server(ssh, DEFAULT_REMOTE_DIR)
    finally:
        ssh.close()
    session = load_session() or {}
    if session.get("host") == resolved_host:
        clear_session()
    typer.echo("Stopped vLLM server on Colab.")


@app.command()
@handle_errors
def logs(
    lines: int = typer.Option(100, "--lines", "-n", help="Number of log lines to show."),
    host: Optional[str] = _host_option(),
    password: Optional[str] = _password_option(),
    cloudflared: Optional[str] = _cloudflared_option(),
) -> None:
    """Show the tail of the remote vLLM log."""
    resolved_host, resolved_password = resolve_credentials(host, password)
    ssh = _connect_backend(resolved_host, resolved_password, cloudflared)
    try:
        result = ssh.run(logs_command(lines, DEFAULT_REMOTE_DIR))
    finally:
        ssh.close()
    output = result.stdout.rstrip("\n")
    typer.echo(output if output else "(no log output)")


@app.command()
@handle_errors
def chat(
    base_url: Optional[str] = typer.Option(
        None, "--base-url", help="OpenAI base URL (default: active session)."
    ),
    api_key: Optional[str] = typer.Option(
        None, "--api-key", envvar="COLABRIDGE_API_KEY", help="API key (default: active session)."
    ),
    model: Optional[str] = typer.Option(
        None, "--model", help="Model name (default: active session)."
    ),
    system_prompt: Optional[str] = typer.Option(
        None, "--system", help="Optional system prompt."
    ),
    prompt: Optional[str] = typer.Option(
        None, "--prompt", "-p", help="Send a single prompt, print the reply, and exit."
    ),
) -> None:
    """Chat with the model behind the forwarded endpoint (active session or flags)."""
    session = load_session() or {}
    resolved_base_url = base_url or session.get("base_url")
    resolved_api_key = api_key or session.get("api_key")
    resolved_model = (
        model or session.get("served_model_name") or session.get("model")
    )
    if not resolved_base_url:
        raise ColabridgeError(
            "No active session. Run 'colabridge up' in another terminal first, "
            "or pass --base-url."
        )
    if not resolved_api_key:
        raise ColabridgeError(
            "Missing API key. Run 'colabridge up' first or pass --api-key."
        )
    if not resolved_model:
        raise ColabridgeError(
            "Missing model name. Run 'colabridge up' first or pass --model."
        )
    if prompt is not None:
        run_prompt(
            str(resolved_base_url),
            str(resolved_api_key),
            str(resolved_model),
            prompt,
            system=system_prompt,
        )
        return
    if not (sys.stdin.isatty() and sys.stdout.isatty()):
        typer.echo(
            f"Chatting with {resolved_model} at {resolved_base_url} "
            "(commands: /reset, /exit, /help)"
        )
    _start_chat(
        str(resolved_base_url),
        str(resolved_api_key),
        str(resolved_model),
        system=system_prompt,
        session=session,
    )


@app.command()
@handle_errors
def env() -> None:
    """Print shell exports for the active session's OpenAI-compatible endpoint."""
    session = load_session()
    if not session or not session.get("base_url"):
        raise ColabridgeError(
            "No active session. Run 'colabridge up' in another terminal first."
        )
    model = session.get("served_model_name") or session.get("model") or ""
    typer.echo(f"export OPENAI_BASE_URL={shlex.quote(str(session['base_url']))}")
    typer.echo(
        f"export OPENAI_API_KEY={shlex.quote(str(session.get('api_key', '')))}"
    )
    typer.echo(f"export COLABRIDGE_MODEL={shlex.quote(str(model))}")


@app.command()
@handle_errors
def presets() -> None:
    """List curated model presets."""
    typer.echo(f"{'PRESET':<18} {'MODEL':<44} {'MAX LEN':<8} {'GPU':<16} NOTES")
    for name, preset_info in PRESETS.items():
        marker = " *" if name == DEFAULT_PRESET else ""
        typer.echo(
            f"{name:<18} {preset_info.model:<44} {preset_info.max_model_len:<8} "
            f"{preset_info.gpu:<16} {preset_info.notes}{marker}"
        )


@kaggle_app.command("auth")
@handle_errors
def kaggle_auth(
    credentials_file: Optional[Path] = typer.Option(
        None,
        "--file",
        help="Path to kaggle.json (auto-discovers ~/.kaggle or ~/Downloads if omitted).",
    ),
    token: Optional[str] = typer.Option(
        None,
        "--token",
        envvar="KAGGLE_API_TOKEN",
        help="Modern Kaggle Bearer access token (KGAT_...).",
    ),
    username: Optional[str] = typer.Option(
        None,
        "--username",
        envvar="KAGGLE_USERNAME",
        help="Kaggle username (optional with legacy kaggle.json).",
    ),
    status: bool = typer.Option(False, "--status", help="Show saved Kaggle credential status."),
) -> None:
    """Configure Kaggle API credentials (supports KGAT_ tokens and legacy kaggle.json)."""
    if status:
        creds = load_kaggle_credentials()
        if creds is None:
            typer.echo("Kaggle credentials: not configured")
            return
        kind = "Bearer token" if creds.is_bearer else "legacy kaggle.json"
        who = creds.username or "(username auto-detected on connect)"
        typer.echo(f"Kaggle credentials: configured ({kind}, user {who})")
        return
    if token and token.strip():
        from .cloud.kaggle_cloud import KaggleCredentials

        creds = KaggleCredentials(username=(username or "").strip(), token=token.strip())
        saved = save_kaggle_credentials(creds)
        typer.echo(f"Saved Kaggle Bearer token to {saved} (0600).")
        return
    if username and username.strip():
        existing = load_kaggle_credentials()
        if existing is not None:
            from .cloud.kaggle_cloud import KaggleCredentials

            creds = KaggleCredentials(
                username=username.strip(), key=existing.key, token=existing.token
            )
            saved = save_kaggle_credentials(creds)
            typer.echo(f"Updated Kaggle username ({creds.username}) in {saved}.")
            return
    target = credentials_file
    if target is None:
        target = discover_kaggle_credentials_file()
    if target is None:
        existing = load_kaggle_credentials()
        if existing is not None and existing.is_bearer:
            saved = save_kaggle_credentials(existing)
            typer.echo(f"Imported existing Kaggle Bearer token into {saved} (0600).")
            return
        raise ColabridgeError(
            "No Kaggle token found. Open https://www.kaggle.com/settings/api — "
            "either run 'colabridge kaggle auth --token KGAT_...' or click "
            "'Create Legacy API Key' to download kaggle.json into ~/Downloads."
        )
    creds = read_kaggle_credentials_file(target)
    saved = save_kaggle_credentials(creds)
    typer.echo(f"Saved Kaggle credentials for {creds.username} to {saved} (0600).")


@kaggle_app.command("status")
@handle_errors
def kaggle_status(
    slug: str = typer.Option(DEFAULT_KAGGLE_SLUG, "--slug", help="Kaggle kernel slug."),
) -> None:
    """Show the status of your colabridge Kaggle GPU kernel."""
    creds = load_kaggle_credentials()
    if creds is None:
        raise ColabridgeError("Kaggle is not configured. Run 'colabridge kaggle auth' first.")
    client = KaggleCloudClient(creds)
    try:
        ref = f"{creds.username}/{slug}"
        data = client.kernel_status(ref)
        typer.echo(f"{ref}: {data.get('status') or 'unknown'}")
    finally:
        client.close()


@kaggle_app.command("up")
@handle_errors
def kaggle_up(
    gpu: str = typer.Option("T4", "--gpu", help="Kaggle GPU accelerator (T4 or P100)."),
    slug: str = typer.Option(DEFAULT_KAGGLE_SLUG, "--slug", help="Kaggle kernel slug."),
    transport: Optional[str] = typer.Option(
        None,
        "--transport",
        envvar="COLABRIDGE_TRANSPORT",
        help="SSH tunnel transport: tailscale or cloudflared.",
    ),
    tailscale_authkey: Optional[str] = typer.Option(
        None,
        "--tailscale-authkey",
        envvar="COLABRIDGE_TAILSCALE_AUTHKEY",
        help="Tailscale auth key (saved with mode 0600).",
    ),
    preset: Optional[str] = typer.Option(
        DEFAULT_PRESET, "--preset", help="Model preset to serve via vLLM."
    ),
    local_port: int = typer.Option(DEFAULT_LOCAL_PORT, "--local-port", help="Local port."),
    open_chat: bool = typer.Option(False, "--chat", help="Open agent UI once ready."),
) -> None:
    """Push a Kaggle GPU bridge kernel, connect over SSH, and serve a model with vLLM."""
    creds = load_kaggle_credentials()
    if creds is None:
        found = discover_kaggle_credentials_file()
        if found is None:
            raise ColabridgeError(
                "No kaggle.json found. Run 'colabridge kaggle auth' first."
            )
        creds = read_kaggle_credentials_file(found)
        save_kaggle_credentials(creds)
        typer.echo(f"Auto-imported Kaggle credentials from {found} (user {creds.username}).")

    ts_key = _resolve_tailscale_authkey(tailscale_authkey)
    mode = (transport or ("tailscale" if ts_key else "cloudflared")).strip().lower()
    client = KaggleCloudClient(creds)
    try:
        kc = provision_kaggle_connection(
            client,
            gpu=gpu,
            slug=slug,
            transport=mode,
            tailscale_authkey=ts_key,
            emit=typer.echo,
        )
    finally:
        client.close()

    options = UpOptions(
        host=kc.connection.host,
        password=kc.connection.password,
        preset=preset,
        local_port=local_port,
        transport=kc.connection.transport or mode,
        ssh_port=kc.connection.ssh_port or DEFAULT_SSH_PORT,
    )
    on_ready = (
        (
            lambda session: run_terminal_chat(
                session["base_url"],
                session["api_key"],
                session.get("served_model_name") or session["model"],
                session=session,
            )
        )
        if open_chat
        else None
    )
    run_up(options, emit=typer.echo, on_ready=on_ready)


@app.command()
@handle_errors
def doctor(
    cloudflared: Optional[Path] = typer.Option(
        None, "--cloudflared", help="Explicit path to a cloudflared binary to check."
    ),
    fix: bool = typer.Option(
        False,
        "--fix",
        help="Download missing cloudflared and tighten config file permissions.",
    ),
    live: bool = typer.Option(
        False,
        "--live",
        help="Probe the official Colab API when Google OAuth is configured.",
    ),
    json_output: bool = typer.Option(
        False, "--json", help="Print diagnostic results as JSON."
    ),
) -> None:
    """Check local environment, permissions, cloudflared, and Colab API setup."""
    results = run_doctor(cloudflared=cloudflared, fix=fix, live=live)
    if json_output:
        typer.echo(json.dumps([result.to_dict() for result in results], indent=2))
    else:
        typer.echo(format_doctor_report(results))
    if has_failures(results):
        raise typer.Exit(code=1)


def main() -> None:
    app()
