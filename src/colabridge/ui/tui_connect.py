"""Background Colab GPU connection worker and local port picker for the TUI."""

from __future__ import annotations

import os
import socket
import webbrowser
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
    KAGGLE_SETTINGS_URL,
    KaggleCloudClient,
    discover_kaggle_credentials_file,
    load_kaggle_credentials,
    provision_kaggle_connection,
    read_kaggle_credentials_file,
    save_kaggle_credentials,
    watch_for_kaggle_credentials,
)
from ..core.config import DEFAULT_LOCAL_PORT, DEFAULT_SSH_PORT, PRESETS
from ..core.errors import ColabridgeError
from ..core.state import (
    clear_session,
    kaggle_path,
    load_connection,
    load_tailscale_config,
    oauth_client_path,
    save_connection,
)
from ..tunnel.serve import UpOptions, run_up


def format_connect_error(exc: Exception) -> str:
    """Turn raw API/SSH/Ollama/OAuth exceptions into concise, actionable messages."""
    raw = str(exc).strip() or exc.__class__.__name__
    low = raw.lower()

    if "invalid_grant" in low or "client_secret" in low or "oauth" in low:
        return (
            "Google sign-in expired or missing.\n"
            "  Fix: run 'colabridge login' once, then press Enter to retry."
        )
    if any(k in low for k in ("resource_exhausted", "quota", "too many runtimes", "429")):
        return (
            "Colab GPU quota exhausted or rate-limited right now.\n"
            "  Fix: check 'colabridge cloud list' to delete stale GPUs, wait a bit, "
            "or press [k] to use Kaggle."
        )
    if "not available for this google account" in low or "no eligible colab gpu" in low:
        return (
            "This GPU is not available on your Colab account (may require Colab Pro).\n"
            "  Fix: pick a T4 [Free] model, or press [k] to use Kaggle."
        )
    if "manifest" in low or "pull model file" in low or "file does not exist" in low:
        return (
            f"Model not found on Ollama.\n  {raw.splitlines()[0][:140]}\n"
            "  Fix: double-check the exact model tag (e.g. 'qwen2.5:3b' or 'dolphin3:8b')."
        )
    if "out of memory" in low or "cuda error: out of memory" in low or "oom" in low:
        return (
            "Not enough GPU VRAM for this model.\n"
            "  Fix: pick a smaller [Free] model like 'qwen2.5:3b' or 'dolphin3:8b'."
        )
    if "tailscale" in low or "authkey" in low:
        return (
            f"Tailscale tunnel failed.\n  {raw.splitlines()[0][:140]}\n"
            "  Fix: check 'sudo tailscale status' and your Tailscale auth key."
        )
    if any(k in low for k in ("timed out", "deadline_exceeded", "timeout")):
        return (
            "Timed out waiting for the remote GPU to respond.\n"
            "  Fix: check your internet connection and press Enter to try again."
        )
    if "authentication failed" in low or "connection refused" in low or "ssh" in low:
        return (
            f"Could not connect over SSH to the remote GPU.\n  {raw.splitlines()[0][:140]}\n"
            "  Fix: press Enter to retry with a fresh runtime."
        )
    if "kaggle.json" in low or "kaggle" in low and ("401" in low or "403" in low):
        return (
            "Kaggle authentication failed.\n"
            "  Fix: verify ~/.config/colabridge/kaggle.json (or download a fresh token)."
        )
    # Keep concise multi-line detail (e.g. Ollama installer / vLLM traceback tail)
    lines = [line for line in raw.splitlines() if line.strip()]
    if len(lines) > 10:
        lines = lines[:1] + ["..."] + lines[-8:]
    return "\n".join(lines)


def pick_local_port(preferred: int = DEFAULT_LOCAL_PORT) -> int:
    """Return ``preferred`` if free on 127.0.0.1, else an available ephemeral port."""
    for candidate in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
                return int(sock.getsockname()[1])
            except OSError:
                continue
    return preferred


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


def _connect_kaggle(state: Any, preset_name: str, emit: Any, app: Any) -> None:
    creds = load_kaggle_credentials()
    if creds is None:
        found = discover_kaggle_credentials_file()
        if found is not None:
            creds = read_kaggle_credentials_file(found)
            save_kaggle_credentials(creds)
            emit(
                f"Imported Kaggle credentials for {creds.username} -> {kaggle_path()} (0600)."
            )
    if creds is None:
        emit("No kaggle.json found — opening Kaggle Settings in your browser...")
        emit(f"  {KAGGLE_SETTINGS_URL}")
        emit("  Scroll to API -> click 'Create New Token' to download kaggle.json.")
        try:
            webbrowser.open(KAGGLE_SETTINGS_URL)
        except Exception:  # noqa: BLE001 - printed URL remains clickable
            pass
        watched = watch_for_kaggle_credentials(
            timeout=180.0,
            emit=emit,
            stop_event=state.shutdown_event,
        )
        if watched is not None:
            creds = read_kaggle_credentials_file(watched)
            save_kaggle_credentials(creds)
            emit(
                f"Saved Kaggle credentials for {creds.username} -> {kaggle_path()} (0600). "
                "You can delete the download copy."
            )
    if creds is None:
        raise ColabridgeError(
            "Timed out waiting for kaggle.json. Download it from "
            f"{KAGGLE_SETTINGS_URL} into ~/Downloads/kaggle.json and press Enter to retry."
        )
    use_tailscale, ts_key = _resolve_tailscale_key()
    transport = "tailscale" if (use_tailscale and ts_key) else "cloudflared"
    client = KaggleCloudClient(creds)
    try:
        kc = provision_kaggle_connection(
            client,
            gpu="T4",
            transport=transport,
            tailscale_authkey=ts_key,
            emit=emit,
        )
    finally:
        client.close()

    backend = os.environ.get("COLABRIDGE_BACKEND", "ollama").strip().lower() or "ollama"
    model_kwargs = {"preset": preset_name} if preset_name in PRESETS else {"model": preset_name}
    options = UpOptions(
        host=kc.connection.host,
        password=kc.connection.password,
        local_port=pick_local_port(DEFAULT_LOCAL_PORT),
        transport=kc.connection.transport or transport,
        ssh_port=kc.connection.ssh_port or DEFAULT_SSH_PORT,
        backend=backend,
        **model_kwargs,
    )

    def on_ready(session: dict[str, Any]) -> None:
        state.mark_connected(session)
        app.invalidate()
        state.shutdown_event.wait()

    run_up(
        options,
        emit=emit,
        on_ready=on_ready,
        wait_forever=lambda: state.shutdown_event.wait(),
    )


def auto_connect_worker(
    state: Any,
    preset_name: str,
    app: Any,
) -> None:
    """Provision/reuse Colab or Kaggle GPU, start vLLM, and attach live session in-place."""

    def emit(line: str) -> None:
        state.push_log(line)
        app.invalidate()

    try:
        if getattr(state, "provider", "colab") == "kaggle":
            _connect_kaggle(state, preset_name, emit, app)
            return
        config = load_oauth_client_config()
        if config is None:
            found = discover_client_secrets_file()
            if found is not None:
                parsed = read_client_secrets_file(found)
                save_oauth_client_config(parsed)
                emit(f"Saved OAuth client -> {oauth_client_path()} (0600).")
                config = load_oauth_client_config()
        if config is None:
            raise ColabridgeError(
                "No client_secret_*.json found. Run 'colabridge login' once to set up Google OAuth."
            )
        token = ensure_google_auth(interactive=True, emit=emit)
        client = ColabCloudClient(token, config.project_id)
        specs = client.list_runtime_specs()
        eligible = eligible_gpu_specs(specs)
        if not eligible:
            raise ColabridgeError("No eligible Colab GPU specs available for your account.")
        spec = next((s for s in eligible if s.accelerator.upper() == "T4"), eligible[0])

        use_tailscale, ts_key = _resolve_tailscale_key()

        if use_tailscale and ts_key:
            cloud = ensure_cloud_connection(
                client,
                spec=spec,
                transport="tailscale",
                tailscale_authkey=ts_key,
                emit=emit,
            )
        else:
            cloud = ensure_cloud_connection(client, spec=spec, emit=emit)

        mode = cloud.connection.transport or (
            "tailscale" if use_tailscale and ts_key else "cloudflared"
        )
        ssh_port = cloud.connection.ssh_port or DEFAULT_SSH_PORT

        state.active_colab_client = client
        state.active_colab_runtime = cloud.runtime.name

        if state.shutdown_event.is_set():
            try:
                client.delete_runtime(cloud.runtime.name, allow_missing=True)
                clear_session()
            except Exception:  # noqa: BLE001 - best-effort cleanup on early exit
                pass
            state.active_colab_runtime = None
            return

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
                "preset": preset_name,
            }
        )
        profile.pop("model", None)
        save_connection(profile)

        backend = os.environ.get("COLABRIDGE_BACKEND", "ollama").strip().lower() or "ollama"
        model_kwargs = {"preset": preset_name} if preset_name in PRESETS else {"model": preset_name}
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
            state.mark_connected(session)
            app.invalidate()
            state.shutdown_event.wait()

        run_up(
            options,
            emit=emit,
            on_ready=on_ready,
            wait_forever=lambda: state.shutdown_event.wait(),
        )
    except Exception as exc:  # noqa: BLE001
        if state.shutdown_event.is_set():
            return
        with state.lock:
            state.connect_error = format_connect_error(exc)
            state.phase = "error"
        app.invalidate()
