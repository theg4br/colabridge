"""High-level orchestration for the ``colabridge up`` workflow and SSH commands."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from ..cloud.remote import (
    RemoteServerInfo,
    ServerSpec,
    alive_pid_command,
    check_vllm_command,
    gpu_info_command,
    install_vllm_command,
    last_log_line_command,
    logs_command,
    parse_server_metadata,
    read_server_metadata_command,
    start_server_command,
    stop_server_command,
)
from ..core.config import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_LOCAL_PORT,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_REMOTE_DIR,
    DEFAULT_REMOTE_PORT,
    DEFAULT_SSH_PORT,
    DEFAULT_STARTUP_TIMEOUT,
    generate_api_key,
    resolve_model,
)
from ..core.errors import ColabridgeError
from ..core.state import clear_session, save_session
from .cloudflared import ensure_cloudflared, normalize_tunnel_host
from .forwarding import PortForwarder
from .ssh import ParamikoSSH, SSHBackend

Emit = Callable[[str], None]


@dataclass
class UpOptions:
    """Options for the ``up`` workflow."""

    host: str
    password: str
    model: str | None = None
    preset: str | None = None
    api_key: str | None = None
    local_port: int = DEFAULT_LOCAL_PORT
    remote_port: int = DEFAULT_REMOTE_PORT
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = DEFAULT_GPU_MEMORY_UTILIZATION
    dtype: str | None = None
    extra_args: tuple[str, ...] = ()
    hf_token: str | None = None
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT
    restart: bool = False
    upgrade_vllm: bool = False
    stop_on_exit: bool = False
    remote_dir: str = DEFAULT_REMOTE_DIR
    served_model_name: str | None = None
    cloudflared: str | None = None
    ssh_port: int = DEFAULT_SSH_PORT
    transport: str = "cloudflared"
    hf_cache_dir: str | None = None


@dataclass(frozen=True)
class ServerStatus:
    """Status of the remote vLLM server."""

    gpu: str | None
    pid: str | None
    info: RemoteServerInfo | None

    @property
    def running(self) -> bool:
        return self.pid is not None


def get_gpu_info(ssh: SSHBackend) -> str:
    """Return the first GPU description reported by nvidia-smi (or empty)."""
    result = ssh.run(gpu_info_command())
    if result.exit_code != 0:
        return ""
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[0] if lines else ""


def get_vllm_version(ssh: SSHBackend) -> str | None:
    """Return the installed vLLM version, or None when it is not importable."""
    result = ssh.run(check_vllm_command())
    if result.exit_code != 0:
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[-1] if lines else "unknown"


def read_remote_server(
    ssh: SSHBackend, remote_dir: str = DEFAULT_REMOTE_DIR
) -> RemoteServerInfo | None:
    result = ssh.run(read_server_metadata_command(remote_dir))
    if result.exit_code != 0:
        return None
    return parse_server_metadata(result.stdout)


def get_alive_pid(ssh: SSHBackend, remote_dir: str = DEFAULT_REMOTE_DIR) -> str | None:
    result = ssh.run(alive_pid_command(remote_dir))
    if result.exit_code != 0:
        return None
    pid = result.stdout.strip()
    return pid or None


def read_logs(
    ssh: SSHBackend, lines: int = 100, remote_dir: str = DEFAULT_REMOTE_DIR
) -> str:
    result = ssh.run(logs_command(lines, remote_dir))
    return result.stdout if result.exit_code == 0 else ""


def _last_log_line(ssh: SSHBackend, remote_dir: str) -> str:
    result = ssh.run(last_log_line_command(remote_dir))
    if result.exit_code != 0:
        return ""
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def install_vllm(ssh: SSHBackend, *, emit: Emit = print) -> str:
    """Install/upgrade vLLM over SSH, streaming installer output, and return its version."""
    exit_code = ssh.run_stream(install_vllm_command(), emit)
    if exit_code != 0:
        raise ColabridgeError(
            f"vLLM installation failed (exit code {exit_code}). "
            "Check the pip output above and the Colab runtime's disk/network."
        )
    version = get_vllm_version(ssh)
    if version is None:
        raise ColabridgeError(
            "vLLM installation finished but 'import vllm' still fails on Colab."
        )
    return version


def ensure_vllm(
    ssh: SSHBackend, *, upgrade: bool = False, emit: Emit = print
) -> str:
    """Ensure vLLM is installed (optionally upgrading) and return its version."""
    version = get_vllm_version(ssh)
    if version is not None and not upgrade:
        emit(f"vLLM {version} is already installed")
        return version
    if version is None:
        emit("Installing vLLM on Colab (this can take several minutes)...")
    else:
        emit(f"Upgrading vLLM {version} on Colab (this can take several minutes)...")
    installed = install_vllm(ssh, emit=emit)
    emit(f"vLLM {installed} ready")
    return installed


def stop_remote_server(
    ssh: SSHBackend, remote_dir: str = DEFAULT_REMOTE_DIR
) -> None:
    """Stop the remote vLLM server (idempotent)."""
    result = ssh.run(stop_server_command(remote_dir))
    if result.exit_code != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise ColabridgeError(f"Failed to stop the remote vLLM server: {detail}")


def get_status(
    ssh: SSHBackend, remote_dir: str = DEFAULT_REMOTE_DIR
) -> ServerStatus:
    """Collect remote server status and GPU info."""
    gpu = get_gpu_info(ssh) or None
    pid = get_alive_pid(ssh, remote_dir)
    info = read_remote_server(ssh, remote_dir)
    return ServerStatus(gpu=gpu, pid=pid, info=info)


def wait_for_health(
    health_url: str,
    ssh: SSHBackend,
    *,
    remote_dir: str = DEFAULT_REMOTE_DIR,
    timeout: float = DEFAULT_STARTUP_TIMEOUT,
    poll_interval: float = 2.0,
    emit: Emit = print,
    client: httpx.Client | None = None,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Poll ``/health`` through the local forward until vLLM is ready or fails."""
    owns_client = client is None
    http = client or httpx.Client(trust_env=False)
    deadline = monotonic() + timeout
    polls = 0
    last_line = ""
    try:
        while True:
            try:
                response = http.get(health_url, timeout=2.0)
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if monotonic() >= deadline:
                tail = read_logs(ssh, 40, remote_dir).strip()
                detail = f"\n--- last vLLM log lines ---\n{tail}" if tail else ""
                raise ColabridgeError(
                    f"vLLM did not become ready within {timeout:.0f}s.{detail}"
                )
            if polls % 3 == 0:
                if get_alive_pid(ssh, remote_dir) is None:
                    tail = read_logs(ssh, 40, remote_dir).strip()
                    detail = (
                        f"\n--- last vLLM log lines ---\n{tail}" if tail else ""
                    )
                    raise ColabridgeError(
                        "vLLM exited before becoming ready (check model name, GPU "
                        f"memory, and vLLM flags).{detail}"
                    )
            if polls % 5 == 0:
                line = _last_log_line(ssh, remote_dir)
                if line and line != last_line:
                    emit(f"  [vLLM] {line}")
                    last_line = line
            polls += 1
            sleep(poll_interval)
    finally:
        if owns_client:
            http.close()


def _wait_forever() -> None:
    while True:
        time.sleep(1.0)


def run_up(
    options: UpOptions,
    *,
    emit: Emit = print,
    on_ready: Callable[[dict[str, Any]], None] | None = None,
    cloudflared_resolver: Callable[[str | None], Path] = ensure_cloudflared,
    ssh_factory: Callable[..., SSHBackend] = ParamikoSSH,
    poll_interval: float = 2.0,
    wait_forever: Callable[[], None] = _wait_forever,
) -> None:
    """Connect to Colab, install/start vLLM, forward the API locally, wait for health."""
    model, preset = resolve_model(options.model, options.preset)
    max_model_len = options.max_model_len
    if max_model_len is None:
        max_model_len = preset.max_model_len if preset else DEFAULT_MAX_MODEL_LEN

    if options.transport == "tailscale":
        ssh = ssh_factory(
            options.host, options.password, None, port=options.ssh_port
        )
    else:
        cloudflared_path = cloudflared_resolver(options.cloudflared)
        ssh = ssh_factory(options.host, options.password, cloudflared_path)
    forwarder: PortForwarder | None = None
    base_url: str | None = None
    try:
        emit("Connecting to Colab over SSH...")
        ssh.connect()

        gpu = get_gpu_info(ssh)
        if gpu:
            emit(f"Colab GPU: {gpu}")
        else:
            emit("Warning: nvidia-smi reported no GPU on this Colab runtime.")

        ensure_vllm(ssh, upgrade=options.upgrade_vllm, emit=emit)

        existing = read_remote_server(ssh, options.remote_dir)
        alive_pid = get_alive_pid(ssh, options.remote_dir)
        can_reuse = (
            not options.restart
            and existing is not None
            and alive_pid is not None
            and existing.model == model
            and existing.port == options.remote_port
            and (
                options.api_key is None
                or options.api_key == existing.api_key
            )
        )
        if can_reuse and existing is not None:
            api_key = existing.api_key or options.api_key or generate_api_key()
            emit(f"Reusing running vLLM server (pid {alive_pid})")
        else:
            api_key = options.api_key or generate_api_key()
            if alive_pid is not None or existing is not None:
                emit("Stopping previous vLLM server...")
                stop_remote_server(ssh, options.remote_dir)
            spec = ServerSpec(
                model=model,
                port=options.remote_port,
                api_key=api_key,
                max_model_len=max_model_len,
                gpu_memory_utilization=options.gpu_memory_utilization,
                dtype=options.dtype,
                extra_args=tuple(options.extra_args),
                hf_token=options.hf_token,
                served_model_name=options.served_model_name,
                remote_dir=options.remote_dir,
                hf_cache_dir=options.hf_cache_dir,
            )
            emit(f"Starting {model} on the Colab GPU (remote port {options.remote_port})...")
            result = ssh.run(start_server_command(spec))
            if result.exit_code != 0:
                detail = (result.stderr or result.stdout).strip()
                raise ColabridgeError(
                    f"Failed to start vLLM on Colab (exit {result.exit_code}): {detail}"
                )

        forwarder = PortForwarder(
            ssh.open_direct_channel,
            "127.0.0.1",
            options.remote_port,
            local_port=options.local_port,
        )
        local_port = forwarder.start()
        base_url = forwarder.base_url
        emit(f"Forwarding 127.0.0.1:{local_port} -> Colab 127.0.0.1:{options.remote_port}")
        emit("Waiting for vLLM to become ready (model download/load can take a while)...")
        wait_for_health(
            f"http://127.0.0.1:{local_port}/health",
            ssh,
            remote_dir=options.remote_dir,
            timeout=options.startup_timeout,
            poll_interval=poll_interval,
            emit=emit,
        )

        served_name = options.served_model_name or model
        session = {
            "host": normalize_tunnel_host(options.host),
            "password": options.password,
            "api_key": api_key,
            "base_url": base_url,
            "model": model,
            "served_model_name": served_name,
            "local_port": local_port,
            "remote_port": options.remote_port,
            "gpu": gpu or None,
            "transport": options.transport,
            "ssh_port": options.ssh_port,
        }
        save_session(session)

        emit("")
        emit(f"OpenAI-compatible endpoint: {base_url}")
        emit(f"API key: {api_key}")
        emit(f"Model: {served_name}")
        emit("")
        emit("From another terminal:")
        emit("  colabridge chat")
        emit('  eval "$(colabridge env)"')
        emit("")
        emit("Shell exports for other tools:")
        emit(f"  OPENAI_BASE_URL={base_url}")
        emit(f"  OPENAI_API_KEY={api_key}")
        emit(f"  COLABRIDGE_MODEL={served_name}")
        emit("")

        if on_ready is not None:
            on_ready(session)
        else:
            emit("Tunnel is active. Press Ctrl+C to close the local endpoint.")
            wait_forever()
    finally:
        if forwarder is not None:
            forwarder.stop()
        if options.stop_on_exit:
            try:
                stop_remote_server(ssh, options.remote_dir)
                emit("Stopped remote vLLM server.")
            except Exception as exc:  # noqa: BLE001 - cleanup must continue
                emit(f"Warning: could not stop remote vLLM server: {exc}")
        if base_url is not None:
            clear_session(expected_base_url=base_url)
        ssh.close()


def install_only(
    host: str,
    password: str,
    *,
    cloudflared: str | None = None,
    upgrade: bool = False,
    emit: Emit = print,
    cloudflared_resolver: Callable[[str | None], Path] = ensure_cloudflared,
    ssh_factory: Callable[[str, str, Path], SSHBackend] = ParamikoSSH,
) -> str:
    """Install or upgrade vLLM on the Colab VM over SSH."""
    cloudflared_path = cloudflared_resolver(cloudflared)
    ssh = ssh_factory(host, password, cloudflared_path)
    try:
        emit("Connecting to Colab over SSH...")
        ssh.connect()
        gpu = get_gpu_info(ssh)
        if gpu:
            emit(f"Colab GPU: {gpu}")
        version = get_vllm_version(ssh)
        if version is not None and not upgrade:
            emit(f"vLLM {version} is already installed (use --upgrade to update).")
            return version
        if version is None:
            emit("Installing vLLM on Colab (this can take several minutes)...")
        else:
            emit(f"Upgrading vLLM {version} on Colab (this can take several minutes)...")
        installed = install_vllm(ssh, emit=emit)
        emit(f"vLLM {installed} ready")
        return installed
    finally:
        ssh.close()
