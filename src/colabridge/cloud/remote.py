"""Shell command builders and parsers for managing vLLM on the Colab VM."""

from __future__ import annotations

import base64
import json
import shlex
from dataclasses import dataclass, field

from ..core.config import DEFAULT_REMOTE_DIR

DRIVE_CACHE_ROOT = "/content/drive/MyDrive/colabridge/cache"

PATH_EXPORT = (
    'export PATH="/usr/local/bin:/usr/bin:/bin:${HOME:-/root}/.local/bin:${PATH:-}"'
)

LD_LIBRARY_EXPORT = (
    'export LD_LIBRARY_PATH="/usr/lib64-nvidia:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"'
)


@dataclass(frozen=True)
class ServerSpec:
    """Parameters for launching ``vllm serve`` on the remote machine."""

    model: str
    port: int
    api_key: str
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    dtype: str | None = None
    extra_args: tuple[str, ...] = ()
    hf_token: str | None = None
    served_model_name: str | None = None
    remote_dir: str = DEFAULT_REMOTE_DIR
    hf_cache_dir: str | None = None

    @property
    def served_name(self) -> str:
        return self.served_model_name or self.model


@dataclass(frozen=True)
class RemoteServerInfo:
    """Metadata persisted remotely in ``server.json``."""

    model: str
    port: int
    api_key: str
    max_model_len: int | None = None
    served_model_name: str | None = None

    @property
    def served_name(self) -> str:
        return self.served_model_name or self.model


@dataclass(frozen=True)
class RemoteFilePaths:
    """Paths of the files colabridge manages on the Colab VM."""

    directory: str = DEFAULT_REMOTE_DIR
    pid: str = field(init=False)
    log: str = field(init=False)
    metadata: str = field(init=False)

    def __post_init__(self) -> None:
        base = self.directory.rstrip("/") or "/"
        object.__setattr__(self, "pid", f"{base}/vllm.pid")
        object.__setattr__(self, "log", f"{base}/vllm.log")
        object.__setattr__(self, "metadata", f"{base}/server.json")


def build_vllm_args(spec: ServerSpec) -> list[str]:
    """Build the argument vector passed to ``vllm`` on the remote machine."""
    args = [
        "serve",
        spec.model,
        "--host",
        "127.0.0.1",
        "--port",
        str(spec.port),
        "--api-key",
        spec.api_key,
    ]
    if spec.max_model_len is not None:
        args.extend(["--max-model-len", str(spec.max_model_len)])
    if spec.gpu_memory_utilization is not None:
        args.extend(["--gpu-memory-utilization", f"{spec.gpu_memory_utilization:g}"])
    if spec.dtype:
        args.extend(["--dtype", spec.dtype])
    if spec.served_model_name:
        args.extend(["--served-model-name", spec.served_model_name])
    args.extend(spec.extra_args)
    return args


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _metadata_json(spec: ServerSpec) -> str:
    return json.dumps(
        {
            "model": spec.model,
            "port": spec.port,
            "api_key": spec.api_key,
            "max_model_len": spec.max_model_len,
            "served_model_name": spec.served_model_name,
        },
        separators=(",", ":"),
    )


def gpu_info_command() -> str:
    return (
        f"{LD_LIBRARY_EXPORT}; "
        "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader "
        "2>/dev/null || true"
    )


def check_vllm_command() -> str:
    return (
        f"{PATH_EXPORT}; {LD_LIBRARY_EXPORT}; "
        'python3 -c "import vllm; print(vllm.__version__)"'
    )


def install_vllm_command() -> str:
    return (
        f"{PATH_EXPORT}; {LD_LIBRARY_EXPORT}; "
        "python3 -m pip install --disable-pip-version-check -U vllm"
    )


def diagnose_vllm_command() -> str:
    """Print Python interpreter path, vLLM package info, and real import traceback."""
    return (
        f"{PATH_EXPORT}; {LD_LIBRARY_EXPORT}; "
        'echo "python3=$(command -v python3 || echo missing)"; '
        'echo "vllm_bin=$(command -v vllm || echo missing)"; '
        'python3 -c "import sys; print(\'sys.executable=\', sys.executable)" 2>&1 || true; '
        'python3 -m pip show vllm 2>&1 | head -n 5 || true; '
        'python3 -c "import vllm; print(\'OK:\', vllm.__version__)" 2>&1 || true'
    )


def check_ollama_command() -> str:
    """Return Ollama version if installed on the remote VM."""
    return (
        f"{PATH_EXPORT}; "
        "command -v ollama >/dev/null && ollama --version"
    )


def install_ollama_command() -> str:
    """Install Ollama via its official single-command Linux installer."""
    return (
        f"{PATH_EXPORT}; "
        "if ! command -v zstd >/dev/null 2>&1 || ! command -v lspci >/dev/null 2>&1; then "
        "DEBIAN_FRONTEND=noninteractive apt-get update -qq >/dev/null 2>&1 && "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq zstd curl ca-certificates pciutils "
        ">/dev/null 2>&1 || true; "
        "fi; "
        "curl -fsSL https://ollama.com/install.sh | sh 2>&1"
    )


def pull_ollama_model_command(model: str, port: int = 11434) -> str:
    """Pull an Ollama model tag against the local loopback Ollama server."""
    host = shlex.quote(f"127.0.0.1:{port}")
    model_q = shlex.quote(model)
    return f"{PATH_EXPORT}; OLLAMA_HOST={host} ollama pull {model_q}"


def start_ollama_command(spec: ServerSpec) -> str:
    """Build the shell script that starts ``ollama serve`` detached on loopback."""
    workdir = shlex.quote(spec.remote_dir)
    host = shlex.quote(f"127.0.0.1:{spec.port}")
    lines = [
        "set -euo pipefail",
        PATH_EXPORT,
        LD_LIBRARY_EXPORT,
        f"mkdir -p {workdir}",
        f"cd {workdir}",
    ]
    if spec.hf_cache_dir:
        cache_q = shlex.quote(spec.hf_cache_dir)
        lines.extend(
            [
                f"mkdir -p {cache_q}/ollama",
                f"export OLLAMA_MODELS={cache_q}/ollama",
            ]
        )
    else:
        drive_q = shlex.quote(DRIVE_CACHE_ROOT)
        lines.extend(
            [
                'if [ -d "/content/drive/MyDrive" ]; then',
                f"  mkdir -p {drive_q}/ollama",
                f"  export OLLAMA_MODELS={drive_q}/ollama",
                "fi",
            ]
        )
    lines.extend(
        [
            f"export OLLAMA_HOST={host}",
            "export OLLAMA_FLASH_ATTENTION=0",
            "export OLLAMA_KEEP_ALIVE=-1",
            "export OLLAMA_NUM_PARALLEL=1",
            "nohup ollama serve > vllm.log 2>&1 < /dev/null &",
            'pid=$!',
            'echo "$pid" > vllm.pid',
            f"printf '%s' {shlex.quote(_b64(_metadata_json(spec)))} | base64 -d > server.json",
            'echo "OLLAMA_PID=$pid"',
        ]
    )
    return "\n".join(lines)


def start_server_command(spec: ServerSpec) -> str:
    """Build the shell script that starts ``vllm serve`` detached."""
    workdir = shlex.quote(spec.remote_dir)
    args = " ".join(shlex.quote(arg) for arg in build_vllm_args(spec))
    env_prefix = ""
    if spec.hf_token:
        env_prefix = f"HF_TOKEN={shlex.quote(spec.hf_token)} "
    lines = [
        "set -euo pipefail",
        PATH_EXPORT,
        LD_LIBRARY_EXPORT,
        f"mkdir -p {workdir}",
        f"cd {workdir}",
    ]
    if spec.hf_cache_dir:
        cache_q = shlex.quote(spec.hf_cache_dir)
        lines.extend(
            [
                f"mkdir -p {cache_q}/hf {cache_q}/vllm",
                f"export HF_HOME={cache_q}/hf",
                f"export VLLM_CACHE_ROOT={cache_q}/vllm",
            ]
        )
    else:
        drive_q = shlex.quote(DRIVE_CACHE_ROOT)
        lines.extend(
            [
                'if [ -d "/content/drive/MyDrive" ]; then',
                f"  mkdir -p {drive_q}/hf {drive_q}/vllm",
                f"  export HF_HOME={drive_q}/hf",
                f"  export VLLM_CACHE_ROOT={drive_q}/vllm",
                "fi",
            ]
        )
    lines.extend(
        [
            f"{env_prefix}nohup vllm {args} > vllm.log 2>&1 < /dev/null &",
            'pid=$!',
            'echo "$pid" > vllm.pid',
            f"printf '%s' {shlex.quote(_b64(_metadata_json(spec)))} | base64 -d > server.json",
            'echo "VLLM_PID=$pid"',
        ]
    )
    return "\n".join(lines)


_IS_ALIVE_FUNCTION = """is_alive() {
  kill -0 "$1" 2>/dev/null || return 1
  state=$(awk '{print $3}' "/proc/$1/stat" 2>/dev/null || true)
  [ "$state" != "Z" ]
}"""


def stop_server_command(remote_dir: str = DEFAULT_REMOTE_DIR) -> str:
    """Build the shell script that terminates the remote vLLM process."""
    workdir = shlex.quote(remote_dir)
    return "\n".join(
        [
            "set -u",
            f"if ! cd {workdir} 2>/dev/null; then echo stopped; exit 0; fi",
            _IS_ALIVE_FUNCTION,
            "if [ -f vllm.pid ]; then",
            "  pid=$(cat vllm.pid 2>/dev/null || true)",
            '  if [ -n "$pid" ] && is_alive "$pid"; then',
            '    kill "$pid" 2>/dev/null || true',
            "    i=0",
            '    while [ "$i" -lt 30 ] && is_alive "$pid"; do '
            "sleep 0.5; i=$((i + 1)); done",
            '    if is_alive "$pid"; then kill -9 "$pid" 2>/dev/null || true; fi',
            "  fi",
            "  rm -f vllm.pid",
            "fi",
            "rm -f server.json",
            "echo stopped",
        ]
    )


def alive_pid_command(remote_dir: str = DEFAULT_REMOTE_DIR) -> str:
    """Build a shell snippet printing the PID if the server process is alive."""
    paths = RemoteFilePaths(remote_dir)
    pid_file = shlex.quote(paths.pid)
    return "\n".join(
        [
            "set -u",
            _IS_ALIVE_FUNCTION,
            f"pid=$(cat {pid_file} 2>/dev/null || true)",
            'if [ -n "$pid" ] && is_alive "$pid"; then echo "$pid"; '
            "else exit 1; fi",
        ]
    )


def read_server_metadata_command(remote_dir: str = DEFAULT_REMOTE_DIR) -> str:
    paths = RemoteFilePaths(remote_dir)
    return f"cat {shlex.quote(paths.metadata)} 2>/dev/null || true"


def logs_command(lines: int = 100, remote_dir: str = DEFAULT_REMOTE_DIR) -> str:
    paths = RemoteFilePaths(remote_dir)
    return f"tail -n {max(0, int(lines))} {shlex.quote(paths.log)} 2>/dev/null || true"


def last_log_line_command(remote_dir: str = DEFAULT_REMOTE_DIR) -> str:
    paths = RemoteFilePaths(remote_dir)
    return f"tail -n 1 {shlex.quote(paths.log)} 2>/dev/null | tail -c 200 || true"


def parse_server_metadata(text: str) -> RemoteServerInfo | None:
    """Parse remote ``server.json`` contents; return None if absent or invalid."""
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    try:
        model = str(data["model"])
        port = int(data["port"])
        api_key = str(data.get("api_key") or "")
    except (KeyError, TypeError, ValueError):
        return None
    max_len = data.get("max_model_len")
    try:
        max_len_int = int(max_len) if max_len is not None else None
    except (TypeError, ValueError):
        max_len_int = None
    served = data.get("served_model_name")
    served_str = str(served) if served else None
    return RemoteServerInfo(
        model=model,
        port=port,
        api_key=api_key,
        max_model_len=max_len_int,
        served_model_name=served_str,
    )
