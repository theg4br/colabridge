from __future__ import annotations

import base64
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path

import pytest

from colabridge.cloud.remote import (
    RemoteFilePaths,
    RemoteServerInfo,
    ServerSpec,
    alive_pid_command,
    build_vllm_args,
    check_ollama_command,
    check_vllm_command,
    diagnose_vllm_command,
    gpu_info_command,
    install_ollama_command,
    install_vllm_command,
    last_log_line_command,
    logs_command,
    parse_server_metadata,
    pull_ollama_model_command,
    read_server_metadata_command,
    start_ollama_command,
    start_server_command,
    stop_server_command,
)

BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="bash is required for shell script tests")


def _spec(**overrides) -> ServerSpec:
    defaults = dict(
        model="Qwen/Qwen2.5-3B-Instruct",
        port=8000,
        api_key="sk-colabridge-test",
        max_model_len=8192,
        gpu_memory_utilization=0.9,
        dtype="bfloat16",
        extra_args=("--enforce-eager",),
        hf_token="hf-secret",
        served_model_name="chat",
        remote_dir="/content/colabridge",
    )
    defaults.update(overrides)
    return ServerSpec(**defaults)


def test_build_vllm_args_full() -> None:
    args = build_vllm_args(_spec())
    assert args == [
        "serve",
        "Qwen/Qwen2.5-3B-Instruct",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--api-key",
        "sk-colabridge-test",
        "--max-model-len",
        "8192",
        "--gpu-memory-utilization",
        "0.9",
        "--dtype",
        "bfloat16",
        "--served-model-name",
        "chat",
        "--enforce-eager",
    ]


def test_build_vllm_args_minimal() -> None:
    spec = ServerSpec(model="org/model", port=8123, api_key="key")
    args = build_vllm_args(spec)
    assert args == [
        "serve",
        "org/model",
        "--host",
        "127.0.0.1",
        "--port",
        "8123",
        "--api-key",
        "key",
    ]


def test_start_command_metadata_is_decodable() -> None:
    spec = _spec(model="org/it's model", api_key="key with space $HOME")
    command = start_server_command(spec)
    match = re.search(r"printf '%s' (\S+) \| base64 -d > server\.json", command)
    assert match is not None
    decoded = json.loads(base64.b64decode(match.group(1)).decode("utf-8"))
    assert decoded == {
        "model": "org/it's model",
        "port": 8000,
        "api_key": "key with space $HOME",
        "max_model_len": 8192,
        "served_model_name": "chat",
    }


def test_shell_commands_pass_bash_syntax_check() -> None:
    commands = [
        start_server_command(_spec(model="org/it's model", api_key="key with space $HOME")),
        stop_server_command("/content/colabridge"),
        alive_pid_command("/content/colabridge"),
        check_vllm_command(),
        diagnose_vllm_command(),
        install_vllm_command(),
        check_ollama_command(),
        install_ollama_command(),
        pull_ollama_model_command("qwen2.5:3b", 11434),
        start_ollama_command(_spec(model="qwen2.5:3b", port=11434)),
        gpu_info_command(),
        read_server_metadata_command("/content/colabridge"),
        logs_command(50, "/content/colabridge"),
        last_log_line_command("/content/colabridge"),
    ]
    for command in commands:
        result = subprocess.run([BASH, "-n", "-c", command], capture_output=True, text=True)
        assert result.returncode == 0, f"{command}\n{result.stderr}"


def _fake_vllm_home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    bin_dir = home / ".local" / "bin"
    bin_dir.mkdir(parents=True)
    script = bin_dir / "vllm"
    script.write_text(
        "#!/bin/sh\n"
        'printf \'%s\\n\' "$@" > "$HOME/vllm_args.txt"\n'
        'printf \'%s\' "${HF_TOKEN:-}" > "$HOME/vllm_token.txt"\n'
        "sleep 60\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    return home


def _wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("condition not met in time")


def _run(command: str, home: Path) -> subprocess.CompletedProcess[str]:
    env = {"HOME": str(home), "PATH": "/usr/bin:/bin"}
    return subprocess.run([BASH, "-c", command], capture_output=True, text=True, env=env)


def _kill_pid_file(path: Path) -> None:
    try:
        pid = int(path.read_text().strip())
    except (OSError, ValueError):
        return
    try:
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def test_start_status_stop_scripts_end_to_end(tmp_path: Path) -> None:
    home = _fake_vllm_home(tmp_path)
    remote_dir = tmp_path / "remote"
    spec = _spec(
        model="org/it's model",
        api_key="key with space $HOME",
        hf_token="hf-test-token",
        remote_dir=str(remote_dir),
    )
    pid_file = remote_dir / "vllm.pid"
    try:
        result = _run(start_server_command(spec), home)
        assert result.returncode == 0, result.stderr
        assert "VLLM_PID=" in result.stdout
        assert pid_file.exists()
        _wait_for(lambda: (home / "vllm_args.txt").exists() and (home / "vllm_token.txt").exists())

        recorded_args = (home / "vllm_args.txt").read_text(encoding="utf-8").splitlines()
        assert recorded_args == build_vllm_args(spec)
        assert (home / "vllm_token.txt").read_text(encoding="utf-8") == "hf-test-token"

        metadata = json.loads((remote_dir / "server.json").read_text(encoding="utf-8"))
        assert metadata["model"] == "org/it's model"
        assert metadata["api_key"] == "key with space $HOME"
        assert metadata["port"] == 8000
        info = parse_server_metadata(read_metadata_text(remote_dir))
        assert info == RemoteServerInfo(
            model="org/it's model",
            port=8000,
            api_key="key with space $HOME",
            max_model_len=8192,
            served_model_name="chat",
        )

        alive = _run(alive_pid_command(str(remote_dir)), home)
        assert alive.returncode == 0
        assert alive.stdout.strip() == pid_file.read_text().strip()

        stopped = _run(stop_server_command(str(remote_dir)), home)
        assert stopped.returncode == 0, stopped.stderr
        assert "stopped" in stopped.stdout
        assert not pid_file.exists()
        assert not (remote_dir / "server.json").exists()
        assert _run(alive_pid_command(str(remote_dir)), home).returncode != 0
        with pytest.raises(ProcessLookupError):
            os.kill(int(alive.stdout.strip()), 0)
    finally:
        _kill_pid_file(pid_file)


def read_metadata_text(remote_dir: Path) -> str:
    return (remote_dir / "server.json").read_text(encoding="utf-8")


def test_stop_when_not_running_is_idempotent(tmp_path: Path) -> None:
    home = _fake_vllm_home(tmp_path)
    missing_dir = tmp_path / "missing"
    result = _run(stop_server_command(str(missing_dir)), home)
    assert result.returncode == 0
    assert "stopped" in result.stdout

    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    result = _run(stop_server_command(str(empty_dir)), home)
    assert result.returncode == 0
    assert "stopped" in result.stdout


def test_alive_and_logs_commands_point_to_remote_dir() -> None:
    paths = RemoteFilePaths("/content/custom")
    assert paths.pid == "/content/custom/vllm.pid"
    assert paths.log == "/content/custom/vllm.log"
    assert paths.metadata == "/content/custom/server.json"
    assert "/content/custom/vllm.pid" in alive_pid_command("/content/custom")
    assert "tail -n 25 /content/custom/vllm.log" in logs_command(25, "/content/custom")
    assert "tail -n 1 /content/custom/vllm.log" in last_log_line_command("/content/custom")
    assert "cat /content/custom/server.json" in read_server_metadata_command("/content/custom")


def test_remote_dir_with_quotes_is_shell_quoted() -> None:
    command = alive_pid_command("/content/weird dir/$x")
    assert "'/content/weird dir/$x/vllm.pid'" in command


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "not json",
        "[]",
        "{}",
        '{"model": "m"}',
        '{"model": "m", "port": "not-a-number"}',
    ],
)
def test_parse_server_metadata_invalid(raw: str) -> None:
    assert parse_server_metadata(raw) is None


def test_parse_server_metadata_valid_minimal() -> None:
    info = parse_server_metadata('{"model": "m", "port": 8000, "api_key": "k"}')
    assert info == RemoteServerInfo(model="m", port=8000, api_key="k")
    assert info.served_name == "m"


def test_start_server_command_configures_drive_or_explicit_cache() -> None:
    auto_cmd = start_server_command(_spec())
    assert 'if [ -d "/content/drive/MyDrive" ]; then' in auto_cmd
    assert "export HF_HOME=/content/drive/MyDrive/colabridge/cache/hf" in auto_cmd
    assert "export VLLM_CACHE_ROOT=/content/drive/MyDrive/colabridge/cache/vllm" in auto_cmd

    explicit_cmd = start_server_command(_spec(hf_cache_dir="/content/custom cache"))
    assert "mkdir -p '/content/custom cache'/hf '/content/custom cache'/vllm" in explicit_cmd
    assert "export HF_HOME='/content/custom cache'/hf" in explicit_cmd
    assert "export VLLM_CACHE_ROOT='/content/custom cache'/vllm" in explicit_cmd
