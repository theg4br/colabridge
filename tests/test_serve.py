from __future__ import annotations

import json
import socket
from pathlib import Path
from typing import Any, Callable

import httpx
import pytest
from helpers import FakeBackend, FakeOpenAIServer

from colabridge.cloud.remote import parse_server_metadata
from colabridge.core.errors import ColabridgeError
from colabridge.core.state import load_session
from colabridge.tunnel.serve import (
    UpOptions,
    get_status,
    install_only,
    read_remote_server,
    stop_remote_server,
    wait_for_health,
)
from colabridge.tunnel.serve import run_up as serve_run_up


@pytest.fixture(autouse=True)
def isolated_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("COLABRIDGE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("COLABRIDGE_DATA_DIR", str(tmp_path / "data"))
    for name in (
        "COLABRIDGE_HOST",
        "COLABRIDGE_PASSWORD",
        "COLABRIDGE_API_KEY",
        "HF_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def _metadata(
    *,
    model: str = "Qwen/Qwen2.5-3B-Instruct",
    port: int = 8000,
    api_key: str = "existing-key",
    max_model_len: int = 8192,
    served_model_name: str | None = None,
) -> str:
    return json.dumps(
        {
            "model": model,
            "port": port,
            "api_key": api_key,
            "max_model_len": max_model_len,
            "served_model_name": served_model_name,
        }
    )


def _run(
    options: UpOptions,
    backend: FakeBackend,
    *,
    on_ready: Callable[[dict[str, Any]], None] | None = None,
) -> list[str]:
    lines: list[str] = []
    serve_run_up(
        options,
        emit=lines.append,
        on_ready=on_ready or (lambda session: None),
        cloudflared_resolver=lambda value: Path("/bin/true"),
        ssh_factory=lambda host, password, path: backend,
        poll_interval=0.01,
    )
    return lines


def _client(handler: Callable[[httpx.Request], httpx.Response]) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler), trust_env=False)


def test_run_up_full_flow_install_start_forward_and_cleanup() -> None:
    with FakeOpenAIServer() as server:
        backend = FakeBackend(installed=False, http_port=server.port)
        observed: dict[str, Any] = {}

        def on_ready(session: dict[str, Any]) -> None:
            observed.update(session)
            assert load_session() == session
            health = httpx.get(
                session["base_url"].removesuffix("/v1") + "/health",
                trust_env=False,
                timeout=5,
            )
            assert health.status_code == 200

        lines = _run(
            UpOptions(
                host="https://abc.trycloudflare.com",
                password="pw",
                preset="qwen2.5-3b",
                local_port=0,
                startup_timeout=10,
            ),
            backend,
            on_ready=on_ready,
        )
        output = "\n".join(lines)

        assert "Colab GPU: Tesla T4, 15360 MiB" in output
        assert "Installing vLLM on Colab" in output
        assert "vLLM 0.9.0 ready" in output
        assert "OpenAI-compatible endpoint:" in output
        assert f"OPENAI_BASE_URL={observed['base_url']}" in output
        assert f"OPENAI_API_KEY={observed['api_key']}" in output
        assert observed["host"] == "abc.trycloudflare.com"
        assert observed["password"] == "pw"
        assert observed["model"] == "Qwen/Qwen2.5-3B-Instruct"
        assert observed["served_model_name"] == "Qwen/Qwen2.5-3B-Instruct"
        assert observed["local_port"] > 0
        assert observed["remote_port"] == 8000
        assert observed["gpu"] == "Tesla T4, 15360 MiB"
        assert observed["api_key"].startswith("sk-colabridge-")

        assert backend.connected is True
        assert backend.closed is True
        assert backend.installed is True
        assert backend.stopped == 0
        assert backend.pid == "4321"
        assert len(backend.started_commands) == 1
        info = parse_server_metadata(backend.server_info or "")
        assert info is not None
        assert info.model == "Qwen/Qwen2.5-3B-Instruct"
        assert info.port == 8000
        assert info.api_key == observed["api_key"]
        assert info.max_model_len == 8192
        assert "--gpu-memory-utilization 0.9" in backend.started_commands[0]
        assert backend.channel_targets
        assert all(target == ("127.0.0.1", 8000) for target in backend.channel_targets)

        assert load_session() is None
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        try:
            assert probe.connect_ex(("127.0.0.1", observed["local_port"])) != 0
        finally:
            probe.close()
        assert any(r["path"] == "/health" for r in server.requests)


def test_run_up_skips_install_when_vllm_present() -> None:
    with FakeOpenAIServer() as server:
        backend = FakeBackend(installed=True, http_port=server.port)
        lines = _run(
            UpOptions(
                host="abc.trycloudflare.com",
                password="pw",
                preset="smollm2-1.7b",
                local_port=0,
                startup_timeout=10,
            ),
            backend,
        )
        output = "\n".join(lines)
        assert "vLLM 0.9.0 is already installed" in output
        assert backend.streamed_commands == []
        info = parse_server_metadata(backend.server_info or "")
        assert info is not None
        assert info.model == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
        assert info.max_model_len == 4096


def test_run_up_reuses_running_server_and_existing_key() -> None:
    with FakeOpenAIServer() as server:
        backend = FakeBackend(installed=True, http_port=server.port)
        backend.pid = "999"
        backend.server_info = _metadata(api_key="existing-key")
        observed: dict[str, Any] = {}
        lines = _run(
            UpOptions(
                host="abc.trycloudflare.com",
                password="pw",
                preset="qwen2.5-3b",
                local_port=0,
                startup_timeout=10,
            ),
            backend,
            on_ready=observed.update,
        )
        assert "Reusing running vLLM server (pid 999)" in "\n".join(lines)
        assert backend.started_commands == []
        assert backend.stopped == 0
        assert observed["api_key"] == "existing-key"
        assert observed["model"] == "Qwen/Qwen2.5-3B-Instruct"


def test_run_up_restarts_when_api_key_differs() -> None:
    with FakeOpenAIServer() as server:
        backend = FakeBackend(installed=True, http_port=server.port)
        backend.pid = "999"
        backend.server_info = _metadata(api_key="old-key")
        observed: dict[str, Any] = {}
        lines = _run(
            UpOptions(
                host="abc.trycloudflare.com",
                password="pw",
                preset="qwen2.5-3b",
                api_key="new-key",
                local_port=0,
                startup_timeout=10,
            ),
            backend,
            on_ready=observed.update,
        )
        output = "\n".join(lines)
        assert "Stopping previous vLLM server..." in output
        assert backend.stopped == 1
        assert len(backend.started_commands) == 1
        info = parse_server_metadata(backend.server_info or "")
        assert info is not None
        assert info.api_key == "new-key"
        assert observed["api_key"] == "new-key"


def test_run_up_restarts_when_model_differs() -> None:
    with FakeOpenAIServer() as server:
        backend = FakeBackend(installed=True, http_port=server.port)
        backend.pid = "999"
        backend.server_info = _metadata(
            model="HuggingFaceTB/SmolLM2-1.7B-Instruct", api_key="existing-key"
        )
        observed: dict[str, Any] = {}
        _run(
            UpOptions(
                host="abc.trycloudflare.com",
                password="pw",
                preset="qwen2.5-3b",
                local_port=0,
                startup_timeout=10,
            ),
            backend,
            on_ready=observed.update,
        )
        assert backend.stopped == 1
        assert len(backend.started_commands) == 1
        assert observed["model"] == "Qwen/Qwen2.5-3B-Instruct"


def test_run_up_restart_flag_forces_restart() -> None:
    with FakeOpenAIServer() as server:
        backend = FakeBackend(installed=True, http_port=server.port)
        backend.pid = "999"
        backend.server_info = _metadata(api_key="existing-key")
        _run(
            UpOptions(
                host="abc.trycloudflare.com",
                password="pw",
                preset="qwen2.5-3b",
                api_key="existing-key",
                restart=True,
                local_port=0,
                startup_timeout=10,
            ),
            backend,
        )
        assert backend.stopped == 1
        assert len(backend.started_commands) == 1


def test_run_up_custom_model_and_flags() -> None:
    with FakeOpenAIServer() as server:
        backend = FakeBackend(installed=True, http_port=server.port)
        observed: dict[str, Any] = {}
        _run(
            UpOptions(
                host="abc.trycloudflare.com",
                password="pw",
                model="org/custom-model",
                api_key="custom-key",
                max_model_len=2048,
                gpu_memory_utilization=0.75,
                dtype="float16",
                extra_args=("--enforce-eager", "--max-num-seqs=4"),
                hf_token="hf-token-123",
                served_model_name="chat-model",
                local_port=0,
                startup_timeout=10,
            ),
            backend,
            on_ready=observed.update,
        )
        assert len(backend.started_commands) == 1
        command = backend.started_commands[0]
        assert "HF_TOKEN=hf-token-123" in command
        assert "vllm serve org/custom-model" in command
        assert "--max-model-len 2048" in command
        assert "--gpu-memory-utilization 0.75" in command
        assert "--dtype float16" in command
        assert "--served-model-name chat-model" in command
        assert "--enforce-eager --max-num-seqs=4" in command
        info = parse_server_metadata(backend.server_info or "")
        assert info is not None
        assert info.model == "org/custom-model"
        assert info.served_model_name == "chat-model"
        assert observed["served_model_name"] == "chat-model"


def test_run_up_start_failure_cleans_up() -> None:
    backend = FakeBackend(installed=True, http_port=None)
    backend.start_exit = 1
    with pytest.raises(ColabridgeError, match="Failed to start vLLM"):
        _run(
            UpOptions(host="abc.trycloudflare.com", password="pw", preset="qwen2.5-3b"),
            backend,
        )
    assert backend.closed is True
    assert backend.channel_targets == []
    assert load_session() is None


def test_run_up_process_exits_before_health() -> None:
    backend = FakeBackend(installed=True, http_port=None)
    backend.kill_after_start = True
    with pytest.raises(ColabridgeError, match="exited before becoming ready") as excinfo:
        _run(
            UpOptions(
                host="abc.trycloudflare.com",
                password="pw",
                preset="qwen2.5-3b",
                local_port=0,
                startup_timeout=10,
            ),
            backend,
        )
    assert "Downloading model weights" in str(excinfo.value)
    assert backend.closed is True
    assert load_session() is None


def test_run_up_on_ready_interrupt_cleans_up_and_stops_on_exit() -> None:
    with FakeOpenAIServer() as server:
        backend = FakeBackend(installed=True, http_port=server.port)
        lines: list[str] = []
        observed: dict[str, Any] = {}

        def on_ready(session: dict[str, Any]) -> None:
            observed.update(session)
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            serve_run_up(
                UpOptions(
                    host="abc.trycloudflare.com",
                    password="pw",
                    preset="qwen2.5-3b",
                    local_port=0,
                    startup_timeout=10,
                    stop_on_exit=True,
                ),
                emit=lines.append,
                on_ready=on_ready,
                cloudflared_resolver=lambda value: Path("/bin/true"),
                ssh_factory=lambda host, password, path: backend,
                poll_interval=0.01,
            )
        assert observed["base_url"].startswith("http://127.0.0.1:")
        assert "Stopped remote vLLM server." in "\n".join(lines)
        assert backend.stopped == 1
        assert backend.closed is True
        assert load_session() is None
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.settimeout(0.5)
        try:
            assert probe.connect_ex(("127.0.0.1", observed["local_port"])) != 0
        finally:
            probe.close()


def test_run_up_upgrade_vllm_flag() -> None:
    with FakeOpenAIServer() as server:
        backend = FakeBackend(installed=True, http_port=server.port)
        lines = _run(
            UpOptions(
                host="abc.trycloudflare.com",
                password="pw",
                preset="qwen2.5-3b",
                upgrade_vllm=True,
                local_port=0,
                startup_timeout=10,
            ),
            backend,
        )
        assert "Upgrading vLLM 0.9.0" in "\n".join(lines)
        assert len(backend.streamed_commands) == 1


def test_wait_for_health_retries_then_ready() -> None:
    backend = FakeBackend(installed=True)
    backend.pid = "4321"
    responses = [503, 503, 200]
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(responses.pop(0))

    sleeps: list[float] = []
    lines: list[str] = []
    clock = iter([0.0, 1.0, 2.0, 3.0])
    wait_for_health(
        "http://127.0.0.1:1234/health",
        backend,
        timeout=10,
        poll_interval=0.5,
        emit=lines.append,
        client=_client(handler),
        monotonic=lambda: next(clock),
        sleep=sleeps.append,
    )
    assert calls == ["http://127.0.0.1:1234/health"] * 3
    assert sleeps == [0.5, 0.5]
    assert any("[vLLM] Downloading model weights" in line for line in lines)


def test_wait_for_health_reports_dead_process() -> None:
    backend = FakeBackend(installed=True)
    backend.pid = None
    lines: list[str] = []
    clock = iter([0.0, 1.0, 2.0])
    with pytest.raises(ColabridgeError, match="exited before becoming ready") as excinfo:
        wait_for_health(
            "http://127.0.0.1:1234/health",
            backend,
            timeout=10,
            poll_interval=0.1,
            emit=lines.append,
            client=_client(lambda request: httpx.Response(503)),
            monotonic=lambda: next(clock),
            sleep=lambda seconds: None,
        )
    assert "Downloading model weights" in str(excinfo.value)


def test_wait_for_health_timeout_includes_logs() -> None:
    backend = FakeBackend(installed=True)
    backend.pid = "4321"

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    clock = iter(range(100))
    with pytest.raises(ColabridgeError, match="did not become ready") as excinfo:
        wait_for_health(
            "http://127.0.0.1:1234/health",
            backend,
            timeout=2.5,
            poll_interval=0.1,
            emit=lambda line: None,
            client=_client(handler),
            monotonic=lambda: float(next(clock)),
            sleep=lambda seconds: None,
        )
    assert "Downloading model weights" in str(excinfo.value)


def test_install_only_missing_vllm_streams_and_installs() -> None:
    backend = FakeBackend(installed=False, version="1.2.3")
    captured: dict[str, Any] = {}

    def resolver(value: str | None) -> Path:
        captured["cloudflared"] = value
        return Path("/bin/cloudflared")

    def factory(host: str, password: str, path: Path) -> FakeBackend:
        captured["ssh"] = (host, password, path)
        return backend

    lines: list[str] = []
    version = install_only(
        "https://abc.trycloudflare.com",
        "pw",
        cloudflared="/custom/cloudflared",
        emit=lines.append,
        cloudflared_resolver=resolver,
        ssh_factory=factory,
    )
    assert version == "1.2.3"
    assert captured["cloudflared"] == "/custom/cloudflared"
    assert captured["ssh"] == (
        "https://abc.trycloudflare.com",
        "pw",
        Path("/bin/cloudflared"),
    )
    assert backend.installed is True
    assert backend.closed is True
    assert any("Successfully installed vllm" in line for line in lines)


def test_install_only_already_installed_and_upgrade() -> None:
    backend = FakeBackend(installed=True, version="0.8.0")
    lines: list[str] = []
    version = install_only(
        "abc.trycloudflare.com",
        "pw",
        emit=lines.append,
        cloudflared_resolver=lambda value: Path("/bin/true"),
        ssh_factory=lambda host, password, path: backend,
    )
    assert version == "0.8.0"
    assert backend.streamed_commands == []
    assert "already installed" in "\n".join(lines)
    assert backend.closed is True

    backend2 = FakeBackend(installed=True, version="0.8.0")
    lines2: list[str] = []
    version2 = install_only(
        "abc.trycloudflare.com",
        "pw",
        upgrade=True,
        emit=lines2.append,
        cloudflared_resolver=lambda value: Path("/bin/true"),
        ssh_factory=lambda host, password, path: backend2,
    )
    assert version2 == "0.8.0"
    assert len(backend2.streamed_commands) == 1
    assert "Upgrading vLLM 0.8.0" in "\n".join(lines2)
    assert backend2.closed is True


def test_install_only_failure_raises() -> None:
    backend = FakeBackend(installed=False)
    backend.install_exit = 2
    with pytest.raises(ColabridgeError, match="installation failed"):
        install_only(
            "abc.trycloudflare.com",
            "pw",
            emit=lambda line: None,
            cloudflared_resolver=lambda value: Path("/bin/true"),
            ssh_factory=lambda host, password, path: backend,
        )
    assert backend.closed is True


def test_get_status_and_stop_helpers() -> None:
    backend = FakeBackend(installed=True)
    backend.pid = "123"
    backend.server_info = _metadata(served_model_name="chat")
    status = get_status(backend)
    assert status.running is True
    assert status.pid == "123"
    assert status.gpu == "Tesla T4, 15360 MiB"
    assert status.info is not None
    assert status.info.served_name == "chat"

    backend.pid = None
    backend.server_info = None
    status2 = get_status(backend)
    assert status2.running is False
    assert status2.info is None

    stop_remote_server(backend)
    assert backend.stopped == 1


def test_read_remote_server_handles_empty() -> None:
    backend = FakeBackend(installed=True)
    assert read_remote_server(backend) is None
    backend.server_info = "not json"
    assert read_remote_server(backend) is None
