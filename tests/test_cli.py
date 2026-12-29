from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from colabridge import __version__, cli
from colabridge.config import PRESETS
from colabridge.errors import ColabridgeError
from colabridge.state import load_session, save_session
from helpers import FakeBackend

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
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


def _out(result: Any) -> str:
    return result.output + getattr(result, "stderr", "")


def test_version() -> None:
    result = runner.invoke(cli.app, ["--version"])
    assert result.exit_code == 0
    assert f"colabridge {__version__}" in result.output


def test_presets_lists_all_models() -> None:
    result = runner.invoke(cli.app, ["presets"])
    assert result.exit_code == 0
    for name, preset in PRESETS.items():
        assert name in result.output
        assert preset.model in result.output
    assert "qwen2.5-3b" in result.output


def test_notebook_command_with_password(tmp_path: Path) -> None:
    target = tmp_path / "out" / "colab.ipynb"
    result = runner.invoke(
        cli.app,
        [
            "notebook",
            "--output",
            str(target),
            "--password",
            "secret-pw",
            "--ssh-port",
            "2223",
        ],
    )
    assert result.exit_code == 0, _out(result)
    assert target.exists()
    assert str(target) in result.output
    notebook = json.loads(target.read_text(encoding="utf-8"))
    config_source = "".join(notebook["cells"][2]["source"])
    assert "SSH_PASSWORD = 'secret-pw'" in config_source
    assert "SSH_PORT = 2223" in config_source


def test_notebook_command_without_password(tmp_path: Path) -> None:
    target = tmp_path / "colab.ipynb"
    result = runner.invoke(cli.app, ["notebook", "--output", str(target)])
    assert result.exit_code == 0, _out(result)
    assert "random SSH password" in result.output
    notebook = json.loads(target.read_text(encoding="utf-8"))
    config_source = "".join(notebook["cells"][2]["source"])
    assert "SSH_PASSWORD = ''" in config_source


def test_up_builds_options_and_calls_run_up(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_up(options: Any, emit: Any, on_ready: Any = None) -> None:
        captured["options"] = options
        captured["on_ready"] = on_ready
        emit("hello from run_up")

    monkeypatch.setattr(cli, "run_up", fake_run_up)
    result = runner.invoke(
        cli.app,
        [
            "up",
            "--host",
            "https://abc.trycloudflare.com",
            "--password",
            "pw",
            "--model",
            "org/model",
            "--api-key",
            "key-1",
            "--local-port",
            "9000",
            "--remote-port",
            "9001",
            "--max-model-len",
            "2048",
            "--gpu-memory-utilization",
            "0.75",
            "--dtype",
            "float16",
            "--vllm-arg",
            "--enforce-eager",
            "--vllm-arg",
            "--max-num-seqs=4",
            "--hf-token",
            "hf-x",
            "--startup-timeout",
            "42",
            "--restart",
            "--upgrade-vllm",
            "--stop-on-exit",
            "--served-model-name",
            "foo",
            "--cloudflared",
            "/x/cloudflared",
        ],
    )
    assert result.exit_code == 0, _out(result)
    assert "hello from run_up" in result.output
    assert captured["on_ready"] is None
    options = captured["options"]
    assert options.host == "abc.trycloudflare.com"
    assert options.password == "pw"
    assert options.model == "org/model"
    assert options.preset is None
    assert options.api_key == "key-1"
    assert options.local_port == 9000
    assert options.remote_port == 9001
    assert options.max_model_len == 2048
    assert options.gpu_memory_utilization == 0.75
    assert options.dtype == "float16"
    assert options.extra_args == ("--enforce-eager", "--max-num-seqs=4")
    assert options.hf_token == "hf-x"
    assert options.startup_timeout == 42
    assert options.restart is True
    assert options.upgrade_vllm is True
    assert options.stop_on_exit is True
    assert options.served_model_name == "foo"
    assert options.cloudflared == "/x/cloudflared"


def test_up_chat_option_runs_repl_after_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_up(options: Any, emit: Any, on_ready: Any = None) -> None:
        captured["on_ready"] = on_ready
        assert on_ready is not None
        on_ready(
            {
                "base_url": "http://127.0.0.1:8000/v1",
                "api_key": "key",
                "served_model_name": "served-model",
                "model": "org/model",
            }
        )

    def fake_run_repl(base_url: str, api_key: str, model: str, **kwargs: Any) -> None:
        captured["chat"] = (base_url, api_key, model, kwargs)

    monkeypatch.setattr(cli, "run_up", fake_run_up)
    monkeypatch.setattr(cli, "run_repl", fake_run_repl)
    result = runner.invoke(
        cli.app,
        [
            "up",
            "--host",
            "abc.trycloudflare.com",
            "--password",
            "pw",
            "--preset",
            "qwen2.5-3b",
            "--chat",
            "--system",
            "be brief",
        ],
    )
    assert result.exit_code == 0, _out(result)
    assert "Starting chat REPL" in result.output
    assert captured["chat"] == (
        "http://127.0.0.1:8000/v1",
        "key",
        "served-model",
        {"system": "be brief"},
    )


def test_up_uses_env_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_up(options: Any, emit: Any, on_ready: Any = None) -> None:
        captured["options"] = options

    monkeypatch.setattr(cli, "run_up", fake_run_up)
    monkeypatch.setenv("COLABRIDGE_HOST", "env-host.trycloudflare.com")
    monkeypatch.setenv("COLABRIDGE_PASSWORD", "env-pw")
    monkeypatch.setenv("COLABRIDGE_API_KEY", "env-key")
    monkeypatch.setenv("HF_TOKEN", "env-hf")
    result = runner.invoke(cli.app, ["up", "--preset", "smollm2-1.7b"])
    assert result.exit_code == 0, _out(result)
    options = captured["options"]
    assert options.host == "env-host.trycloudflare.com"
    assert options.password == "env-pw"
    assert options.api_key == "env-key"
    assert options.hf_token == "env-hf"
    assert options.preset == "smollm2-1.7b"
    assert options.local_port == 8000
    assert options.remote_port == 8000
    assert options.gpu_memory_utilization == 0.9


def test_up_falls_back_to_session_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_run_up(options: Any, emit: Any, on_ready: Any = None) -> None:
        captured["options"] = options

    monkeypatch.setattr(cli, "run_up", fake_run_up)
    save_session({"host": "abc.trycloudflare.com", "password": "session-pw"})
    result = runner.invoke(cli.app, ["up", "--preset", "smollm2-1.7b"])
    assert result.exit_code == 0, _out(result)
    assert captured["options"].host == "abc.trycloudflare.com"
    assert captured["options"].password == "session-pw"


def test_up_missing_credentials_fails() -> None:
    result = runner.invoke(cli.app, ["up"])
    assert result.exit_code == 1
    assert "Missing --host" in _out(result)


def test_resolve_credentials_rejects_mismatched_session_host() -> None:
    save_session({"host": "old.trycloudflare.com", "password": "old-pw"})
    with pytest.raises(ColabridgeError, match="Missing --password"):
        cli.resolve_credentials("new.trycloudflare.com", None)


def test_up_handles_domain_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run_up(options: Any, emit: Any, on_ready: Any = None) -> None:
        raise ColabridgeError("boom")

    monkeypatch.setattr(cli, "run_up", fake_run_up)
    result = runner.invoke(cli.app, ["up", "--host", "abc.trycloudflare.com", "--password", "pw"])
    assert result.exit_code == 1
    assert "Error: boom" in _out(result)


def test_up_handles_keyboard_interrupt(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run_up(options: Any, emit: Any, on_ready: Any = None) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_up", fake_run_up)
    result = runner.invoke(cli.app, ["up", "--host", "abc.trycloudflare.com", "--password", "pw"])
    assert result.exit_code == 130
    assert "Interrupted." in _out(result)


def _patch_backend(monkeypatch: pytest.MonkeyPatch, backend: FakeBackend) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def fake_connect(host: str, password: str, cloudflared: str | None = None) -> FakeBackend:
        captured["connect"] = (host, password, cloudflared)
        return backend

    monkeypatch.setattr(cli, "_connect_backend", fake_connect)
    return captured


def test_status_running(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend(installed=True)
    backend.pid = "123"
    backend.server_info = json.dumps(
        {
            "model": "org/model",
            "port": 8000,
            "api_key": "k",
            "max_model_len": 4096,
            "served_model_name": "chat",
        }
    )
    captured = _patch_backend(monkeypatch, backend)
    result = runner.invoke(
        cli.app,
        ["status", "--host", "https://abc.trycloudflare.com", "--password", "pw"],
    )
    assert result.exit_code == 0, _out(result)
    assert "GPU: Tesla T4, 15360 MiB" in result.output
    assert "Server: running (pid 123)" in result.output
    assert "Model: org/model" in result.output
    assert "Served name: chat" in result.output
    assert "Remote port: 8000" in result.output
    assert captured["connect"] == ("abc.trycloudflare.com", "pw", None)
    assert backend.closed is True


def test_status_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend(installed=True)
    backend.gpu = ""
    _patch_backend(monkeypatch, backend)
    result = runner.invoke(
        cli.app, ["status", "--host", "abc.trycloudflare.com", "--password", "pw"]
    )
    assert result.exit_code == 0, _out(result)
    assert "GPU: unknown" in result.output
    assert "Server: stopped" in result.output
    assert "Model: (none)" in result.output


def test_stop_command_clears_matching_session(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend(installed=True)
    save_session({"host": "abc.trycloudflare.com", "password": "pw"})
    captured = _patch_backend(monkeypatch, backend)
    result = runner.invoke(cli.app, ["stop", "--host", "abc.trycloudflare.com"])
    assert result.exit_code == 0, _out(result)
    assert "Stopped vLLM server on Colab." in result.output
    assert backend.stopped == 1
    assert backend.closed is True
    assert captured["connect"][1] == "pw"
    assert load_session() is None


def test_stop_command_keeps_other_session(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend(installed=True)
    save_session({"host": "other.trycloudflare.com", "password": "pw"})
    _patch_backend(monkeypatch, backend)
    result = runner.invoke(
        cli.app, ["stop", "--host", "abc.trycloudflare.com", "--password", "pw"]
    )
    assert result.exit_code == 0, _out(result)
    assert load_session() == {"host": "other.trycloudflare.com", "password": "pw"}


def test_logs_command(monkeypatch: pytest.MonkeyPatch) -> None:
    backend = FakeBackend(installed=True)
    backend.log_text = "line1\nline2\n"
    _patch_backend(monkeypatch, backend)
    result = runner.invoke(
        cli.app,
        ["logs", "-n", "5", "--host", "abc.trycloudflare.com", "--password", "pw"],
    )
    assert result.exit_code == 0, _out(result)
    assert "line1" in result.output
    assert "line2" in result.output
    assert any("tail -n 5" in command for command in backend.commands)

    backend2 = FakeBackend(installed=True)
    backend2.log_text = ""
    _patch_backend(monkeypatch, backend2)
    result2 = runner.invoke(
        cli.app, ["logs", "--host", "abc.trycloudflare.com", "--password", "pw"]
    )
    assert result2.exit_code == 0, _out(result2)
    assert "(no log output)" in result2.output


def test_install_command_calls_install_only(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_install_only(host: str, password: str, **kwargs: Any) -> str:
        captured["args"] = (host, password)
        captured["kwargs"] = kwargs
        kwargs["emit"]("installed output")
        return "1.0.0"

    monkeypatch.setattr(cli, "install_only", fake_install_only)
    result = runner.invoke(
        cli.app,
        [
            "install",
            "--host",
            "https://abc.trycloudflare.com",
            "--password",
            "pw",
            "--upgrade",
            "--cloudflared",
            "/bin/cf",
        ],
    )
    assert result.exit_code == 0, _out(result)
    assert "installed output" in result.output
    assert captured["args"] == ("abc.trycloudflare.com", "pw")
    assert captured["kwargs"]["upgrade"] is True
    assert captured["kwargs"]["cloudflared"] == "/bin/cf"
    assert callable(captured["kwargs"]["emit"])
