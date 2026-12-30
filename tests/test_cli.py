from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from helpers import FakeBackend
from typer.testing import CliRunner

from colabridge import __version__, cli
from colabridge.cloud.colab_cloud import CloudConnection, RuntimeInfo, RuntimeSpec
from colabridge.cloud.connection import ParsedConnection
from colabridge.core.config import PRESETS
from colabridge.core.errors import ColabridgeError
from colabridge.core.state import (
    clear_connection,
    load_connection,
    load_oauth_client,
    load_oauth_token,
    load_session,
    oauth_token_path,
    save_connection,
    save_oauth_client,
    save_oauth_token,
    save_session,
)

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("COLABRIDGE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("COLABRIDGE_DATA_DIR", str(tmp_path / "data"))
    for name in (
        "COLABRIDGE_HOST",
        "COLABRIDGE_PASSWORD",
        "COLABRIDGE_API_KEY",
        "COLABRIDGE_GPU",
        "COLABRIDGE_GOOGLE_CLIENT_ID",
        "COLABRIDGE_GOOGLE_CLIENT_SECRET",
        "COLABRIDGE_GOOGLE_PROJECT_ID",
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
    assert "Starting chat." in result.output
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
    assert options.local_port == 18742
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


def test_help_still_works_and_lists_commands() -> None:
    result = runner.invoke(cli.app, ["--help"])
    assert result.exit_code == 0, _out(result)
    assert "Commands" in result.output
    assert "start" in result.output
    assert "up" in result.output
    assert "auth" in result.output
    assert "cloud" in result.output


def test_bare_invocation_runs_start_wizard(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_wizard(**kwargs: Any) -> None:
        captured.update(kwargs)
        kwargs["emit"]("wizard output")

    monkeypatch.setattr(cli, "run_wizard", fake_wizard)
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0, _out(result)
    assert "wizard output" in result.output
    assert captured["host"] is None
    assert captured["password"] is None
    assert captured["gpu"] is None
    assert captured["preset"] is None
    assert captured["model"] is None
    assert captured["cloudflared"] is None
    assert callable(captured["emit"])


def test_start_command_passes_options_to_wizard(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_wizard(**kwargs: Any) -> None:
        captured.update(kwargs)

    monkeypatch.setattr(cli, "run_wizard", fake_wizard)
    result = runner.invoke(
        cli.app,
        [
            "start",
            "--host",
            "https://abc.trycloudflare.com",
            "--password",
            "pw",
            "--preset",
            "qwen2.5-3b",
            "--model",
            "org/model",
            "--cloudflared",
            "/bin/cf",
        ],
    )
    assert result.exit_code == 0, _out(result)
    assert captured["host"] == "https://abc.trycloudflare.com"
    assert captured["password"] == "pw"
    assert captured["preset"] == "qwen2.5-3b"
    assert captured["model"] == "org/model"
    assert captured["cloudflared"] == "/bin/cf"


def test_start_command_uses_env_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        cli, "run_wizard", lambda **kwargs: captured.update(kwargs)
    )
    monkeypatch.setenv("COLABRIDGE_HOST", "env.trycloudflare.com")
    monkeypatch.setenv("COLABRIDGE_PASSWORD", "env-pw")
    result = runner.invoke(cli.app, ["start"])
    assert result.exit_code == 0, _out(result)
    assert captured["host"] == "env.trycloudflare.com"
    assert captured["password"] == "env-pw"


def test_bare_command_uses_env_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(
        cli, "run_wizard", lambda **kwargs: captured.update(kwargs)
    )
    monkeypatch.setenv("COLABRIDGE_HOST", "env.trycloudflare.com")
    monkeypatch.setenv("COLABRIDGE_PASSWORD", "env-pw")
    result = runner.invoke(cli.app, [])
    assert result.exit_code == 0, _out(result)
    assert captured["host"] == "env.trycloudflare.com"
    assert captured["password"] == "env-pw"


def test_start_command_handles_domain_errors_and_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(**kwargs: Any) -> None:
        raise ColabridgeError("wizard boom")

    monkeypatch.setattr(cli, "run_wizard", failing)
    result = runner.invoke(cli.app, ["start"])
    assert result.exit_code == 1
    assert "Error: wizard boom" in _out(result)

    def interrupted(**kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_wizard", interrupted)
    result2 = runner.invoke(cli.app, [])
    assert result2.exit_code == 130
    assert "Interrupted." in _out(result2)


def test_resolve_credentials_falls_back_to_saved_connection() -> None:
    save_connection(
        {"host": "saved.trycloudflare.com", "password": "saved-pw", "preset": "qwen2.5-3b"}
    )
    assert cli.resolve_credentials(None, None) == ("saved.trycloudflare.com", "saved-pw")
    assert cli.resolve_credentials("https://saved.trycloudflare.com", None) == (
        "saved.trycloudflare.com",
        "saved-pw",
    )
    with pytest.raises(ColabridgeError, match="Missing --password"):
        cli.resolve_credentials("other.trycloudflare.com", None)
    assert cli.resolve_credentials(None, "override-pw") == (
        "saved.trycloudflare.com",
        "override-pw",
    )
    clear_connection()
    with pytest.raises(ColabridgeError, match="Missing --host"):
        cli.resolve_credentials(None, None)


def test_start_chat_uses_terminal_ui_when_tty(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    class FakeStdin:
        def isatty(self) -> bool:
            return True

    class FakeStdout:
        def isatty(self) -> bool:
            return True

    def fake_terminal(base_url: str, api_key: str, model: str, **kwargs: Any) -> None:
        captured["terminal"] = (base_url, api_key, model, kwargs)

    def fake_repl(*args: Any, **kwargs: Any) -> None:
        captured["repl"] = True

    monkeypatch.setattr(cli.sys, "stdin", FakeStdin())
    monkeypatch.setattr(cli.sys, "stdout", FakeStdout())
    monkeypatch.setattr(cli, "run_terminal_chat", fake_terminal)
    monkeypatch.setattr(cli, "run_repl", fake_repl)
    session = {"local_port": 8000}
    cli._start_chat("http://x/v1", "key", "model", system="sys", session=session)
    assert captured == {
        "terminal": (
            "http://x/v1",
            "key",
            "model",
            {"system": "sys", "session": session},
        )
    }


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


def test_start_command_passes_gpu_and_bare_uses_env_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    monkeypatch.setattr(cli, "run_wizard", lambda **kwargs: captured.update(kwargs))

    result = runner.invoke(cli.app, ["start", "--gpu", "L4"])
    assert result.exit_code == 0, _out(result)
    assert captured["gpu"] == "L4"
    assert captured["host"] is None
    assert captured["password"] is None

    monkeypatch.setenv("COLABRIDGE_GPU", "T4")
    result2 = runner.invoke(cli.app, [])
    assert result2.exit_code == 0, _out(result2)
    assert captured["gpu"] == "T4"


def _cloud_result(accelerator: str = "T4") -> CloudConnection:
    spec = RuntimeSpec("VARIANT_GPU", accelerator, "SHAPE_STANDARD", True)
    return CloudConnection(
        connection=ParsedConnection(
            host="cloud.trycloudflare.com", password="cloud-pw"
        ),
        runtime=RuntimeInfo("runtimes/rt-1", spec),
        spec=spec,
    )


def test_up_gpu_provisions_cloud_updates_profile_and_runs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_connection(
        {
            "host": "old.trycloudflare.com",
            "password": "old-pw",
            "model": "old/model",
            "extra": "keep",
        }
    )
    captured: dict[str, Any] = {}

    def fake_provision(gpu: str, *, emit: Any) -> CloudConnection:
        captured["gpu"] = gpu
        emit("provisioning cloud runtime")
        return _cloud_result(gpu)

    def fake_run_up(options: Any, emit: Any, on_ready: Any = None) -> None:
        captured["options"] = options
        captured["on_ready"] = on_ready

    monkeypatch.setattr(cli, "_provision_cloud_for_up", fake_provision)
    monkeypatch.setattr(cli, "run_up", fake_run_up)
    result = runner.invoke(
        cli.app, ["up", "--gpu", "T4", "--preset", "qwen2.5-3b"]
    )
    assert result.exit_code == 0, _out(result)
    assert "provisioning cloud runtime" in result.output
    assert captured["gpu"] == "T4"
    options = captured["options"]
    assert options.host == "cloud.trycloudflare.com"
    assert options.password == "cloud-pw"
    assert options.preset == "qwen2.5-3b"
    assert captured["on_ready"] is None
    assert load_connection() == {
        "host": "cloud.trycloudflare.com",
        "password": "cloud-pw",
        "extra": "keep",
        "mode": "cloud",
        "gpu": "T4",
        "runtime": "runtimes/rt-1",
        "preset": "qwen2.5-3b",
        "transport": "cloudflared",
        "ssh_port": 2223,
    }


def test_up_gpu_uses_env_and_rejects_mixed_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLABRIDGE_GPU", "L4")
    captured: dict[str, Any] = {}

    def fake_provision(gpu: str, *, emit: Any) -> CloudConnection:
        captured["gpu"] = gpu
        return _cloud_result(gpu)

    monkeypatch.setattr(cli, "_provision_cloud_for_up", fake_provision)
    monkeypatch.setattr(
        cli, "run_up", lambda options, emit, on_ready=None: captured.update(options=options)
    )
    result = runner.invoke(cli.app, ["up"])
    assert result.exit_code == 0, _out(result)
    assert captured["gpu"] == "L4"
    assert captured["options"].host == "cloud.trycloudflare.com"

    result2 = runner.invoke(
        cli.app, ["up", "--gpu", "T4", "--host", "abc.trycloudflare.com"]
    )
    assert result2.exit_code == 1
    assert "Use either --gpu or --host/--password" in _out(result2)


def test_up_gpu_reports_missing_google_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failing(gpu: str, *, emit: Any) -> CloudConnection:
        raise ColabridgeError("Google OAuth is not configured. Run 'colabridge auth'.")

    monkeypatch.setattr(cli, "_provision_cloud_for_up", failing)
    result = runner.invoke(cli.app, ["up", "--gpu", "T4"])
    assert result.exit_code == 1
    assert "Error: Google OAuth is not configured" in _out(result)


def test_cloud_client_from_saved_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ColabridgeError, match="Google OAuth is not configured"):
        cli._cloud_client_from_saved_auth()

    save_oauth_client(
        {"client_id": "cid", "client_secret": "secret", "project_id": "proj-9"}
    )
    captured: dict[str, Any] = {}

    def fake_ensure(*, interactive: bool, emit: Any) -> str:
        captured["interactive"] = interactive
        return "token-9"

    monkeypatch.setattr(cli, "ensure_google_auth", fake_ensure)
    client = cli._cloud_client_from_saved_auth()
    assert client.access_token == "token-9"
    assert client.project_id == "proj-9"
    assert captured["interactive"] is False


class FakeCloudApiClient:
    def __init__(
        self,
        *,
        specs: list[RuntimeSpec] | None = None,
        runtimes: list[RuntimeInfo] | None = None,
    ) -> None:
        self.specs = specs or []
        self.runtimes = runtimes or []
        self.deleted: list[str] = []

    def list_runtime_specs(self) -> list[RuntimeSpec]:
        return self.specs

    def list_runtimes(self) -> list[RuntimeInfo]:
        return self.runtimes

    def delete_runtime(self, name: str, *, allow_missing: bool = True) -> None:
        self.deleted.append(name)


def test_auth_status_unconfigured() -> None:
    result = runner.invoke(cli.app, ["auth", "--status"])
    assert result.exit_code == 0, _out(result)
    assert "Google OAuth client: not configured" in result.output
    assert "Google sign-in: not signed in" in result.output


def test_auth_flags_save_client_and_login(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_login(config: Any, *, emit: Any, open_browser: Any) -> dict[str, Any]:
        captured["config"] = config
        captured["emit"] = emit
        captured["open_browser"] = open_browser
        emit("fake sign-in")
        return {"access_token": "tok"}

    monkeypatch.setattr(cli, "login_oauth", fake_login)
    result = runner.invoke(
        cli.app,
        [
            "auth",
            "--client-id",
            "cid",
            "--client-secret",
            "csecret",
            "--project-id",
            "proj-1",
            "--no-browser",
        ],
    )
    assert result.exit_code == 0, _out(result)
    assert "fake sign-in" in result.output
    assert str(oauth_token_path()) in result.output
    assert load_oauth_client() == {
        "client_id": "cid",
        "client_secret": "csecret",
        "project_id": "proj-1",
    }
    assert captured["config"].client_id == "cid"
    assert captured["config"].project_id == "proj-1"
    assert captured["open_browser"]("https://example.test") is False


def test_auth_client_secrets_file_and_env_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    logins: list[Any] = []

    def fake_login(config: Any, *, emit: Any, open_browser: Any) -> dict[str, Any]:
        logins.append(config)
        return {"access_token": "tok"}

    monkeypatch.setattr(cli, "login_oauth", fake_login)
    secrets_file = tmp_path / "client-secrets.json"
    secrets_file.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "file-cid",
                    "client_secret": "file-secret",
                    "project_id": "file-proj",
                }
            }
        ),
        encoding="utf-8",
    )
    result = runner.invoke(
        cli.app, ["auth", "--client-secrets", str(secrets_file), "--no-browser"]
    )
    assert result.exit_code == 0, _out(result)
    assert load_oauth_client() == {
        "client_id": "file-cid",
        "client_secret": "file-secret",
        "project_id": "file-proj",
    }
    assert logins[-1].client_id == "file-cid"

    # Environment overrides are stored when 'auth' runs.
    monkeypatch.setenv("COLABRIDGE_GOOGLE_CLIENT_ID", "env-cid")
    monkeypatch.setenv("COLABRIDGE_GOOGLE_CLIENT_SECRET", "env-secret")
    monkeypatch.setenv("COLABRIDGE_GOOGLE_PROJECT_ID", "env-proj")
    result2 = runner.invoke(cli.app, ["auth", "--no-browser"])
    assert result2.exit_code == 0, _out(result2)
    assert load_oauth_client() == {
        "client_id": "env-cid",
        "client_secret": "env-secret",
        "project_id": "env-proj",
    }
    assert logins[-1].project_id == "env-proj"


def test_auth_missing_setup_non_interactive_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "discover_client_secrets_file", lambda: None)
    result = runner.invoke(cli.app, ["auth"])
    # CliRunner is not a TTY, so missing flags/config must fail with guidance instead of hanging.
    assert result.exit_code == 1
    output = _out(result)
    assert "Missing Google OAuth setup" in output
    assert "client_id, client_secret, project_id" in output
    assert "COLABRIDGE_GOOGLE_CLIENT_ID" in output


def test_login_auto_discovers_and_logout_revokes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    secret_file = tmp_path / "client_secret_demo.json"
    secret_file.write_text(
        json.dumps(
            {
                "installed": {
                    "client_id": "demo-id",
                    "client_secret": "demo-secret",
                    "project_id": "demo-proj",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(cli, "discover_client_secrets_file", lambda: secret_file)
    ensured: list[bool] = []
    monkeypatch.setattr(
        cli,
        "ensure_google_auth",
        lambda **kwargs: (ensured.append(True) or "tok-123"),
    )
    res_login = runner.invoke(cli.app, ["login", "--no-browser"])
    assert res_login.exit_code == 0, _out(res_login)
    assert ensured == [True]
    assert "Auto-imported Google OAuth client" in _out(res_login)
    assert "demo-proj" in _out(res_login)

    revoked: list[tuple[bool, bool]] = []
    monkeypatch.setattr(
        cli,
        "logout_google",
        lambda **kwargs: (
            revoked.append((bool(kwargs.get("revoke")), bool(kwargs.get("clear_client")))) or True
        ),
    )
    res_logout = runner.invoke(cli.app, ["logout", "--all"])
    assert res_logout.exit_code == 0, _out(res_logout)
    assert revoked == [(True, True)]


def test_auth_status_signed_in_logout_and_conflicting_flags(
    tmp_path: Path,
) -> None:
    save_oauth_client(
        {"client_id": "cid", "client_secret": "secret", "project_id": "proj-1"}
    )
    import time

    save_oauth_token(
        {
            "access_token": "tok",
            "refresh_token": "ref",
            "expires_at": int(time.time()) + 3600,
        }
    )
    result = runner.invoke(cli.app, ["auth", "--status"])
    assert result.exit_code == 0, _out(result)
    assert "configured (project proj-1)" in result.output
    assert "signed in (refresh token saved; access token valid)" in result.output

    result2 = runner.invoke(cli.app, ["auth", "--logout"])
    assert result2.exit_code == 0, _out(result2)
    assert "Signed out of Google" in result2.output
    assert load_oauth_token() is None
    assert load_oauth_client() is not None

    result3 = runner.invoke(cli.app, ["auth", "--logout"])
    assert result3.exit_code == 0, _out(result3)
    assert "No saved Google sign-in" in result3.output

    result4 = runner.invoke(cli.app, ["auth", "--status", "--logout"])
    assert result4.exit_code == 1
    assert "Use either --status or --logout" in _out(result4)


def test_cloud_specs_command(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCloudApiClient(
        specs=[
            RuntimeSpec("VARIANT_GPU", "T4", "SHAPE_STANDARD", True),
            RuntimeSpec("VARIANT_GPU", "A100", "SHAPE_HIGHMEM", False),
            RuntimeSpec("VARIANT_CPU", "NONE", "SHAPE_STANDARD", True),
        ]
    )
    monkeypatch.setattr(cli, "_cloud_client_from_saved_auth", lambda: fake)
    result = runner.invoke(cli.app, ["cloud", "specs"])
    assert result.exit_code == 0, _out(result)
    lines = result.output.splitlines()
    t4_line = next(line for line in lines if line.startswith("T4"))
    assert "gpu" in t4_line
    assert "standard" in t4_line
    assert t4_line.rstrip().endswith("yes")
    a100_line = next(line for line in lines if line.startswith("A100"))
    assert "highmem" in a100_line
    assert "False" in a100_line
    assert not a100_line.rstrip().endswith("yes")
    cpu_line = next(line for line in lines if line.startswith("NONE"))
    assert "cpu" in cpu_line
    assert not cpu_line.rstrip().endswith("yes")

    monkeypatch.setattr(cli, "_cloud_client_from_saved_auth", lambda: FakeCloudApiClient())
    empty = runner.invoke(cli.app, ["cloud", "specs"])
    assert empty.exit_code == 0, _out(empty)
    assert "No Colab runtime specs returned." in empty.output


def test_cloud_list_command(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCloudApiClient(
        runtimes=[
            RuntimeInfo(
                "runtimes/rt-1", RuntimeSpec("VARIANT_GPU", "L4", "SHAPE_STANDARD")
            ),
            RuntimeInfo(
                "runtimes/rt-2",
                RuntimeSpec("VARIANT_GPU", "T4", "SHAPE_HIGHMEM"),
            ),
        ]
    )
    monkeypatch.setattr(cli, "_cloud_client_from_saved_auth", lambda: fake)
    result = runner.invoke(cli.app, ["cloud", "list"])
    assert result.exit_code == 0, _out(result)
    assert "runtimes/rt-1" in result.output
    assert "runtimes/rt-2" in result.output
    assert "L4" in result.output
    assert "highmem" in result.output

    monkeypatch.setattr(cli, "_cloud_client_from_saved_auth", lambda: FakeCloudApiClient())
    empty = runner.invoke(cli.app, ["cloud", "list"])
    assert empty.exit_code == 0, _out(empty)
    assert "No Colab runtimes assigned to this account." in empty.output


def test_cloud_list_requires_saved_auth() -> None:
    result = runner.invoke(cli.app, ["cloud", "list"])
    assert result.exit_code == 1
    assert "Google OAuth is not configured" in _out(result)
    assert "colabridge auth" in _out(result)


def test_cloud_delete_command(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCloudApiClient()
    monkeypatch.setattr(cli, "_cloud_client_from_saved_auth", lambda: fake)

    missing = runner.invoke(cli.app, ["cloud", "delete"])
    assert missing.exit_code == 1
    assert "Pass a runtime name" in _out(missing)

    both = runner.invoke(cli.app, ["cloud", "delete", "rt-1", "--all"])
    assert both.exit_code == 1
    assert "either a runtime name or --all" in _out(both)

    result = runner.invoke(cli.app, ["cloud", "delete", "rt-1", "--yes"])
    assert result.exit_code == 0, _out(result)
    assert fake.deleted == ["runtimes/rt-1"]
    assert "Deleted runtimes/rt-1" in result.output

    result2 = runner.invoke(
        cli.app, ["cloud", "delete", "runtimes/rt-2", "--yes"]
    )
    assert result2.exit_code == 0, _out(result2)
    assert fake.deleted[-1] == "runtimes/rt-2"

    declined = runner.invoke(cli.app, ["cloud", "delete", "rt-3"], input="n\n")
    assert declined.exit_code == 0, _out(declined)
    assert "Cancelled." in declined.output
    assert fake.deleted == ["runtimes/rt-1", "runtimes/rt-2"]


def test_cloud_delete_all_command(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeCloudApiClient(
        runtimes=[
            RuntimeInfo("runtimes/a", RuntimeSpec("VARIANT_GPU", "T4", "SHAPE_STANDARD")),
            RuntimeInfo("runtimes/b", RuntimeSpec("VARIANT_GPU", "L4", "SHAPE_STANDARD")),
        ]
    )
    monkeypatch.setattr(cli, "_cloud_client_from_saved_auth", lambda: fake)
    result = runner.invoke(cli.app, ["cloud", "delete", "--all", "--yes"])
    assert result.exit_code == 0, _out(result)
    assert fake.deleted == ["runtimes/a", "runtimes/b"]
    assert "Deleted runtimes/a" in result.output
    assert "Deleted runtimes/b" in result.output

    empty_fake = FakeCloudApiClient()
    monkeypatch.setattr(cli, "_cloud_client_from_saved_auth", lambda: empty_fake)
    empty = runner.invoke(cli.app, ["cloud", "delete", "--all", "--yes"])
    assert empty.exit_code == 0, _out(empty)
    assert "No Colab runtimes to delete." in empty.output
