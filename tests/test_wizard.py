from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any

import pytest

from colabridge.auth.google_auth import load_oauth_client_config, save_oauth_client_config
from colabridge.cloud.colab_cloud import CloudConnection, RuntimeInfo, RuntimeSpec
from colabridge.cloud.connection import ParsedConnection
from colabridge.core.config import PRESETS
from colabridge.core.errors import ColabridgeError
from colabridge.core.state import load_connection, save_connection
from colabridge.ui import wizard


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


class FakePrompter:
    def __init__(
        self,
        *,
        texts: list[str] | None = None,
        selects: list[str] | None = None,
        confirms: list[bool] | None = None,
    ) -> None:
        self.texts = deque(texts or [])
        self.selects = deque(selects or [])
        self.confirms = deque(confirms or [])
        self.text_calls: list[tuple[str, str, bool]] = []
        self.select_calls: list[tuple[str, list[tuple[str, str]], str | None]] = []
        self.confirm_calls: list[tuple[str, bool]] = []

    def text(self, message: str, *, default: str = "", password: bool = False) -> str:
        self.text_calls.append((message, default, password))
        if self.texts:
            return self.texts.popleft()
        return default

    def select(
        self,
        message: str,
        choices: list[tuple[str, str]],
        *,
        default: str | None = None,
    ) -> str:
        self.select_calls.append((message, choices, default))
        if self.selects:
            return self.selects.popleft()
        return default or choices[0][0]

    def confirm(self, message: str, *, default: bool = True) -> bool:
        self.confirm_calls.append((message, default))
        if self.confirms:
            return self.confirms.popleft()
        return default


def _json_connection(host: str = "abc.trycloudflare.com", password: str = "pw") -> str:
    return json.dumps({"host": host, "user": "root", "password": password, "ssh_port": 2222})


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def __call__(self, options: Any, *, emit: Any, on_ready: Any) -> None:
        self.calls.append({"options": options, "emit": emit, "on_ready": on_ready})
        if on_ready is not None:
            on_ready(
                {
                    "base_url": "http://127.0.0.1:8000/v1",
                    "api_key": options.api_key or "generated",
                    "model": options.model or PRESETS[options.preset].model,
                    "served_model_name": options.served_model_name,
                }
            )


def test_run_wizard_quick_chat_paste_json() -> None:
    prompter = FakePrompter(
        texts=[_json_connection()],
        selects=["manual", "preset:qwen2.5-1.5b", "chat"],
        confirms=[True],
    )
    runner = FakeRunner()
    chats: list[dict[str, Any]] = []
    lines: list[str] = []

    wizard.run_wizard(
        prompter=prompter,
        emit=lines.append,
        run_up_fn=runner,
        chat_launcher=chats.append,
    )

    assert len(runner.calls) == 1
    call = runner.calls[0]
    options = call["options"]
    assert options.host == "abc.trycloudflare.com"
    assert options.password == "pw"
    assert options.model is None
    assert options.preset == "qwen2.5-1.5b"
    assert options.max_model_len == 8192
    assert options.gpu_memory_utilization == 0.9
    assert call["on_ready"] is not None
    assert chats == [
        {
            "base_url": "http://127.0.0.1:8000/v1",
            "api_key": "generated",
            "model": PRESETS["qwen2.5-1.5b"].model,
            "served_model_name": None,
        }
    ]
    output = "\n".join(lines)
    assert "abc.trycloudflare.com" in output
    assert PRESETS["qwen2.5-1.5b"].model in output
    assert "chat in this terminal" in output
    assert load_connection() == {
        "host": "abc.trycloudflare.com",
        "password": "pw",
        "preset": "qwen2.5-1.5b",
    }
    assert prompter.select_calls[0][0] == "How should colabridge connect to Colab?"
    assert prompter.select_calls[0][2] == "cloud"
    model_default = prompter.select_calls[1][2]
    assert model_default == "preset:qwen2.5-3b"


def test_run_wizard_reuses_saved_connection_and_server_mode() -> None:
    save_connection(
        {
            "host": "saved.trycloudflare.com",
            "password": "saved-pw",
            "preset": "qwen2.5-1.5b",
        }
    )
    prompter = FakePrompter(
        selects=["saved", "preset:qwen2.5-1.5b", "server"],
        confirms=[True],
    )
    runner = FakeRunner()
    chats: list[dict[str, Any]] = []

    wizard.run_wizard(
        prompter=prompter,
        emit=lambda line: None,
        run_up_fn=runner,
        chat_launcher=chats.append,
    )

    connection_choices = [value for value, _ in prompter.select_calls[0][1]]
    assert connection_choices == ["cloud", "saved", "manual"]
    assert prompter.select_calls[0][2] == "cloud"
    assert prompter.select_calls[1][2] == "preset:qwen2.5-1.5b"
    call = runner.calls[0]
    assert call["options"].host == "saved.trycloudflare.com"
    assert call["options"].password == "saved-pw"
    assert call["on_ready"] is None
    assert chats == []


def test_run_wizard_explicit_credentials_and_forced_preset_custom_runtime() -> None:
    monkeypatch_env = {"COLABRIDGE_API_KEY": "env-key", "HF_TOKEN": "env-hf"}
    import os

    for key, value in monkeypatch_env.items():
        os.environ[key] = value
    try:
        prompter = FakePrompter(
            texts=["2048", "0.75", "float16", "--enforce-eager --max-num-seqs=4"],
            selects=["custom"],
            confirms=[True, True],
        )
        runner = FakeRunner()
        lines: list[str] = []
        wizard.run_wizard(
            host="https://abc.trycloudflare.com",
            password="pw",
            preset="qwen2.5-3b",
            prompter=prompter,
            emit=lines.append,
            run_up_fn=runner,
            chat_launcher=lambda session: None,
        )
    finally:
        for key in monkeypatch_env:
            os.environ.pop(key, None)

    assert [call[0] for call in prompter.text_calls] == [
        "Max context length (tokens):",
        "GPU memory utilization (0-1):",
        "Dtype (leave blank for vLLM default, e.g. float16, bfloat16):",
        "Extra vLLM arguments (optional, e.g. --enforce-eager):",
    ]
    assert prompter.select_calls[0][0] == "Choose a runtime:"
    options = runner.calls[0]["options"]
    assert options.host == "abc.trycloudflare.com"
    assert options.preset == "qwen2.5-3b"
    assert options.model is None
    assert options.api_key == "env-key"
    assert options.hf_token == "env-hf"
    assert options.max_model_len == 2048
    assert options.gpu_memory_utilization == 0.75
    assert options.dtype == "float16"
    assert options.extra_args == ("--enforce-eager", "--max-num-seqs=4")
    assert options.stop_on_exit is True


def test_run_wizard_custom_model_flow() -> None:
    prompter = FakePrompter(
        texts=[_json_connection(), "org/custom-model", "4096", "hf-token-123"],
        selects=["manual", "custom", "chat"],
        confirms=[True],
    )
    runner = FakeRunner()
    chats: list[dict[str, Any]] = []
    wizard.run_wizard(
        prompter=prompter,
        emit=lambda line: None,
        run_up_fn=runner,
        chat_launcher=chats.append,
    )
    options = runner.calls[0]["options"]
    assert options.model == "org/custom-model"
    assert options.preset is None
    assert options.max_model_len == 4096
    assert options.hf_token == "hf-token-123"
    assert load_connection() == {
        "host": "abc.trycloudflare.com",
        "password": "pw",
        "model": "org/custom-model",
    }
    assert chats[0]["model"] == "org/custom-model"


def test_run_wizard_custom_model_skips_token_prompt_when_env_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "env-token")
    prompter = FakePrompter(
        texts=[_json_connection(), "org/model", "2048"],
        selects=["manual", "custom", "server"],
        confirms=[True],
    )
    runner = FakeRunner()
    wizard.run_wizard(
        prompter=prompter,
        emit=lambda line: None,
        run_up_fn=runner,
        chat_launcher=lambda session: None,
    )
    assert runner.calls[0]["options"].hf_token == "env-token"
    assert [call[0] for call in prompter.text_calls] == [
        "Paste the Connection JSON or 'colabridge up ...' line from Colab "
        "(leave blank to enter host/password):",
        "HuggingFace model ID:",
        "Max context length (tokens):",
    ]


def test_run_wizard_manual_host_and_password_when_paste_blank() -> None:
    prompter = FakePrompter(
        texts=["", "https://manual.trycloudflare.com", "manual-pw"],
        selects=["manual", "preset:smollm2-1.7b", "server"],
        confirms=[True],
    )
    runner = FakeRunner()
    wizard.run_wizard(
        prompter=prompter,
        emit=lambda line: None,
        run_up_fn=runner,
        chat_launcher=lambda session: None,
    )
    options = runner.calls[0]["options"]
    assert options.host == "manual.trycloudflare.com"
    assert options.password == "manual-pw"
    assert options.preset == "smollm2-1.7b"
    assert prompter.text_calls[-1][2] is True


def test_run_wizard_reprompts_invalid_paste_and_values() -> None:
    prompter = FakePrompter(
        texts=[
            "not a connection",
            _json_connection(),
            "abc",
            "1024",
            "2",
            "0.5",
            "",
            "unterminated '",
            "--enforce-eager",
        ],
        selects=["manual", "preset:qwen2.5-3b", "custom"],
        confirms=[False, True],
    )
    runner = FakeRunner()
    lines: list[str] = []
    wizard.run_wizard(
        prompter=prompter,
        emit=lines.append,
        run_up_fn=runner,
        chat_launcher=lambda session: None,
    )
    output = "\n".join(lines)
    assert "Paste the Connection JSON" in output
    assert "Max context length must be a whole number" in output
    assert "GPU memory utilization must be between 0 and 1" in output
    assert "Could not parse extra vLLM arguments" in output
    options = runner.calls[0]["options"]
    assert options.max_model_len == 1024
    assert options.gpu_memory_utilization == 0.5
    assert options.extra_args == ("--enforce-eager",)
    assert options.dtype is None


def test_run_wizard_reprompts_host_and_password_when_blank() -> None:
    prompter = FakePrompter(
        texts=["", "", "abc.trycloudflare.com", "", "pw"],
        selects=["manual", "preset:qwen2.5-3b", "server"],
        confirms=[True],
    )
    runner = FakeRunner()
    lines: list[str] = []
    wizard.run_wizard(
        prompter=prompter,
        emit=lines.append,
        run_up_fn=runner,
        chat_launcher=lambda session: None,
    )
    output = "\n".join(lines)
    assert "Host cannot be empty." in output
    assert "Password cannot be empty." in output
    assert runner.calls[0]["options"].host == "abc.trycloudflare.com"
    assert runner.calls[0]["options"].password == "pw"


def test_run_wizard_loops_when_confirmation_declined() -> None:
    prompter = FakePrompter(
        texts=[_json_connection()],
        selects=[
            "manual",
            "preset:qwen2.5-1.5b",
            "chat",
            "preset:smollm2-1.7b",
            "chat",
        ],
        confirms=[False, True],
    )
    runner = FakeRunner()
    wizard.run_wizard(
        prompter=prompter,
        emit=lambda line: None,
        run_up_fn=runner,
        chat_launcher=lambda session: None,
    )
    assert runner.calls[0]["options"].preset == "smollm2-1.7b"
    assert load_connection()["preset"] == "smollm2-1.7b"
    assert len(prompter.select_calls) == 5


def test_run_wizard_parses_pasted_up_command_overrides() -> None:
    command = (
        "colabridge up --host abc.trycloudflare.com --password pw "
        "--preset deepseek-r1-1.5b --local-port 9100 --remote-port 8100"
    )
    prompter = FakePrompter(
        texts=[command],
        selects=["manual", "preset:qwen2.5-3b", "server"],
        confirms=[True],
    )
    runner = FakeRunner()
    wizard.run_wizard(
        prompter=prompter,
        emit=lambda line: None,
        run_up_fn=runner,
        chat_launcher=lambda session: None,
    )
    options = runner.calls[0]["options"]
    assert options.local_port == 9100
    assert options.remote_port == 8100
    # The user's explicit model selection wins over the preset in the pasted command.
    assert options.preset == "qwen2.5-3b"


def test_run_wizard_rejects_model_and_preset_together() -> None:
    prompter = FakePrompter()
    with pytest.raises(ColabridgeError, match="either --model or --preset"):
        wizard.run_wizard(
            host="abc.trycloudflare.com",
            password="pw",
            model="org/model",
            preset="qwen2.5-3b",
            prompter=prompter,
            emit=lambda line: None,
            run_up_fn=FakeRunner(),
            chat_launcher=lambda session: None,
        )


def test_run_wizard_requires_tty_when_using_real_prompter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class NotATty:
        def isatty(self) -> bool:
            return False

    monkeypatch.setattr(wizard.sys, "stdin", NotATty())
    monkeypatch.setattr(wizard.sys, "stdout", NotATty())
    with pytest.raises(ColabridgeError, match="needs a terminal"):
        wizard.run_wizard(
            host="abc.trycloudflare.com",
            password="pw",
            emit=lambda line: None,
            run_up_fn=FakeRunner(),
        )


def test_questionary_prompter_delegates_and_handles_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import questionary

    calls: dict[str, Any] = {}

    class FakeQuestion:
        def __init__(self, answer: Any) -> None:
            self.answer = answer

        def ask(self) -> Any:
            return self.answer

    def fake_text(message: str, default: str = "", style: Any = None) -> FakeQuestion:
        calls["text"] = (message, default)
        return FakeQuestion("value")

    def fake_password(message: str, default: str = "", style: Any = None) -> FakeQuestion:
        calls["password"] = (message, default)
        return FakeQuestion("secret")

    def fake_select(
        message: str, choices: Any, default: Any = None, style: Any = None
    ) -> FakeQuestion:
        calls["select"] = (message, default, [(c.value, c.title) for c in choices])
        return FakeQuestion("preset:qwen2.5-3b")

    def fake_confirm(message: str, default: bool = True, style: Any = None) -> FakeQuestion:
        calls["confirm"] = (message, default)
        return FakeQuestion(True)

    monkeypatch.setattr(questionary, "text", fake_text)
    monkeypatch.setattr(questionary, "password", fake_password)
    monkeypatch.setattr(questionary, "select", fake_select)
    monkeypatch.setattr(questionary, "confirm", fake_confirm)

    prompter = wizard.QuestionaryPrompter()
    assert prompter.text("Question", default="d") == "value"
    assert calls["text"] == ("Question", "d")
    assert prompter.text("Password", password=True) == "secret"
    assert calls["password"] == ("Password", "")
    assert (
        prompter.select("Pick", [("a", "A"), ("b", "B")], default="b") == "preset:qwen2.5-3b"
    )
    assert calls["select"] == ("Pick", "b", [("a", "A"), ("b", "B")])
    assert prompter.confirm("Ok?", default=False) is True
    assert calls["confirm"] == ("Ok?", False)

    monkeypatch.setattr(questionary, "text", lambda *a, **k: FakeQuestion(None))
    with pytest.raises(KeyboardInterrupt):
        prompter.text("Cancel")
    monkeypatch.setattr(questionary, "select", lambda *a, **k: FakeQuestion(None))
    with pytest.raises(KeyboardInterrupt):
        prompter.select("Cancel", [("a", "A")])
    monkeypatch.setattr(questionary, "confirm", lambda *a, **k: FakeQuestion(None))
    with pytest.raises(KeyboardInterrupt):
        prompter.confirm("Cancel")


class FakeCloudClient:
    instances: list["FakeCloudClient"] = []

    def __init__(self, access_token: str, project_id: str) -> None:
        self.access_token = access_token
        self.project_id = project_id
        self.specs = [
            RuntimeSpec("VARIANT_CPU", "NONE", "SHAPE_STANDARD", True),
            RuntimeSpec("VARIANT_GPU", "T4", "SHAPE_STANDARD", True),
            RuntimeSpec("VARIANT_GPU", "L4", "SHAPE_STANDARD", True),
        ]
        FakeCloudClient.instances.append(self)

    def list_runtime_specs(self) -> list[RuntimeSpec]:
        return self.specs


def _patch_cloud(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    FakeCloudClient.instances.clear()
    captured: dict[str, Any] = {}
    monkeypatch.setattr(wizard, "ColabCloudClient", FakeCloudClient)
    monkeypatch.setattr(wizard, "ensure_google_auth", lambda **kwargs: "token-123")

    def fake_ensure_cloud_connection(
        client: Any, *, spec: RuntimeSpec, emit: Any
    ) -> CloudConnection:
        captured["client"] = client
        captured["spec"] = spec
        runtime = RuntimeInfo("runtimes/colabridge-test", spec)
        return CloudConnection(
            connection=ParsedConnection(host="cloud.trycloudflare.com", password="cloud-pw"),
            runtime=runtime,
            spec=spec,
        )

    monkeypatch.setattr(wizard, "ensure_cloud_connection", fake_ensure_cloud_connection)
    return captured


def test_run_wizard_cloud_flow_selects_gpu_and_saves_cloud_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_oauth_client_config(
        {"client_id": "cid", "client_secret": "csecret", "project_id": "proj-1"}
    )
    captured = _patch_cloud(monkeypatch)
    prompter = FakePrompter(
        selects=[
            "cloud",
            "VARIANT_GPU|L4|SHAPE_STANDARD",
            "preset:qwen2.5-1.5b",
            "chat",
        ],
        confirms=[True],
    )
    runner = FakeRunner()
    chats: list[dict[str, Any]] = []
    lines: list[str] = []

    wizard.run_wizard(
        prompter=prompter,
        emit=lines.append,
        run_up_fn=runner,
        chat_launcher=chats.append,
    )

    assert captured["client"].access_token == "token-123"
    assert captured["client"].project_id == "proj-1"
    assert captured["spec"].accelerator == "L4"
    assert prompter.select_calls[1][0] == "Choose a Colab GPU:"
    assert prompter.select_calls[1][2] == "VARIANT_GPU|T4|SHAPE_STANDARD"
    options = runner.calls[0]["options"]
    assert options.host == "cloud.trycloudflare.com"
    assert options.password == "cloud-pw"
    assert options.preset == "qwen2.5-1.5b"
    assert len(chats) == 1
    assert "cloud L4" in "\n".join(lines)
    assert load_connection() == {
        "host": "cloud.trycloudflare.com",
        "password": "cloud-pw",
        "mode": "cloud",
        "gpu": "L4",
        "runtime": "runtimes/colabridge-test",
        "preset": "qwen2.5-1.5b",
        "transport": "cloudflared",
        "ssh_port": 2223,
    }


def test_run_wizard_gpu_flag_prompts_for_oauth_setup_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _patch_cloud(monkeypatch)
    prompter = FakePrompter(
        texts=["client-id", "client-secret", "project-9"],
        selects=["preset:smollm2-1.7b", "chat"],
        confirms=[True],
    )
    runner = FakeRunner()

    wizard.run_wizard(
        gpu="L4",
        prompter=prompter,
        emit=lambda line: None,
        run_up_fn=runner,
        chat_launcher=lambda session: None,
    )

    assert [call[0] for call in prompter.text_calls] == [
        "Google OAuth client ID:",
        "Google OAuth client secret:",
        "Google Cloud project ID (with the Colab API enabled):",
    ]
    config = load_oauth_client_config()
    assert config is not None
    assert config.client_id == "client-id"
    assert config.client_secret == "client-secret"
    assert config.project_id == "project-9"
    assert captured["client"].project_id == "project-9"
    assert captured["spec"].accelerator == "L4"
    assert runner.calls[0]["options"].host == "cloud.trycloudflare.com"
    assert load_connection()["gpu"] == "L4"
    # No connection-method prompt or GPU picker when --gpu forces the accelerator.
    assert [call[0] for call in prompter.select_calls] == [
        "Choose a model:",
        "Choose a runtime:",
    ]


def test_run_wizard_oauth_client_uses_env_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("COLABRIDGE_GOOGLE_CLIENT_ID", "env-cid")
    monkeypatch.setenv("COLABRIDGE_GOOGLE_CLIENT_SECRET", "env-secret")
    monkeypatch.setenv("COLABRIDGE_GOOGLE_PROJECT_ID", "env-proj")
    captured = _patch_cloud(monkeypatch)
    prompter = FakePrompter(
        selects=["preset:qwen2.5-3b", "server"],
        confirms=[True],
    )
    wizard.run_wizard(
        gpu="T4",
        prompter=prompter,
        emit=lambda line: None,
        run_up_fn=FakeRunner(),
        chat_launcher=lambda session: None,
    )
    assert prompter.text_calls == []
    assert captured["client"].project_id == "env-proj"
    assert captured["spec"].accelerator == "T4"


def test_run_wizard_rejects_gpu_with_manual_credentials() -> None:
    with pytest.raises(ColabridgeError, match="either --gpu or --host/--password"):
        wizard.run_wizard(
            host="abc.trycloudflare.com",
            password="pw",
            gpu="T4",
            prompter=FakePrompter(),
            emit=lambda line: None,
            run_up_fn=FakeRunner(),
            chat_launcher=lambda session: None,
        )
