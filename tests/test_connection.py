from __future__ import annotations

import json

import pytest

from colabridge.cloud.connection import parse_connection_text
from colabridge.core.errors import ColabridgeError


def test_parse_connection_json() -> None:
    text = json.dumps(
        {
            "host": "https://brave-tiger.trycloudflare.com",
            "user": "root",
            "password": "secret-pw",
            "ssh_port": 2222,
        },
        indent=2,
    )
    parsed = parse_connection_text(text)
    assert parsed.host == "brave-tiger.trycloudflare.com"
    assert parsed.password == "secret-pw"
    assert parsed.model is None
    assert parsed.preset is None


def test_parse_connection_json_embedded_in_notebook_output() -> None:
    text = """
Colabridge SSH tunnel is ready.

Connection JSON:
{
  "host": "early-bird.trycloudflare.com",
  "user": "root",
  "password": "pw-123",
  "ssh_port": 2222
}

Run this on your local machine:
colabridge up --host early-bird.trycloudflare.com --password pw-123 --preset qwen2.5-3b
"""
    parsed = parse_connection_text(text)
    assert parsed.host == "early-bird.trycloudflare.com"
    assert parsed.password == "pw-123"


def test_parse_connection_json_with_overrides() -> None:
    parsed = parse_connection_text(
        json.dumps(
            {
                "host": "abc.trycloudflare.com",
                "password": "pw",
                "model": "org/model",
                "api_key": "key",
                "local_port": 9000,
                "remote_port": 9001,
                "max_model_len": "2048",
                "gpu_memory_utilization": "0.75",
                "dtype": "float16",
                "hf_token": "hf-x",
                "served_model_name": "chat",
                "stop_on_exit": True,
            }
        )
    )
    assert parsed.model == "org/model"
    assert parsed.api_key == "key"
    assert parsed.local_port == 9000
    assert parsed.remote_port == 9001
    assert parsed.max_model_len == 2048
    assert parsed.gpu_memory_utilization == 0.75
    assert parsed.dtype == "float16"
    assert parsed.hf_token == "hf-x"
    assert parsed.served_model_name == "chat"
    assert parsed.stop_on_exit is True


def test_parse_connection_up_command() -> None:
    parsed = parse_connection_text(
        "colabridge up --host https://abc.trycloudflare.com --password 'p w' "
        "--preset qwen2.5-1.5b --local-port 9000 --remote-port 9001 "
        "--max-model-len 2048 --gpu-memory-utilization 0.8 --dtype float16 "
        "--vllm-arg --enforce-eager --vllm-arg=--max-num-seqs=4 --restart "
        "--upgrade-vllm --stop-on-exit --chat"
    )
    assert parsed.host == "abc.trycloudflare.com"
    assert parsed.password == "p w"
    assert parsed.preset == "qwen2.5-1.5b"
    assert parsed.local_port == 9000
    assert parsed.remote_port == 9001
    assert parsed.max_model_len == 2048
    assert parsed.gpu_memory_utilization == 0.8
    assert parsed.dtype == "float16"
    assert parsed.extra_args == ("--enforce-eager", "--max-num-seqs=4")
    assert parsed.restart is True
    assert parsed.upgrade_vllm is True
    assert parsed.stop_on_exit is True


def test_parse_connection_command_inline_values() -> None:
    parsed = parse_connection_text(
        "colabridge up --host=abc.trycloudflare.com --password=pw --model=org/model "
        "--api-key=key --served-model-name=chat --hf-token=hf-x"
    )
    assert parsed.host == "abc.trycloudflare.com"
    assert parsed.password == "pw"
    assert parsed.model == "org/model"
    assert parsed.api_key == "key"
    assert parsed.served_model_name == "chat"
    assert parsed.hf_token == "hf-x"


def test_parse_connection_command_missing_values_raise() -> None:
    with pytest.raises(ColabridgeError, match="--password"):
        parse_connection_text("colabridge up --host abc.trycloudflare.com")
    with pytest.raises(ColabridgeError, match="requires a value"):
        parse_connection_text("colabridge up --host abc.trycloudflare.com --password")
    with pytest.raises(ColabridgeError, match="--vllm-arg requires a value"):
        parse_connection_text(
            "colabridge up --host abc.trycloudflare.com --password pw --vllm-arg"
        )


def test_parse_connection_invalid_inputs() -> None:
    with pytest.raises(ColabridgeError, match="No connection details"):
        parse_connection_text("   ")
    with pytest.raises(ColabridgeError, match="Could not parse"):
        parse_connection_text("{not json")
    with pytest.raises(ColabridgeError, match="Paste the Connection JSON"):
        parse_connection_text("just some text")
    with pytest.raises(ColabridgeError, match="missing a valid 'host'"):
        parse_connection_text(json.dumps({"password": "pw"}))
    with pytest.raises(ColabridgeError, match="missing a valid 'password'"):
        parse_connection_text(json.dumps({"host": "abc.trycloudflare.com"}))
    with pytest.raises(ColabridgeError, match="Invalid tunnel host"):
        parse_connection_text(
            json.dumps({"host": "bad host", "password": "pw"})
        )
    with pytest.raises(ColabridgeError, match="Invalid value for local_port"):
        parse_connection_text(
            json.dumps(
                {"host": "abc.trycloudflare.com", "password": "pw", "local_port": "x"}
            )
        )
    with pytest.raises(ColabridgeError, match="Invalid value for gpu_memory_utilization"):
        parse_connection_text(
            json.dumps(
                {
                    "host": "abc.trycloudflare.com",
                    "password": "pw",
                    "gpu_memory_utilization": "nope",
                }
            )
        )
    with pytest.raises(ColabridgeError, match="Could not parse connection command"):
        parse_connection_text("colabridge up --host abc --password 'unterminated")
