"""Parse Colab connection details pasted from the notebook or CLI."""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass, replace

from ..core.errors import ColabridgeError
from ..tunnel.cloudflared import normalize_tunnel_host


@dataclass(frozen=True)
class ParsedConnection:
    """Connection details and optional overrides extracted from user input."""

    host: str
    password: str
    model: str | None = None
    preset: str | None = None
    api_key: str | None = None
    local_port: int | None = None
    remote_port: int | None = None
    max_model_len: int | None = None
    gpu_memory_utilization: float | None = None
    dtype: str | None = None
    extra_args: tuple[str, ...] = ()
    hf_token: str | None = None
    served_model_name: str | None = None
    stop_on_exit: bool = False
    restart: bool = False
    upgrade_vllm: bool = False
    ssh_port: int | None = None
    transport: str | None = None


_VALUE_FLAGS = {
    "--host": "host",
    "--password": "password",
    "--model": "model",
    "--preset": "preset",
    "--api-key": "api_key",
    "--local-port": "local_port",
    "--remote-port": "remote_port",
    "--max-model-len": "max_model_len",
    "--gpu-memory-utilization": "gpu_memory_utilization",
    "--dtype": "dtype",
    "--hf-token": "hf_token",
    "--served-model-name": "served_model_name",
    "--ssh-port": "ssh_port",
    "--transport": "transport",
}
_BOOL_FLAGS = {
    "--stop-on-exit": "stop_on_exit",
    "--restart": "restart",
    "--upgrade-vllm": "upgrade_vllm",
}
def _from_mapping(data: dict[str, object]) -> ParsedConnection:
    host_value = data.get("host")
    password_value = data.get("password")
    if not isinstance(host_value, str) or not host_value.strip():
        raise ColabridgeError("Connection JSON is missing a valid 'host'.")
    if not isinstance(password_value, str) or not password_value:
        raise ColabridgeError("Connection JSON is missing a valid 'password'.")
    model = data.get("model")
    preset = data.get("preset")
    api_key = data.get("api_key")
    dtype = data.get("dtype")
    hf_token = data.get("hf_token")
    served = data.get("served_model_name")
    return ParsedConnection(
        host=normalize_tunnel_host(host_value),
        password=password_value,
        model=model if isinstance(model, str) and model else None,
        preset=preset if isinstance(preset, str) and preset else None,
        api_key=api_key if isinstance(api_key, str) and api_key else None,
        local_port=_optional_int(data.get("local_port"), "local_port"),
        remote_port=_optional_int(data.get("remote_port"), "remote_port"),
        max_model_len=_optional_int(data.get("max_model_len"), "max_model_len"),
        gpu_memory_utilization=_optional_float(
            data.get("gpu_memory_utilization"), "gpu_memory_utilization"
        ),
        dtype=dtype if isinstance(dtype, str) and dtype else None,
        hf_token=hf_token if isinstance(hf_token, str) and hf_token else None,
        served_model_name=served if isinstance(served, str) and served else None,
        stop_on_exit=bool(data.get("stop_on_exit", False)),
        restart=bool(data.get("restart", False)),
        upgrade_vllm=bool(data.get("upgrade_vllm", False)),
        ssh_port=_optional_int(data.get("ssh_port"), "ssh_port"),
        transport=(
            str(data["transport"]).strip().lower()
            if isinstance(data.get("transport"), str) and str(data["transport"]).strip()
            else None
        ),
    )


def _optional_int(value: object, name: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ColabridgeError(f"Invalid value for {name}: {value!r}")
    try:
        return int(str(value))
    except (TypeError, ValueError) as exc:
        raise ColabridgeError(f"Invalid value for {name}: {value!r}") from exc


def _optional_float(value: object, name: str) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ColabridgeError(f"Invalid value for {name}: {value!r}")
    try:
        return float(str(value))
    except (TypeError, ValueError) as exc:
        raise ColabridgeError(f"Invalid value for {name}: {value!r}") from exc


def _try_json(text: str) -> ParsedConnection | None:
    start = text.find("{")
    if start == -1:
        return None
    try:
        payload, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return _from_mapping(payload)


def _parse_command(text: str) -> ParsedConnection:
    try:
        tokens = shlex.split(text)
    except ValueError as exc:
        raise ColabridgeError(f"Could not parse connection command: {exc}") from exc

    values: dict[str, object] = {}
    extra_args: list[str] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        index += 1
        if not token.startswith("--"):
            continue
        name, has_inline, inline_value = token.partition("=")
        if name == "--vllm-arg":
            if has_inline:
                extra_args.append(inline_value)
            elif index < len(tokens):
                extra_args.append(tokens[index])
                index += 1
            else:
                raise ColabridgeError("--vllm-arg requires a value.")
            continue
        if name in _BOOL_FLAGS:
            values[_BOOL_FLAGS[name]] = True
            continue
        if name in _VALUE_FLAGS:
            if has_inline:
                value = inline_value
            elif index < len(tokens):
                value = tokens[index]
                index += 1
            else:
                raise ColabridgeError(f"{name} requires a value.")
            values[_VALUE_FLAGS[name]] = value
            continue
        # Ignore unknown colabridge flags (e.g. --chat) in pasted commands.

    host_value = values.get("host")
    password_value = values.get("password")
    if not isinstance(host_value, str) or not host_value.strip():
        raise ColabridgeError(
            "Could not find --host in the pasted command. Paste the full Connection JSON "
            "or a 'colabridge up --host ... --password ...' command."
        )
    if not isinstance(password_value, str) or not password_value:
        raise ColabridgeError(
            "Could not find --password in the pasted command. Paste the full Connection "
            "JSON or a 'colabridge up --host ... --password ...' command."
        )

    data: dict[str, object] = {
        "host": host_value,
        "password": password_value,
        "model": values.get("model"),
        "preset": values.get("preset"),
        "api_key": values.get("api_key"),
        "dtype": values.get("dtype"),
        "hf_token": values.get("hf_token"),
        "served_model_name": values.get("served_model_name"),
        "local_port": values.get("local_port"),
        "remote_port": values.get("remote_port"),
        "max_model_len": values.get("max_model_len"),
        "gpu_memory_utilization": values.get("gpu_memory_utilization"),
        "stop_on_exit": values.get("stop_on_exit", False),
        "restart": values.get("restart", False),
        "upgrade_vllm": values.get("upgrade_vllm", False),
        "ssh_port": values.get("ssh_port"),
        "transport": values.get("transport"),
    }
    parsed = _from_mapping(data)
    if extra_args:
        parsed = replace(parsed, extra_args=tuple(extra_args))
    return parsed


def parse_connection_text(text: str) -> ParsedConnection:
    """Parse a pasted Connection JSON blob or ``colabridge up ...`` command."""
    stripped = (text or "").strip()
    if not stripped:
        raise ColabridgeError("No connection details were provided.")
    if stripped.startswith("{"):
        parsed = _try_json(stripped)
        if parsed is None:
            raise ColabridgeError(
                "Could not parse the pasted Connection JSON. Copy the whole JSON block "
                "from the Colab notebook and try again."
            )
        return parsed
    if "{" in stripped:
        parsed = _try_json(stripped)
        if parsed is not None:
            return parsed
    if "--host" in stripped or stripped.startswith("colabridge"):
        return _parse_command(stripped)
    raise ColabridgeError(
        "Paste the Connection JSON block or the 'colabridge up ...' command printed by "
        "the Colab notebook."
    )
