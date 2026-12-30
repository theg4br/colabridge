"""Constants, presets and configuration directory helpers."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from .errors import ColabridgeError

APP_NAME = "colabridge"

DEFAULT_REMOTE_DIR = "/content/colabridge"
DEFAULT_REMOTE_PORT = 8000
DEFAULT_LOCAL_PORT = 18742
DEFAULT_SSH_PORT = 2223
DEFAULT_SSH_USER = "root"
DEFAULT_MAX_MODEL_LEN = 4096
DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
DEFAULT_STARTUP_TIMEOUT = 1200.0
API_KEY_PREFIX = "sk-colabridge-"


@dataclass(frozen=True)
class Preset:
    """A curated model configuration for a Colab GPU tier."""

    name: str
    model: str
    max_model_len: int
    gpu: str
    notes: str
    vram_gb: int = 12


PRESETS: dict[str, Preset] = {
    "smollm2-1.7b": Preset(
        name="smollm2-1.7b",
        model="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        max_model_len=4096,
        gpu="T4 16GB",
        notes="Smallest option, fast to download and start",
        vram_gb=5,
    ),
    "qwen2.5-1.5b": Preset(
        name="qwen2.5-1.5b",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Fast general chat model",
        vram_gb=6,
    ),
    "qwen2.5-3b": Preset(
        name="qwen2.5-3b",
        model="Qwen/Qwen2.5-3B-Instruct",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Recommended default for free Colab T4",
        vram_gb=9,
    ),
    "deepseek-r1-1.5b": Preset(
        name="deepseek-r1-1.5b",
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Small reasoning model",
        vram_gb=6,
    ),
    "qwen2.5-7b": Preset(
        name="qwen2.5-7b",
        model="Qwen/Qwen2.5-7B-Instruct",
        max_model_len=8192,
        gpu="L4 24GB / A100",
        notes="Needs at least 24GB VRAM (Colab Pro)",
        vram_gb=20,
    ),
}


def preset_fits_gpu(preset: Preset, available_vram_gb: float = 15.0) -> bool:
    """Return True when ``preset`` fits comfortably inside ``available_vram_gb``."""
    return preset.vram_gb <= available_vram_gb
DEFAULT_PRESET = "qwen2.5-3b"


def generate_api_key() -> str:
    """Generate a random API key for the vLLM server."""
    return API_KEY_PREFIX + secrets.token_urlsafe(24)


def resolve_model(model: str | None, preset: str | None) -> tuple[str, Preset | None]:
    """Resolve ``--model`` / ``--preset`` into a model ID and optional preset."""
    if model and preset:
        raise ColabridgeError("Use either --model or --preset, not both.")
    if preset:
        selected = PRESETS.get(preset)
        if selected is None:
            available = ", ".join(sorted(PRESETS))
            raise ColabridgeError(
                f"Unknown preset {preset!r}. Available presets: {available}"
            )
        return selected.model, selected
    if model:
        return model, None
    selected = PRESETS[DEFAULT_PRESET]
    return selected.model, selected


def _xdg_dir(env_var: str, fallback: str) -> Path:
    value = os.environ.get(env_var)
    if value:
        return Path(value).expanduser() / APP_NAME
    return Path.home() / fallback / APP_NAME


def get_config_dir() -> Path:
    """Directory holding session state (override: ``COLABRIDGE_CONFIG_DIR``)."""
    override = os.environ.get("COLABRIDGE_CONFIG_DIR")
    if override:
        return Path(override).expanduser()
    return _xdg_dir("XDG_CONFIG_HOME", ".config")


def get_data_dir() -> Path:
    """Directory holding managed binaries (override: ``COLABRIDGE_DATA_DIR``)."""
    override = os.environ.get("COLABRIDGE_DATA_DIR")
    if override:
        return Path(override).expanduser()
    return _xdg_dir("XDG_DATA_HOME", ".local/share")
