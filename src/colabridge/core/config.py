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
DEFAULT_OLLAMA_PORT = 11434
DEFAULT_LOCAL_PORT = 18742
DEFAULT_SSH_PORT = 2223
DEFAULT_SSH_USER = "root"
DEFAULT_MAX_MODEL_LEN = 4096
DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
DEFAULT_STARTUP_TIMEOUT = 1200.0
DEFAULT_BACKEND = "ollama"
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
    ollama_model: str = ""
    category: str = "General"


PRESETS: dict[str, Preset] = {
    # --- 1. Uncensored · Security & Coding (Free T4 16GB via Ollama Q4) ---
    "qwen2.5-coder-7b-ab": Preset(
        name="qwen2.5-coder-7b-ab",
        model="huihui-ai/Qwen2.5-Coder-7B-Instruct-abliterated",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Fast uncensored coder/security (~42t/s)",
        vram_gb=5,
        ollama_model="huihui_ai/qwen2.5-coder-abliterate:7b",
        category="Security",
    ),
    "qwen2.5-coder-14b-ab": Preset(
        name="qwen2.5-coder-14b-ab",
        model="huihui-ai/Qwen2.5-Coder-14B-Instruct-abliterated",
        max_model_len=8192,
        gpu="T4 16GB / L4",
        notes="Strongest T4 coder/security model",
        vram_gb=10,
        ollama_model="huihui_ai/qwen2.5-coder-abliterate:14b",
        category="Security",
    ),
    "qwen2.5-7b-ablit": Preset(
        name="qwen2.5-7b-ablit",
        model="huihui-ai/Qwen2.5-7B-Instruct-abliterated",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Best speed + tool-calling balance",
        vram_gb=5,
        ollama_model="huihui_ai/qwen2.5-abliterate:7b",
        category="Uncensored",
    ),
    "qwen2.5-14b-ablit": Preset(
        name="qwen2.5-14b-ablit",
        model="huihui-ai/Qwen2.5-14B-Instruct-abliterated",
        max_model_len=8192,
        gpu="T4 16GB / L4",
        notes="Strongest T4 general + security",
        vram_gb=10,
        ollama_model="huihui_ai/qwen2.5-abliterate:14b",
        category="Security",
    ),
    "dolphin3-8b": Preset(
        name="dolphin3-8b",
        model="cognitivecomputations/Dolphin3.0-Llama3.1-8B",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Dolphin 3.0 (Llama 3.1 8B)",
        vram_gb=5,
        ollama_model="dolphin3:8b",
        category="Uncensored",
    ),
    "hermes3-8b": Preset(
        name="hermes3-8b",
        model="NousResearch/Hermes-3-Llama-3.1-8B",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Smart uncensored chat (Llama 3.1)",
        vram_gb=5,
        ollama_model="hermes3:8b",
        category="Uncensored",
    ),
    "gemma2-9b-ablit": Preset(
        name="gemma2-9b-ablit",
        model="huihui-ai/gemma-2-9b-it-abliterated",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Best natural uncensored chat (9B)",
        vram_gb=6,
        ollama_model="huihui_ai/gemma2-abliterate:9b",
        category="Uncensored",
    ),
    "dolphin-llama3-8b": Preset(
        name="dolphin-llama3-8b",
        model="cognitivecomputations/dolphin-2.9-llama3-8b",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Classic Dolphin Llama 3 8B",
        vram_gb=5,
        ollama_model="dolphin-llama3:8b",
        category="Uncensored",
    ),
    "dolphin-mistral-7b": Preset(
        name="dolphin-mistral-7b",
        model="cognitivecomputations/dolphin-2.8-mistral-7b-v02",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Dolphin Mistral 7B",
        vram_gb=5,
        ollama_model="dolphin-mistral:7b",
        category="Uncensored",
    ),
    "r1-8b-ablit": Preset(
        name="r1-8b-ablit",
        model="huihui-ai/DeepSeek-R1-Distill-Llama-8B-abliterated",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Uncensored DeepSeek-R1 reasoning",
        vram_gb=6,
        ollama_model="huihui_ai/deepseek-r1-abliterated:8b",
        category="Reasoning",
    ),
    # --- 2. General / Fast (Free T4 16GB) ---
    "qwen2.5-3b": Preset(
        name="qwen2.5-3b",
        model="Qwen/Qwen2.5-3B-Instruct",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Default for free Colab T4",
        vram_gb=9,
        ollama_model="qwen2.5:3b",
        category="General",
    ),
    "qwen2.5-1.5b": Preset(
        name="qwen2.5-1.5b",
        model="Qwen/Qwen2.5-1.5B-Instruct",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Fast general chat model",
        vram_gb=6,
        ollama_model="qwen2.5:1.5b",
        category="General",
    ),
    "smollm2-1.7b": Preset(
        name="smollm2-1.7b",
        model="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        max_model_len=4096,
        gpu="T4 16GB",
        notes="Smallest option, fast start",
        vram_gb=5,
        ollama_model="smollm2:1.7b",
        category="General",
    ),
    "deepseek-r1-1.5b": Preset(
        name="deepseek-r1-1.5b",
        model="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        max_model_len=8192,
        gpu="T4 16GB",
        notes="Compact reasoning model",
        vram_gb=6,
        ollama_model="deepseek-r1:1.5b",
        category="Reasoning",
    ),
    # --- 3. Large / Colab Pro (L4 24GB / A100 40–80GB) ---
    "qwen2.5-7b": Preset(
        name="qwen2.5-7b",
        model="Qwen/Qwen2.5-7B-Instruct",
        max_model_len=8192,
        gpu="L4 24GB / A100",
        notes="Q4 on T4 (Ollama) / 24GB vLLM",
        vram_gb=20,
        ollama_model="qwen2.5:7b",
        category="General",
    ),
    "qwen2.5-32b-ablit": Preset(
        name="qwen2.5-32b-ablit",
        model="huihui-ai/Qwen2.5-32B-Instruct-abliterated",
        max_model_len=8192,
        gpu="L4/A100 (Pro)",
        notes="Uncensored Qwen2.5 32B",
        vram_gb=20,
        ollama_model="huihui_ai/qwen2.5-abliterate:32b",
        category="Pro-Ablit",
    ),
    "qwen4-35b-heretic": Preset(
        name="qwen4-35b-heretic",
        model="OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF",
        max_model_len=8192,
        gpu="A100 40GB+ (Pro)",
        notes="35B-A3B MoE Heretic (Q4 ~36GB)",
        vram_gb=36,
        ollama_model="hf.co/OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF:Q4_K_M",
        category="Pro-Ablit",
    ),
    "dolphin-mixtral-8x7b": Preset(
        name="dolphin-mixtral-8x7b",
        model="cognitivecomputations/dolphin-2.7-mixtral-8x7b",
        max_model_len=8192,
        gpu="A100 40GB (Pro)",
        notes="Uncensored Mixtral 8x7B MoE",
        vram_gb=26,
        ollama_model="dolphin-mixtral:8x7b",
        category="Pro-Ablit",
    ),
    "dolphin-llama3-70b": Preset(
        name="dolphin-llama3-70b",
        model="cognitivecomputations/dolphin-2.9-llama3-70b",
        max_model_len=8192,
        gpu="A100 80GB (Pro)",
        notes="Uncensored Llama 3 70B",
        vram_gb=40,
        ollama_model="dolphin-llama3:70b",
        category="Pro-Ablit",
    ),
    "qwen2.5-72b-ablit": Preset(
        name="qwen2.5-72b-ablit",
        model="huihui-ai/Qwen2.5-72B-Instruct-abliterated",
        max_model_len=8192,
        gpu="A100 80GB (Pro)",
        notes="Uncensored Qwen2.5 72B",
        vram_gb=44,
        ollama_model="huihui_ai/qwen2.5-abliterate:72b",
        category="Pro-Ablit",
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


def resolve_ollama_model(model: str | None, preset: str | None) -> tuple[str, Preset | None]:
    """Resolve ``--model`` / ``--preset`` into an Ollama model tag and optional preset."""
    if model and preset:
        raise ColabridgeError("Use either --model or --preset, not both.")
    if preset:
        selected = PRESETS.get(preset)
        if selected is None:
            available = ", ".join(sorted(PRESETS))
            raise ColabridgeError(
                f"Unknown preset {preset!r}. Available presets: {available}"
            )
        return selected.ollama_model or selected.model, selected
    if model:
        return model, None
    selected = PRESETS[DEFAULT_PRESET]
    return selected.ollama_model or selected.model, selected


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
