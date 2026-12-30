from __future__ import annotations

from pathlib import Path

import pytest

from colabridge.core.config import (
    API_KEY_PREFIX,
    DEFAULT_PRESET,
    PRESETS,
    generate_api_key,
    get_config_dir,
    get_data_dir,
    resolve_model,
)
from colabridge.core.errors import ColabridgeError


def test_resolve_model_defaults_to_preset() -> None:
    model, preset = resolve_model(None, None)
    assert preset is not None
    assert preset.name == DEFAULT_PRESET
    assert model == PRESETS[DEFAULT_PRESET].model


def test_resolve_model_with_preset() -> None:
    model, preset = resolve_model(None, "smollm2-1.7b")
    assert model == "HuggingFaceTB/SmolLM2-1.7B-Instruct"
    assert preset is not None
    assert preset.max_model_len == 4096


def test_resolve_model_with_explicit_model() -> None:
    model, preset = resolve_model("some-org/some-model", None)
    assert model == "some-org/some-model"
    assert preset is None


def test_resolve_model_rejects_both() -> None:
    with pytest.raises(ColabridgeError, match="either --model or --preset"):
        resolve_model("org/model", "qwen2.5-3b")


def test_resolve_model_rejects_unknown_preset() -> None:
    with pytest.raises(ColabridgeError, match="Unknown preset"):
        resolve_model(None, "does-not-exist")


def test_generate_api_key_is_random_with_prefix() -> None:
    first = generate_api_key()
    second = generate_api_key()
    assert first.startswith(API_KEY_PREFIX)
    assert first != second


def test_config_and_data_dir_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("COLABRIDGE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("COLABRIDGE_DATA_DIR", str(tmp_path / "data"))
    assert get_config_dir() == tmp_path / "cfg"
    assert get_data_dir() == tmp_path / "data"


def test_config_and_data_dir_xdg_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("COLABRIDGE_CONFIG_DIR", raising=False)
    monkeypatch.delenv("COLABRIDGE_DATA_DIR", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    assert get_config_dir() == tmp_path / ".config" / "colabridge"
    assert get_data_dir() == tmp_path / ".local" / "share" / "colabridge"

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg-config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg-data"))
    assert get_config_dir() == tmp_path / "xdg-config" / "colabridge"
    assert get_data_dir() == tmp_path / "xdg-data" / "colabridge"


def test_preset_fits_gpu_vram_check() -> None:
    from colabridge.core.config import PRESETS, preset_fits_gpu

    assert preset_fits_gpu(PRESETS["qwen2.5-3b"], 15.0) is True
    assert preset_fits_gpu(PRESETS["qwen2.5-7b"], 15.0) is False
    assert preset_fits_gpu(PRESETS["qwen2.5-7b"], 24.0) is True
