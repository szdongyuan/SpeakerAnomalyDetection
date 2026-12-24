import json
from copy import deepcopy
from pathlib import Path

from consts.running_consts import DEFAULT_DIR


_DEFAULT_STIMULUS_SOURCE_KEY = "default_stimulus_source"
_GENERATED_NOISE_KEY = "generated_noise"


def has_default_stimulus_source(detail) -> bool:
    return isinstance((detail or {}).get(_DEFAULT_STIMULUS_SOURCE_KEY), dict)


def get_default_generated_noise(detail):
    """Return a copy of the queue's saved noise association, if present."""
    if has_default_stimulus_source(detail):
        noise = detail[_DEFAULT_STIMULUS_SOURCE_KEY].get(_GENERATED_NOISE_KEY)
        if isinstance(noise, dict):
            return deepcopy(noise)
    return None


def set_default_generated_noise(detail, noise: dict) -> bool:
    """Stage an association on an existing default source and report a change."""
    source = detail[_DEFAULT_STIMULUS_SOURCE_KEY]
    if source.get(_GENERATED_NOISE_KEY) == noise:
        return False
    source[_GENERATED_NOISE_KEY] = deepcopy(noise)
    return True


def load_default_stimulus_config(path=None) -> dict:
    """Read a fresh acquisition payload, preserving the configured WAV candidates."""
    if path is None:
        path = Path(DEFAULT_DIR) / "ui" / "ui_config" / "default_stimulus.json"
    path = Path(path)
    try:
        detail = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot read default stimulus configuration {path}: {error}") from error
    if not isinstance(detail, dict):
        raise ValueError(f"Default stimulus configuration {path} must contain a JSON object")

    detail[_DEFAULT_STIMULUS_SOURCE_KEY] = {}
    info = detail.setdefault("stimulus_info", {})
    has_candidates = detail.get("load_stimulus_signal_path") or detail.get("stimulus_signal_path")
    if isinstance(info, dict) and not has_candidates:
        info["use_custom_stimulus"] = True
    return detail
