import json
from copy import deepcopy

from base.stimulus_resolver import (
    load_selected_stimulus_wav,
    required_stimulus_wav_key,
    set_data_struct_stimulus_signal,
)
from base.stimulus_signal.frequency_stepped import resolve_frequency_stepped_schedule
from base.stimulus_signal.methods import normalize_stimulus_method
from consts.frequency_stepped_consts import FREQUENCY_STEPPED_METHOD
from consts.running_consts import DEFAULT_DIR


def has_default_stimulus(detail):
    return isinstance((detail or {}).get("default_stimulus_source"), dict)


def stimulus_config_fields(detail):
    """Copy the fields that identify a queue stimulus and its source."""
    return {key: deepcopy(detail[key]) for key in (
        "stimulus_info", "load_stimulus_signal_path", "default_stimulus_source",
    ) if key in detail}


def load_default_stimulus(config_path):
    with open(config_path, encoding="utf-8") as file:
        detail = json.load(file)
    if not isinstance(detail, dict) or not isinstance(detail.get("stimulus_info"), dict):
        raise ValueError("Default stimulus configuration must contain stimulus_info")
    detail = stimulus_config_fields(detail)
    detail["default_stimulus_source"] = {}
    return detail


def default_wav_length(detail, rate, queue_path=None):
    samples, _, _ = load_selected_stimulus_wav(detail, rate, queue_path, data_dir=DEFAULT_DIR)
    return len(samples) if samples is not None else None


def configured_stimulus_sample_count(detail, rate, queue_path=None):
    if required_stimulus_wav_key(detail):
        return default_wav_length(detail, rate, queue_path)

    info = detail.get("stimulus_info") or {}
    if not isinstance(info, dict) or not info.get("stimulus_method"):
        return None
    if normalize_stimulus_method(info["stimulus_method"]) == FREQUENCY_STEPPED_METHOD:
        try:
            return resolve_frequency_stepped_schedule(info, rate).metadata["playback_sample_count"]
        except (ValueError, TypeError, OverflowError):
            return None
    total_time = info.get("total_time")
    if total_time is None:
        total_time = detail.get("total_time")
    try:
        count = int(float(total_time) * rate)
    except (ValueError, TypeError, OverflowError):
        return None
    return count if count > 0 else None


def prepare_default_stimulus(data, detail, rate, *, queue_path=None, logger=None):
    """Prepare a default in memory and propagate errors for the selected source."""
    if detail is None:
        return False
    set_data_struct_stimulus_signal(
        data, detail, using_config_path=queue_path, runtime_sample_rate=rate, logger=logger,
    )
    return True
