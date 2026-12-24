import json
import os
import tempfile
from copy import deepcopy
from pathlib import Path

from base.load_audio import load_audio_preserve_rate
from base.save_data import save_audio_simple
from base.stimulus_resolver import (
    _generate_stimulus_data,
    _iter_candidate_paths,
    _runtime_sample_rate_value,
    _sync_loaded_wav_runtime_metadata,
    _try_load_existing_wav,
    noise_filename_stem,
)
from base.stimulus_signal.frequency_stepped import resolve_frequency_stepped_schedule
from base.stimulus_signal.methods import normalize_stimulus_method
from consts import model_consts
from consts.frequency_stepped_consts import FREQUENCY_STEPPED_METHOD
from consts.running_consts import DEFAULT_DIR


def has_default_stimulus(detail):
    return isinstance((detail or {}).get("default_stimulus_source"), dict)


def load_default_stimulus(config_path):
    with open(config_path, encoding="utf-8") as file:
        detail = json.load(file)
    if not isinstance(detail, dict) or not isinstance(detail.get("stimulus_info"), dict):
        raise ValueError("Default stimulus configuration must contain stimulus_info")
    detail["default_stimulus_source"] = {}
    return detail


def _load_default_wav(detail, rate, queue_path, logger):
    return _try_load_existing_wav(
        detail, rate, [DEFAULT_DIR, os.path.dirname(queue_path) if queue_path else None],
        logger, keys=("load_stimulus_signal_path", "stimulus_signal_path"),
    )


def default_wav_length(detail, rate, queue_path=None):
    samples, _ = _load_default_wav(detail, rate, queue_path, None)
    return len(samples) if samples is not None else None


def default_editor_detail(detail, queue_path=None, logger=None):
    """Adapt a default for the existing editor while leaving its saved definition intact."""
    editor_detail = deepcopy(detail)
    _, path = _load_default_wav(detail, None, queue_path, logger)
    info = editor_detail["stimulus_info"]
    info["use_custom_stimulus"] = path is None
    editor_detail["load_stimulus_signal_path"] = path
    editor_detail["stimulus_signal_path"] = path
    if path:
        try:
            _runtime_sample_rate_value(info.get("sample_rate"))
        except (ValueError, OverflowError):
            _, info["sample_rate"] = load_audio_preserve_rate(path)
    if path and normalize_stimulus_method(info.get("stimulus_method")) == FREQUENCY_STEPPED_METHOD:
        # Present the external audio through the existing WAV controls. The queue
        # still retains the original step definition for the parameter fallback.
        info.update(stimulus_method="chirp", stimulus_type="log")
    return editor_detail


def prepare_default_stimulus(data, detail, rate, *, queue_path=None, write_wav, logger=None):
    """Prepare only a test queue's default. Preview and queue load stay in memory."""
    runtime_detail = deepcopy(detail)
    info = runtime_detail["stimulus_info"]
    samples, source = _load_default_wav(detail, rate, queue_path, logger)
    if samples is None:
        if not info.get("stimulus_method"):
            raise ValueError("Missing default stimulus parameters")
        info["use_custom_stimulus"] = True
        samples, rate, info, method = _generate_stimulus_data(runtime_detail, rate, logger)
        if write_wav:
            _save_generated_default(detail, samples, rate, queue_path)
    else:
        method = normalize_stimulus_method(info.get("stimulus_method", "chirp"))
        info.update(stimulus_method=method, use_custom_stimulus=False)
        if method == FREQUENCY_STEPPED_METHOD:
            try:
                schedule = resolve_frequency_stepped_schedule(info, rate).metadata
            except (TypeError, ValueError, OverflowError):
                schedule = {}
            if schedule.get("playback_sample_count") == len(samples):
                info.update(schedule)
            else:
                # The WAV is usable, but has no verified step boundaries.
                method = info["stimulus_method"] = "external_wav"
                info.pop("alignment_sample_count", None)

    if method != FREQUENCY_STEPPED_METHOD:
        _sync_loaded_wav_runtime_metadata(info, samples, rate)
        info.pop("alignment_sample_count", None)
    if hasattr(data, "alignment_sample_count"):
        del data.alignment_sample_count
    if method == FREQUENCY_STEPPED_METHOD and "alignment_sample_count" in info:
        data.alignment_sample_count = info["alignment_sample_count"]
    data.stimulus_data = samples
    data.stimulus_info = info
    data.sample_rate = rate
    return True


def _save_generated_default(detail, samples, rate, queue_path):
    directory = Path(model_consts.STORED_STIMULUS_PATH) / "default_generated"
    name = noise_filename_stem(samples, rate).replace("noise_", "stimulus_", 1)
    destination = directory / f"{name}.wav"
    directories = [DEFAULT_DIR, os.path.dirname(queue_path) if queue_path else None]
    source_paths = {Path(path).resolve() for key in ("load_stimulus_signal_path", "stimulus_signal_path")
                    for path in _iter_candidate_paths(detail.get(key), directories)}
    while destination.resolve() in source_paths:
        destination = destination.with_name(f"{destination.stem}_generated.wav")
    if destination.is_file():
        return
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".wav", delete=False) as file:
        temporary = Path(file.name)
    try:
        save_audio_simple(temporary, samples, rate)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
