"""Versioned polarity reference metadata paired with the existing golden WAV."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from base.core_algorithm.polarity import compare_polarity, validate_config
from base.stimulus_signal.methods import normalize_stimulus_method
from consts.frequency_stepped_consts import FREQUENCY_STEPPED_METHOD


def is_supported_polarity_stimulus(method):
    return normalize_stimulus_method(method) in {"chirp", "step", FREQUENCY_STEPPED_METHOD}


def reference_wav_path_for_json(wav_path, json_path):
    """Prefer portable relative paths; Windows volumes require absolute paths."""
    try:
        path = os.path.relpath(wav_path, os.path.dirname(os.path.abspath(json_path)))
    except ValueError:
        path = os.path.abspath(wav_path)
    return path.replace("\\", "/")


def waveform_digest(data):
    array = np.asarray(data, dtype="<f4").reshape(-1)
    if not array.size or not np.all(np.isfinite(array)):
        raise ValueError("invalid_audio")
    return hashlib.sha256(array.tobytes()).hexdigest()


def create_reference_metadata(wav_path, stimulus, sample_rate, channel=0):
    audio, sr = sf.read(wav_path, dtype="float32", always_2d=True)
    if sr != sample_rate or audio.shape[1] != 1:
        raise ValueError("reference_mismatch")
    quality = compare_polarity(audio[:, 0], audio[:, 0], sr)
    if not quality["passed"]:
        raise ValueError(quality["reason"])
    return dict(schema_version=1, known_positive=True, sample_rate=int(sr),
                input_channel=int(channel), stimulus_sha256=waveform_digest(stimulus),
                waveform_sha256=waveform_digest(audio[:, 0]), sample_count=len(audio))


def load_reference(json_path, stimulus, sample_rate, channel=0):
    path = Path(json_path)
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, dict):
        raise ValueError("invalid_reference")
    metadata = payload.get("polarity_reference", {})
    if not isinstance(metadata, dict):
        raise ValueError("invalid_reference")
    if metadata.get("schema_version") != 1 or metadata.get("known_positive") is not True:
        raise ValueError("invalid_reference")
    if metadata.get("sample_rate") != sample_rate or metadata.get("input_channel") != channel:
        raise ValueError("reference_mismatch")
    if metadata.get("stimulus_sha256") != waveform_digest(stimulus):
        raise ValueError("stimulus_mismatch")
    wav_name = metadata.get("wav_path") or payload.get("recorded_wav_path")
    if not isinstance(wav_name, str) or not wav_name:
        raise ValueError("invalid_reference")
    wav_path = Path(wav_name)
    if not wav_path.is_absolute():
        wav_path = path.parent / wav_path
    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    if sr != sample_rate or audio.shape != (metadata.get("sample_count"), 1):
        raise ValueError("reference_mismatch")
    if waveform_digest(audio[:, 0]) != metadata.get("waveform_sha256"):
        raise ValueError("reference_changed")
    return audio[:, 0], metadata


def validate_polarity_setup(data_struct, analysis_config, mode, reference_root, input_channel=0):
    """Validate configured POL items before acquiring a new production sample."""
    items = [analysis_config.get(key, {}) for key in analysis_config.get("display_sequence", [])]
    items = [item for item in items if isinstance(item, dict) and item.get("type") == "POL"]
    if not items:
        return
    if mode != "PLAY_AND_RECORD":
        raise ValueError("unsupported_mode")
    info = data_struct.stimulus_info or {}
    if not is_supported_polarity_stimulus(info.get("stimulus_method", "")):
        raise ValueError("unsupported_stimulus")
    reference = analysis_config.get("golden_sample_result_path")
    if not reference:
        raise ValueError("missing_reference")
    path = Path(reference)
    if not path.is_absolute():
        path = Path(reference_root) / path
    golden, _ = load_reference(path, data_struct.stimulus_data, data_struct.sample_rate, input_channel)
    for item in items:
        validate_config(item)
        result = compare_polarity(golden, golden, data_struct.sample_rate, item)
        if not result["passed"]:
            raise ValueError(result["reason"])
