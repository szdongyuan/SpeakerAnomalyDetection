"""Regression coverage for the five release-review defects."""

import os
from unittest.mock import patch

import numpy as np
import pytest
from scipy.signal import chirp

from base.core_algorithm.polarity import compare_polarity, validate_config
from base.pre_processing.swept_sine_chirps import StimulusSignal


def step_waveform():
    return .2 * StimulusSignal.generate_steps(start_freq=100, stop_freq=8000,
        total_time=.5, num_steps=10, sample_rate=24000, stimulus_type="linear")[0]


@pytest.mark.parametrize("delay", [-240, -200, 200, 240])
@pytest.mark.parametrize("sign", [1, -1])
def test_out_of_range_step_alias_is_never_accepted(delay, sign):
    g = step_waveform()
    d = abs(delay)
    shifted = np.r_[np.zeros(d), g[:-d]] if delay > 0 else np.r_[g[d:], np.zeros(d)]
    result = compare_polarity(g, sign * shifted, 24000)
    assert result["status"] == "indeterminate", result
    assert result["passed"] is False
    assert result["reason"] == "delay_out_of_range"
    wider = compare_polarity(g, sign * shifted, 24000, {"max_delay_ms": 15})
    assert wider["status"] == ("same" if sign > 0 else "inverted"), wider


@pytest.mark.parametrize("gain", [1e-4, 1e-6])
@pytest.mark.parametrize("edge", ["leading", "trailing"])
def test_discarded_transient_cannot_bypass_effective_rms(gain, edge):
    t = np.arange(12000) / 24000
    g = .2 * chirp(t, 100, .5, 9000) * np.hanning(len(t))
    y = g * gain
    noise = np.random.default_rng(42).normal(0, .1, 120)
    y[:120] = noise if edge == "leading" else y[:120]
    y[-120:] = noise if edge == "trailing" else y[-120:]
    result = compare_polarity(g, y, 24000)
    assert result["passed"] is False, result
    assert result["reason"] == "low_level"


@pytest.mark.parametrize("sign", [1, -1])
def test_unit_threshold_accepts_numerically_identical_waveforms(sign):
    g = step_waveform()
    result = compare_polarity(g, sign * g, 24000, {"correlation_threshold": 1})
    assert result["status"] == ("same" if sign > 0 else "inverted"), result


def test_unit_threshold_still_rejects_nonidentical_waveforms():
    g = step_waveform()
    y = g + np.random.default_rng(11).normal(0, .001, len(g))
    assert compare_polarity(g, y, 24000, {"correlation_threshold": 1})["passed"] is False


@pytest.mark.parametrize("key", ["start_time", "end_time"])
@pytest.mark.parametrize("value", [1e308, -1, 3600.001])
def test_imported_window_outside_ui_limits_is_rejected(key, value):
    with pytest.raises(ValueError, match="invalid_parameters"):
        validate_config({key: value})


def test_relative_reference_path_is_used_on_same_volume(tmp_path):
    from base.polarity_reference import reference_wav_path_for_json
    path = reference_wav_path_for_json(tmp_path / "audio/golden.wav", tmp_path / "golden.json")
    assert path == "audio/golden.wav"


def test_reference_path_falls_back_to_absolute_across_volumes(tmp_path):
    from base.polarity_reference import reference_wav_path_for_json
    wav = tmp_path / "audio/golden.wav"
    with patch("base.polarity_reference.os.path.relpath", side_effect=ValueError("different drives")):
        path = reference_wav_path_for_json(wav, tmp_path / "golden.json")
    assert path == os.path.abspath(wav).replace("\\", "/")


@pytest.mark.skipif(os.name != "nt", reason="Native Windows cross-volume path semantics")
def test_native_cross_drive_reference_path():
    from base.polarity_reference import reference_wav_path_for_json
    assert reference_wav_path_for_json("D:/recordings/golden.wav", "C:/Users/test/golden.json") == "D:/recordings/golden.wav"
