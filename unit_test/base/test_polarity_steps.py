"""Polarity regressions using the project's actual stepped generators."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from base.core_algorithm.polarity import compare_polarity
from base.polarity_reference import create_reference_metadata, validate_polarity_setup, load_reference
from base.pre_processing.swept_sine_chirps import StimulusSignal
from base.stimulus_signal.frequency_stepped import generate_frequency_stepped


@pytest.fixture(params=["linear", "log", "custom_linear", "custom_log", "octave"])
def step_signal(request):
    sr = 24000
    mode = request.param
    if mode in ("linear", "log"):
        stimulus, _ = StimulusSignal.generate_steps(start_freq=100, stop_freq=8000,
            total_time=.6, repeat_times=2, sample_rate=sr, num_steps=10, stimulus_type=mode)
        return sr, .2 * stimulus, .2 * stimulus, "step"
    generated = generate_frequency_stepped(sample_rate=sr, repeat_times=2,
        min_duration=.02, min_cycles=3, frequency_mode=mode, start_freq=100,
        stop_freq=8000, num_steps=10, resolution="R3")
    # The playback tail is excluded by the existing recording alignment path.
    return (sr, .2 * generated.data,
            .2 * generated.data[:generated.metadata["alignment_sample_count"]], "frequency_stepped")


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("delay", [-35.5, 0, .5, 23.5])
def test_real_steps_with_subsample_delay_and_gain(step_signal, sign, delay):
    sr, _, golden, _ = step_signal
    y = .6 * sign * np.fft.irfft(np.fft.rfft(golden) *
        np.exp(-2j * np.pi * np.fft.rfftfreq(len(golden)) * delay), n=len(golden))
    result = compare_polarity(golden, y, sr)
    assert result["status"] == ("same" if sign > 0 else "inverted"), result
    assert result["passed"] == (sign > 0)
    assert result["correlation"] == pytest.approx(sign, abs=.005)
    assert result["delay_ms"] == pytest.approx(delay * 1000 / sr, abs=.01)


def test_actual_step_reference_capture_and_admission(step_signal, tmp_path):
    sr, stimulus, golden, method = step_signal
    wav = tmp_path / "golden.wav"
    sf.write(wav, golden, sr, subtype="FLOAT")
    metadata = create_reference_metadata(wav, stimulus, sr, channel=2)
    metadata["wav_path"] = wav.name
    path = tmp_path / "golden.json"
    path.write_text(json.dumps({"polarity_reference": metadata}), encoding="utf-8")
    data = SimpleNamespace(sample_rate=sr, stimulus_data=stimulus, stimulus_info={"stimulus_method": method})
    config = {"display_sequence": ["POL1"], "POL1": {"type": "POL"}, "golden_sample_result_path": str(path)}
    validate_polarity_setup(data, config, "PLAY_AND_RECORD", tmp_path, 2)
    loaded, _ = load_reference(path, stimulus, sr, 2)
    assert len(loaded) == len(golden)
    assert compare_polarity(loaded, -loaded, sr)["status"] == "inverted"
    # Changed frequencies, segment timing, repetitions or tail change the digest.
    data.stimulus_data = stimulus.copy()
    data.stimulus_data[len(stimulus) // 2] += .001
    with pytest.raises(ValueError, match="stimulus_mismatch"):
        validate_polarity_setup(data, config, "PLAY_AND_RECORD", tmp_path, 2)


def test_window_inside_one_step_is_not_accepted(step_signal):
    sr, _, g, _ = step_signal
    result = compare_polarity(g, -g, sr, {"start_time": .006, "end_time": .026, "max_delay_ms": 0})
    assert result["passed"] is False
    assert result["status"] == "indeterminate"


@pytest.mark.parametrize("method", ["step", "frequency_stepped", "frequency_step", "Frequency Stepped"])
def test_stepped_method_aliases_are_supported(method):
    from base.polarity_reference import is_supported_polarity_stimulus
    assert is_supported_polarity_stimulus(method)
