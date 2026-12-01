"""Numerical polarity and fail-closed quality regression tests."""

import numpy as np
import pytest
from scipy.signal import chirp

from base.core_algorithm.polarity import compare_polarity, validate_config


@pytest.fixture
def waveform():
    sr = 24000
    t = np.arange(sr // 2) / sr
    return sr, 0.2 * chirp(t, 100, t[-1], 9000, method="logarithmic") * np.hanning(len(t))


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("delay", [-53, 0, 67])
@pytest.mark.parametrize("gain", [0.1, 2])
def test_polarity_with_gain_and_delay(waveform, sign, delay, gain):
    sr, g = waveform
    y = np.roll(g, delay) * sign * gain
    original = y.copy()
    result = compare_polarity(g, y, sr)
    assert result["status"] == ("same" if sign == 1 else "inverted")
    assert result["passed"] == (sign == 1)
    assert result["correlation"] == pytest.approx(sign, abs=0.001)
    assert result["delay_ms"] == pytest.approx(delay * 1000 / sr, abs=0.01)
    np.testing.assert_array_equal(y, original)


@pytest.mark.parametrize("sign", [1, -1])
def test_fractional_sample_delay(waveform, sign):
    sr, g = waveform
    delay = 23.5
    y = np.fft.irfft(np.fft.rfft(g) * np.exp(-2j * np.pi * np.fft.rfftfreq(len(g)) * delay), n=len(g))
    result = compare_polarity(g, sign * y, sr)
    assert result["status"] == ("same" if sign == 1 else "inverted")
    assert result["correlation"] == pytest.approx(sign, abs=0.005)
    assert result["delay_ms"] == pytest.approx(delay * 1000 / sr, abs=0.01)


def test_noise_and_dc_offset(waveform):
    sr, g = waveform
    y = 0.7 * g + 0.02 + np.random.default_rng(10).normal(0, 0.005, len(g))
    assert compare_polarity(g, y, sr)["passed"]


@pytest.mark.parametrize("kind, reason", [
    ("silence", "low_level"), ("clipping", "clipping"),
    ("short", "length_mismatch"), ("nan", "invalid_audio"),
    ("unrelated", "low_correlation"),
])
def test_invalid_measurements_are_ng(waveform, kind, reason):
    sr, g = waveform
    y = g.copy()
    if kind == "silence":
        y[:] = 0
    elif kind == "clipping":
        y[:500] = 1
    elif kind == "short":
        y = y[:-1]
    elif kind == "nan":
        y[20] = np.nan
    else:
        y = np.random.default_rng(9).normal(0, 0.1, len(g))
    result = compare_polarity(g, y, sr)
    assert result["status"] == "indeterminate"
    assert result["passed"] is False
    assert result["reason"] == reason


def test_tone_cannot_masquerade_as_correct_polarity():
    sr = 24000
    g = 0.2 * np.sin(2 * np.pi * 1000 * np.arange(sr) / sr)
    result = compare_polarity(g, -g, sr)
    assert result["reason"] == "narrowband_reference"
    assert result["passed"] is False


def test_high_frequency_narrow_sweep_cannot_hide_reversal_with_half_cycle():
    sr = 24000
    n = 12000
    t = np.arange(n) / sr
    g = 0.2 * chirp(t, 8000, 0.5, 9000) * np.hanning(n)
    y = -np.fft.irfft(np.fft.rfft(g) * np.exp(-2j * np.pi * np.fft.rfftfreq(n) * 0.5), n=n)
    result = compare_polarity(g, y, sr)
    assert result["passed"] is False
    assert result["status"] in ("inverted", "indeterminate")


def test_delay_at_search_boundary_is_not_accepted(waveform):
    sr, g = waveform
    result = compare_polarity(g, np.roll(g, 120), sr)
    assert result["reason"] == "delay_at_boundary"
    assert result["passed"] is False


def test_ambiguous_repeated_broadband_reference_is_ng():
    sr = 24000
    period = np.random.default_rng(9).normal(0, 0.1, 60)
    g = np.tile(period, 200)
    result = compare_polarity(g, -g, sr)
    assert result["reason"] == "ambiguous_delay"
    assert result["passed"] is False


def test_invalid_window_and_empty_data(waveform):
    sr, g = waveform
    assert compare_polarity(g, g, sr, {"start_time": 0.49})["reason"] == "insufficient_samples"
    assert compare_polarity([], [], sr)["reason"] == "insufficient_samples"


@pytest.mark.parametrize("config", [
    {"correlation_threshold": 0}, {"correlation_threshold": 1.01},
    {"max_delay_ms": -1}, {"max_delay_ms": float("nan")},
    {"end_time": 0.1, "start_time": 0.2}, {"min_rms_dbfs": 0},
])
def test_invalid_parameters_rejected(config):
    with pytest.raises(ValueError):
        validate_config(config)
