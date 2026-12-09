from unittest.mock import Mock

import numpy as np
import pytest
from scipy.signal import chirp

from base.core_algorithm.polarity import compare_polarity
from base.core_algorithm import polarity_prepared


@pytest.fixture
def golden():
    sample_rate = 48000
    time = np.arange(sample_rate // 2) / sample_rate
    wave = (.14 * chirp(time, 100, .5, 8000, method="logarithmic")).astype(np.float32)
    return wave, sample_rate


def shifted(wave, offset, sign=1):
    phase = -2j * np.pi * np.fft.rfftfreq(len(wave)) * offset
    return (.63 * sign * np.fft.irfft(np.fft.rfft(wave) * np.exp(phase), n=len(wave))).astype(np.float32)


@pytest.mark.parametrize("sign", [1, -1])
def test_clear_fractional_peak_preserves_all_result_fields(golden, sign, monkeypatch):
    wave, sample_rate = golden
    measured = shifted(wave, 23.5, sign)
    expected = compare_polarity(wave, measured, sample_rate)
    assert expected["status"] == ("same" if sign > 0 else "inverted")
    prepared = polarity_prepared.prepare_polarity_reference(wave, sample_rate, {})
    assert prepared is not None

    original = Mock(side_effect=AssertionError("Clear peak fell back to the full comparison"))
    monkeypatch.setattr(polarity_prepared, "compare_polarity", original)
    assert prepared.compare(measured) == expected
    original.assert_not_called()


@pytest.mark.parametrize("offset", [0, 240, 300])
def test_uncertain_fractional_peaks_keep_the_full_comparison(golden, offset, monkeypatch):
    wave, sample_rate = golden
    measured = shifted(wave, offset)
    expected = compare_polarity(wave, measured, sample_rate)
    prepared = polarity_prepared.prepare_polarity_reference(wave, sample_rate, {})
    assert prepared is not None

    original = Mock(wraps=compare_polarity)
    monkeypatch.setattr(polarity_prepared, "compare_polarity", original)
    assert prepared.compare(measured) == expected
    original.assert_called_once()


def test_preparation_leaves_large_windows_to_the_normal_comparison(golden, monkeypatch):
    wave, sample_rate = golden
    monkeypatch.setattr(polarity_prepared, "_MAX_PREPARED_SAMPLES", len(wave) - 1)
    assert polarity_prepared.prepare_polarity_reference(wave, sample_rate, {}) is None
