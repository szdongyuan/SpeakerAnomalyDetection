"""Single-sided peak acceleration, expressed in dB relative to 1 m/s²."""

import numpy as np
from scipy.signal import get_window

from base.analysis_config_validation import validate_vibration_spec
from base.core_algorithm.response.spectrogram_analyzer import linear_spectrogram_magnitude


AMPLITUDE_FLOOR = 1e-12


def acceleration_spectrogram(acceleration, sample_rate, config):
    validate_vibration_spec(config)
    size = config.get("n_fft", 4096)
    window = config.get("window_func", "hann")
    frequencies, times, magnitude = linear_spectrogram_magnitude(
        acceleration, sample_rate, n_fft=size, hop_length=config.get("hop_length", 256),
        window=window, max_time_bins=None,
    )
    # The periodic window's coherent gain corrects bin-centred tones. All supported
    # FFT lengths are even, so only interior bins have negative-frequency partners.
    magnitude /= get_window(window, size, fftbins=True).sum()
    magnitude[1:-1] *= 2
    np.maximum(magnitude, AMPLITUDE_FLOOR, out=magnitude)
    np.log10(magnitude, out=magnitude)
    magnitude *= 20
    return frequencies, times, magnitude
