"""
Sottek Hearing Model front end of ECMA-418-2:2025 (4th edition), Clause 5.

Project-local implementation written from the printed standard. It covers the
parts shared by the roughness and fluctuation-strength procedures: resampling
to 48 kHz, the fade-in window, the outer and middle/inner ear filter, the
53-band auditory filter bank and the compressive nonlinearity with the
specific loudness threshold.
"""

from math import comb
from typing import Literal

import numpy as np
from scipy import signal as scipy_signal

from consts.acoustic_analysis.common_consts import REFERENCE_PRESSURE_PA as P_REF_PA
from consts.acoustic_analysis.specific_consts.ecma418_2_hearing_consts import (
    AUDITORY_FILTER_E, AUDITORY_FILTER_ORDER, BAND_CENTER_FREQUENCIES_HZ, BAND_COUNT,
    BAND_WIDTHS_HZ, CRITICAL_BAND_RATE, CRITICAL_BAND_STEP, EAR_FILTER_TABLE_1, FADE_IN_SAMPLES,
    NONLINEARITY_ALPHA, NONLINEARITY_C_N, NONLINEARITY_EXPONENTS, NONLINEARITY_THRESHOLDS_DB,
    SAMPLE_RATE_HZ, SPECIFIC_LOUDNESS_THRESHOLD,
)

FieldType = Literal["free", "diffuse"]


def as_mono_signal(samples: np.ndarray) -> np.ndarray:
    """Accept one channel, including a single row or column of samples."""
    x = np.asarray(samples)
    if x.ndim != 1:
        x = np.squeeze(x)
    if x.ndim != 1:
        raise ValueError("fluctuation strength requires a mono signal; process each channel separately")
    return x


def prepare_input_signal(signal_pa: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample to 48 kHz and apply the 5 ms fade-in of Formula (1)."""

    x = as_mono_signal(signal_pa).astype(np.float64, copy=False)
    if x.size == 0:
        raise ValueError("input signal is empty")
    if not np.all(np.isfinite(x)):
        raise ValueError("input signal contains non-finite values")
    fs = int(sample_rate)
    if fs <= 0:
        raise ValueError("sample_rate must be > 0")
    if fs != SAMPLE_RATE_HZ:
        divisor = np.gcd(fs, SAMPLE_RATE_HZ)
        x = scipy_signal.resample_poly(x, SAMPLE_RATE_HZ // divisor, fs // divisor)
    x = x.copy()
    n_fade = min(FADE_IN_SAMPLES, x.size)
    x[:n_fade] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(n_fade) / FADE_IN_SAMPLES)
    return x


def ear_filter_sos(field_type: FieldType = "free") -> np.ndarray:
    """Second-order sections of the outer and middle/inner ear filter (Table 1)."""

    if field_type == "free":
        rows = EAR_FILTER_TABLE_1
    elif field_type == "diffuse":
        rows = EAR_FILTER_TABLE_1[2:]
    else:
        raise ValueError(f"unsupported field_type: {field_type!r}")
    ones = np.ones((rows.shape[0], 1))
    return np.hstack([rows[:, :3], ones, rows[:, 3:]])


def apply_ear_filter(signal_pa: np.ndarray, field_type: FieldType = "free") -> np.ndarray:
    return scipy_signal.sosfilt(ear_filter_sos(field_type), np.asarray(signal_pa, dtype=np.float64))


def auditory_filter_coefficients(band_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Complex band-pass coefficients of Formulae (14)-(17) for one band."""

    k = AUDITORY_FILTER_ORDER
    tau = comb(2 * k - 2, k - 1) / (2.0 ** (2 * k - 1)) / BAND_WIDTHS_HZ[band_index]
    d = np.exp(-1.0 / (SAMPLE_RATE_HZ * tau))
    e = np.asarray(AUDITORY_FILTER_E)
    m_a = np.arange(k + 1)
    m_b = np.arange(k)
    a = np.array([comb(k, int(m)) for m in m_a], dtype=np.float64) * (-d) ** m_a
    gain = (1.0 - d) ** k / np.sum(e[1:] * d ** np.arange(1, k))
    b = gain * d**m_b * e
    rotation = np.exp(1j * 2.0 * np.pi * BAND_CENTER_FREQUENCIES_HZ[band_index] / SAMPLE_RATE_HZ)
    return b * rotation**m_b, a * rotation**m_a


def auditory_band_signal(ear_filtered: np.ndarray, band_index: int) -> np.ndarray:
    """Real-valued band-pass signal: twice the real part of the complex filter output."""

    b, a = auditory_filter_coefficients(band_index)
    return 2.0 * np.real(scipy_signal.lfilter(b, a, ear_filtered))


def specific_loudness_from_rms(rms_pa: np.ndarray) -> np.ndarray:
    """Formula (23): specific loudness without threshold, in sone_HMS/Bark_HMS."""

    p = np.maximum(np.asarray(rms_pa, dtype=np.float64), 0.0)
    thresholds_pa = P_REF_PA * 10.0 ** (NONLINEARITY_THRESHOLDS_DB / 20.0)
    exponent_steps = np.diff(np.concatenate([[1.0], NONLINEARITY_EXPONENTS])) / NONLINEARITY_ALPHA
    ratio = p[..., None] / thresholds_pa
    product = np.prod((1.0 + ratio**NONLINEARITY_ALPHA) ** exponent_steps, axis=-1)
    return NONLINEARITY_C_N * (p / P_REF_PA) * product


def apply_loudness_threshold(specific_loudness: np.ndarray) -> np.ndarray:
    """Formula (25): subtract LTQ(z) per band (last axis) and clip at zero."""

    return np.maximum(np.asarray(specific_loudness, dtype=np.float64) - SPECIFIC_LOUDNESS_THRESHOLD, 0.0)
