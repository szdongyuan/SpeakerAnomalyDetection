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

SAMPLE_RATE_HZ = 48000
P_REF_PA = 20e-6
FADE_IN_SAMPLES = 240

# Table 1: (b0, b1, b2, a1, a2) per second-order section, free sound field.
_EAR_FILTER_TABLE_1 = np.array(
    [
        [1.015896, -1.925299, 0.922118, -1.925299, 0.938014],
        [0.958943, -1.806088, 0.876439, -1.806088, 0.835382],
        [0.961372, -1.763632, 0.821788, -1.763632, 0.783160],
        [2.225804, -1.434650, -0.498204, -1.434650, 0.727599],
        [0.471735, -0.366092, 0.244145, -0.366092, -0.284120],
        [0.115267, 0.000000, -0.115267, -1.796003, 0.805838],
        [0.988029, -1.912434, 0.926132, -1.912434, 0.914161],
        [1.952238, 0.162320, -0.667994, 0.162320, 0.284244],
    ],
    dtype=np.float64,
)

CRITICAL_BAND_RATE = np.arange(1, 54, dtype=np.float64) * 0.5
CRITICAL_BAND_STEP = 0.5
BAND_COUNT = CRITICAL_BAND_RATE.size
_DELTA_F_AT_ZERO_HZ = 81.9289
_BANDWIDTH_SLOPE = 0.1618
AUDITORY_FILTER_ORDER = 5
_AUDITORY_FILTER_E = (0.0, 1.0, 11.0, 11.0, 1.0)

# Formula (9) and (10).
BAND_CENTER_FREQUENCIES_HZ = _DELTA_F_AT_ZERO_HZ / _BANDWIDTH_SLOPE * np.sinh(_BANDWIDTH_SLOPE * CRITICAL_BAND_RATE)
BAND_WIDTHS_HZ = np.sqrt(_DELTA_F_AT_ZERO_HZ**2 + (_BANDWIDTH_SLOPE * BAND_CENTER_FREQUENCIES_HZ) ** 2)

# Table 2.
_NONLINEARITY_C_N = 0.0211964
_NONLINEARITY_ALPHA = 1.5
_NONLINEARITY_THRESHOLDS_DB = np.array([15.0, 25.0, 35.0, 45.0, 55.0, 65.0, 75.0, 85.0])
_NONLINEARITY_EXPONENTS = np.array([0.6602, 0.0864, 0.6384, 0.0328, 0.4068, 0.2082, 0.3994, 0.6434])

# Table 3, z = 0.5 ... 26.5.
SPECIFIC_LOUDNESS_THRESHOLD = np.array(
    [
        0.3310, 0.1625, 0.1051, 0.0757, 0.0576, 0.0453, 0.0365, 0.0298, 0.0247, 0.0207, 0.0176,
        0.0151, 0.0131, 0.0115, 0.0103, 0.0093, 0.0086, 0.0081, 0.0077, 0.0074, 0.0073, 0.0072,
        0.0071, 0.0072, 0.0073, 0.0074, 0.0076, 0.0079, 0.0082, 0.0086, 0.0092, 0.0100, 0.0109,
        0.0122, 0.0138, 0.0157, 0.0172, 0.0180, 0.0180, 0.0177, 0.0176, 0.0177, 0.0182, 0.0190,
        0.0202, 0.0217, 0.0237, 0.0263, 0.0296, 0.0339, 0.0398, 0.0485, 0.0622,
    ],
    dtype=np.float64,
)

FieldType = Literal["free", "diffuse"]


def prepare_input_signal(signal_pa: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample to 48 kHz and apply the 5 ms fade-in of Formula (1)."""

    x = np.asarray(signal_pa, dtype=np.float64).reshape(-1)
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
        rows = _EAR_FILTER_TABLE_1
    elif field_type == "diffuse":
        rows = _EAR_FILTER_TABLE_1[2:]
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
    e = np.asarray(_AUDITORY_FILTER_E)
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
    thresholds_pa = P_REF_PA * 10.0 ** (_NONLINEARITY_THRESHOLDS_DB / 20.0)
    exponent_steps = np.diff(np.concatenate([[1.0], _NONLINEARITY_EXPONENTS])) / _NONLINEARITY_ALPHA
    ratio = p[..., None] / thresholds_pa
    product = np.prod((1.0 + ratio**_NONLINEARITY_ALPHA) ** exponent_steps, axis=-1)
    return _NONLINEARITY_C_N * (p / P_REF_PA) * product


def apply_loudness_threshold(specific_loudness: np.ndarray) -> np.ndarray:
    """Formula (25): subtract LTQ(z) per band (last axis) and clip at zero."""

    return np.maximum(np.asarray(specific_loudness, dtype=np.float64) - SPECIFIC_LOUDNESS_THRESHOLD, 0.0)
