"""Signed, delay-tolerant comparison of paired loudspeaker recordings."""

import numpy as np
from scipy.signal import correlate, resample
from scipy.optimize import minimize_scalar
from scipy.fft import next_fast_len


DEFAULT_POLARITY_CONFIG = {
    "correlation_threshold": 0.8,
    "max_delay_ms": 5.0,
    "min_rms_dbfs": -80.0,
    "start_time": 0.0,
    "end_time": 0.0,
}
MAX_ANALYSIS_TIME_SECONDS = 3600.0
CORRELATION_TOLERANCE = 1e-12


def indeterminate(reason):
    return dict(status="indeterminate", passed=False, correlation=None,
                delay_ms=None, reason=reason, valid_samples=0)


def validate_config(config):
    try:
        values = {key: float(config.get(key, default)) for key, default in DEFAULT_POLARITY_CONFIG.items()}
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("invalid_parameters") from error
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("invalid_parameters")
    if not 0 < values["correlation_threshold"] <= 1:
        raise ValueError("invalid_parameters")
    if not 0 <= values["max_delay_ms"] <= 100:
        raise ValueError("invalid_parameters")
    if not -120 <= values["min_rms_dbfs"] < 0:
        raise ValueError("invalid_parameters")
    if not (0 <= values["start_time"] <= MAX_ANALYSIS_TIME_SECONDS
            and 0 <= values["end_time"] <= MAX_ANALYSIS_TIME_SECONDS):
        raise ValueError("invalid_parameters")
    if values["end_time"] != 0 and values["end_time"] <= values["start_time"]:
        raise ValueError("invalid_parameters")
    return values


def _mono(data):
    array = np.asarray(data, dtype=np.float64)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError("invalid_audio")
    return array


def _aligned_segment(spectrum, rotation, offset, length, peak, count):
    shifted = np.fft.irfft(spectrum * np.exp(rotation * offset), n=length)
    segment = shifted[peak:peak + count]
    return segment - segment.mean()


def _refine_lag(spectrum, rotation, length, peak, template, lower, upper):
    scores = {}

    def objective(offset):
        if offset not in scores:
            segment = _aligned_segment(spectrum, rotation, offset, length, peak, len(template))
            energy = np.sqrt(np.dot(segment, segment) * np.dot(template, template))
            score = float(np.dot(segment, template) / energy) if energy > 0 else 0.0
            scores[offset] = score, np.sqrt(np.mean(segment * segment))
        return -abs(scores[offset][0])

    optimum = minimize_scalar(objective, bounds=(lower, upper), method="bounded", options={"xatol": 0.001})
    # Reuse the signed score and level from the chosen evaluation.
    objective(optimum.x)
    score, level = scores[optimum.x]
    return float(optimum.x), score, level


def compare_polarity(reference, measured, sample_rate, config=None):
    """Return a fail-closed result; never modify either input waveform.

    The fixed reference window and all candidate measured windows have equal
    length. This prevents tiny overlaps from producing a false perfect match.
    """
    config = validate_config(config or {})
    if isinstance(sample_rate, bool) or not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("invalid_sample_rate")
    try:
        g, y = _mono(reference), _mono(measured)
    except (ValueError, TypeError):
        return indeterminate("invalid_audio")
    if g.size != y.size:
        return indeterminate("length_mismatch")
    sr = float(sample_rate)
    # Compare seconds before multiplication, including imported configurations.
    duration = len(g) / sr
    if config["start_time"] >= duration or config["end_time"] > duration:
        return indeterminate("insufficient_samples")
    start = int(config["start_time"] * sr)
    end = int(config["end_time"] * sr) if config["end_time"] else len(g)
    if end > len(g):
        return indeterminate("insufficient_samples")
    g, y = g[start:end].copy(), y[start:end].copy()
    margin = int(round((config["max_delay_ms"] / 1000) * sr))
    count = len(g) - 2 * margin
    if count < max(64, int(sr * 0.02)):
        return indeterminate("insufficient_samples")
    if any(np.mean(np.abs(a) >= 0.999) >= 0.001 for a in (g, y)):
        return indeterminate("clipping")
    g -= np.mean(g)
    y -= np.mean(y)
    minimum = 10 ** (config["min_rms_dbfs"] / 20)
    if any(np.sqrt(np.mean(a * a)) < minimum for a in (g, y)):
        return indeterminate("low_level")
    template = g[margin:margin + count]

    # Reject narrowband references: delay and polarity are ambiguous for tones.
    power = np.abs(np.fft.rfft(template * np.hanning(count))) ** 2
    power[0] = 0
    cumulative = np.cumsum(power)
    if cumulative[-1] <= np.finfo(float).tiny:
        return indeterminate("low_level")
    low, high = np.searchsorted(cumulative, cumulative[-1] * np.array([0.05, 0.95]))
    bandwidth = (high - low) * sr / count
    if bandwidth < max(100.0, 8 * sr / count):
        return indeterminate("narrowband_reference")

    raw = correlate(y, template, mode="valid", method="fft")
    sums = np.concatenate(([0.0], np.cumsum(y)))
    squares = np.concatenate(([0.0], np.cumsum(y * y)))
    energies = squares[count:] - squares[:-count] - (sums[count:] - sums[:-count]) ** 2 / count
    template = template - template.mean()
    raw -= (sums[count:] - sums[:-count]) * np.mean(g[margin:margin + count])
    denom = np.sqrt(np.maximum(energies, 0) * np.dot(template, template))
    correlations = np.divide(raw, denom, out=np.zeros_like(raw), where=denom > np.finfo(float).tiny)
    spectrum = np.fft.rfft(y)
    rotation = 2j * np.pi * np.fft.rfftfreq(len(y))
    # Search between samples before selecting the two signed candidates. A
    # stepped waveform's true sub-sample peak can be weaker on the integer
    # grid than a distant half-cycle alias, even when it is an exact match.
    oversampling = 8
    circular = np.fft.irfft(spectrum * np.conj(np.fft.rfft(template, n=len(y))), n=len(y))
    fine_raw = resample(circular, len(y) * oversampling)[:2 * margin * oversampling + 1]
    fine_offsets = np.arange(len(fine_raw)) / oversampling
    fine_denom = np.interp(fine_offsets, np.arange(len(denom)), denom)
    fine_correlations = np.divide(fine_raw, fine_denom, out=np.zeros_like(fine_raw),
                                  where=fine_denom > np.finfo(float).tiny)
    candidates = []
    # Refine both signs: an inverted narrow sweep may otherwise lock onto the
    # neighboring positive half-cycle and be incorrectly accepted as normal.
    for fine_peak in {int(np.argmax(fine_correlations)), int(np.argmin(fine_correlations))}:
        location = float(fine_offsets[fine_peak])
        peak = int(round(location))
        rho = float(np.clip(correlations[peak], -1, 1))
        fractional = 0.0
        aligned_level = None
        lower = max(-peak, location - peak - 1 / oversampling)
        upper = min(2 * margin - peak, location - peak + 1 / oversampling)
        if upper > lower:
            offset, refined, level = _refine_lag(spectrum, rotation, len(y), peak, template, lower, upper)
            if abs(refined) > abs(rho):
                fractional, rho = offset, float(np.clip(refined, -1, 1))
                aligned_level = level
        candidates.append((abs(rho), peak, fractional, rho, aligned_level))
    _, peak, fractional, rho, aligned_level = max(candidates, key=lambda candidate: candidate[:4])
    result = indeterminate("low_correlation")
    result.update(correlation=rho, delay_ms=(peak + fractional - margin) * 1000 / sr, valid_samples=count)
    # A transient in discarded margins must not qualify a silent matched signal.
    if aligned_level is None:
        aligned = _aligned_segment(spectrum, rotation, fractional, len(y), peak, count)
        aligned_level = np.sqrt(np.mean(aligned * aligned))
    if np.sqrt(np.mean(template * template)) < minimum or aligned_level < minimum:
        result["reason"] = "low_level"
        return result
    if abs(rho) + CORRELATION_TOLERANCE < config["correlation_threshold"]:
        return result
    if any(value[3] * rho < 0 and value[0] >= abs(rho) * 0.95 for value in candidates):
        result["reason"] = "ambiguous_delay"
        return result
    # Separated competing peaks indicate periodicity or an ambiguous alignment.
    exclusion = max(2, int(np.ceil(sr / bandwidth)))
    competitors = np.abs(correlations).copy()
    competitors[max(0, peak - exclusion):peak + exclusion + 1] = 0
    if np.max(competitors) >= abs(rho) * 0.95:
        result["reason"] = "ambiguous_delay"
        return result
    if margin and (peak + fractional < 0.01 or peak + fractional > 2 * margin - 0.01):
        result["reason"] = "delay_at_boundary"
        return result
    # Independently inspect the whole linear lag domain. Restricting both signed
    # candidates to the allowed range can otherwise accept an interior alias
    # while the true, stronger (possibly inverted) match lies outside it.
    full_correlation = correlate(y, g, mode="full", method="fft")
    # Linear correlation has length 2N-1, often a costly prime FFT size. Pad to
    # a fast length before interpolation and exclude the padded lag samples.
    guard_length = next_fast_len(len(full_correlation), real=True)
    guard_input = np.pad(full_correlation, (0, guard_length - len(full_correlation)))
    full_fine = resample(guard_input, guard_length * oversampling)[:(len(full_correlation) - 1) * oversampling + 1]
    strongest_lag = int(np.argmax(np.abs(full_fine))) / oversampling - (len(g) - 1)
    if abs(strongest_lag) > margin + 0.01:
        result["reason"] = "delay_out_of_range"
        return result
    result.update(status="same" if rho > 0 else "inverted", passed=bool(rho > 0), reason="")
    return result
