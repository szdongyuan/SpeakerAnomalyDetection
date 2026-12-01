"""Signed, delay-tolerant comparison of paired loudspeaker recordings."""

import numpy as np
from scipy.signal import correlate
from scipy.optimize import minimize_scalar


DEFAULT_POLARITY_CONFIG = {
    "correlation_threshold": 0.8,
    "max_delay_ms": 5.0,
    "min_rms_dbfs": -80.0,
    "start_time": 0.0,
    "end_time": 0.0,
}


def indeterminate(reason):
    return dict(status="indeterminate", passed=False, correlation=None,
                delay_ms=None, reason=reason, valid_samples=0)


def validate_config(config):
    values = {key: float(config.get(key, default)) for key, default in DEFAULT_POLARITY_CONFIG.items()}
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("invalid_parameters")
    if not 0 < values["correlation_threshold"] <= 1:
        raise ValueError("invalid_parameters")
    if not 0 <= values["max_delay_ms"] <= 100:
        raise ValueError("invalid_parameters")
    if not -120 <= values["min_rms_dbfs"] < 0:
        raise ValueError("invalid_parameters")
    if values["start_time"] < 0 or (values["end_time"] != 0 and values["end_time"] <= values["start_time"]):
        raise ValueError("invalid_parameters")
    return values


def _mono(data):
    array = np.asarray(data, dtype=np.float64)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1 or not np.all(np.isfinite(array)):
        raise ValueError("invalid_audio")
    return array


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
    start = int(config["start_time"] * sr)
    end = int(config["end_time"] * sr) if config["end_time"] else len(g)
    if end > len(g):
        return indeterminate("insufficient_samples")
    g, y = g[start:end].copy(), y[start:end].copy()
    margin = int(round(config["max_delay_ms"] * sr / 1000))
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
    frequencies = np.fft.rfftfreq(len(y))
    candidates = []
    # Refine both signs: an inverted narrow sweep may otherwise lock onto the
    # neighboring positive half-cycle and be incorrectly accepted as normal.
    for peak in {int(np.argmax(correlations)), int(np.argmin(correlations))}:
        rho = float(np.clip(correlations[peak], -1, 1))
        fractional = 0.0
        if 0 < peak < len(correlations) - 1:
            def fractional_correlation(offset):
                shifted = np.fft.irfft(spectrum * np.exp(2j * np.pi * frequencies * offset), n=len(y))
                segment = shifted[peak:peak + count]
                segment = segment - segment.mean()
                energy = np.sqrt(np.dot(segment, segment) * np.dot(template, template))
                return float(np.dot(segment, template) / energy) if energy > 0 else 0.0

            optimum = minimize_scalar(lambda offset: -abs(fractional_correlation(offset)),
                                      bounds=(-0.75, 0.75), method="bounded", options={"xatol": 0.01})
            refined = fractional_correlation(optimum.x)
            if abs(refined) > abs(rho):
                fractional, rho = float(optimum.x), float(np.clip(refined, -1, 1))
        candidates.append((abs(rho), peak, fractional, rho))
    _, peak, fractional, rho = max(candidates)
    result = indeterminate("low_correlation")
    result.update(correlation=rho, delay_ms=(peak + fractional - margin) * 1000 / sr, valid_samples=count)
    if abs(rho) < config["correlation_threshold"]:
        return result
    if any(value[3] * rho < 0 and value[0] >= abs(rho) * 0.95 for value in candidates):
        result["reason"] = "ambiguous_delay"
        return result
    if margin and peak in (0, 2 * margin):
        result["reason"] = "delay_at_boundary"
        return result

    # Separated competing peaks indicate periodicity or an ambiguous alignment.
    exclusion = max(2, int(np.ceil(sr / bandwidth)))
    competitors = np.abs(correlations).copy()
    competitors[max(0, peak - exclusion):peak + exclusion + 1] = 0
    if np.max(competitors) >= abs(rho) * 0.95:
        result["reason"] = "ambiguous_delay"
        return result
    result.update(status="same" if rho > 0 else "inverted", passed=bool(rho > 0), reason="")
    return result
