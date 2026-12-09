"""Reuse a verified golden waveform when its delay peak can be resolved safely."""

import numpy as np
from scipy.fft import next_fast_len
from scipy.signal import ZoomFFT, correlate, resample

from base.core_algorithm.polarity import (
    CORRELATION_TOLERANCE,
    _mono,
    _refine_lag,
    compare_polarity,
    validate_config,
)

_OVERSAMPLING = 8
# Preparation temporarily interpolates the full autocorrelation. Bound the size
# of that allocation and use the usual comparison for larger recordings.
_MAX_PREPARED_SAMPLES = 524_288


def _lag_envelope(reference, margin):
    """Maximum absolute autocorrelation outside each integer search radius."""
    correlation = correlate(reference, reference, mode="full", method="fft")
    padded_size = next_fast_len(len(correlation), real=True)
    padded = np.pad(correlation, (0, padded_size - len(correlation)))
    fine = np.abs(resample(padded, padded_size * _OVERSAMPLING))
    center = (len(reference) - 1) * _OVERSAMPLING
    distances = np.arange(margin * _OVERSAMPLING + 1)
    local = np.maximum(fine[center - distances], fine[center + distances])
    local[-1] = max(local[-1], fine[:center - distances[-1] + 1].max(), fine[center + distances[-1]:].max())
    envelope = np.maximum.accumulate(local[::-1])[::-1]
    return envelope[::_OVERSAMPLING].copy()


def prepare_polarity_reference(reference, sample_rate, config):
    """Prepare immutable reference data for an optional faster comparison."""
    try:
        reference = _mono(reference)
    except (TypeError, ValueError):
        return None
    config = validate_config(config)
    duration = len(reference) / sample_rate
    if config["start_time"] >= duration or config["end_time"] > duration:
        return None
    start = int(config["start_time"] * sample_rate)
    end = int(config["end_time"] * sample_rate) if config["end_time"] else len(reference)
    length = end - start
    margin = int(round(config["max_delay_ms"] / 1000 * sample_rate))
    count = length - 2 * margin
    if not (0 < margin <= length // 32 and count >= max(64, int(sample_rate * .02))):
        return None
    if len(reference) > _MAX_PREPARED_SAMPLES:
        return None

    window = slice(start, end)
    golden = reference[window].copy()
    if not len(golden) or np.max(np.abs(golden)) > 1 or np.mean(np.abs(golden) >= .999) >= .001:
        return None
    golden -= golden.mean()
    minimum = 10 ** (config["min_rms_dbfs"] / 20)
    if np.sqrt(np.mean(golden * golden)) < minimum:
        return None
    template = golden[margin:margin + count]
    power = np.abs(np.fft.rfft(template * np.hanning(count))) ** 2
    power[0] = 0
    cumulative = np.cumsum(power)
    if cumulative[-1] <= np.finfo(float).tiny:
        return None
    low, high = np.searchsorted(cumulative, cumulative[-1] * np.array([.05, .95]))
    bandwidth = (high - low) * sample_rate / count
    if bandwidth < max(100, 8 * sample_rate / count):
        return None

    return PreparedPolarityReference(reference, sample_rate, config, window, margin, golden, template, bandwidth)


class PreparedPolarityReference:
    def __init__(self, reference, sample_rate, config, window, margin, golden, template, bandwidth):
        self._reference = reference.copy()
        self._reference.setflags(write=False)
        self._sample_rate = float(sample_rate)
        self._config = dict(config)
        self._window = window
        self._margin = margin
        self._golden = golden
        self._golden_energy = np.dot(golden, golden)
        self._minimum = 10 ** (config["min_rms_dbfs"] / 20)
        self._exclusion = max(2, int(np.ceil(sample_rate / bandwidth)))
        self._template = template - template.mean()
        self._template_energy = np.dot(self._template, self._template)
        self._template_sum = self._template.sum()
        self._template_spectrum = np.fft.rfft(self._template, n=len(golden)).conj()
        self._lag_envelope = _lag_envelope(golden, margin)

        length = len(golden)
        points = 2 * margin * _OVERSAMPLING + 1
        self._offsets = np.arange(points) / _OVERSAMPLING
        # Evaluate the inverse FFT only at the delays searched by the original algorithm.
        self._local_grid = ZoomFFT(length // 2 + 1, [0, points], m=points, fs=length * _OVERSAMPLING)
        self._rotation = 2j * np.pi * np.fft.rfftfreq(length)
        self._omega_squared = self._rotation.imag ** 2
        self._omega_fourth = self._omega_squared ** 2
        self._discarded_indices = np.arange(-2 * margin, 2 * margin)
        # A conservative allowance for floating point error keeps near ties on
        # the original FFT and decision path.
        self._roundoff = 256 * np.finfo(float).eps * length

    def compare(self, measured):
        try:
            waveform = _mono(measured)
        except (TypeError, ValueError):
            return compare_polarity(self._reference, measured, self._sample_rate, self._config)
        if len(waveform) == len(self._reference):
            result = self._try_compare(waveform[self._window].copy())
            if result is not None:
                return result
        return compare_polarity(self._reference, waveform, self._sample_rate, self._config)

    def _local_correlation(self, product):
        coefficients = product.conj()
        coefficients[0] *= .5
        if len(self._golden) % 2 == 0:
            coefficients[-1] *= .5
        return (2 / len(self._golden)) * self._local_grid(coefficients).real

    def _outside_lags_are_weaker(self, measured, energy, shift):
        """Bound every outside lag using the golden autocorrelation and residual norm."""
        radius = self._margin - abs(shift)
        if shift > 0:
            overlap = np.dot(measured[shift:], self._golden[:-shift])
        elif shift < 0:
            overlap = np.dot(measured[:shift], self._golden[-shift:])
        else:
            overlap = np.dot(measured, self._golden)
        gain = overlap / self._golden_energy
        projected_energy = overlap * gain
        residual_energy = max(0.0, energy - projected_energy) + self._roundoff * (energy + projected_energy)
        # Fractional shifts cannot increase the residual's norm. Cauchy-Schwarz
        # therefore bounds its contribution at every interpolated lag.
        slack = 2 * self._roundoff * np.sqrt(energy * self._golden_energy)
        outside = abs(gain) * self._lag_envelope[radius] + np.sqrt(residual_energy * self._golden_energy)
        return abs(overlap) > outside + slack

    def _opposite_peak_bound(self, measured, y_spectrum, energy, numerator, amplitude, sign, slack):
        """Upper bound for the opposite sign's correlation during fractional refinement."""
        length = len(measured)
        count = len(self._template)
        curvature = np.sqrt((2 / length) * np.dot(np.abs(y_spectrum) ** 2, self._omega_fourth))
        # The discarded samples lie near the ends. Bound their norm between
        # integer samples using the second derivative of the shifted waveform.
        edge_norm = max(np.linalg.norm(measured[self._discarded_indices + shift]) for shift in (-1, 0, 1))
        excluded_norm = edge_norm + curvature / 8 + self._roundoff * np.sqrt(energy)
        excluded_sum = np.sqrt(2 * self._margin) * excluded_norm + abs(y_spectrum[0].real)
        nyquist_energy = y_spectrum[-1].real ** 2 / length if length % 2 == 0 else 0.0
        variance = energy * (1 - self._roundoff) - excluded_norm ** 2 - excluded_sum ** 2 / count - nyquist_energy
        if variance <= energy * .5:
            return np.inf

        # The search grid has 1/8-sample spacing. A second derivative bound
        # limits how much an opposite-sign peak can rise between grid points.
        max_curve = np.dot(amplitude, self._omega_squared)
        between = max_curve / (8 * _OVERSAMPLING ** 2)
        mean_adjustment = excluded_sum / count * abs(self._template_sum)
        opposite = np.max(-sign * numerator) + between + slack + mean_adjustment
        return opposite / np.sqrt(variance * self._template_energy)

    def _try_compare(self, measured):
        absolute = np.abs(measured)
        if absolute.max() > 1 or np.mean(absolute >= .999) >= .001:
            return None
        measured -= measured.mean()
        if np.sqrt(np.mean(measured * measured)) < self._minimum:
            return None
        energy = np.dot(measured, measured)
        spectrum = np.fft.rfft(measured)
        product = spectrum * self._template_spectrum
        fine = self._local_correlation(product)

        count = len(self._template)
        window_sum = np.cumsum(np.r_[0., measured])
        window_square_sum = np.cumsum(np.r_[0., measured * measured])
        sums = window_sum[count:] - window_sum[:-count]
        variance = window_square_sum[count:] - window_square_sum[:-count] - sums ** 2 / count
        denominator = np.sqrt(np.maximum(variance, 0) * self._template_energy)
        minimum_denominator = denominator.min()
        scale = np.sqrt(energy * self._template_energy)
        if not minimum_denominator > scale * .5:
            return None
        amplitude = np.abs(product) * (2 / len(measured))
        slack = self._roundoff * (scale + amplitude.sum())
        relative_slack = slack / minimum_denominator
        sign = 1 if fine.max() > -fine.min() else -1
        normalized = sign * fine / np.interp(self._offsets, np.arange(len(denominator)), denominator)
        peak_index = int(np.argmax(normalized))
        strongest = np.partition(normalized, len(normalized) - 2)[-2:]
        if strongest[-1] - strongest[0] <= 2 * relative_slack:
            return None

        location = self._offsets[peak_index]
        peak = int(round(location))
        lower = max(-peak, location - peak - 1 / _OVERSAMPLING)
        upper = min(2 * self._margin - peak, location - peak + 1 / _OVERSAMPLING)
        if not upper > lower:
            return None
        integer = fine[::_OVERSAMPLING] / denominator
        initial = float(np.clip(integer[peak], -1, 1))
        if sign * initial <= 4 * relative_slack:
            return None
        opposite = self._opposite_peak_bound(measured, spectrum, energy, fine, amplitude, sign, slack)
        if opposite >= .95 * abs(initial) - 4 * relative_slack:
            return None
        if not self._outside_lags_are_weaker(measured, energy, peak - self._margin):
            return None

        offset, refined, aligned_level = _refine_lag(
            spectrum, self._rotation, len(measured), peak, self._template, lower, upper
        )
        if not sign * refined > abs(initial) + 4 * relative_slack:
            return None
        rho = float(np.clip(refined, -1, 1))
        if abs(rho) + CORRELATION_TOLERANCE < self._config["correlation_threshold"]:
            return None
        if aligned_level < self._minimum or np.sqrt(np.mean(self._template * self._template)) < self._minimum:
            return None
        lag = peak + offset
        if not .01 < lag < 2 * self._margin - .01:
            return None
        competitors = np.abs(integer)
        competitors[max(0, peak - self._exclusion):peak + self._exclusion + 1] = 0
        if competitors.max() >= .95 * abs(rho) - 4 * relative_slack:
            return None
        return dict(
            status="same" if rho > 0 else "inverted",
            passed=bool(rho > 0),
            correlation=rho,
            delay_ms=(lag - self._margin) * 1000 / self._sample_rate,
            reason="",
            valid_samples=count,
        )
