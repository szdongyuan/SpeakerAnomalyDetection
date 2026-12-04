"""
Psychoacoustic fluctuation strength of ECMA-418-2:2025 (4th edition), Clause 9.

Project-local implementation written from the printed standard. The printed
Clause 9 contains formulae that are internally inconsistent; this module
follows the mathematically consistent reading at the following places:

* Formula (127): the window kernel is the DFT of the rectangular analysis
  window of Formula (120), whose phase term is exp(-j*pi*f_n*(n1 + n2)). The
  printed 2*pi does not reproduce the spectrum of a windowed sinusoid.
* Formula (144): the three-bin centroid is used without the "-1" offset,
  because k starts at 0 (Formula (122)).
* Clause 5.1.5.2: regular blocks stop at the last block that fits inside the
  zero-padded signal; a final block is aligned flush with the signal end.
* Clause 9.1.7: the constants of Formulae (149)-(152) are applied to the
  modulation rate normalised by the envelope sampling rate (f / 1500 Hz).
  Read in Hz, the step cap would freeze the fine tuning completely.

Interpretations of under-specified steps:

* Spectral lines of the HSA are the complex amplitudes c of the envelope model
  p0 + sum(c * exp(j*w*n) + conj(c) * exp(-j*w*n)), so p0**2 + 2*sum(|c|**2)
  is the mean square of the envelope (Formulae (159)/(160)).
* Clause 9.1.3.6: the relative standard deviation is the standard deviation of
  the linear-regression residual divided by the mean of the smoothed envelope.
* Clause 9.1.8: every order of the dominant harmonic complex is re-estimated
  with one single-line-pair HSA at its corrected rate; components sharing an
  order are merged.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import fft as scipy_fft
from scipy import interpolate as scipy_interpolate
from scipy import ndimage as scipy_ndimage
from scipy import signal as scipy_signal

from . import ecma418_2_hearing_model as hearing_model

BLOCK_SIZE = 65536
HOP_SIZE = 16384
DOWNSAMPLE_FACTOR = 32
ENVELOPE_SAMPLE_RATE_HZ = hearing_model.SAMPLE_RATE_HZ / DOWNSAMPLE_FACTOR
ENVELOPE_BLOCK_SIZE = BLOCK_SIZE // DOWNSAMPLE_FACTOR
MODULATION_RESOLUTION_HZ = ENVELOPE_SAMPLE_RATE_HZ / ENVELOPE_BLOCK_SIZE

_EDGE_ZEROS = ENVELOPE_BLOCK_SIZE // 32
_SMOOTHING_LENGTH = ENVELOPE_BLOCK_SIZE // 64 + 1
_MIN_QUIET_LENGTH = ENVELOPE_BLOCK_SIZE * 5 // 32
_MIN_INTERVAL_END = ENVELOPE_BLOCK_SIZE // 4 - 1
_REGRESSION_EDGE = ENVELOPE_BLOCK_SIZE * 5 // 1024
_MIN_RELATIVE_STD = 1e-3
_SILENT_ENVELOPE_PA = 5e-6
_QUIET_THRESHOLD_RATIO = 0.01

_HSA_MAX_BINS = 49
_PEAK_RELATIVE_THRESHOLD = 1e-3
_PEAK_ABSOLUTE_THRESHOLD = 0.15
_ERROR_GRID_HZ = 0.25 * 2.0 ** ((np.arange(1, 17) - 2) / 3.0)
_DUPLICATE_TOLERANCE_HZ = 1.25 * MODULATION_RESOLUTION_HZ
_LINE_RELATIVE_THRESHOLD = 0.05

_W_Q1_LOW = 0.33048
_W_Q2_LOW = 0.85902
_W_Q1_HIGH = 0.21792
_W_Q2_HIGH = 4.6728
_W_F_MAX_HZ = 4.8659

_NEWTON_DELTA = 1e-5
_NEWTON_STEP_CAP = 2e-4
_NEWTON_TOLERANCE = 1e-7
_NEWTON_MAX_ITERATIONS = 40
_MIN_MODULATION_RATE_HZ = 0.125

_MAX_HARMONIC_ORDER = 5
_ASSUMED_ORDERS = (1, 2, 3)
_HARMONIC_TOLERANCE = 0.04
_W_BW_SCALE = 0.79577
_W_BW_EXPONENT = 0.43461
_A_THRESHOLD = 5.2519

OUTPUT_SAMPLE_RATE_HZ = 50.0
CALIBRATION_FACTOR_C_F = 0.003840572
_SPREAD_MEDIAN_LENGTH = 71
_SMOOTHING_TAU_S = 0.75
TRANSIENT_SKIP_SAMPLES = 36
PROMINENCE_THRESHOLD_VACIL = 0.2
REPRESENTATIVE_PERCENTILE = 90.0

_EPS0 = np.finfo(np.float64).eps


@dataclass(frozen=True)
class FluctuationStrengthResult:
    """Outputs of Clause 9.1.11 - 9.1.14."""

    fluctuation_strength_vacil: float
    time_s: np.ndarray
    fluctuation_strength_vs_time: np.ndarray
    specific_fluctuation_strength: np.ndarray
    average_specific_fluctuation_strength: np.ndarray
    bark_axis: np.ndarray
    band_center_frequencies_hz: np.ndarray
    field_type: str
    metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def is_prominent(self) -> bool:
        return self.fluctuation_strength_vacil > PROMINENCE_THRESHOLD_VACIL


@dataclass(frozen=True)
class _BlockAnalysis:
    weighted_sum: float
    harmonic_power: float
    fundamental_hz: float


_SILENT_BLOCK = _BlockAnalysis(0.0, 0.0, 0.0)


def _round_half_away(value: float) -> int:
    return int(np.sign(value) * np.floor(abs(value) + 0.5))


def _block_layout(n_samples: int) -> Tuple[np.ndarray, np.ndarray]:
    """Block start indices in the zero-padded signal and block times (Formula (162))."""

    regular_count = n_samples // HOP_SIZE + 1
    starts = list(np.arange(regular_count) * HOP_SIZE)
    if starts[-1] < n_samples:
        starts.append(n_samples)
    starts_arr = np.asarray(starts, dtype=np.int64)
    return starts_arr, starts_arr / float(hearing_model.SAMPLE_RATE_HZ)


def _rectangular_window(n_begin: int, n_end: int) -> np.ndarray:
    window = np.zeros(ENVELOPE_BLOCK_SIZE)
    window[n_begin : ENVELOPE_BLOCK_SIZE - n_end] = 1.0
    return window


def _analysis_window_bounds(envelope: np.ndarray) -> Optional[Tuple[int, int]]:
    """Clause 9.1.3: return (n1, n2) of the analysis window or None for a quieter block."""

    size = ENVELOPE_BLOCK_SIZE
    smoothed = np.round(scipy_ndimage.median_filter(envelope, size=_SMOOTHING_LENGTH, mode="nearest"), 8)
    n_begin = n_end = _EDGE_ZEROS
    smoothed = smoothed * _rectangular_window(n_begin, n_end)
    envelope_max = float(np.max(smoothed))
    if envelope_max <= _SILENT_ENVELOPE_PA:
        return None

    threshold = round(_QUIET_THRESHOLD_RATIO * envelope_max, 8)
    loud = smoothed >= threshold
    loud_indexes = np.flatnonzero(loud)
    n_begin = int(loud_indexes[0])
    n_end = size - 1 - int(loud_indexes[-1])

    first, last = n_begin, size - 1 - n_end
    quiet = ~loud[first : last + 1]
    edges = np.diff(np.concatenate([[0], quiet.astype(np.int8), [0]]))
    run_starts = np.flatnonzero(edges == 1) + first
    run_ends = np.flatnonzero(edges == -1) - 1 + first
    if run_starts.size:
        lengths = run_ends - run_starts + 1
        longest = int(np.argmax(lengths))
        if lengths[longest] > _MIN_QUIET_LENGTH:
            quiet_begin, quiet_end = int(run_starts[longest]), int(run_ends[longest])
            left_length = quiet_begin - (n_begin + _EDGE_ZEROS)
            right_length = (size - 1 - n_end - _EDGE_ZEROS) - quiet_end
            if left_length > right_length:
                n_end = size - 1 - quiet_begin + _EDGE_ZEROS
            else:
                n_begin = quiet_end + _EDGE_ZEROS

    n1, n2 = n_begin, size - 1 - n_end
    if n2 - n1 + 1 < _MIN_QUIET_LENGTH or n2 < _MIN_INTERVAL_END:
        return None
    segment = smoothed[n1 + _REGRESSION_EDGE : n2 - _REGRESSION_EDGE + 1]
    mean_value = float(np.mean(segment))
    if mean_value <= 0.0:
        return None
    index = np.arange(segment.size, dtype=np.float64)
    slope, intercept = np.polyfit(index, segment, 1)
    residual_std = float(np.std(segment - (slope * index + intercept)))
    if residual_std / mean_value < _MIN_RELATIVE_STD:
        return None
    return n1, n2


class _EnvelopeSpectrum:
    """DFT of one windowed envelope block and the HSA of Clause 9.1.4."""

    def __init__(self, envelope: np.ndarray, n1: int, n2: int):
        self.n1 = n1
        self.length = n2 - n1 + 1
        self.phase_center = n1 + n2
        windowed = np.zeros(ENVELOPE_BLOCK_SIZE)
        windowed[n1 : n2 + 1] = envelope[n1 : n2 + 1]
        self.spectrum = np.fft.fft(windowed)[:_HSA_MAX_BINS]
        self.power = np.abs(self.spectrum) ** 2
        self._bins = np.arange(_HSA_MAX_BINS, dtype=np.float64)

    def _kernel(self, rates_hz: np.ndarray, bins: int) -> np.ndarray:
        """Formula (127) with the corrected phase term; one row per rate."""

        f_n = self._bins[:bins] / ENVELOPE_BLOCK_SIZE - np.asarray(rates_hz)[..., None] / ENVELOPE_SAMPLE_RATE_HZ + _EPS0
        denominator = np.sin(np.pi * f_n)
        safe = np.abs(denominator) > 1e-12
        ratio = np.full(f_n.shape, float(self.length))
        ratio[safe] = np.sin(np.pi * f_n[safe] * self.length) / denominator[safe]
        return np.exp(-1j * np.pi * f_n * self.phase_center) * ratio

    @staticmethod
    def bin_count(highest_rate_hz: float) -> int:
        """Formula (125)."""

        return min(max(17, _round_half_away(highest_rate_hz / MODULATION_RESOLUTION_HZ) + 8), _HSA_MAX_BINS)

    def _solve(self, basis: np.ndarray, bins: int) -> Tuple[np.ndarray, np.ndarray]:
        """Real least squares of Formulae (130)-(134), stacked over the leading axis."""

        real_basis = np.concatenate([basis.real, basis.imag], axis=-2)
        target = self.spectrum[:bins]
        real_target = np.concatenate([target.real, target.imag])
        rcond = _EPS0 * max(real_basis.shape[-2:])
        solution = np.einsum("...ij,j->...i", np.linalg.pinv(real_basis, rcond=rcond), real_target)
        residual = np.einsum("...ij,...j->...i", real_basis, solution) - real_target
        return solution, np.sum(residual**2, axis=-1)

    def fit(self, rates_hz: List[float]) -> Tuple[float, np.ndarray, float]:
        """HSA with several line pairs: (p0, complex lines c_m, error E of Formula (124))."""

        bins = self.bin_count(max(rates_hz))
        positive = self._kernel(np.asarray(rates_hz), bins)
        negative = self._kernel(-np.asarray(rates_hz), bins)
        columns = [self._kernel(np.zeros(1), bins)[0]]
        for pos, neg in zip(positive, negative):
            columns.extend([pos + neg, 1j * (pos - neg)])
        solution, error = self._solve(np.stack(columns, axis=1), bins)
        return float(solution[0]), solution[1::2] + 1j * solution[2::2], float(error)

    def single_pair_fits(self, rates_hz: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Clause 9.1.4.1 for each rate independently: (p0, c, E) arrays."""

        rates = np.atleast_1d(np.asarray(rates_hz, dtype=np.float64))
        p0 = np.empty(rates.size)
        lines = np.empty(rates.size, dtype=np.complex128)
        errors = np.empty(rates.size)
        bins_per_rate = np.array([self.bin_count(r) for r in rates])
        for bins in np.unique(bins_per_rate):
            group = bins_per_rate == bins
            positive = self._kernel(rates[group], bins)
            negative = self._kernel(-rates[group], bins)
            constant = np.broadcast_to(self._kernel(np.zeros(1), bins), positive.shape)
            basis = np.stack([constant, positive + negative, 1j * (positive - negative)], axis=-1)
            solution, error = self._solve(basis, bins)
            p0[group] = solution[:, 0]
            lines[group] = solution[:, 1] + 1j * solution[:, 2]
            errors[group] = error
        return p0, lines, errors


def _modulation_weight(rate_hz: float, center_frequency_hz: float) -> float:
    """Formula (148)."""

    if rate_hz <= 0.0:
        return 0.0
    detuning = rate_hz / _W_F_MAX_HZ - _W_F_MAX_HZ / rate_hz
    if rate_hz <= _W_F_MAX_HZ:
        return 1.0 / (1.0 + (detuning * _W_Q1_LOW) ** 2) ** _W_Q2_LOW
    carrier = 1.0 / (1.0 + 0.092623 * abs(np.log2(center_frequency_hz / 1000.0)) ** 1.24)
    return carrier / (1.0 + (detuning * _W_Q1_HIGH) ** 2) ** _W_Q2_HIGH


def _local_maxima_rates(power: np.ndarray) -> List[float]:
    """Clause 9.1.5 local maxima (Formula (143)) and their rates (Formula (144))."""

    threshold = max(_PEAK_RELATIVE_THRESHOLD * power[0], _PEAK_ABSOLUTE_THRESHOLD)
    rates = []
    for k in range(1, _HSA_MAX_BINS - 1):
        if power[k] > power[k - 1] and power[k] > power[k + 1] and power[k] >= threshold:
            neighbours = power[k - 1 : k + 2]
            centroid = float(np.dot(np.arange(k - 1, k + 2), neighbours) / np.sum(neighbours))
            rates.append(centroid * MODULATION_RESOLUTION_HZ)
    return rates


def _error_grid_minimum(spectrum: _EnvelopeSpectrum) -> Optional[float]:
    errors = spectrum.single_pair_fits(_ERROR_GRID_HZ)[2]
    interior = np.arange(1, errors.size - 1)
    minima = interior[(errors[interior] < errors[interior - 1]) & (errors[interior] < errors[interior + 1])]
    if minima.size == 0:
        return None
    return float(_ERROR_GRID_HZ[minima[np.argmin(errors[minima])]])


def _candidate_rates(spectrum: _EnvelopeSpectrum) -> Optional[Tuple[List[float], np.ndarray]]:
    """Clause 9.1.5: candidate line pairs and their HSA amplitudes, or None if unmodulated."""

    peak_rates = _local_maxima_rates(spectrum.power)
    minimum_rate = _error_grid_minimum(spectrum)
    if minimum_rate is None:
        if not peak_rates:
            return None
        rates = sorted(peak_rates)
        _, lines, _ = spectrum.fit(rates)
        return rates, lines

    duplicates = {i for i, rate in enumerate(peak_rates) if abs(minimum_rate - rate) < _DUPLICATE_TOLERANCE_HZ}
    if duplicates:
        options = [
            sorted([minimum_rate] + [r for i, r in enumerate(peak_rates) if i not in duplicates]),
            sorted(peak_rates),
        ]
    else:
        options = [sorted([minimum_rate] + peak_rates)]
    best = None
    for rates in options:
        _, lines, error = spectrum.fit(rates)
        if best is None or error < best[2]:
            best = (rates, lines, error)
    return best[0], best[1]


def _fine_tune(spectrum: _EnvelopeSpectrum, start_hz: float) -> float:
    """Clause 9.1.7 damped Newton search on the normalised modulation rate."""

    x = start_hz / ENVELOPE_SAMPLE_RATE_HZ
    for _ in range(1, _NEWTON_MAX_ITERATIONS):
        probes = np.array([x - _NEWTON_DELTA, x, x + _NEWTON_DELTA]) * ENVELOPE_SAMPLE_RATE_HZ
        e_minus, e_center, e_plus = spectrum.single_pair_fits(probes)[2]
        first = (e_plus - e_minus) / (2.0 * _NEWTON_DELTA)
        second = (e_plus - 2.0 * e_center + e_minus) / _NEWTON_DELTA**2
        step = 0.25 * np.sign(first) * min(abs(first) / (abs(second) + _EPS0), _NEWTON_STEP_CAP)
        x -= step
        if abs(step) <= _NEWTON_TOLERANCE:
            break
    return x * ENVELOPE_SAMPLE_RATE_HZ


def _harmonic_orders(rates: np.ndarray, weighted: np.ndarray, reference_hz: float) -> Tuple[float, List[int]]:
    """Clause 9.1.8: fundamental rate and the harmonic orders of the dominant complex."""

    best_energy, best_fundamental, best_orders = -1.0, reference_hz, [1]
    for order in _ASSUMED_ORDERS:
        fundamental = reference_hz / order
        ratios = np.array([_round_half_away(rate / fundamental) for rate in rates])
        ratios[ratios > _MAX_HARMONIC_ORDER] = 0
        valid = ratios > 0
        members = np.zeros(rates.size, dtype=bool)
        members[valid] = np.abs(rates[valid] / (ratios[valid] * fundamental) - 1.0) < _HARMONIC_TOLERANCE
        energy = float(np.sum(weighted[members]))
        if energy > best_energy:
            best_energy, best_fundamental = energy, fundamental
            best_orders = sorted(set(int(r) for r in ratios[members]))
    return best_fundamental, best_orders


def _analyse_block(envelope: np.ndarray, center_frequency_hz: float) -> _BlockAnalysis:
    """Clauses 9.1.3 - 9.1.9 for one envelope block of one band."""

    bounds = _analysis_window_bounds(envelope)
    if bounds is None:
        return _SILENT_BLOCK
    spectrum = _EnvelopeSpectrum(envelope, *bounds)

    candidates = _candidate_rates(spectrum)
    if candidates is None:
        return _SILENT_BLOCK
    rates, lines = candidates
    amplitudes = np.abs(lines) ** 2
    keep = amplitudes > _LINE_RELATIVE_THRESHOLD * np.max(amplitudes)
    if not np.any(keep):
        return _SILENT_BLOCK
    rates_arr = np.asarray(rates)[keep]
    amplitudes = amplitudes[keep]
    weighted = amplitudes * np.array([_modulation_weight(r, center_frequency_hz) for r in rates_arr])
    i_max = int(np.argmax(weighted))

    reference_hz = float(rates_arr[i_max])
    tuned_hz = _fine_tune(spectrum, reference_hz)
    if abs(tuned_hz - reference_hz) <= _DUPLICATE_TOLERANCE_HZ:
        reference_hz = tuned_hz
        _, tuned_lines, _ = spectrum.single_pair_fits(tuned_hz)
        rates_arr[i_max] = tuned_hz
        amplitudes[i_max] = abs(tuned_lines[0]) ** 2
        weighted[i_max] = amplitudes[i_max] * _modulation_weight(tuned_hz, center_frequency_hz)
    if reference_hz < _MIN_MODULATION_RATE_HZ:
        return _SILENT_BLOCK

    fundamental_hz, orders = _harmonic_orders(rates_arr, weighted, reference_hz)
    order_rates_arr = np.asarray(orders, dtype=np.float64) * fundamental_hz
    constants, order_lines, _ = spectrum.single_pair_fits(order_rates_arr)
    order_amplitudes_arr = np.abs(order_lines) ** 2
    order_weighted = order_amplitudes_arr * np.array(
        [_modulation_weight(r, center_frequency_hz) for r in order_rates_arr]
    )
    constant = float(np.mean(constants))

    weighted_total = float(np.sum(order_weighted))
    centroid = float(np.dot(order_rates_arr, order_weighted)) / (weighted_total + _EPS0)
    spread_weight = 1.0 + _W_BW_SCALE * abs(centroid - reference_hz) ** _W_BW_EXPONENT
    return _BlockAnalysis(
        weighted_sum=spread_weight * weighted_total,
        harmonic_power=constant**2 + 2.0 * float(np.sum(order_amplitudes_arr)),
        fundamental_hz=fundamental_hz,
    )


def _band_envelopes(band_signal: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """Formula (119) per block followed by keep-every-32nd downsampling.

    Taking every 32nd sample of the analytic signal equals the inverse DFT of
    its one-sided spectrum folded onto ENVELOPE_BLOCK_SIZE bins.
    """

    segments = np.stack([band_signal[s : s + BLOCK_SIZE] for s in starts])
    half = scipy_fft.rfft(segments, axis=1, workers=-1)
    one_sided = np.zeros((len(starts), BLOCK_SIZE), dtype=np.complex128)
    one_sided[:, 0] = half[:, 0]
    one_sided[:, 1 : BLOCK_SIZE // 2] = 2.0 * half[:, 1 : BLOCK_SIZE // 2]
    one_sided[:, BLOCK_SIZE // 2] = half[:, BLOCK_SIZE // 2]
    folded = one_sided.reshape(len(starts), DOWNSAMPLE_FACTOR, ENVELOPE_BLOCK_SIZE).sum(axis=1)
    return np.abs(scipy_fft.ifft(folded, axis=1, workers=-1)) / DOWNSAMPLE_FACTOR


def _truncated_moving_median(values: np.ndarray, length: int) -> np.ndarray:
    half = length // 2
    padded = np.concatenate([np.full(half, np.nan), values, np.full(half, np.nan)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, length)
    return np.nanmedian(windows, axis=1)


def _scale_with_hsa_loudness(blocks: List[List[_BlockAnalysis]]) -> Tuple[np.ndarray, np.ndarray]:
    """Clause 9.1.10: A(l, z) and the fundamental rates f1(l, z)."""

    weighted_sum = np.array([[b.weighted_sum for b in row] for row in blocks])
    harmonic_power = np.array([[b.harmonic_power for b in row] for row in blocks])
    fundamental = np.array([[b.fundamental_hz for b in row] for row in blocks])
    specific_loudness = hearing_model.apply_loudness_threshold(
        hearing_model.specific_loudness_from_rms(np.sqrt(0.5 * harmonic_power))
    )
    loudness_max = np.max(specific_loudness, axis=1, keepdims=True)
    scaled = (
        specific_loudness**2
        / (loudness_max + _EPS0)
        / (harmonic_power + _EPS0)
        * ENVELOPE_BLOCK_SIZE
        * weighted_sum
    )
    below = scaled < _A_THRESHOLD
    scaled[below] = 0.0
    fundamental[below] = 0.0
    return scaled, fundamental


def _specific_fluctuation_strength(
    scaled: np.ndarray, block_times_s: np.ndarray, duration_s: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Clause 9.1.11: interpolation to 50 Hz, nonlinear calibration and smoothing."""

    output_times = np.arange(int(np.floor(duration_s * OUTPUT_SAMPLE_RATE_HZ)) + 1) / OUTPUT_SAMPLE_RATE_HZ
    estimate = scipy_interpolate.PchipInterpolator(block_times_s, scaled, axis=0)(output_times)
    estimate = np.maximum(estimate, 0.0)

    quadratic_mean = np.sqrt(np.mean(estimate**2, axis=1))
    linear_mean = np.mean(estimate, axis=1)
    spread = _truncated_moving_median(quadratic_mean / (linear_mean + _EPS0), _SPREAD_MEDIAN_LENGTH)
    exponent = 0.37106 * (np.tanh(1.6407 * (spread - 2.5804)) + 1.0) * 0.5 + 0.58449
    calibrated = CALIBRATION_FACTOR_C_F * estimate ** exponent[:, None]

    decay = np.exp(-1.0 / (OUTPUT_SAMPLE_RATE_HZ * _SMOOTHING_TAU_S))
    smoothed, _ = scipy_signal.lfilter(
        [1.0 - decay], [1.0, -decay], calibrated, axis=0, zi=decay * calibrated[:1]
    )
    return output_times, smoothed


def compute_fluctuation_strength(
    signal_pa: np.ndarray,
    sample_rate: int,
    *,
    field_type: hearing_model.FieldType = "free",
) -> FluctuationStrengthResult:
    """Fluctuation strength of a mono sound-pressure signal (Pa) per ECMA-418-2:2025 Clause 9."""

    x = hearing_model.prepare_input_signal(signal_pa, sample_rate)
    n_samples = x.size
    duration_s = n_samples / float(hearing_model.SAMPLE_RATE_HZ)
    if int(np.floor(duration_s * OUTPUT_SAMPLE_RATE_HZ)) < TRANSIENT_SKIP_SAMPLES:
        raise ValueError(
            f"signal too short: at least {TRANSIENT_SKIP_SAMPLES / OUTPUT_SAMPLE_RATE_HZ:.2f} s are required"
        )

    ear_filtered = hearing_model.apply_ear_filter(np.concatenate([np.zeros(BLOCK_SIZE), x]), field_type)
    starts, block_times_s = _block_layout(n_samples)

    blocks: List[List[_BlockAnalysis]] = [[_SILENT_BLOCK] * hearing_model.BAND_COUNT for _ in starts]
    for band_index, center_hz in enumerate(hearing_model.BAND_CENTER_FREQUENCIES_HZ):
        envelopes = _band_envelopes(hearing_model.auditory_band_signal(ear_filtered, band_index), starts)
        for block_index, envelope in enumerate(envelopes):
            blocks[block_index][band_index] = _analyse_block(envelope, float(center_hz))

    scaled, fundamental = _scale_with_hsa_loudness(blocks)
    output_times, specific = _specific_fluctuation_strength(scaled, block_times_s, duration_s)
    vs_time = hearing_model.CRITICAL_BAND_STEP * np.sum(specific, axis=1)
    settled = slice(TRANSIENT_SKIP_SAMPLES, None)
    return FluctuationStrengthResult(
        fluctuation_strength_vacil=float(np.percentile(vs_time[settled], REPRESENTATIVE_PERCENTILE)),
        time_s=output_times,
        fluctuation_strength_vs_time=vs_time,
        specific_fluctuation_strength=specific,
        average_specific_fluctuation_strength=np.mean(specific[settled], axis=0),
        bark_axis=hearing_model.CRITICAL_BAND_RATE.copy(),
        band_center_frequencies_hz=hearing_model.BAND_CENTER_FREQUENCIES_HZ.copy(),
        field_type=field_type,
        metadata={
            "standard": "ECMA-418-2:2025 Clause 9",
            "sample_rate_input_hz": int(sample_rate),
            "sample_rate_internal_hz": hearing_model.SAMPLE_RATE_HZ,
            "block_times_s": block_times_s,
            "block_fundamental_rate_hz": fundamental,
        },
    )
