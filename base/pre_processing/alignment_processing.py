"""
Alignment processing for audio signals using GCC-PHAT algorithm.
Provides alignment functionality for play+record mode.
"""

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft

from base.log_manager import LogManager


def _padded_alignment(stimulus_signal, recorded_signal):
    stimulus = np.asarray(stimulus_signal)
    recorded = np.asarray(recorded_signal)
    if stimulus.ndim != 1 or recorded.ndim != 1 or stimulus.size < 12 or not recorded.size:
        return None
    length = stimulus.size + recorded.size
    padded_length = next_fast_len(length, real=True)
    # The original inverse FFT infers an even length. Keep its interpretation
    # of odd lengths, and use the usual FFT when its length is already fast.
    if length % 2 or padded_length == length or np.iscomplexobj(stimulus) or np.iscomplexobj(recorded):
        return None
    stimulus = np.asarray(stimulus, dtype=np.float64)
    recorded = np.asarray(recorded, dtype=np.float64)
    scale = np.linalg.norm(stimulus) * np.linalg.norm(recorded)
    if not np.isfinite(scale) or scale <= 0:
        return None
    error = 256 * np.finfo(float).eps * length * scale

    # Extra zero padding preserves the linear correlation. Reassemble the
    # original lag ordering before checking the same set of windows.
    correlation = irfft(rfft(recorded, padded_length) * rfft(stimulus, padded_length).conj(), padded_length)
    center = length // 2
    shifted = np.r_[correlation[-center:], correlation[:center]]
    step, width = stimulus.size // 12, stimulus.size // 11
    windows = range(length // 3, length - step, step)
    ranges = [np.ptp(shifted[start:start + width]) for start in windows]
    best_range = max(ranges)
    if not best_range > 2 * error:
        return None

    # A different padding length can move peaks slightly. Use the padded FFT
    # only if every window that could win still picks the same sample.
    peak = None
    for start, score in zip(windows, ranges):
        if best_range - score > 4 * error:
            continue
        values = np.abs(shifted[start:start + width])
        index = int(values.argmax())
        if values[index] - np.partition(values, -2)[-2] <= 2 * error:
            return None
        if peak is not None and peak != start + index:
            return None
        peak = start + index
    return None if peak is None else peak - center


class AlignmentProcessing:
    """
    Handles alignment of recorded signals with stimulus signals using GCC-PHAT.
    """

    @staticmethod
    def gcc_phat(stimulus_signal, recorded_signal):
        """
        Calculate GCC-PHAT cross-correlation and return delay.

        Args:
            stimulus_signal (np.ndarray): Reference stimulus signal
            recorded_signal (np.ndarray): Recorded signal to align

        Returns:
            tuple: (delay_samples, correlation_function, max_shift)
        """
        n = len(recorded_signal) + len(stimulus_signal)
        n_11 = len(stimulus_signal) // 11

        # Compute FFTs
        SIG = np.fft.rfft(recorded_signal, n=n)
        REF = np.fft.rfft(stimulus_signal, n=n)

        # GCC-PHAT: R = SIG * conj(REF) / |SIG * conj(REF)|
        R = SIG * np.conj(REF)

        # Compute correlation
        max_shift = n // 2
        corr_func_r = np.fft.irfft(R)
        corr_func_shifted_r = np.fft.fftshift(corr_func_r)

        # Find peak in correlation
        new_delay_samples_r = 0
        tmp_max = 0
        # Keep the ordering of the original reductions for nonfinite input.
        if np.isnan(corr_func_shifted_r).any():
            maximum, minimum = max, min
        else:
            maximum, minimum = np.max, np.min
        step = len(stimulus_signal) // 12
        for i in range(n // 3, n - step, step):
            segment = corr_func_shifted_r[i:i + n_11]
            max_min_diff = maximum(segment) - minimum(segment)
            if max_min_diff >= tmp_max:
                tmp_max = max_min_diff
                new_delay_samples_r = i + np.argmax(np.abs(segment))

        new_delay_samples_r -= max_shift
        return new_delay_samples_r, corr_func_shifted_r, max_shift

    @staticmethod
    def estimate_delay(stimulus_signal, recorded_signal):
        delay = _padded_alignment(stimulus_signal, recorded_signal)
        if delay is None:
            delay, _, _ = AlignmentProcessing.gcc_phat(stimulus_signal, recorded_signal)
        return delay

    @staticmethod
    def align_play_and_rec_data_using_gccphat(stimulus_signal, recorded_signal):
        """
        Align recorded signal with stimulus signal using GCC-PHAT and extract aligned portion.

        This method finds where the stimulus appears in the recorded signal and extracts
        only the aligned stimulus portion, matching the old blocking behavior.

        Args:
            stimulus_signal (np.ndarray): Original stimulus signal (without padding)
            recorded_signal (np.ndarray): Recorded signal containing:
                - prepare_frames of silence at start
                - stimulus response
                - prolong_frames of silence at end

        Returns:
            np.ndarray: Aligned audio data with length equal to stimulus_signal length
        """
        logger = LogManager.set_log_handler("alignment")
        recorded_signal = np.asarray(recorded_signal)
        result_dtype = recorded_signal.dtype if np.issubdtype(recorded_signal.dtype, np.floating) else np.float32

        # Calculate alignment offset using GCC-PHAT
        align_frames = AlignmentProcessing.estimate_delay(stimulus_signal, recorded_signal)

        logger.info(f"GCC-PHAT alignment: offset = {align_frames} samples")

        # Extract aligned portion (only the stimulus length)
        # This matches the old behavior: rec_data[align_frames: align_frames + len(stimulus)]
        end_frame = align_frames + len(stimulus_signal)

        # Validate bounds
        if align_frames < 0:
            logger.warning(f"Negative alignment offset {align_frames}, clipping to 0")
            align_frames = 0

        if end_frame > len(recorded_signal):
            logger.warning(f"Alignment end {end_frame} exceeds recording length {len(recorded_signal)}, clipping")
            end_frame = len(recorded_signal)

        # Extract aligned stimulus portion
        aligned_data = recorded_signal[align_frames:end_frame]

        logger.info(f"Extracted aligned data: {len(aligned_data)} samples (expected {len(stimulus_signal)})")

        # If extraction is shorter than expected due to clipping, pad with zeros
        if len(aligned_data) < len(stimulus_signal):
            shortfall = len(stimulus_signal) - len(aligned_data)
            logger.warning(f"Aligned data is {shortfall} samples short, padding with zeros")
            aligned_data = np.pad(aligned_data, (0, shortfall), mode='constant', constant_values=0)

        return aligned_data.astype(result_dtype, copy=False)
