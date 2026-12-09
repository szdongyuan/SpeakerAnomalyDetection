import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from base.pre_processing.alignment_processing import AlignmentProcessing


def test_align_play_and_rec_preserves_recorded_float64_when_padding(monkeypatch):
    monkeypatch.setattr(
        AlignmentProcessing,
        "gcc_phat",
        staticmethod(lambda stimulus, recorded: (2, None, None)),
    )

    stimulus = np.arange(5, dtype=np.float32)
    recorded = np.array([10.0, 11.0, 12.0], dtype=np.float64)

    aligned = AlignmentProcessing.align_play_and_rec_data_using_gccphat(stimulus, recorded)

    assert aligned.dtype == np.float64
    np.testing.assert_array_equal(aligned, np.array([12.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64))


def test_align_play_and_rec_preserves_recorded_float32(monkeypatch):
    monkeypatch.setattr(
        AlignmentProcessing,
        "gcc_phat",
        staticmethod(lambda stimulus, recorded: (0, None, None)),
    )

    stimulus = np.arange(3, dtype=np.float32)
    recorded = np.array([1.0, 2.0, 3.0], dtype=np.float32)

    aligned = AlignmentProcessing.align_play_and_rec_data_using_gccphat(stimulus, recorded)

    assert aligned.dtype == np.float32
    np.testing.assert_array_equal(aligned, recorded)


def test_padded_fft_keeps_the_original_cut_for_both_recording_paths(monkeypatch):
    from base.soundcard_audio_processor import SoundcardAudioProcessor

    stimulus = np.random.default_rng(23).normal(0, .04, 39520).astype(np.float32)
    recording = np.r_[np.zeros(100, np.float32), stimulus, np.zeros(1000, np.float32)]
    expected, _, _ = AlignmentProcessing.gcc_phat(stimulus, recording)
    assert expected == 100

    def unexpected_fallback(*args):
        raise AssertionError("The clear peak should use the shorter padded FFT path")

    monkeypatch.setattr(AlignmentProcessing, "gcc_phat", staticmethod(unexpected_fallback))
    assert SoundcardAudioProcessor.calculate_alignment(stimulus, recording) == expected
    np.testing.assert_array_equal(
        AlignmentProcessing.align_play_and_rec_data_using_gccphat(stimulus, recording),
        stimulus,
    )


def test_padded_fft_falls_back_for_odd_lengths_and_equal_peaks(monkeypatch):
    from unittest.mock import Mock

    stimulus = np.random.default_rng(29).normal(0, .04, 39520).astype(np.float32)
    odd_recording = np.r_[np.zeros(101, np.float32), stimulus, np.zeros(1000, np.float32)]
    silent_recording = np.zeros(len(odd_recording) + 1, np.float32)
    original = AlignmentProcessing.gcc_phat
    expected = [original(stimulus, recorded)[0] for recorded in (odd_recording, silent_recording)]
    fallback = Mock(wraps=original)
    monkeypatch.setattr(AlignmentProcessing, "gcc_phat", staticmethod(fallback))

    actual = [AlignmentProcessing.estimate_delay(stimulus, recorded) for recorded in (odd_recording, silent_recording)]
    assert actual == expected
    assert fallback.call_count == 2
