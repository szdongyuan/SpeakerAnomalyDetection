"""Cold start and exact parity with the original librosa feature pipeline."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from base.pre_processing.audio_feature_extraction import AudioFeatureExtraction


STFT = {"n_fft": 2048, "hop_length": 1024, "center": True}


def test_first_spectrogram_does_not_load_librosa():
    # Other tests can already have imported librosa in the pytest process.
    code = """
import sys
import numpy as np
from base.pre_processing.preprocessing_manager import PreprocessingManager

result = PreprocessingManager().process(
    np.zeros(132300, dtype=np.float32), 44100, preprocess_method="spectrogram",
    preprocess_param={"extraction_kwargs": %r},
)
assert result.shape == (130, 1025)
assert 'librosa' not in sys.modules
""" % STFT
    subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2],
        check=True, timeout=60,
    )


@pytest.mark.parametrize("length", [2048, 3071, 3072, 3073, 132300])
@pytest.mark.parametrize("time_first, flatten", [(True, False), (False, False), (True, True)])
def test_spectrogram_matches_librosa_exactly(length, time_first, flatten):
    from librosa.core.spectrum import stft

    signal = np.random.default_rng(18).standard_normal(length).astype(np.float32)
    signal[0], signal[-1] = 1, -1
    expected = np.abs(stft(y=signal, **STFT))
    if time_first:
        expected = expected.T
    if flatten:
        expected = expected.ravel()
    actual = AudioFeatureExtraction.spectrogram(
        signal, 44100, extraction_kwargs=STFT, time_series_first=time_first, flatten=flatten,
    )
    np.testing.assert_array_equal(actual, expected, strict=True)


@pytest.mark.parametrize("params", [
    {**STFT, "center": False}, {**STFT, "window": "hamming"}, {"n_fft": 512}, {},
])
def test_other_spectrogram_settings_keep_librosa(params):
    from librosa.core.spectrum import stft

    signal = np.linspace(-1, 1, 4096, dtype=np.float32)
    actual = AudioFeatureExtraction.spectrogram(signal, 44100, extraction_kwargs=params)
    np.testing.assert_array_equal(actual, np.abs(stft(y=signal, **params)).T, strict=True)


def test_invalid_input_keeps_librosa_validation():
    from librosa.util.exceptions import ParameterError

    signal = np.zeros(4096, dtype=np.float32)
    signal[0] = np.nan
    with pytest.raises(ParameterError):
        AudioFeatureExtraction.spectrogram(signal, 44100, extraction_kwargs=STFT)


def test_other_features_still_use_their_librosa_defaults():
    import librosa.feature.spectral as spectral
    import librosa.util

    signal = np.random.default_rng(23).standard_normal(4096).astype(np.float32)
    sr = 44100
    for method, expected in (
        (AudioFeatureExtraction.mfcc, spectral.mfcc(y=signal, sr=sr).T),
        (AudioFeatureExtraction.mel_spec, spectral.melspectrogram(y=signal, sr=sr).T),
        (AudioFeatureExtraction.zero_crossing_rate, spectral.zero_crossing_rate(y=signal).T),
        (AudioFeatureExtraction.spectral_flatness, spectral.spectral_flatness(y=signal).T),
        (AudioFeatureExtraction.data_normalize, librosa.util.normalize(signal)),
    ):
        np.testing.assert_array_equal(method(signal, sr), expected, strict=True)
