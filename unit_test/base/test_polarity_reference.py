"""Reference integrity, portability and acquisition admission tests."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import chirp

from base import polarity_reference
from base.polarity_reference import PolaritySetupCache, create_reference_metadata, load_reference, validate_polarity_setup


@pytest.fixture
def reference(tmp_path):
    sr = 24000
    t = np.arange(sr // 2) / sr
    stimulus = (0.2 * chirp(t, 100, 0.5, 9000) * np.hanning(len(t))).astype(np.float32)
    wav = tmp_path / "golden.wav"
    sf.write(wav, stimulus, sr, subtype="FLOAT")
    metadata = create_reference_metadata(wav, stimulus, sr, channel=2)
    metadata["wav_path"] = "golden.wav"
    payload = {"polarity_reference": metadata, "recorded_wav_path": "obsolete/absolute/path.wav"}
    path = tmp_path / "golden.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, stimulus, sr, payload


def test_portable_reference_with_integrity_check(reference):
    path, stimulus, sr, _ = reference
    audio, metadata = load_reference(path, stimulus, sr, 2)
    np.testing.assert_allclose(audio, stimulus)
    assert metadata["known_positive"] is True


@pytest.mark.parametrize("kind, match", [
    ("stimulus", "stimulus_mismatch"), ("sample_rate", "reference_mismatch"),
    ("channel", "reference_mismatch"), ("changed", "reference_changed"),
    ("confirmation", "invalid_reference"), ("version", "invalid_reference"),
])
def test_reference_rejection(reference, kind, match):
    path, stimulus, sr, payload = reference
    channel = 2
    if kind == "stimulus":
        stimulus = -stimulus
    elif kind == "sample_rate":
        sr = 48000
    elif kind == "channel":
        channel = 0
    elif kind == "changed":
        sf.write(path.with_suffix(".wav"), -stimulus, sr, subtype="FLOAT")
    elif kind == "confirmation":
        payload["polarity_reference"]["known_positive"] = False
    else:
        payload["polarity_reference"]["schema_version"] = 2
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_reference(path, stimulus, sr, channel)


def test_pol_only_sequence_admission(reference):
    path, stimulus, sr, _ = reference
    data = SimpleNamespace(stimulus_data=stimulus, sample_rate=sr, stimulus_info={"stimulus_method": "chirp"})
    config = {"display_sequence": ["POL1"], "POL1": {"type": "POL"}, "golden_sample_result_path": str(path)}
    validate_polarity_setup(data, config, "PLAY_AND_RECORD", path.parent, 2)
    with pytest.raises(ValueError, match="unsupported_mode"):
        validate_polarity_setup(data, config, "RECORD_ONLY", path.parent, 2)
    data.stimulus_info["stimulus_method"] = "noise"
    with pytest.raises(ValueError, match="unsupported_stimulus"):
        validate_polarity_setup(data, config, "PLAY_AND_RECORD", path.parent, 2)


def test_non_pol_configuration_needs_no_reference():
    validate_polarity_setup(None, {"display_sequence": ["FR1"], "FR1": {"type": "FR"}}, "RECORD_ONLY", ".")


def test_prepared_setup_reuses_quality_checks_and_revalidates_changes(reference, monkeypatch):
    path, stimulus, sr, payload = reference
    data = SimpleNamespace(stimulus_data=stimulus, sample_rate=sr, stimulus_info={"stimulus_method": "chirp"})
    config = {
        "display_sequence": ["POL1", "POL2"],
        "POL1": {"type": "POL"},
        "POL2": {"type": "POL", "correlation_threshold": "0.8"},
        "golden_sample_result_path": str(path),
    }
    cache = PolaritySetupCache()
    compare = Mock(wraps=polarity_reference.compare_polarity)
    monkeypatch.setattr(polarity_reference, "compare_polarity", compare)

    def check():
        validate_polarity_setup(data, config, "PLAY_AND_RECORD", path.parent, 2, cache=cache)

    check()
    check()
    assert compare.call_count == 1

    config["POL1"]["correlation_threshold"] = 0.9
    check()
    assert compare.call_count == 3

    silent = np.zeros_like(stimulus)
    sf.write(path.with_suffix(".wav"), silent, sr, subtype="FLOAT")
    with pytest.raises(ValueError, match="reference_changed"):
        check()
    assert compare.call_count == 3

    payload["polarity_reference"]["waveform_sha256"] = polarity_reference.waveform_digest(silent)
    path.write_text(json.dumps(payload), encoding="utf-8")
    for _ in range(2):
        with pytest.raises(ValueError, match="low_level"):
            check()
    assert compare.call_count == 4


def test_silent_reference_cannot_be_created(tmp_path):
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(24000), 24000, subtype="FLOAT")
    with pytest.raises(ValueError, match="low_level"):
        create_reference_metadata(path, np.ones(24000), 24000)
