from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from base import stimulus_resolver
from base.stimulus_signal.frequency_stepped import generate_frequency_stepped, resolve_frequency_stepped_schedule
from consts import model_consts
from consts.frequency_stepped_consts import (
    FREQUENCY_STEPPED_GENERATOR_KEYS,
    SUPPORTED_STIMULUS_METHODS,
)


@pytest.fixture
def stored_stimulus_path(monkeypatch, tmp_path):
    path = tmp_path / "generated"
    monkeypatch.setattr(model_consts, "STORED_STIMULUS_PATH", str(path))
    return path


def _runtime_info(**overrides):
    info = {
        "stimulus_method": "frequency_stepped",
        "frequency_mode": "custom_linear",
        "stimulus_type": "custom_log",
        "sample_rate": 48000,
        "repeat_times": 2,
        "min_duration": 0.01,
        "min_cycles": 4,
        "start_freq": 100,
        "stop_freq": 1000,
        "num_steps": 10,
        "frequencies": [1000.0, 2000.0],
        "amplitude": 0.25,
        "voltage": 2.5,
        "voltage_type": "RMS",
    }
    info.update(overrides)
    return info


def test_stimulus_resolver_reexports_moved_constant_collections():
    assert stimulus_resolver.FREQUENCY_STEPPED_GENERATOR_KEYS is FREQUENCY_STEPPED_GENERATOR_KEYS
    assert stimulus_resolver.SUPPORTED_STIMULUS_METHODS is SUPPORTED_STIMULUS_METHODS


def _prepare_playback(detail, sample_rate=48000):
    target = SimpleNamespace()
    stimulus_resolver.set_data_struct_stimulus_signal(
        target, detail, runtime_sample_rate=sample_rate,
    )
    return target


def test_supported_aliases_normalize_and_retained_frequencies_regenerate_authoritative_metadata():
    detail = {"stimulus_info": _runtime_info(stimulus_method="Frequency Stepped")}
    before = deepcopy(detail)

    target = _prepare_playback(detail)

    metadata = target.stimulus_info
    assert target.sample_rate == 48000
    assert len(target.stimulus_data) == metadata["playback_sample_count"]
    assert metadata["stimulus_method"] == "frequency_stepped"
    assert metadata["frequency_mode"] == "custom_linear"
    assert metadata["frequencies"] == [1000.0, 2000.0]
    assert metadata["num_steps"] == 2
    assert metadata["alignment_sample_count"] < metadata["playback_sample_count"]
    assert target.alignment_sample_count == metadata["alignment_sample_count"]
    assert detail == before


def _source_definition(method):
    if method == "frequency_stepped":
        return _runtime_info()
    return {
        "stimulus_method": method,
        "stimulus_type": "white_noise" if method == "noise" else "linear",
        "start_freq": 100,
        "stop_freq": 1000,
        "total_time": 0.01,
        "repeat_times": 1,
    }


@pytest.fixture(params=[
    stimulus_resolver.set_data_struct_stimulus_signal,
    stimulus_resolver.set_data_struct_analysis_reference_signal,
], ids=["playback", "analysis"])
def prepare_runtime(request):
    return request.param


@pytest.fixture
def source_spies(monkeypatch, tmp_path):
    manual = tmp_path / "manual.wav"
    manual.touch()
    loaded = np.array([0.25, 0.5], dtype=np.float32)
    generated = np.array([-0.25, -0.5, 0.0], dtype=np.float32)
    loaded_paths = []
    generated_methods = []

    def load(path, rate):
        assert Path(path) == manual
        loaded_paths.append(path)
        return loaded, None

    def generate(detail, info, rate, logger=None):
        method = info["stimulus_method"]
        generated_methods.append(method)
        return generated, rate, info, method

    monkeypatch.setattr(stimulus_resolver, "load_audio_simple", load)
    monkeypatch.setattr(stimulus_resolver, "_generate_stimulus_data_at_rate", generate)
    return SimpleNamespace(
        manual=manual, loaded=loaded, generated=generated,
        loaded_paths=loaded_paths, generated_methods=generated_methods,
    )


@pytest.mark.parametrize("method", ["frequency_stepped", "chirp", "noise"])
@pytest.mark.parametrize("custom", [True, False, None], ids=["custom", "external-flag", "no-flag"])
@pytest.mark.parametrize("has_path", [True, False], ids=["manual-path", "no-manual-path"])
def test_all_methods_follow_the_same_source_rule(
    method, custom, has_path, prepare_runtime, source_spies, stored_stimulus_path,
):
    info = _source_definition(method)
    if custom is not None:
        info["use_custom_stimulus"] = custom
    detail = {
        "stimulus_info": info,
        "load_stimulus_signal_path": str(source_spies.manual) if has_path else "",
    }
    before = deepcopy(detail)
    target = SimpleNamespace()

    prepare_runtime(target, detail, runtime_sample_rate=48000)

    use_manual = has_path and custom is not True
    np.testing.assert_array_equal(
        target.stimulus_data, source_spies.loaded if use_manual else source_spies.generated,
    )
    assert len(source_spies.loaded_paths) == int(use_manual)
    assert source_spies.generated_methods == ([] if use_manual else [method])
    assert detail == before
    assert not list(stored_stimulus_path.rglob("*.wav"))


@pytest.mark.parametrize("method", ["frequency_stepped", "chirp", "noise"])
@pytest.mark.parametrize("legacy_value", ["readable", "missing", "corrupt", {"unexpected": [1, None]}])
def test_obsolete_field_is_equivalent_to_omitting_it(
    method, legacy_value, prepare_runtime, source_spies, stored_stimulus_path, monkeypatch, tmp_path,
):
    if isinstance(legacy_value, str):
        path = tmp_path / f"{legacy_value}.wav"
        if legacy_value == "readable":
            wavfile.write(path, 48000, np.ones(5, dtype=np.float32))
        elif legacy_value == "corrupt":
            path.write_bytes(b"invalid")
        legacy_value = str(path)

    def unexpected_probe(*args, **kwargs):
        pytest.fail("Parameter mode must not resolve a waveform path")

    monkeypatch.setattr(stimulus_resolver, "_iter_candidate_paths", unexpected_probe)
    detail = {"stimulus_info": _source_definition(method)}
    target_without, target_with = SimpleNamespace(), SimpleNamespace()

    prepare_runtime(target_without, detail, runtime_sample_rate=48000)
    prepare_runtime(
        target_with, {**detail, "stimulus_signal_path": legacy_value}, runtime_sample_rate=48000,
    )

    np.testing.assert_array_equal(target_with.stimulus_data, target_without.stimulus_data)
    assert target_with.stimulus_info == target_without.stimulus_info
    assert source_spies.generated_methods == [method, method]
    assert not list(stored_stimulus_path.rglob("*.wav"))


@pytest.mark.parametrize("method", ["frequency_stepped", "chirp", "noise"])
@pytest.mark.parametrize("failure", ["missing", "corrupt", "empty", "nonfinite"])
def test_unusable_manual_wav_does_not_fall_back(
    method, failure, prepare_runtime, source_spies, monkeypatch, tmp_path,
):
    legacy = tmp_path / "readable.wav"
    wavfile.write(legacy, 48000, np.ones(5, dtype=np.float32))
    detail = {
        "stimulus_info": _source_definition(method),
        "stimulus_signal_path": str(legacy),
        "load_stimulus_signal_path": str(source_spies.manual),
    }
    before = deepcopy(detail)
    existing_data = np.arange(3)
    target = SimpleNamespace(stimulus_data=existing_data, stimulus_info={"keep": True}, sample_rate=32000)

    if failure == "missing":
        source_spies.manual.unlink()

    def load(path, rate):
        assert Path(path) == source_spies.manual
        if failure == "corrupt":
            raise ValueError("corrupt WAV")
        if failure == "empty":
            return np.array([]), None
        return np.array([np.nan]), None

    monkeypatch.setattr(stimulus_resolver, "load_audio_simple", load)
    if prepare_runtime == stimulus_resolver.set_data_struct_stimulus_signal:
        with pytest.raises(ValueError, match="Cannot load stimulus WAV"):
            prepare_runtime(target, detail, runtime_sample_rate=48000)
    else:
        assert prepare_runtime(target, detail, runtime_sample_rate=48000) is False

    assert not source_spies.generated_methods
    assert target.stimulus_data is existing_data
    assert target.stimulus_info == {"keep": True}
    assert target.sample_rate == 32000
    assert detail == before


@pytest.mark.parametrize("matches", [True, False], ids=["matching-length", "different-length"])
def test_manual_frequency_stepped_wav_requires_matching_length_for_alignment(
    matches, prepare_runtime, monkeypatch, tmp_path,
):
    rate = 48000
    schedule = resolve_frequency_stepped_schedule(_runtime_info(), rate).metadata
    detail = {
        "stimulus_info": deepcopy(schedule),
        "load_stimulus_signal_path": str(tmp_path / "manual.wav"),
    }
    num_samples = schedule["playback_sample_count"] + (0 if matches else 1)
    samples = np.full(num_samples, 0.25, dtype=np.float32)
    wavfile.write(detail["load_stimulus_signal_path"], rate, samples)
    monkeypatch.setattr(stimulus_resolver, "load_audio_simple", lambda path, sr: (samples, None))
    target = SimpleNamespace(alignment_sample_count=-1)

    prepare_runtime(target, detail, runtime_sample_rate=rate)

    np.testing.assert_array_equal(target.stimulus_data, samples)
    assert target.stimulus_info["total_time"] == pytest.approx(num_samples / rate)
    assert target.stimulus_info["playback_sample_count"] == num_samples
    if matches:
        assert target.alignment_sample_count == schedule["alignment_sample_count"]
        assert target.stimulus_info["segments"] == schedule["segments"]
    else:
        assert target.stimulus_info["stimulus_method"] == "external_wav"
        assert not hasattr(target, "alignment_sample_count")
        assert "alignment_sample_count" not in target.stimulus_info
        assert "segments" not in target.stimulus_info


def test_step_sc_method_is_rejected_without_loading_wav_or_generating_silence(monkeypatch):
    def fail_if_loaded(*args, **kwargs):
        raise AssertionError("legacy step(sc) must not load an existing WAV")

    monkeypatch.setattr(stimulus_resolver, "_try_load_existing_wav", fail_if_loaded)
    detail = {
        "stimulus_signal_path": "existing.wav",
        "stimulus_info": _runtime_info(stimulus_method="step(sc)"),
    }
    data_struct = SimpleNamespace()

    with pytest.raises(ValueError, match=r"Unsupported stimulus_method: step\(sc\)"):
        stimulus_resolver.set_data_struct_stimulus_signal(
            data_struct,
            detail,
            runtime_sample_rate=48000,
        )

    assert not hasattr(data_struct, "stimulus_data")


def test_cached_same_rate_schedule_is_reused_only_with_matching_provenance():
    generated = generate_frequency_stepped(
        sample_rate=48000,
        repeat_times=2,
        min_duration=0.01,
        min_cycles=4,
        frequency_mode="custom_linear",
        frequencies=[1000.0, 2000.0],
        generate_waveform=False,
    )
    detail = {"stimulus_info": dict(generated.metadata)}

    target = _prepare_playback(detail)

    assert target.stimulus_info["segments"] == generated.metadata["segments"]

    stale = dict(generated.metadata)
    stale["schedule_provenance"] = dict(stale["schedule_provenance"])
    stale["schedule_provenance"]["frequencies"] = [2000.0, 1000.0]
    stale["segments"] = [
        {**segment, "sample_count": segment["sample_count"] + 7}
        for segment in stale["segments"]
    ]
    detail = {"stimulus_info": stale}

    target = _prepare_playback(detail)

    assert target.stimulus_info["segments"] == generated.metadata["segments"]


def test_cross_rate_cached_schedule_rebuilds_from_retained_frequencies():
    cached = generate_frequency_stepped(
        sample_rate=48000,
        repeat_times=1,
        min_duration=0.01,
        min_cycles=4,
        frequency_mode="custom_linear",
        frequencies=[1000.0, 2000.0],
        generate_waveform=False,
    )
    expected = generate_frequency_stepped(
        sample_rate=44100,
        repeat_times=1,
        min_duration=0.01,
        min_cycles=4,
        frequency_mode="custom_linear",
        frequencies=[1000.0, 2000.0],
        generate_waveform=False,
    )
    metadata = dict(cached.metadata)
    metadata["sample_rate"] = 44100
    detail = {"stimulus_info": metadata}

    target = _prepare_playback(detail, 44100)

    assert target.stimulus_info["sample_rate"] == 44100
    assert target.stimulus_info["segments"] == expected.metadata["segments"]


def test_insufficient_frequency_stepped_metadata_raises_value_error():
    detail = {
        "stimulus_info": {
            "stimulus_method": "frequency_stepped",
            "sample_rate": 48000,
            "frequency_mode": "custom_linear",
        }
    }

    with pytest.raises(ValueError, match="frequency_stepped"):
        _prepare_playback(detail)


def test_frequency_stepped_runtime_sample_rate_is_injected_when_config_missing():
    info = _runtime_info()
    info.pop("sample_rate")
    detail = {"stimulus_info": info}

    target = _prepare_playback(detail)

    assert target.stimulus_info["sample_rate"] == 48000
    assert target.stimulus_info["schedule_sample_rate"] == 48000


def test_runtime_extra_fields_are_filtered_before_generator_call(monkeypatch):
    calls = []
    real_generate = stimulus_resolver.generate_frequency_stepped

    def spy_generate(**kwargs):
        calls.append(dict(kwargs))
        return real_generate(**kwargs)

    monkeypatch.setattr(stimulus_resolver, "generate_frequency_stepped", spy_generate)
    info = _runtime_info(
        stimulus_id=123,
        stimulus_name="saved",
        is_default=True,
        stimulus_label="step(sc)",
        segments=[{"bad": "cache"}],
        step_durations=[{"bad": "cache"}],
        stimulus_payload={"nested": True},
        step_sc_row_state="valid",
        stimulus_metadata_json="{}",
        stimulus_signal_path="old.wav",
        load_stimulus_signal_path="old.wav",
        voltage_display="2.5 Vrms",
    )
    detail = {"stimulus_info": info}

    target = _prepare_playback(detail)

    assert calls
    assert set(calls[-1]) <= set(stimulus_resolver.FREQUENCY_STEPPED_GENERATOR_KEYS)
    assert "stimulus_id" not in calls[-1]
    assert "segments" not in calls[-1]
    assert target.stimulus_info["stimulus_id"] == 123
    assert target.stimulus_info["voltage_display"] == "2.5 Vrms"


def test_retained_frequencies_take_precedence_over_scalar_reconstruction_fields():
    detail = {
        "stimulus_info": _runtime_info(
            start_freq=20.0,
            stop_freq=20000.0,
            num_steps=99,
            frequencies=[315.5, 630.5, 1250.5],
        )
    }

    target = _prepare_playback(detail)

    assert target.stimulus_info["frequencies"] == [315.5, 630.5, 1250.5]
    assert target.stimulus_info["num_steps"] == 3
    assert target.stimulus_info["start_freq"] == 315.5
    assert target.stimulus_info["stop_freq"] == 1250.5


def test_voltage_and_amplitude_fields_are_preserved_but_generator_uses_unit_gain(
    monkeypatch,
):
    calls = []
    real_generate = stimulus_resolver.generate_frequency_stepped

    def spy_generate(**kwargs):
        calls.append(dict(kwargs))
        return real_generate(**kwargs)

    monkeypatch.setattr(stimulus_resolver, "generate_frequency_stepped", spy_generate)
    detail = {
        "stimulus_info": _runtime_info(
            amplitude=0.4,
            voltage=9.9,
            voltage_type="peak",
            voltage_ui_label="display-only",
        )
    }

    target = _prepare_playback(detail)

    assert "amplitude" not in calls[-1]
    assert "voltage" not in calls[-1]
    assert target.stimulus_info["amplitude"] == 0.4
    assert target.stimulus_info["voltage"] == 9.9
    assert target.stimulus_info["voltage_type"] == "peak"
    assert target.stimulus_info["voltage_ui_label"] == "display-only"


def test_frequency_stepped_runtime_rate_rebuilds_metadata():
    detail = {"stimulus_info": _runtime_info(sample_rate=44100)}
    data_struct = SimpleNamespace()

    stimulus_resolver.set_data_struct_stimulus_signal(
        data_struct,
        detail,
        runtime_sample_rate=48000,
    )

    assert data_struct.sample_rate == 48000
    assert data_struct.stimulus_info["sample_rate"] == 48000
    assert data_struct.stimulus_info["schedule_sample_rate"] == 48000


def test_runtime_playback_amplitude_does_not_change_generated_waveform():
    signals = []
    for amplitude in [0.25, 0.5, None]:
        info = _runtime_info()
        if amplitude is None:
            info.pop("amplitude", None)
        else:
            info["amplitude"] = amplitude
        data, _, metadata, _ = stimulus_resolver._generate_stimulus_data(
            {"stimulus_info": info}, 48000
        )
        signals.append(data)
        assert metadata.get("amplitude") == amplitude
        assert ("amplitude" in metadata) == (amplitude is not None)
    np.testing.assert_array_equal(signals[0], signals[1])
    np.testing.assert_array_equal(signals[0], signals[2])


@pytest.mark.parametrize("mode", [None, "invalid"])
def test_runtime_rejects_alias_only_or_invalid_mode(mode):
    info = _runtime_info(frequency_mode=mode, stimulus_type="custom_linear")
    with pytest.raises(ValueError, match="frequency_mode"):
        stimulus_resolver._generate_frequency_stepped_runtime(info, 48000)


@pytest.mark.parametrize("entrypoint", ["generate", "playback", "analysis"])
def test_runtime_config_cannot_disable_waveform_generation(entrypoint):
    detail = {"stimulus_info": _runtime_info(generate_waveform=False)}
    if entrypoint == "generate":
        data, _, metadata, _ = stimulus_resolver._generate_stimulus_data(detail, 48000)
    else:
        target = SimpleNamespace()
        setter = (stimulus_resolver.set_data_struct_stimulus_signal if entrypoint == "playback"
                  else stimulus_resolver.set_data_struct_analysis_reference_signal)
        setter(target, detail, runtime_sample_rate=48000)
        data, metadata = target.stimulus_data, target.stimulus_info
    assert data.size == metadata["playback_sample_count"] > 0
    assert np.max(np.abs(data)) > 0.9
