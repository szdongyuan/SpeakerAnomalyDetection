import copy
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Lock
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from base import stimulus_defaults, stimulus_resolver
from base.stimulus_signal.frequency_stepped import generate_frequency_stepped


@pytest.fixture(autouse=True)
def app_data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(stimulus_defaults, "DEFAULT_DIR", str(tmp_path))
    monkeypatch.setattr(stimulus_resolver, "DEFAULT_DIR", str(tmp_path))
    monkeypatch.setattr(
        stimulus_resolver.model_consts, "STORED_STIMULUS_PATH", str(tmp_path / "generated")
    )


def _detail(**overrides):
    detail = {
        "stimulus_info": {
            "stimulus_method": "chirp",
            "stimulus_type": "log",
            "sample_rate": 48000,
            "total_time": 1.0,
            "repeat_times": 1,
            "start_freq": 80,
            "stop_freq": 2000,
            "use_custom_stimulus": False,
        },
        "load_stimulus_signal_path": None,
        "stimulus_signal_path": None,
        "default_stimulus_source": {},
    }
    detail.update(overrides)
    return detail


def test_default_prefers_readable_wav(tmp_path):
    queue_dir = tmp_path / "queue"
    queue_dir.mkdir()
    preferred = queue_dir / "source.wav"
    backup = tmp_path / "backup.wav"
    wavfile.write(preferred, 24000, np.full(4800, 0.25, dtype=np.float32))
    wavfile.write(backup, 48000, np.full(48000, 0.5, dtype=np.float32))
    detail = _detail(load_stimulus_signal_path=preferred.name, stimulus_signal_path=backup.name)
    queue_path = queue_dir / "queue.json"
    original = copy.deepcopy(detail)

    stimulus_resolver.validate_default_stimulus_config(detail, using_config_path=queue_path)
    samples, rate, info, path = stimulus_resolver.resolve_default_stimulus(
        detail, runtime_sample_rate=48000, using_config_path=queue_path
    )

    assert Path(path) == preferred
    assert rate == info["sample_rate"] == 48000
    assert len(samples) == 9600
    assert info["total_time"] == 0.2
    assert samples[len(samples) // 2] == pytest.approx(0.25, abs=1e-4)
    assert detail == original
    assert set(tmp_path.rglob("*.wav")) == {preferred, backup}


@pytest.mark.parametrize("bad_samples", [None, [], [float("nan"), 1]])
def test_default_tries_backup_after_decode_failure(tmp_path, caplog, bad_samples):
    preferred = tmp_path / "unusable.wav"
    backup = tmp_path / "backup.wav"
    if bad_samples is None:
        preferred.write_bytes(b"invalid WAV")
    else:
        wavfile.write(preferred, 48000, np.asarray(bad_samples, dtype=np.float32))
    expected = np.full(480, 0.5, dtype=np.float32)
    wavfile.write(backup, 48000, expected)
    detail = _detail(
        load_stimulus_signal_path=preferred.name,
        stimulus_signal_path=backup.name,
        stimulus_info={"stimulus_method": "unavailable"},
    )

    stimulus_resolver.validate_default_stimulus_config(detail, logger=logging.getLogger(__name__))
    samples, _, _, path = stimulus_resolver.resolve_default_stimulus(
        detail, runtime_sample_rate=48000, logger=logging.getLogger(__name__)
    )

    assert Path(path) == backup
    np.testing.assert_array_equal(samples, expected)
    assert preferred.name in caplog.text


@pytest.mark.parametrize(
    ("malformation", "has_backup"),
    [("empty", True), ("truncated", False), ("zero-rate", True)],
)
def test_default_falls_back_after_malformed_wav(tmp_path, caplog, malformation, has_backup):
    preferred = tmp_path / "incomplete.wav"
    if malformation == "zero-rate":
        wavfile.write(preferred, 48000, np.zeros(480, dtype=np.int16))
        malformed_wav = bytearray(preferred.read_bytes())
        # Clear both the sample rate and byte rate in the PCM format chunk.
        malformed_wav[24:32] = bytes(8)
        preferred.write_bytes(malformed_wav)
    else:
        preferred.write_bytes(b"" if malformation == "empty" else b"RIFF\x00")
    detail = _detail(load_stimulus_signal_path=preferred.name)
    if has_backup:
        backup = tmp_path / "backup.wav"
        expected = np.full(480, 0.5, dtype=np.float32)
        wavfile.write(backup, 48000, expected)
        detail["stimulus_signal_path"] = backup.name

    stimulus_resolver.validate_default_stimulus_config(detail)
    samples, _, _, path = stimulus_resolver.resolve_default_stimulus(detail, runtime_sample_rate=48000)

    if has_backup:
        assert Path(path) == backup
        np.testing.assert_array_equal(samples, expected)
    else:
        assert path is None
        assert len(samples) == 48000
        assert list(tmp_path.rglob("*.wav")) == [preferred]
    assert preferred.name in caplog.text


def test_default_uses_original_params_after_wav_removal(tmp_path):
    preferred = tmp_path / "source.wav"
    wavfile.write(preferred, 48000, np.full(9600, 0.25, dtype=np.float32))
    detail = _detail(load_stimulus_signal_path=preferred.name)
    original = copy.deepcopy(detail)
    assert len(stimulus_resolver.resolve_default_stimulus(detail, runtime_sample_rate=48000)[0]) == 9600
    preferred.unlink()

    samples, rate, info, path = stimulus_resolver.resolve_default_stimulus(
        detail, runtime_sample_rate=44100
    )

    assert path is None
    assert len(samples) == rate == info["sample_rate"] == 44100
    assert info["use_custom_stimulus"] is True
    assert info["total_time"] == 1.0
    assert detail == original
    assert list(tmp_path.rglob("*.wav")) == []


def test_default_generated_duration_matches_samples_after_repeat_rounding():
    detail = _detail()
    detail["stimulus_info"]["repeat_times"] = 7
    original = copy.deepcopy(detail)

    samples, rate, info, _ = stimulus_resolver.resolve_default_stimulus(detail, runtime_sample_rate=48000)

    assert len(samples) == 47999
    assert info["total_time"] == len(samples) / rate
    assert detail == original


def test_default_wav_keeps_frequency_stepped_schedule_counts(tmp_path):
    stepped = generate_frequency_stepped(
        sample_rate=48000, frequency_mode="custom_linear", frequencies=[1000, 2000],
        min_duration=0.01, min_cycles=4,
    )
    preferred = tmp_path / "stepped.wav"
    wav_samples = np.append(stepped.data, np.zeros(5)).astype(np.float32)
    wavfile.write(preferred, 48000, wav_samples)
    detail = _detail(stimulus_info=stepped.metadata, load_stimulus_signal_path=preferred.name)
    original = copy.deepcopy(detail)

    samples, rate, info, _ = stimulus_resolver.resolve_default_stimulus(detail, runtime_sample_rate=48000)

    assert len(samples) == len(wav_samples)
    assert info["total_time"] == len(samples) / rate
    assert info["alignment_sample_count"] == stepped.metadata["alignment_sample_count"]
    assert info["playback_sample_count"] == stepped.metadata["playback_sample_count"]
    assert detail == original


def test_default_deduplicates_candidates_that_resolve_to_same_path(tmp_path, monkeypatch, caplog):
    preferred = tmp_path / "unreadable.wav"
    wavfile.write(preferred, 48000, np.ones(480, dtype=np.float32))
    attempted_paths = []

    def unavailable(path, sample_rate):
        attempted_paths.append(Path(path))
        raise PermissionError("Access denied")

    monkeypatch.setattr(stimulus_resolver, "load_audio_simple", unavailable)
    detail = _detail(
        load_stimulus_signal_path=preferred.name,
        stimulus_signal_path=str(preferred),
    )

    samples, _, _, path = stimulus_resolver.resolve_default_stimulus(
        detail, runtime_sample_rate=48000, using_config_path=tmp_path / "queue.json"
    )

    assert path is None
    assert len(samples) == 48000
    assert attempted_paths == [preferred]
    assert "unreadable.wav" in caplog.text and "Access denied" in caplog.text


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        ({"stimulus_method": "unavailable"}, "stimulus_method"),
        ({"stimulus_type": "unavailable"}, "stimulus_type"),
        ({"total_time": None}, "total_time"),
        ({"total_time": 0.000001}, "total_time"),
        ({"total_time": 1e100}, "total_time"),
        ({"total_time": 30000}, "total_time"),
        ({"start_freq": float("inf")}, "start_freq"),
        ({"start_freq": 5e-324}, "start_freq.*stop_freq"),
        ({"stop_freq": 5e-324}, "start_freq.*stop_freq"),
        ({"stimulus_type": "mirror_log", "start_freq": 5e-324}, "start_freq.*stop_freq"),
        ({"repeat_times": True}, "repeat_times"),
        ({"stimulus_method": "step", "num_steps": 0}, "num_steps"),
        ({"stimulus_method": "frequency_stepped", "frequency_mode": "custom_linear"}, "min_duration"),
    ],
)
def test_default_reports_invalid_parameters(overrides, field, monkeypatch):
    def unexpected_generation(*args, **kwargs):
        pytest.fail("invalid parameters reached waveform generation")

    monkeypatch.setattr(stimulus_resolver, "_generate_stimulus_data", unexpected_generation)
    info = {**_detail()["stimulus_info"], **overrides}
    detail = _detail(stimulus_info=info, load_stimulus_signal_path="missing.wav")

    with pytest.raises(ValueError, match=field) as error:
        stimulus_resolver.validate_default_stimulus_config(detail)
    assert "missing.wav" in str(error.value)
    with pytest.raises(ValueError, match=field):
        stimulus_resolver.resolve_default_stimulus(detail, runtime_sample_rate=48000)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("repeat_times", float("inf")),
        ("num_steps", float("inf")),
        ("num_steps", np.iinfo(np.intp).max),
        ("min_duration", 1e308),
        ("min_cycles", 1e308),
    ],
)
def test_default_stepped_overflow_reports_field_and_wav_path(field, value):
    info = {
        **_detail()["stimulus_info"],
        "stimulus_method": "frequency_stepped",
        "frequency_mode": "custom_linear",
        "min_duration": 0.01,
        "min_cycles": 4,
        "num_steps": 3,
    }
    info[field] = value
    detail = _detail(stimulus_info=info, load_stimulus_signal_path="missing.wav")

    with pytest.raises(ValueError, match=f"missing.wav.*{field}"):
        stimulus_resolver.validate_default_stimulus_config(detail)
    with pytest.raises(ValueError, match=f"missing.wav.*{field}"):
        stimulus_resolver.resolve_default_stimulus(detail, runtime_sample_rate=48000)


@pytest.mark.parametrize("cache_field", ["per_repetition_sample_count", "step_durations", "schedule_provenance"])
def test_default_stepped_rebuilds_overflowed_cache(cache_field):
    stepped = generate_frequency_stepped(
        sample_rate=48000, frequency_mode="custom_linear", frequencies=[1000, 2000],
        min_duration=0.01, min_cycles=4,
    )
    info = copy.deepcopy(stepped.metadata)
    if cache_field == "step_durations":
        info[cache_field][0]["sample_count"] = float("inf")
    elif cache_field == "schedule_provenance":
        info[cache_field]["min_duration"] = 10**400
    else:
        info[cache_field] = float("inf")
    detail = _detail(stimulus_info=info)
    original = copy.deepcopy(detail)

    stimulus_resolver.validate_default_stimulus_config(detail)
    samples, _, runtime_info, source_path = stimulus_resolver.resolve_default_stimulus(
        detail, runtime_sample_rate=48000
    )

    assert source_path is None
    assert detail == original
    assert runtime_info[cache_field] == stepped.metadata[cache_field]
    np.testing.assert_array_equal(samples, stepped.data.astype(np.float32))


def test_default_stepped_rebuilds_overflowed_frequencies_from_valid_bounds():
    frequency_inputs = dict(
        sample_rate=48000, frequency_mode="custom_linear", start_freq=1000, stop_freq=2000,
        num_steps=2, min_duration=0.01, min_cycles=4,
    )
    oversized_frequencies = [10**400]
    with pytest.raises(ValueError, match="frequencies"):
        generate_frequency_stepped(**frequency_inputs, frequencies=oversized_frequencies)

    detail = _detail(stimulus_info={
        **frequency_inputs, "stimulus_method": "frequency_stepped", "frequencies": oversized_frequencies,
    })
    stimulus_resolver.validate_default_stimulus_config(detail)
    samples, _, runtime_info, _ = stimulus_resolver.resolve_default_stimulus(detail, runtime_sample_rate=48000)

    assert runtime_info["frequencies"] == [1000, 2000]
    assert detail["stimulus_info"]["frequencies"] == oversized_frequencies
    expected = generate_frequency_stepped(**frequency_inputs)
    np.testing.assert_array_equal(samples, expected.data.astype(np.float32))


def test_default_requires_explicit_generation_definition():
    detail = _detail(stimulus_info={"sample_rate": 48000})

    with pytest.raises(ValueError, match="stimulus_method"):
        stimulus_resolver.validate_default_stimulus_config(detail)


def test_default_configuration_checks_config_rate_and_does_not_generate(monkeypatch):
    def unexpected_generation(*args, **kwargs):
        pytest.fail("configuration validation generated a waveform")

    monkeypatch.setattr(stimulus_resolver, "_generate_stimulus_data", unexpected_generation)
    detail = _detail()
    for duration in (0.2, 1.0, 60.0):
        detail["stimulus_info"]["total_time"] = duration
        stimulus_resolver.validate_default_stimulus_config(detail)

    for invalid_rate in (0, float("inf")):
        detail["stimulus_info"]["sample_rate"] = invalid_rate
        with pytest.raises(ValueError, match="sample_rate"):
            stimulus_resolver.validate_default_stimulus_config(detail)


def test_load_default_config_accepts_empty_source_marker_and_no_paths(tmp_path):
    expected_file = tmp_path / "ui" / "ui_config" / "default_stimulus.json"
    expected_file.parent.mkdir(parents=True)
    raw = _detail()
    del raw["default_stimulus_source"]
    expected_file.write_text(json.dumps(raw), encoding="utf-8")

    detail = stimulus_defaults.load_default_stimulus_config()
    samples, _, _, source_path = stimulus_resolver.resolve_default_stimulus(detail, runtime_sample_rate=48000)

    assert len(samples) == 48000 and source_path is None
    assert stimulus_defaults.has_default_stimulus_source(detail)
    assert not stimulus_defaults.has_default_stimulus_source(raw)
    assert detail["stimulus_info"]["use_custom_stimulus"] is True
    assert json.loads(expected_file.read_text(encoding="utf-8")) == raw
    assert list(tmp_path.rglob("*.wav")) == []


@pytest.mark.parametrize("content", ["{invalid json", "null", "[]"])
def test_load_default_config_reports_invalid_json(tmp_path, content):
    path = tmp_path / "default_stimulus.json"
    path.write_text(content, encoding="utf-8")

    with pytest.raises(ValueError, match="default_stimulus.json"):
        stimulus_defaults.load_default_stimulus_config(path)

def _noise_detail():
    detail = _detail()
    detail["stimulus_info"].update(stimulus_method="noise", stimulus_type="white_noise", total_time=0.025)
    return detail


def _generated_wavs(tmp_path):
    return set((tmp_path / "generated" / "default_generated").glob("*.wav"))


@pytest.mark.parametrize(("entrypoint", "expected"), [
    ("set_data_struct_stimulus_signal", False),
    ("set_data_struct_analysis_reference_signal", True),
])
def test_default_runtime_writes_resolved_samples_at_runtime_rate(tmp_path, entrypoint, expected):
    detail = _detail()
    original = copy.deepcopy(detail)
    runtime = SimpleNamespace()
    set_signal = getattr(stimulus_resolver, entrypoint)

    assert set_signal(runtime, detail, runtime_sample_rate=44100) is expected

    [path] = _generated_wavs(tmp_path)
    rate, samples = wavfile.read(path)
    assert rate == runtime.sample_rate == runtime.stimulus_info["sample_rate"] == 44100
    assert len(samples) == 44100
    np.testing.assert_array_equal(samples, runtime.stimulus_data)
    assert detail == original


@pytest.mark.parametrize("change", [
    None, "equivalent-input", "parameters", "runtime-rate", "missing", "bad-rate", "bad-length", "bad-samples",
    "foreign-path",
])
def test_default_runtime_reuses_saved_noise_after_reopen(tmp_path, change):
    detail = _noise_detail()
    runtime = SimpleNamespace()
    set_playback = stimulus_resolver.set_data_struct_stimulus_signal
    assert set_playback(runtime, detail, runtime_sample_rate=48000) is True
    [path] = _generated_wavs(tmp_path)
    rate, initial_samples = wavfile.read(path)
    np.testing.assert_array_equal(initial_samples, runtime.stimulus_data)

    reopened = json.loads(json.dumps(detail))
    initial_association = copy.deepcopy(reopened["default_stimulus_source"])
    runtime_rate = rate
    if change == "equivalent-input":
        reopened["stimulus_info"]["repeat_times"] = 1
        reopened["stimulus_info"]["sample_rate"] = 32000
    elif change == "parameters":
        reopened["stimulus_info"]["stimulus_type"] = "pink_noise"
    elif change == "runtime-rate":
        runtime_rate = 44100
    elif change == "missing":
        path.unlink()
    elif change == "bad-rate":
        wavfile.write(path, 44100, initial_samples)
    elif change == "bad-length":
        wavfile.write(path, rate, initial_samples[:-1])
    elif change == "bad-samples":
        wavfile.write(path, rate, np.zeros_like(initial_samples))
    elif change == "foreign-path":
        foreign = tmp_path / "foreign.wav"
        wavfile.write(foreign, rate, initial_samples)
        reopened["default_stimulus_source"]["generated_noise"]["path"] = foreign.name

    previous_parameters = copy.deepcopy(reopened["stimulus_info"])
    reference = SimpleNamespace()
    assert stimulus_resolver.set_data_struct_analysis_reference_signal(
        reference, reopened, runtime_sample_rate=runtime_rate,
    ) is True
    new_association = reopened["default_stimulus_source"]
    noise = new_association["generated_noise"]
    relative_path = Path(noise["path"])
    assert not relative_path.is_absolute()
    new_path = tmp_path / relative_path
    assert new_path in _generated_wavs(tmp_path)
    saved_rate, saved_samples = wavfile.read(new_path)
    assert saved_rate == reference.sample_rate == runtime_rate
    np.testing.assert_array_equal(saved_samples, reference.stimulus_data)
    assert reopened["stimulus_info"] == previous_parameters
    assert reopened["load_stimulus_signal_path"] is None
    assert reopened["stimulus_signal_path"] is None

    if change in (None, "equivalent-input"):
        assert new_path == path
        assert new_association == initial_association
        np.testing.assert_array_equal(saved_samples, initial_samples)
    else:
        assert new_path != path
        assert new_association != initial_association

    assert set_playback(runtime, reopened, runtime_sample_rate=runtime_rate) is False
    np.testing.assert_array_equal(runtime.stimulus_data, saved_samples)


def test_default_source_still_precedes_generated_noise(tmp_path):
    path = tmp_path / "old-default.wav"
    detail = _noise_detail()
    detail["load_stimulus_signal_path"] = path.name
    runtime = SimpleNamespace()
    set_playback = stimulus_resolver.set_data_struct_stimulus_signal
    assert set_playback(runtime, detail, runtime_sample_rate=48000) is True
    original = copy.deepcopy(detail)
    generated = _generated_wavs(tmp_path)
    fallback_samples = runtime.stimulus_data
    expected = np.full(480, 0.25, dtype=np.float32)
    wavfile.write(path, 48000, expected)

    assert set_playback(runtime, detail, runtime_sample_rate=48000) is False
    np.testing.assert_array_equal(runtime.stimulus_data, expected)
    assert runtime.stimulus_info["total_time"] == 0.01
    assert detail == original
    assert _generated_wavs(tmp_path) == generated

    path.unlink()
    assert set_playback(runtime, detail, runtime_sample_rate=48000) is False
    np.testing.assert_array_equal(runtime.stimulus_data, fallback_samples)


@pytest.mark.parametrize(("path_key", "existing"), [
    ("load_stimulus_signal_path", True),
    ("stimulus_signal_path", True),
    ("stimulus_signal_path", False),
    (None, True),
])
def test_default_runtime_preserves_source_path_on_collision(tmp_path, path_key, existing):
    runtime = SimpleNamespace()
    detail = _detail()
    set_playback = stimulus_resolver.set_data_struct_stimulus_signal
    set_playback(runtime, detail, runtime_sample_rate=48000)
    [collision] = _generated_wavs(tmp_path)
    collision.unlink()
    if existing:
        collision.write_bytes(b"the original undecodable file")
    if path_key:
        detail[path_key] = collision.relative_to(tmp_path).as_posix()
    original = copy.deepcopy(detail)

    assert set_playback(runtime, detail, runtime_sample_rate=48000) is False

    if existing:
        assert collision.read_bytes() == b"the original undecodable file"
    else:
        assert not collision.exists()
    [generated] = _generated_wavs(tmp_path) - {collision}
    rate, saved = wavfile.read(generated)
    assert rate == 48000
    np.testing.assert_array_equal(saved, runtime.stimulus_data)
    assert detail == original


@pytest.mark.parametrize("entrypoint", [
    "set_data_struct_stimulus_signal", "set_data_struct_analysis_reference_signal",
])
def test_default_runtime_failed_write_keeps_state_unpublished(tmp_path, monkeypatch, entrypoint):
    runtime = SimpleNamespace(stimulus_data=None, stimulus_info=None, sample_rate=None)
    detail = _noise_detail()
    original = copy.deepcopy(detail)

    def interrupted_write(path, samples, sample_rate):
        Path(path).write_bytes(b"partial wav")
        raise PermissionError("simulated disk failure")

    monkeypatch.setattr(stimulus_resolver, "save_audio_simple", interrupted_write)
    with pytest.raises(OSError, match=r"default_generated.*simulated disk failure"):
        getattr(stimulus_resolver, entrypoint)(runtime, detail, runtime_sample_rate=48000)

    assert not list(tmp_path.rglob("*.wav"))
    assert detail == original
    assert runtime.stimulus_data is None
    assert runtime.stimulus_info is None
    assert runtime.sample_rate is None


def test_default_runtime_concurrent_saves_publish_complete_wav(tmp_path, monkeypatch):
    both_writing = Barrier(2, timeout=10)
    replacing = Lock()
    write_wav = stimulus_resolver.save_audio_simple
    replace = stimulus_resolver.os.replace

    def interleaved_write(path, samples, sample_rate):
        both_writing.wait()
        write_wav(path, samples, sample_rate)

    def replace_once(source, target):
        with replacing:
            if Path(target) in _generated_wavs(tmp_path):
                raise PermissionError("simulated Windows sharing violation")
            replace(source, target)

    def prepare():
        runtime = SimpleNamespace()
        stimulus_resolver.set_data_struct_stimulus_signal(runtime, _detail(), runtime_sample_rate=48000)
        return runtime.stimulus_data

    monkeypatch.setattr(stimulus_resolver, "save_audio_simple", interleaved_write)
    monkeypatch.setattr(stimulus_resolver.os, "replace", replace_once)
    with ThreadPoolExecutor(max_workers=2) as pool:
        captures = [pool.submit(prepare) for _ in range(2)]
        samples = [capture.result() for capture in captures]

    [published] = _generated_wavs(tmp_path)
    rate, saved = wavfile.read(published)
    assert rate == 48000
    for runtime_samples in samples:
        np.testing.assert_array_equal(saved, runtime_samples)
