"""Exercise old queue files with the deployed data and program directories separated."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication

from base import stimulus_resolver
from base.core_algorithm.polarity import compare_polarity
from base.polarity_reference import create_reference_metadata, load_reference
from base.pre_processing.swept_sine_chirps import StimulusSignal
from base.save_data import save_audio_simple
from ui import stimulus_window
from ui.stimulus_window import StimulusWindow


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def data_dir(tmp_path, monkeypatch, app):
    data = tmp_path / "xiting_data"
    directory = data / "audio_data/stimulus"
    directory.mkdir(parents=True)
    program = tmp_path / "app"
    program.mkdir()
    monkeypatch.chdir(program)
    monkeypatch.setattr(stimulus_window, "DEFAULT_DIR", str(data))
    monkeypatch.setattr(stimulus_resolver, "DEFAULT_DIR", str(data))
    monkeypatch.setattr(stimulus_window.model_consts, "STORED_STIMULUS_PATH", str(directory))
    monkeypatch.setattr(StimulusWindow, "get_max_input_voltage", lambda self: 5.)
    return data


def settings(method, rate):
    return dict(stimulus_method=method, stimulus_type="log", start_freq=100, stop_freq=8000,
                total_time=1., repeat_times=2, num_steps=10, sample_rate=rate,
                voltage=.1, voltage_type="RMS", use_custom_stimulus=True)


@pytest.mark.parametrize("method", ["chirp", "step"])
@pytest.mark.parametrize("rate", [44100, 48000])
def test_reopening_without_generated_wav_preserves_existing_golden(data_dir, monkeypatch, method, rate):
    info = settings(method, rate)
    generate = StimulusSignal.generate_chirps if method == "chirp" else StimulusSignal.generate_steps
    samples, _ = generate(**info)
    samples = samples.astype("float32")
    golden = data_dir / "golden.wav"
    save_audio_simple(str(golden), .2 * samples, rate)
    metadata = create_reference_metadata(golden, samples, rate)
    metadata["wav_path"] = golden.name
    reference = data_dir / "golden.json"
    reference.write_text(json.dumps({"polarity_reference": metadata}), encoding="utf-8")
    expected = compare_polarity(.2 * samples, -.2 * samples, rate)
    assert expected["status"] == "inverted"

    detail = dict(stimulus_info=info, stimulus_signal_path="audio_data/stimulus/obsolete.wav",
                  load_stimulus_signal_path="old-import.wav")
    monkeypatch.setattr(stimulus_window, "load_audio_simple", lambda *a: pytest.fail("opened a stale WAV"))
    window = StimulusWindow(detail, speaker={"samplerate": rate})
    window.ok_btn_clicked()
    saved = window.final_save_data
    assert saved["stimulus_signal_path"] is None and saved["load_stimulus_signal_path"] is None
    for payload in (detail, saved):
        target = SimpleNamespace()
        assert not stimulus_resolver.set_data_struct_stimulus_signal(
            target, deepcopy(payload), runtime_sample_rate=rate
        )
        np.testing.assert_array_equal(target.stimulus_data, samples)
        original, _ = load_reference(reference, target.stimulus_data, rate)
        assert compare_polarity(original, -.2 * samples, rate) == expected
    assert not list((data_dir / "audio_data/stimulus").iterdir())


@pytest.mark.parametrize("kind", ["white_noise", "pink_noise"])
def test_noise_reopen_and_voltage_edit_reuse_identical_samples(data_dir, kind):
    rate = 48000
    speaker = {"samplerate": rate}
    info = dict(settings("noise", rate), stimulus_type=kind)
    window = StimulusWindow({"stimulus_info": info}, speaker=speaker)
    samples = window.stimulus_data.astype("float32")
    window.ok_btn_clicked()
    saved = window.final_save_data
    assert (data_dir / saved["stimulus_signal_path"]).is_file()
    reopened = StimulusWindow(saved, speaker=speaker)
    reopened.voltage_spin_box.setValue(.2)
    np.testing.assert_array_equal(reopened.stimulus_data, samples)
    reopened.ok_btn_clicked()
    for setter in (stimulus_resolver.set_data_struct_stimulus_signal,
                   stimulus_resolver.set_data_struct_analysis_reference_signal):
        target = SimpleNamespace()
        setter(target, deepcopy(reopened.final_save_data), runtime_sample_rate=rate)
        np.testing.assert_array_equal(target.stimulus_data, samples)


@pytest.mark.parametrize("noise", [True, False])
@pytest.mark.parametrize("corrupt", [True, False])
def test_missing_or_unreadable_audio_allows_repair_without_substituting_samples(
    data_dir, monkeypatch, app, noise, corrupt
):
    rate = 48000
    path = "audio_data/stimulus/old.wav"
    if corrupt:
        (data_dir / path).write_bytes(b"invalid")
    if noise:
        info = dict(settings("noise", rate), stimulus_type="white_noise")
    else:
        info = dict(settings("chirp", rate), use_custom_stimulus=False)
    payload = dict(stimulus_info=info, stimulus_signal_path=path,
                   load_stimulus_signal_path=None if noise else path)
    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *a: warnings.append(a[-1]))
    window = StimulusWindow(payload, speaker={"samplerate": rate})
    window.show()
    app.processEvents()
    assert window.isVisible() and warnings and window.stimulus_data is None
    assert not window.custom_chk_box.isChecked()
    with pytest.raises(ValueError, match="WAV"):
        stimulus_resolver.set_data_struct_stimulus_signal(SimpleNamespace(), payload, runtime_sample_rate=rate)
    assert not stimulus_resolver.set_data_struct_analysis_reference_signal(
        SimpleNamespace(), payload, runtime_sample_rate=rate
    )
    replacement = data_dir / "replacement.wav"
    samples = np.linspace(-.1, .1, rate, dtype=np.float32)
    save_audio_simple(str(replacement), samples, rate)
    monkeypatch.setattr(stimulus_window.QFileDialog, "getOpenFileName", lambda *a: (str(replacement), ""))
    window.load_wav_btn_clicked()
    np.testing.assert_array_equal(window.stimulus_data, samples)
    monkeypatch.setattr(window, "set_ai_popup", lambda: None)
    window.ok_btn_clicked()
    assert window.final_save_data["load_stimulus_signal_path"] == "replacement.wav"


def test_external_wav_uses_data_directory_and_keeps_its_own_duration(data_dir):
    rate = 44100
    info = dict(settings("chirp", rate), use_custom_stimulus=False)
    samples = np.linspace(-.2, .2, 2 * rate, dtype=np.float32)
    save_audio_simple(str(data_dir / "input.wav"), samples, rate)
    save_audio_simple("input.wav", -samples, rate)
    payload = dict(stimulus_info=info, stimulus_signal_path="missing-cache.wav",
                   load_stimulus_signal_path="input.wav")
    window = StimulusWindow(payload, offline_reference_authoring=True)
    np.testing.assert_array_equal(window.stimulus_data, samples)
    assert window.stimulus_info["total_time"] == 2.
    window.ok_btn_clicked()
    assert window.final_save_data["load_stimulus_signal_path"] == "input.wav"
    target = SimpleNamespace()
    stimulus_resolver.set_data_struct_stimulus_signal(target, payload, runtime_sample_rate=rate)
    np.testing.assert_array_equal(target.stimulus_data, samples)


def test_resampled_legacy_wav_keeps_golden_digest_until_waveform_is_edited(data_dir):
    rate = 48000
    info = settings("chirp", 44100)
    samples, _ = StimulusSignal.generate_chirps(**info)
    path = "audio_data/stimulus/legacy.wav"
    save_audio_simple(str(data_dir / path), samples, 44100)
    payload = dict(stimulus_info=info, stimulus_signal_path=path)
    target = SimpleNamespace()
    stimulus_resolver.set_data_struct_stimulus_signal(target, deepcopy(payload), runtime_sample_rate=rate)
    golden = data_dir / "golden.wav"
    save_audio_simple(str(golden), .2 * target.stimulus_data, rate)
    metadata = create_reference_metadata(golden, target.stimulus_data, rate)
    metadata["wav_path"] = golden.name
    reference = data_dir / "golden.json"
    reference.write_text(json.dumps({"polarity_reference": metadata}), encoding="utf-8")

    window = StimulusWindow(payload, speaker={"samplerate": rate})
    saved = window.save_stimulus_to_json()
    assert saved["stimulus_signal_path"] == path
    again = SimpleNamespace()
    stimulus_resolver.set_data_struct_stimulus_signal(again, saved, runtime_sample_rate=rate)
    np.testing.assert_array_equal(target.stimulus_data, again.stimulus_data)
    load_reference(reference, again.stimulus_data, rate)
    window.stop_freq_box.setValue(7500)
    updated = window.save_stimulus_to_json()
    assert updated["stimulus_signal_path"] is None
    stimulus_resolver.set_data_struct_stimulus_signal(again, updated, runtime_sample_rate=rate)
    with pytest.raises(ValueError, match="stimulus_mismatch"):
        load_reference(reference, again.stimulus_data, rate)
    window.close()
