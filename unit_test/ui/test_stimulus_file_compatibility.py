"""Exercise old queue files with the deployed data and program directories separated."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication
from scipy.io import wavfile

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
    assert "stimulus_signal_path" not in saved
    assert saved["load_stimulus_signal_path"] is None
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
def test_noise_reopen_regenerates_from_parameters_and_voltage_edit_keeps_preview(data_dir, kind, monkeypatch):
    rate = 48000
    speaker = {"samplerate": rate}
    info = dict(settings("noise", rate), stimulus_type=kind)
    monkeypatch.setattr(np.random, "normal", np.random.default_rng(1234).normal)
    window = StimulusWindow({"stimulus_info": info}, speaker=speaker)
    first = window.stimulus_data.copy()
    window.ok_btn_clicked()
    saved = window.final_save_data
    assert "stimulus_signal_path" not in saved
    monkeypatch.setattr(stimulus_window, "load_audio_simple", lambda *_: pytest.fail("decoded stale WAV"))
    reopened = StimulusWindow(dict(saved, stimulus_signal_path="unused.wav"), speaker=speaker)
    samples = reopened.stimulus_data.copy()
    assert not np.array_equal(first, samples)
    reopened.voltage_spin_box.setValue(.2)
    np.testing.assert_array_equal(reopened.stimulus_data, samples)
    reopened.ok_btn_clicked()
    assert reopened.final_save_data["stimulus_info"]["voltage"] == .2
    assert not list((data_dir / "audio_data/stimulus").iterdir())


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
    historical = data_dir / "historical.wav"
    wavfile.write(historical, rate, np.full(16, .5, np.float32))
    payload = dict(stimulus_info=dict(info, use_custom_stimulus=False), stimulus_signal_path=str(historical),
                   load_stimulus_signal_path=path)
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


def test_historical_wav_does_not_affect_parameter_preview_or_golden_digest(data_dir, monkeypatch):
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

    monkeypatch.setattr(stimulus_window, "load_selected_stimulus_wav", lambda *_, **__: pytest.fail("resolved historical WAV"))
    window = StimulusWindow(payload, speaker={"samplerate": rate})
    saved = window.save_stimulus_to_json()
    assert "stimulus_signal_path" not in saved
    again = SimpleNamespace()
    stimulus_resolver.set_data_struct_stimulus_signal(again, saved, runtime_sample_rate=rate)
    np.testing.assert_array_equal(target.stimulus_data, again.stimulus_data)
    load_reference(reference, again.stimulus_data, rate)
    window.stop_freq_box.setValue(7500)
    updated = window.save_stimulus_to_json()
    assert "stimulus_signal_path" not in updated
    stimulus_resolver.set_data_struct_stimulus_signal(again, updated, runtime_sample_rate=rate)
    with pytest.raises(ValueError, match="stimulus_mismatch"):
        load_reference(reference, again.stimulus_data, rate)
    window.close()


@pytest.mark.parametrize("method", ["chirp", "noise", "step_sc"])
@pytest.mark.parametrize("custom", [True, False, None])
@pytest.mark.parametrize("manual", [True, False])
def test_editor_chooses_source_before_method(data_dir, monkeypatch, method, custom, manual):
    rate = 48000
    info = settings(method, rate)
    if method == "noise":
        info["stimulus_type"] = "white_noise"
    elif method == "step_sc":
        info.update(stimulus_method="frequency_stepped", frequency_mode="custom_linear", stimulus_type="custom_linear",
                    min_cycles=2., min_duration=.01)
    if custom is None:
        info.pop("use_custom_stimulus")
    else:
        info["use_custom_stimulus"] = custom
    path = data_dir / "manual.wav"
    samples = np.linspace(-.25, .25, 4800, dtype=np.float32)
    wavfile.write(path, rate, samples)
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)
    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    payload = dict(stimulus_info=info, stimulus_signal_path={"unknown": [1, 2]},
                   load_stimulus_signal_path=path.name if manual else None)
    window = StimulusWindow(payload, speaker={"samplerate": rate})
    assert not warnings
    selected = custom is not True and manual
    assert window.custom_chk_box.isChecked() is not selected
    if selected:
        np.testing.assert_array_equal(window.stimulus_data, samples)
        assert window.stimulus_info["total_time"] == .1
    else:
        assert window.stimulus_data is not None and len(window.stimulus_data) != len(samples)
    window.ok_btn_clicked()
    saved = window.final_save_data
    assert saved["load_stimulus_signal_path"] == (path.name if selected else None)
    assert saved["stimulus_info"]["stimulus_method"] == info["stimulus_method"]
    assert "stimulus_signal_path" not in saved
    if selected:
        reopened = StimulusWindow(saved, speaker={"samplerate": rate})
        np.testing.assert_array_equal(reopened.stimulus_data, samples)
        if method == "step_sc":
            assert saved["stimulus_info"]["min_cycles"] == info["min_cycles"]
            reopened.custom_chk_box.setChecked(True)
            assert reopened.custom_chk_box.isChecked()
            assert len(reopened.stimulus_data) != len(samples)


@pytest.mark.parametrize("manual", [True, False])
def test_export_wav_keeps_selected_source(data_dir, monkeypatch, manual):
    rate = 48000
    path = data_dir / "manual.wav"
    wavfile.write(path, rate, np.linspace(-.2, .2, 4800, dtype=np.float32))
    info = dict(settings("chirp", rate), use_custom_stimulus=not manual)
    window = StimulusWindow(dict(stimulus_info=info, load_stimulus_signal_path=path.name),
                            speaker={"samplerate": rate})
    output = data_dir / "export.wav"
    monkeypatch.setattr(stimulus_window.QFileDialog, "getSaveFileName", lambda *_: ("", ""))
    window.save_wav_btn_clicked()
    assert not output.exists()
    preview = window.stimulus_data.copy()
    monkeypatch.setattr(stimulus_window.QFileDialog, "getSaveFileName", lambda *_: (str(output), ""))
    window.save_wav_btn_clicked()
    actual_rate, samples = wavfile.read(output)
    assert actual_rate == rate
    np.testing.assert_array_equal(samples, preview.astype(np.float32))
    window.ok_btn_clicked()
    assert window.final_save_data["load_stimulus_signal_path"] == (path.name if manual else None)


@pytest.mark.parametrize("legacy_key", [False, True])
@pytest.mark.parametrize("incomplete_info", [None, {"total_time": 1., "sample_rate": 48000}])
def test_saved_queue_without_definition_requires_reconfiguration(
    data_dir, monkeypatch, legacy_key, incomplete_info,
):
    payload = {}
    if incomplete_info is not None:
        payload["stimulus_info"] = incomplete_info
    if legacy_key:
        payload["stimulus_signal_path"] = "historical.wav"
        wavfile.write(data_dir / "historical.wav", 48000, np.ones(1600, np.float32))

    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(stimulus_window, "load_audio_simple", lambda *_: pytest.fail("decoded historical WAV"))
    monkeypatch.setattr(StimulusWindow, "miss_popup", lambda self: warnings.append("missing stimulus"))
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)
    with pytest.raises(ValueError, match="Missing stimulus parameters"):
        stimulus_resolver.set_data_struct_stimulus_signal(SimpleNamespace(), payload, runtime_sample_rate=48000)
    window = StimulusWindow(payload, speaker={"samplerate": 48000})
    assert warnings
    assert window.stimulus_data is None
    assert not window.custom_chk_box.isChecked()
    window.ok_btn_clicked()
    assert window.final_save_data is None
    exported = data_dir / "export.wav"
    monkeypatch.setattr(stimulus_window.QFileDialog, "getSaveFileName", lambda *_: (str(exported), ""))
    window.save_wav_btn_clicked()
    assert not exported.exists()

    window.custom_chk_box.setChecked(True)
    assert window.stimulus_data is not None
    window.ok_btn_clicked()
    assert window.final_save_data["stimulus_info"]["use_custom_stimulus"] is True


@pytest.mark.parametrize("repeat", [None, ["invalid"], 10**80])
def test_manual_wav_opens_and_round_trips_with_malformed_generator_fields(data_dir, monkeypatch, repeat):
    rate = 48000
    path = data_dir / "selected.wav"
    samples = np.linspace(-.25, .25, 4800, dtype=np.float32)
    wavfile.write(path, rate, samples)
    info = dict(settings("chirp", rate), use_custom_stimulus=False, repeat_times=repeat)
    payload = {"stimulus_info": info, "load_stimulus_signal_path": path.name}
    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)
    speaker = {"samplerate": rate}
    window = StimulusWindow(payload, speaker=speaker)
    np.testing.assert_array_equal(window.stimulus_data, samples)
    assert window.stimulus_info["sample_rate"] == rate
    assert window.stimulus_info["total_time"] == .1
    assert window.voltage_spin_box.value() == info["voltage"]
    window.ok_btn_clicked()
    saved = window.final_save_data
    assert saved["load_stimulus_signal_path"] == path.name
    assert saved["stimulus_info"]["repeat_times"] == repeat
    assert saved["stimulus_info"]["stimulus_method"] == "chirp"

    reopened = StimulusWindow(saved, speaker=speaker)
    reopened.custom_chk_box.setChecked(True)
    assert reopened.custom_chk_box.isChecked()
    assert len(reopened.stimulus_data) != len(samples)
    reopened.ok_btn_clicked()
    assert reopened.final_save_data["load_stimulus_signal_path"] is None
    assert not warnings


def test_failed_controller_generation_cannot_confirm_or_export_old_preview(data_dir, monkeypatch):
    rate = 48000
    info = dict(settings("chirp", rate), stimulus_type="mirror_log")
    window = StimulusWindow({"stimulus_info": info}, speaker={"samplerate": rate})
    assert window.stimulus_data is not None
    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)

    window.stop_freq_box.setValue(info["start_freq"])
    window.stop_freq_box.editingFinished.emit()
    assert warnings
    window.ok_btn_clicked()
    assert window.final_save_data is None
    exported = data_dir / "export.wav"
    monkeypatch.setattr(stimulus_window.QFileDialog, "getSaveFileName", lambda *_: (str(exported), ""))
    window.save_wav_btn_clicked()
    assert not exported.exists()

    window.stop_freq_box.setValue(info["stop_freq"])
    window.stop_freq_box.editingFinished.emit()
    window.ok_btn_clicked()
    assert window.final_save_data["stimulus_info"]["stop_freq"] == info["stop_freq"]


@pytest.mark.parametrize("finish_as_custom", [False, True])
def test_switching_sources_preserves_parameter_edits_and_the_manual_definition(
    data_dir, monkeypatch, finish_as_custom,
):
    rate = 48000
    path = data_dir / "selected.wav"
    samples = np.linspace(-.25, .25, 4800, dtype=np.float32)
    wavfile.write(path, rate, samples)
    info = dict(settings("chirp", rate), use_custom_stimulus=False)
    payload = {"stimulus_info": info, "load_stimulus_signal_path": path.name}
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)
    window = StimulusWindow(payload, speaker={"samplerate": rate})
    window.custom_chk_box.setChecked(True)
    window.stop_freq_box.setValue(6500)
    window.total_time_box.setValue(1.5)
    generated = window.stimulus_data.copy()

    window.custom_chk_box.setChecked(False)
    np.testing.assert_array_equal(window.stimulus_data, samples)
    if finish_as_custom:
        window.custom_chk_box.setChecked(True)
        assert window.stop_freq_box.value() == 6500
        assert window.total_time_box.value() == 1.5
        np.testing.assert_array_equal(window.stimulus_data, generated)

    window.ok_btn_clicked()
    saved = window.final_save_data
    assert saved["load_stimulus_signal_path"] == (None if finish_as_custom else path.name)
    assert saved["stimulus_info"]["stop_freq"] == (6500 if finish_as_custom else info["stop_freq"])
    assert saved["stimulus_info"]["total_time"] == (1.5 if finish_as_custom else info["total_time"])


@pytest.mark.parametrize("start_manual", [False, True])
def test_last_imported_wav_is_used_after_switching_sources(data_dir, monkeypatch, start_manual):
    rate = 48000
    first = data_dir / "first.wav"
    replacement = data_dir / "replacement.wav"
    exported = data_dir / "export.wav"
    first_samples = np.full(4800, .125, np.float32)
    replacement_samples = np.linspace(-.25, .25, 9600, dtype=np.float32)
    wavfile.write(first, rate, first_samples)
    wavfile.write(replacement, rate, replacement_samples)
    info = dict(settings("chirp", rate), use_custom_stimulus=not start_manual)
    payload = {"stimulus_info": info, "load_stimulus_signal_path": first.name if start_manual else None}
    prompts = []
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: prompts.append("changed"))

    window = StimulusWindow(payload, speaker={"samplerate": rate})
    if start_manual:
        np.testing.assert_array_equal(window.stimulus_data, first_samples)
    else:
        window.custom_chk_box.setChecked(False)
    chosen = iter([(str(replacement), ""), ("", "")])
    monkeypatch.setattr(stimulus_window.QFileDialog, "getOpenFileName", lambda *_: next(chosen))
    window.load_wav_btn_clicked()
    window.load_wav_btn_clicked()
    np.testing.assert_array_equal(window.stimulus_data, replacement_samples)

    window.custom_chk_box.setChecked(True)
    assert not np.array_equal(window.stimulus_data, replacement_samples)
    window.custom_chk_box.setChecked(False)
    np.testing.assert_array_equal(window.stimulus_data, replacement_samples)

    monkeypatch.setattr(stimulus_window.QFileDialog, "getSaveFileName", lambda *_: (str(exported), ""))
    window.save_wav_btn_clicked()
    rate_written, samples_written = wavfile.read(exported)
    assert rate_written == rate
    np.testing.assert_array_equal(samples_written, replacement_samples)
    window.ok_btn_clicked()
    assert window.final_save_data["load_stimulus_signal_path"] == replacement.name
    assert prompts == ["changed"]


@pytest.mark.parametrize("subtype", ["white_noise", "invalid", None])
def test_existing_parameter_queue_with_invalid_subtype_requires_repair(data_dir, monkeypatch, subtype):
    rate = 48000
    info = dict(settings("chirp", rate), stimulus_type=subtype)
    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(StimulusWindow, "miss_popup", lambda self: None)
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)

    window = StimulusWindow({"stimulus_info": info}, speaker={"samplerate": rate})
    assert warnings
    assert window.stimulus_data is None
    assert not window.custom_chk_box.isChecked()
    window.ok_btn_clicked()
    assert window.final_save_data is None

    window.custom_chk_box.setChecked(True)
    assert window.stimulus_data is not None
    window.ok_btn_clicked()
    assert window.final_save_data["stimulus_info"]["stimulus_type"] == "log"


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("finish_as_custom", [False, True])
def test_frequency_stepped_source_toggle_keeps_selected_wav_and_generated_plan(
    data_dir, monkeypatch, replace, finish_as_custom,
):
    rate = 48000
    manual = data_dir / "manual.wav"
    samples = np.linspace(-.25, .25, 4800, dtype=np.float32)
    wavfile.write(manual, rate, samples)
    info = dict(settings("frequency_stepped", rate), use_custom_stimulus=False,
                stimulus_type="custom_linear", frequency_mode="custom_linear", min_cycles=2.,
                min_duration=.01, start_freq=100, stop_freq=400, num_steps=3)
    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)
    window = StimulusWindow({"stimulus_info": info, "load_stimulus_signal_path": manual.name},
                            speaker={"samplerate": rate})
    np.testing.assert_array_equal(window.stimulus_data, samples)
    if replace:
        manual = data_dir / "replacement.wav"
        samples = np.linspace(.25, -.25, 9600, dtype=np.float32)
        wavfile.write(manual, rate, samples)
        monkeypatch.setattr(stimulus_window.QFileDialog, "getOpenFileName", lambda *_: (str(manual), ""))
        window.load_wav_btn_clicked()
        np.testing.assert_array_equal(window.stimulus_data, samples)

    window.custom_chk_box.setChecked(True)
    assert window.total_time_box.isReadOnly()
    window.min_duration_box.setValue(.04)
    generated = window.stimulus_data.copy()
    schedule = window.stimulus_info["segments"]

    window.custom_chk_box.setChecked(False)
    assert not window.custom_chk_box.isChecked()
    assert not window.total_time_box.isReadOnly()
    np.testing.assert_array_equal(window.stimulus_data, samples)
    if finish_as_custom:
        window.custom_chk_box.setChecked(True)
        assert window.custom_chk_box.isChecked()
        assert window.total_time_box.isReadOnly()
        assert window.stimulus_info["segments"] == schedule
        np.testing.assert_array_equal(window.stimulus_data, generated)

    window.ok_btn_clicked()
    saved = window.final_save_data
    assert saved["load_stimulus_signal_path"] == (None if finish_as_custom else manual.name)
    assert saved["stimulus_info"]["stimulus_method"] == "frequency_stepped"
    assert saved["stimulus_info"]["min_duration"] == (.04 if finish_as_custom else info["min_duration"])
    assert saved["stimulus_info"]["voltage"] == info["voltage"]
    assert not warnings


def test_first_manual_import_does_not_inherit_a_later_generated_step_plan(data_dir, monkeypatch):
    rate = 48000
    manual = data_dir / "imported.wav"
    samples = np.linspace(-.25, .25, 4800, dtype=np.float32)
    wavfile.write(manual, rate, samples)
    info = settings("chirp", rate)
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)
    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(stimulus_window.QFileDialog, "getOpenFileName", lambda *_: (str(manual), ""))
    window = StimulusWindow({"stimulus_info": info}, speaker={"samplerate": rate})
    window.custom_chk_box.setChecked(False)
    window.load_wav_btn_clicked()

    window.custom_chk_box.setChecked(True)
    step_index = window.stimulus_method_combo_box.findData(StimulusWindow.STEP_SC_METHOD_DISPLAY_LABEL)
    assert step_index >= 0
    window.stimulus_method_combo_box.setCurrentIndex(step_index)
    assert window.stimulus_info["stimulus_method"] == "frequency_stepped"
    assert window.stimulus_info["segments"]

    window.custom_chk_box.setChecked(False)
    assert not window.custom_chk_box.isChecked()
    np.testing.assert_array_equal(window.stimulus_data, samples)
    exported = data_dir / "export.wav"
    monkeypatch.setattr(stimulus_window.QFileDialog, "getSaveFileName", lambda *_: (str(exported), ""))
    window.save_wav_btn_clicked()
    written_rate, written = wavfile.read(exported)
    assert written_rate == rate
    np.testing.assert_array_equal(written, samples)

    window.ok_btn_clicked()
    saved = window.final_save_data
    assert saved["load_stimulus_signal_path"] == manual.name
    assert saved["stimulus_info"]["stimulus_method"] == "chirp"
    assert saved["stimulus_info"]["stop_freq"] == info["stop_freq"]
    assert "segments" not in saved["stimulus_info"]
    assert "playback_sample_count" not in saved["stimulus_info"]
    assert not warnings

@pytest.mark.parametrize("confirm_at_initial_rate", [False, True])
def test_two_manual_imports_save_the_replacement_duration_and_rate(
    data_dir, monkeypatch, confirm_at_initial_rate,
):
    initial_rate, replacement_rate = 48000, 44100
    initial = data_dir / "initial.wav"
    replacement = data_dir / "replacement.wav"
    wavfile.write(initial, initial_rate, np.full(4800, .125, np.float32))
    replacement_samples = np.linspace(-.25, .25, 8820, dtype=np.float32)
    wavfile.write(replacement, replacement_rate, replacement_samples)
    choices = iter((str(initial), str(replacement)))
    monkeypatch.setattr(stimulus_window.QFileDialog, "getOpenFileName", lambda *_: (next(choices), ""))
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)

    speaker = {"samplerate": initial_rate}
    info = settings("chirp", initial_rate)
    window = StimulusWindow({"stimulus_info": info}, speaker=speaker)
    window.custom_chk_box.setChecked(False)
    window.load_wav_btn_clicked()
    assert window.stimulus_info["total_time"] == .1
    speaker["samplerate"] = replacement_rate
    window.load_wav_btn_clicked()
    np.testing.assert_array_equal(window.stimulus_data, replacement_samples)

    if confirm_at_initial_rate:
        speaker["samplerate"] = initial_rate
    window.ok_btn_clicked()
    confirmed_rate = initial_rate if confirm_at_initial_rate else replacement_rate
    assert len(window.stimulus_data) == int(.2 * confirmed_rate)
    saved = window.final_save_data
    assert saved["load_stimulus_signal_path"] == replacement.name
    assert saved["stimulus_info"]["total_time"] == .2
    assert saved["stimulus_info"]["sample_rate"] == confirmed_rate
    assert saved["stimulus_info"]["stimulus_method"] == info["stimulus_method"]


def test_confirm_keeps_declared_manual_definition_without_explicit_import(data_dir, monkeypatch):
    rate = 44100
    info = dict(settings("chirp", rate), use_custom_stimulus=False)
    path = data_dir / "declared.wav"
    wavfile.write(path, rate, np.full(8820, .125, np.float32))
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)
    window = StimulusWindow({"stimulus_info": info, "load_stimulus_signal_path": path.name},
                            speaker={"samplerate": 48000})
    assert len(window.stimulus_data) == 9600
    window.ok_btn_clicked()
    saved = window.final_save_data
    assert saved["load_stimulus_signal_path"] == path.name
    assert saved["stimulus_info"]["sample_rate"] == rate
    assert saved["stimulus_info"]["total_time"] == info["total_time"]
