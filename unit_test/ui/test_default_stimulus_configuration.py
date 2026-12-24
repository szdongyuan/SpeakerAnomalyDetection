import json
import logging
import os
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication
from scipy.io import wavfile

from base import stimulus_defaults, stimulus_resolver
from base.load_config import LoadUiConfig
from base.pre_processing.swept_sine_chirps import StimulusSignal
from base.stimulus_signal.frequency_stepped import resolve_frequency_stepped_schedule
from ui import acquisition_config_window, operation_sequence, stimulus_window


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def paths(app, tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config_dir = data_dir / "ui/ui_config"
    config_dir.mkdir(parents=True)
    output = data_dir / "stimulus"
    queue_dir = tmp_path / "queue"
    queue_dir.mkdir()
    queue = queue_dir / "sequence.json"
    queue.write_text("[]", encoding="utf-8")
    for module in (operation_sequence, stimulus_window, stimulus_defaults, stimulus_resolver):
        monkeypatch.setattr(module, "DEFAULT_DIR", str(data_dir) + os.sep)
    monkeypatch.setattr(operation_sequence, "load_acquisition_defaults", lambda **kwargs: {})
    monkeypatch.setattr(stimulus_window.StimulusWindow, "get_max_input_voltage", lambda self: 5.0)
    monkeypatch.setattr(stimulus_window.StimulusWindow, "set_ai_popup", lambda self: None)
    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    return SimpleNamespace(default=config_dir / "default_stimulus.json", queue=queue, data=data_dir,
                           output=output, warnings=warnings)


def write_default(paths, **overrides):
    raw = {
        "stimulus_info": {
            "total_time": 1.0, "repeat_times": 1, "voltage": 0.1, "voltage_type": "RMS",
            "stimulus_method": "chirp", "stimulus_type": "log", "start_freq": 100,
            "stop_freq": 8000, "sample_rate": 48000, "use_custom_stimulus": False,
        },
        "load_stimulus_signal_path": None,
        "stimulus_signal_path": None,
        **overrides,
    }
    paths.default.write_text(json.dumps(raw), encoding="utf-8")
    return raw


@pytest.mark.parametrize("mode", ["播放与录制", "导入激励与音频"])
@pytest.mark.parametrize("source", ["parameters", "manual"])
def test_add_and_save_default_queue_without_materializing_wav(paths, mode, source):
    wav = paths.queue.parent / "original.wav"
    wavfile.write(wav, 48000, np.full(9600, 0.25, dtype=np.float32))
    historical = paths.queue.parent / "old.wav"
    wavfile.write(historical, 48000, np.full(1000, .125, np.float32))
    raw = write_default(paths, load_stimulus_signal_path=wav.name if source == "manual" else None,
                        stimulus_signal_path=historical.name)
    device = {"name": "test", "samplerate": 48000}
    items = operation_sequence.OptionList(logging.getLogger(__name__), str(paths.queue), mic=device, speaker=device)
    items.set_sound_item(mode)

    detail = items.config[0].detail
    assert stimulus_defaults.has_default_stimulus(detail)
    assert detail["stimulus_info"] == raw["stimulus_info"]
    assert "stimulus_signal_path" not in detail
    count = 9600 if source == "manual" else 48000
    if mode == "播放与录制":
        assert items.signal_len == count
        editor = operation_sequence.PlayRecordConfigWindow(detail, mic=device, speaker=device,
                                                            using_config_path=str(paths.queue))
        assert editor.time_input.text().startswith(f"{count / 48000:.1f}")
    assert LoadUiConfig.save_sequence_config_to_json([item.config_info for item in items.config], str(paths.queue))
    reopened = operation_sequence.OptionList(logging.getLogger(__name__), str(paths.queue), mic=device, speaker=device)
    window = stimulus_window.StimulusWindow(reopened.config[0].detail, speaker=device, using_config_path=str(paths.queue))
    assert len(window.stimulus_data) == count
    if source == "manual":
        np.testing.assert_array_equal(window.stimulus_data, np.full(count, .25, np.float32))
    window.ok_btn_clicked()
    assert window.final_save_data["load_stimulus_signal_path"] == raw["load_stimulus_signal_path"]
    assert not paths.output.exists()
    assert paths.warnings == []


@pytest.mark.parametrize("old", ["omitted", "missing", "corrupt", "readable", "malformed"])
@pytest.mark.parametrize("manual", [True, False])
def test_restore_default_previews_only_selected_source(paths, monkeypatch, old, manual):
    wav = paths.queue.parent / "manual.wav"
    samples = np.full(9600, .25, dtype=np.float32)
    wavfile.write(wav, 48000, samples)
    historical = paths.queue.parent / "old.wav"
    if old == "readable":
        wavfile.write(historical, 48000, np.full(1000, .125, np.float32))
    elif old == "corrupt":
        historical.write_bytes(b"bad wav")
    value = {"unknown": True} if old == "malformed" else historical.name
    raw = write_default(paths, load_stimulus_signal_path=wav.name if manual else None, stimulus_signal_path=value)
    if old == "omitted":
        raw.pop("stimulus_signal_path")
        paths.default.write_text(json.dumps(raw), encoding="utf-8")
    original = stimulus_window.load_audio_simple

    def only_manual(path, rate):
        assert manual and os.path.samefile(path, wav)
        return original(path, rate)

    monkeypatch.setattr(stimulus_window, "load_audio_simple", only_manual)
    window = stimulus_window.StimulusWindow(offline_reference_authoring=True, using_config_path=str(paths.queue))
    window.default_config_btn_clicked()
    if manual:
        np.testing.assert_array_equal(window.stimulus_data, samples)
    else:
        assert len(window.stimulus_data) == 48000
    window.ok_btn_clicked()
    assert window.final_save_data == {key: val for key, val in dict(raw, default_stimulus_source={}).items()
                                      if key != "stimulus_signal_path"}
    assert not paths.output.exists()
    assert paths.warnings == []


@pytest.mark.parametrize("corrupt", [True, False])
def test_broken_selected_default_reports_error_and_preserves_previous_preview(paths, corrupt):
    selected = paths.queue.parent / "selected.wav"
    if corrupt:
        selected.write_bytes(b"bad wav")
    historical = paths.queue.parent / "old.wav"
    wavfile.write(historical, 48000, np.full(1000, .125, np.float32))
    write_default(paths, load_stimulus_signal_path=selected.name, stimulus_signal_path=historical.name)
    window = stimulus_window.StimulusWindow(offline_reference_authoring=True, using_config_path=str(paths.queue))
    preview = window.stimulus_data.copy()
    assert window.total_time_box.isEnabled()
    assert all(not widget.isEnabled() for widget in window.box_checked_disable_list)
    window.default_config_btn_clicked()
    np.testing.assert_array_equal(window.stimulus_data, preview)
    assert window.custom_chk_box.isChecked()
    assert window.total_time_box.isEnabled()
    assert all(not widget.isEnabled() for widget in window.box_checked_disable_list)
    assert paths.warnings

@pytest.mark.parametrize("mode", ["PLAY_AND_RECORD", "IMPORT_STIMULUS_AUDIO"])
@pytest.mark.parametrize("default", [True, False])
@pytest.mark.parametrize("save_as", [True, False])
def test_save_old_queue_without_opening_stimulus_editor(paths, monkeypatch, mode, default, save_as):
    raw = write_default(paths, stimulus_signal_path={"invalid": [1]}, unknown_setting="discard me",
                        sample_rate=48000, total_time=1.25)
    if mode == "PLAY_AND_RECORD":
        raw.update(use_streaming_recording=True, recording_start_delay_ms=155.)
    if default:
        raw["default_stimulus_source"] = {}
    item = operation_sequence.SequenceData("seq1")
    item.mode, item.detail = mode, raw
    item.display_sequence = ["POL"]
    item.analysis_list["POL"] = {"type": "POL", "enabled": True}
    output = paths.queue.parent / "alternate.json" if save_as else paths.queue
    monkeypatch.setattr(LoadUiConfig, "append_sequence_config_registry_entry", lambda *_: None)
    monkeypatch.setattr(operation_sequence.QFileDialog, "getSaveFileName", lambda *_, **__: (str(output), ""))
    dialog = SimpleNamespace(select_list=SimpleNamespace(config=[item]),
                             auto_analysis_box=SimpleNamespace(isChecked=lambda: True),
                             _new_target_path_selected=True, using_config_path=str(paths.queue),
                             accept=lambda: None)
    dialog.format_config_data = operation_sequence.AnalysisModelSelect.format_config_data.__get__(dialog)
    method = "save_btn_clicked" if save_as else "ok_btn_clicked"
    getattr(operation_sequence.AnalysisModelSelect, method)(dialog)
    saved = json.loads(output.read_text(encoding="utf-8"))[0]["seq1"]
    assert saved["acq"]["detail"] == {key: val for key, val in raw.items()
                                       if key not in {"stimulus_signal_path", "unknown_setting"}}
    assert item.detail == raw
    assert saved["analysis_list"]["auto_analysis"] is True
    assert saved["analysis_list"]["POL"] == {"type": "POL", "enabled": True}

def test_save_as_keeps_queue_relative_manual_source(paths, monkeypatch):
    wav = paths.queue.parent / "manual.wav"
    wavfile.write(wav, 48000, np.full(9600, .125, np.float32))
    output = paths.queue.parent / "other" / "alternate.json"
    item = operation_sequence.SequenceData("seq1")
    item.mode = "IMPORT_STIMULUS_AUDIO"
    item.detail = write_default(paths, load_stimulus_signal_path=wav.name)
    monkeypatch.setattr(LoadUiConfig, "append_sequence_config_registry_entry", lambda *_: None)
    monkeypatch.setattr(operation_sequence.QFileDialog, "getSaveFileName", lambda *_, **__: (str(output), ""))
    dialog = SimpleNamespace(select_list=SimpleNamespace(config=[item], config_path=str(paths.queue)),
                             using_config_path=str(paths.queue),
                             auto_analysis_box=SimpleNamespace(isChecked=lambda: False))
    dialog.format_config_data = operation_sequence.AnalysisModelSelect.format_config_data.__get__(dialog)
    operation_sequence.AnalysisModelSelect.save_btn_clicked(dialog)
    detail = json.loads(output.read_text(encoding="utf-8"))[0]["seq1"]["acq"]["detail"]
    assert stimulus_defaults.default_wav_length(detail, 48000, output) == 9600
    assert item.detail["load_stimulus_signal_path"] == wav.name

def test_new_play_record_uses_step_schedule_duration_at_device_rate(paths):
    raw = write_default(paths)
    info = dict(raw["stimulus_info"], stimulus_method="frequency_stepped", stimulus_type="custom_linear",
                frequency_mode="custom_linear", num_steps=3, start_freq=100, stop_freq=300,
                min_cycles=4., min_duration=.02, total_time=5.)
    write_default(paths, stimulus_info=info)
    rate = 44100
    expected = resolve_frequency_stepped_schedule(info, rate).metadata["playback_sample_count"]
    device = {"name": "test", "samplerate": rate}
    items = operation_sequence.OptionList(logging.getLogger(__name__), str(paths.queue), mic=device, speaker=device)
    items.set_sound_item("播放与录制")
    assert items.signal_len == expected
    editor = operation_sequence.PlayRecordConfigWindow(items.config[0].detail, mic=device, speaker=device)
    assert editor.time_input.text().startswith(f"{expected / rate:.1f}")


@pytest.mark.parametrize("label,dialog_type", [
    ("播放与录制", acquisition_config_window.PlayRecordConfigWindow),
    ("导入激励与音频", acquisition_config_window.ImportStimulusAudioConfigWindow),
])
@pytest.mark.parametrize("data_readable", [False, True])
def test_queue_dialog_preserves_relative_wav_and_save_as_preserves_decode_precedence(
    paths, monkeypatch, label, dialog_type, data_readable,
):
    wav_name = "manual.wav"
    queue_samples = np.full(9600, .125, np.float32)
    data_samples = np.full(4800, .25, np.float32)
    wavfile.write(paths.queue.parent / wav_name, 48000, queue_samples)
    if data_readable:
        wavfile.write(paths.data / wav_name, 48000, data_samples)
    else:
        (paths.data / wav_name).write_bytes(b"unreadable WAV")
    expected = data_samples if data_readable else queue_samples
    write_default(paths, load_stimulus_signal_path=wav_name)
    device = {"name": "test", "samplerate": 48000}
    items = operation_sequence.OptionList(logging.getLogger(__name__), str(paths.queue), mic=device, speaker=device)
    items.set_sound_item(label)
    # Exercise the same WAV in an ordinary queue, without default-source shortcuts.
    items.config[0].detail.pop("default_stimulus_source")

    def accept_stimulus(window):
        np.testing.assert_array_equal(window.stimulus_data, expected)
        window.ok_btn_clicked()
        return window.refresh_stimulus_info

    def edit_and_confirm(dialog):
        assert dialog.stimulus_config_data["load_stimulus_signal_path"] == wav_name
        dialog.open_stimulus_window()
        dialog.on_click_ok_btn()
        return dialog.final_data

    monkeypatch.setattr(stimulus_window.StimulusWindow, "on_exec", accept_stimulus)
    monkeypatch.setattr(dialog_type, "exec", edit_and_confirm)
    items.show_dialog(label)
    assert items.config[0].detail["load_stimulus_signal_path"] == wav_name

    output = paths.queue.parent / "other" / "alternate.json"
    monkeypatch.setattr(LoadUiConfig, "append_sequence_config_registry_entry", lambda *_: None)
    monkeypatch.setattr(operation_sequence.QFileDialog, "getSaveFileName", lambda *_, **__: (str(output), ""))
    dialog = SimpleNamespace(select_list=items, auto_analysis_box=SimpleNamespace(isChecked=lambda: False))
    dialog.format_config_data = operation_sequence.AnalysisModelSelect.format_config_data.__get__(dialog)
    operation_sequence.AnalysisModelSelect.save_btn_clicked(dialog)
    detail = json.loads(output.read_text(encoding="utf-8"))[0]["seq1"]["acq"]["detail"]
    target = SimpleNamespace()
    stimulus_resolver.set_data_struct_stimulus_signal(
        target, detail, using_config_path=str(output), runtime_sample_rate=48000,
    )
    np.testing.assert_array_equal(target.stimulus_data, expected)
    assert not paths.warnings


@pytest.mark.parametrize("method,invalid", [
    ("chirp", {"repeat_times": 0}),
    ("noise", {"repeat_times": 0}),
    ("chirp", {"total_time": 1e-6}),
])
def test_invalid_default_generation_preserves_previous_preview_and_definition(paths, method, invalid):
    raw = write_default(paths)
    write_default(paths, stimulus_info=dict(raw["stimulus_info"], stimulus_method=method,
                                             stimulus_type="white_noise" if method == "noise" else "log",
                                             **invalid))
    previous = {"stimulus_info": dict(raw["stimulus_info"], sample_rate=44100)}
    window = stimulus_window.StimulusWindow(
        previous, offline_reference_authoring=True, using_config_path=str(paths.queue),
    )
    preview = window.stimulus_data.copy()
    info = window.stimulus_info.copy()
    config = deepcopy(window.stimulus_config_data)
    window.default_config_btn_clicked()
    np.testing.assert_array_equal(window.stimulus_data, preview)
    assert window.stimulus_info == info
    assert window.stimulus_config_data == config
    assert window.repeat_box.value() == info["repeat_times"]
    assert paths.warnings


@pytest.mark.parametrize("corrupt", [False, True])
def test_save_as_does_not_substitute_a_destination_wav_for_a_broken_source(paths, monkeypatch, corrupt):
    wav_name = "selected.wav"
    if corrupt:
        (paths.data / wav_name).write_bytes(b"unreadable WAV")
    output = paths.queue.parent / "other" / "alternate.json"
    output.parent.mkdir()
    wavfile.write(output.parent / wav_name, 48000, np.full(4800, .125, np.float32))
    item = operation_sequence.SequenceData("seq1")
    item.mode = "IMPORT_STIMULUS_AUDIO"
    item.detail = write_default(paths, load_stimulus_signal_path=wav_name)
    monkeypatch.setattr(LoadUiConfig, "append_sequence_config_registry_entry", lambda *_: None)
    monkeypatch.setattr(operation_sequence.QFileDialog, "getSaveFileName", lambda *_, **__: (str(output), ""))
    dialog = SimpleNamespace(select_list=SimpleNamespace(config=[item], config_path=str(paths.queue)),
                             auto_analysis_box=SimpleNamespace(isChecked=lambda: False))
    dialog.format_config_data = operation_sequence.AnalysisModelSelect.format_config_data.__get__(dialog)
    in_place = dialog.format_config_data([item], destination=str(paths.queue))
    assert in_place[0]["seq1"]["acq"]["detail"]["load_stimulus_signal_path"] == wav_name
    operation_sequence.AnalysisModelSelect.save_btn_clicked(dialog)
    detail = json.loads(output.read_text(encoding="utf-8"))[0]["seq1"]["acq"]["detail"]
    with pytest.raises(ValueError, match="Cannot load stimulus WAV"):
        stimulus_resolver.set_data_struct_stimulus_signal(
            SimpleNamespace(), detail, using_config_path=str(output), runtime_sample_rate=48000,
        )
    assert os.path.isabs(detail["load_stimulus_signal_path"])
    assert item.detail["load_stimulus_signal_path"] == wav_name


@pytest.mark.parametrize("manual", [False, True])
def test_default_rejects_invalid_chirp_subtype_only_for_generated_source(paths, manual):
    raw = write_default(paths)
    info = dict(raw["stimulus_info"], stimulus_type="white_noise")
    wav = paths.queue.parent / "manual.wav"
    samples = np.full(4800, .125, np.float32)
    if manual:
        wavfile.write(wav, 48000, samples)
    write_default(paths, stimulus_info=info, load_stimulus_signal_path=wav.name if manual else None)
    window = stimulus_window.StimulusWindow(offline_reference_authoring=True, using_config_path=str(paths.queue))
    previous = window.stimulus_info.copy()
    preview = window.stimulus_data.copy()
    window.default_config_btn_clicked()
    window.ok_btn_clicked()
    if manual:
        assert not paths.warnings
        np.testing.assert_array_equal(window.stimulus_data, samples)
        assert window.final_save_data["stimulus_info"] == info
        assert window.final_save_data["load_stimulus_signal_path"] == wav.name
    else:
        assert paths.warnings
        np.testing.assert_array_equal(window.stimulus_data, preview)
        assert window.final_save_data["stimulus_info"] == previous
        assert "default_stimulus_source" not in window.final_save_data


@pytest.mark.parametrize("method,subtype,generate", [
    ("chirp", "log", StimulusSignal.generate_chirps),
    ("step", "linear", StimulusSignal.generate_steps),
    ("noise", "white_noise", None),
])
def test_default_without_subtype_uses_the_generators_default(paths, method, subtype, generate):
    raw = write_default(paths)
    info = dict(raw["stimulus_info"], stimulus_method=method, num_steps=3)
    info.pop("stimulus_type")
    write_default(paths, stimulus_info=info)
    window = stimulus_window.StimulusWindow(offline_reference_authoring=True, using_config_path=str(paths.queue))
    window.default_config_btn_clicked()
    assert not paths.warnings
    assert window.stimulus_info["stimulus_type"] == subtype
    if generate is not None:
        samples, _ = generate(**info)
        np.testing.assert_array_equal(window.stimulus_data, samples)
    window.ok_btn_clicked()
    assert "stimulus_type" not in window.final_save_data["stimulus_info"]
