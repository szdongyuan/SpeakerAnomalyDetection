import json
import logging
import os
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication, QDialog

from base import stimulus_defaults, stimulus_resolver
from base.load_config import LoadUiConfig
from base.save_data import save_audio_simple
from ui import operation_sequence, stimulus_window
from ui.stimulus_window import StimulusWindow


DEVICE = {"name": "test device", "samplerate": 48000, "index": 0}
SOURCE_KEY = "default_stimulus_source"


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def paths(qapp, tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config_dir = data_dir / "ui" / "ui_config"
    config_dir.mkdir(parents=True)
    stimulus_dir = data_dir / "audio_data" / "stimulus"
    stimulus_dir.mkdir(parents=True)
    queue_dir = tmp_path / "queue"
    queue_dir.mkdir()
    queue = queue_dir / "sequence.json"
    queue.write_text("[]", encoding="utf-8")
    (config_dir / "sequence_config.json").write_text("[]", encoding="utf-8")
    for module in (operation_sequence, stimulus_window, stimulus_defaults, stimulus_resolver):
        monkeypatch.setattr(module, "DEFAULT_DIR", str(data_dir) + os.sep)
    monkeypatch.setattr(stimulus_window.model_consts, "STORED_STIMULUS_PATH", str(stimulus_dir))
    monkeypatch.setattr(StimulusWindow, "get_max_input_voltage", lambda self: 5.0)
    monkeypatch.setattr(StimulusWindow, "set_ai_popup", lambda self: None)
    monkeypatch.setattr(operation_sequence, "load_acquisition_defaults", lambda **kwargs: {})
    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    return SimpleNamespace(
        default=config_dir / "default_stimulus.json",
        queue=queue,
        stimulus_dir=stimulus_dir,
        warnings=warnings,
    )


def _stimulus_detail(**changes):
    return {
        "stimulus_info": {
            "stimulus_method": "chirp",
            "stimulus_type": "log",
            "start_freq": 100,
            "stop_freq": 8000,
            "sample_rate": 44100,
            "total_time": 1.0,
            "repeat_times": 1,
            "voltage": 0.1,
            "voltage_type": "RMS",
            "use_custom_stimulus": False,
            **changes,
        },
        "load_stimulus_signal_path": None,
        "stimulus_signal_path": None,
    }


def _write_default(paths, detail):
    paths.default.write_text(json.dumps(detail), encoding="utf-8")


def _option_list(paths, *, use_devices=True):
    device = DEVICE if use_devices else None
    return operation_sequence.OptionList(logging.getLogger(__name__), str(paths.queue), mic=device, speaker=device)


def _save_queue(paths, option_list):
    assert LoadUiConfig.save_sequence_config_to_json(
        [item.config_info for item in option_list.config], str(paths.queue)
    )


@pytest.mark.parametrize(
    "mode, devices, expected_length",
    [("播放与录制", True, 48000), ("播放与录制", False, 0), ("导入激励与音频", False, 0)],
)
def test_add_default_acquisition_without_wav(paths, mode, devices, expected_length):
    _write_default(paths, _stimulus_detail())
    items = _option_list(paths, use_devices=devices)

    items.set_sound_item(mode)

    detail = items.config[0].detail
    assert detail[SOURCE_KEY] == {}
    assert detail["stimulus_info"]["use_custom_stimulus"] is True
    assert items.signal_len == expected_length
    _save_queue(paths, items)
    reopened_items = _option_list(paths, use_devices=devices)
    assert reopened_items.config[0].detail == detail
    assert reopened_items.signal_len == expected_length
    assert not list(paths.stimulus_dir.iterdir())
    assert paths.warnings == []


def test_default_wav_length_used_for_analysis_setup(paths, monkeypatch):
    detail = _stimulus_detail()
    detail["load_stimulus_signal_path"] = "short.wav"
    path = paths.queue.parent / "short.wav"
    save_audio_simple(str(path), np.full(8820, 0.2, dtype=np.float32), 44100)
    _write_default(paths, detail)
    items = _option_list(paths)
    items.set_sound_item("播放与录制")
    assert items.signal_len == 9600
    assert items.config[0].detail["stimulus_info"] == detail["stimulus_info"]

    seen = []

    def accept_stimulus_editor(window):
        assert len(window.stimulus_data) == 9600
        assert window.stimulus_info["total_time"] == pytest.approx(0.2)
        window.ok_btn_clicked()
        return window.refresh_stimulus_info

    def accept_acquisition_editor(window):
        window.open_stimulus_window()
        window.recording_start_delay_ms_input.setValue(250)
        window.on_click_ok_btn()
        return window.final_data

    monkeypatch.setattr(StimulusWindow, "on_exec", accept_stimulus_editor)
    monkeypatch.setattr(operation_sequence.PlayRecordConfigWindow, "exec", accept_acquisition_editor)
    items.show_dialog("播放与录制")
    assert items.signal_len == 9600
    assert items.config[0].detail["recording_start_delay_ms"] == 250
    assert items.config[0].detail["stimulus_info"] == detail["stimulus_info"]
    assert items.config[0].detail["load_stimulus_signal_path"] == "short.wav"

    def create_ai_dialog(config_manager, name, signal_len, available_channels=None):
        seen.append(signal_len)
        return SimpleNamespace(setWindowTitle=lambda title: None, exec_=lambda: QDialog.Rejected)

    monkeypatch.setattr(operation_sequence, "AIConfigWindow", create_ai_dialog)
    acquisition = items.config[0]
    acquisition.display_sequence.append("AI1")
    acquisition.analysis_list["AI1"] = {"type": "AI"}
    items.show_dialog("AI1")
    _save_queue(paths, items)
    reopened = _option_list(paths)
    assert reopened.signal_len == 9600
    reopened.show_dialog("AI1")
    assert seen == [9600, 9600]
    assert not list(paths.stimulus_dir.iterdir())
    assert paths.warnings == []


def test_offline_default_preview_keeps_definition_rate_after_audition(paths, monkeypatch):
    detail = _stimulus_detail()
    detail["load_stimulus_signal_path"] = "short.wav"
    samples = np.full(1234, 0.2, dtype=np.float32)
    save_audio_simple(str(paths.queue.parent / "short.wav"), samples, 44100)
    _write_default(paths, detail)
    items = _option_list(paths)
    items.set_sound_item("导入激励与音频")
    played = []
    monkeypatch.setattr(
        stimulus_window.SoundcardAudioProcessor, "sd_play", lambda self, params: played.append(params) or (0, "")
    )

    def accept_stimulus_editor(window):
        assert window.stimulus_info["sample_rate"] == 44100
        np.testing.assert_array_equal(window.stimulus_data, samples)
        assert window.total_time_box.value() == pytest.approx(len(samples) / 44100, abs=1e-6)
        window.play_btn_clicked()
        assert played[-1]["sr"] == 48000
        assert len(played[-1]["data"]) == 1344
        assert window.stimulus_info["sample_rate"] == 44100
        np.testing.assert_array_equal(window.stimulus_data, samples)
        window.ok_btn_clicked()
        return window.refresh_stimulus_info

    def accept_acquisition_editor(window):
        window.open_stimulus_window()
        window.on_click_ok_btn()
        return window.final_data

    monkeypatch.setattr(StimulusWindow, "on_exec", accept_stimulus_editor)
    monkeypatch.setattr(operation_sequence.ImportStimulusAudioConfigWindow, "exec", accept_acquisition_editor)
    items.show_dialog("导入激励与音频")

    assert items.signal_len == 0
    assert items.config[0].detail == {**detail, SOURCE_KEY: {}}
    assert paths.warnings == []
    assert not list(paths.stimulus_dir.iterdir())


def test_confirming_unmodified_default_noise_does_not_write(paths):
    detail = _stimulus_detail(stimulus_method="noise", stimulus_type="white_noise", use_custom_stimulus=True)
    _write_default(paths, detail)
    items = _option_list(paths, use_devices=False)
    items.set_sound_item("导入激励与音频")
    detail = deepcopy(items.config[0].detail)

    for _ in range(2):
        window = StimulusWindow(detail, offline_reference_authoring=True)
        assert len(window.stimulus_data) == 44100
        window.ok_btn_clicked()
        assert window.final_save_data == detail
        items.config[0].detail = window.final_save_data
        _save_queue(paths, items)
        items = _option_list(paths, use_devices=False)

    assert not list(paths.stimulus_dir.iterdir())
    assert paths.warnings == []


def test_default_button_stages_new_source_and_clears_stale_paths(paths, monkeypatch):
    previous = _stimulus_detail(use_custom_stimulus=True)
    previous["stimulus_signal_path"] = "stale.wav"
    window = StimulusWindow(previous, speaker=DEVICE, using_config_path=str(paths.queue))
    source = paths.queue.parent / "short.wav"
    save_audio_simple(str(source), np.full(8820, 0.2, dtype=np.float32), 44100)
    detail = _stimulus_detail()
    detail["load_stimulus_signal_path"] = "short.wav"
    _write_default(paths, detail)

    window.default_config_btn_clicked()
    assert len(window.stimulus_data) == 9600
    assert window.total_time_box.value() == pytest.approx(0.2)
    assert np.mean(window.stimulus_data) == pytest.approx(0.2, rel=0.01)
    window.ok_btn_clicked()
    assert window.final_save_data == {**detail, SOURCE_KEY: {}}

    params = _stimulus_detail()
    _write_default(paths, params)
    reopened = StimulusWindow(window.final_save_data, speaker=DEVICE, using_config_path=str(paths.queue))
    reopened.default_config_btn_clicked()
    assert len(reopened.stimulus_data) == 48000
    assert not reopened.load_wav_path
    assert not reopened.load_stimulus_signal_path
    reopened.stop_freq_box.setValue(7000)
    reopened.ok_btn_clicked()
    assert SOURCE_KEY not in reopened.final_save_data
    assert reopened.final_save_data["stimulus_info"]["stop_freq"] == 7000

    window = StimulusWindow({**detail, SOURCE_KEY: {}}, speaker=DEVICE, using_config_path=str(paths.queue))
    monkeypatch.setattr(stimulus_window.QFileDialog, "getOpenFileName", lambda *args: (str(source), ""))
    window.load_wav_btn_clicked()
    window.ok_btn_clicked()
    assert SOURCE_KEY not in window.final_save_data
    assert window.final_save_data["load_stimulus_signal_path"]
    cancelled = StimulusWindow(previous, speaker=DEVICE, using_config_path=str(paths.queue))
    cancelled.default_config_btn_clicked()
    cancelled.cancel_btn_clicked()
    assert cancelled.final_save_data is None
    assert not list(paths.stimulus_dir.iterdir())
    assert paths.warnings == []


@pytest.mark.parametrize("entry", ["播放与录制", "导入激励与音频", "default_button"])
@pytest.mark.parametrize("invalid_json", [False, True])
def test_invalid_default_is_rejected_before_updating_configuration(paths, entry, invalid_json):
    if invalid_json:
        paths.default.write_text("invalid json", encoding="utf-8")
        expected_reason = "default_stimulus.json"
    else:
        detail = _stimulus_detail(stimulus_method="unknown_method")
        detail["load_stimulus_signal_path"] = "missing.wav"
        _write_default(paths, detail)
        expected_reason = "unknown_method"

    if entry == "default_button":
        window = StimulusWindow(_stimulus_detail(use_custom_stimulus=True), speaker=DEVICE)
        before = deepcopy(window.stimulus_info)
        waveform = window.stimulus_data.copy()
        window.default_config_btn_clicked()
        assert window.stimulus_info == before
        np.testing.assert_array_equal(window.stimulus_data, waveform)
    else:
        items = _option_list(paths, use_devices=False)
        items.signal_len = 17
        items.set_sound_item(entry)
        assert items.signal_len == 17
        assert items.config == []
        assert items.model().rowCount() == 0
    assert any(expected_reason in message for message in paths.warnings)
    if not invalid_json:
        assert any("missing.wav" in message for message in paths.warnings)
    assert not list(paths.stimulus_dir.iterdir())


def test_new_queue_uses_its_own_relative_default_wav(paths, monkeypatch):
    target_dir = paths.queue.parent / "new"
    target_dir.mkdir()
    target = target_dir / "different.json"
    save_audio_simple(str(paths.queue.parent / "reference.wav"), np.full(4800, 0.1, dtype=np.float32), 48000)
    new_samples = np.full(9600, 0.3, dtype=np.float32)
    save_audio_simple(str(target_dir / "reference.wav"), new_samples, 48000)
    detail = _stimulus_detail()
    detail["load_stimulus_signal_path"] = "reference.wav"
    _write_default(paths, detail)
    dialog = operation_sequence.AnalysisModelSelect(str(paths.queue), mic=DEVICE, speaker=DEVICE)
    monkeypatch.setattr(operation_sequence.QFileDialog, "exec_", lambda self: QDialog.Accepted)
    monkeypatch.setattr(operation_sequence.QFileDialog, "selectedFiles", lambda self: [str(target)])
    monkeypatch.setattr(LoadUiConfig, "append_sequence_config_registry_entry", lambda *args: None)

    dialog.new_btn_clicked()
    dialog.select_list.set_sound_item("播放与录制")

    assert dialog.select_list.signal_len == len(new_samples)
    dialog.ok_btn_clicked()
    reopened = operation_sequence.OptionList(logging.getLogger(__name__), str(target), mic=DEVICE, speaker=DEVICE)
    assert reopened.signal_len == len(new_samples)

    def cancel_stimulus_editor(window):
        np.testing.assert_array_equal(window.stimulus_data, new_samples)
        return False

    def cancel_acquisition_editor(window):
        window.open_stimulus_window()
        return None

    monkeypatch.setattr(StimulusWindow, "on_exec", cancel_stimulus_editor)
    monkeypatch.setattr(operation_sequence.PlayRecordConfigWindow, "exec", cancel_acquisition_editor)
    dialog.select_list.show_dialog("播放与录制")
    assert paths.warnings == []


def test_default_frequency_stepped_rejected_mode_change_preserves_source(paths):
    detail = _stimulus_detail(
        stimulus_method="frequency_stepped",
        stimulus_type="custom_linear",
        frequency_mode="custom_linear",
        min_duration=0.02,
        min_cycles=4.0,
        num_steps=3,
        use_custom_stimulus=True,
    )
    detail.update(
        default_stimulus_source={},
        load_stimulus_signal_path="missing.wav",
        stimulus_signal_path="missing-backup.wav",
    )
    window = StimulusWindow(detail, speaker=DEVICE, using_config_path=str(paths.queue))
    samples = window.stimulus_data

    window.custom_chk_box.setChecked(False)
    window.ok_btn_clicked()

    assert window.custom_chk_box.isChecked()
    assert window.final_save_data == detail
    assert window.stimulus_data is samples
    assert paths.warnings == []
    assert not list(paths.stimulus_dir.iterdir())


@pytest.mark.parametrize("bad_voltage", [None, "invalid"])
def test_default_wav_previews_with_malformed_controls(paths, bad_voltage, monkeypatch):
    detail = _stimulus_detail(
        stimulus_method="unknown_method",
        start_freq=None,
        voltage=bad_voltage,
        voltage_type=None,
    )
    samples = np.full(9600, 0.3, dtype=np.float32)
    save_audio_simple(str(paths.queue.parent / "reference.wav"), samples, 48000)
    detail["load_stimulus_signal_path"] = "reference.wav"
    _write_default(paths, detail)
    window = StimulusWindow(
        _stimulus_detail(use_custom_stimulus=True), speaker=DEVICE, using_config_path=str(paths.queue)
    )

    window.default_config_btn_clicked()

    np.testing.assert_array_equal(window.stimulus_data, samples)
    assert np.isfinite(window.voltage_spin_box.value())
    assert paths.warnings == []

    def calibrate(speaker, voltage, voltage_type):
        assert voltage == bad_voltage
        return SimpleNamespace(error="invalid configured voltage")

    with monkeypatch.context() as audition:
        audition.setattr(stimulus_window, "resolve_output_amplitude", calibrate)
        audition.setattr(
            stimulus_window.SoundcardAudioProcessor, "sd_play", lambda *args: pytest.fail("played with invalid voltage")
        )
        window.play_btn_clicked()
    assert paths.warnings == ["invalid configured voltage"]

    window.ok_btn_clicked()
    assert window.final_save_data == {**detail, SOURCE_KEY: {}}


def test_default_noise_previews_with_null_unused_frequency(paths):
    detail = _stimulus_detail(
        stimulus_method="noise",
        stimulus_type="white_noise",
        start_freq=None,
        use_custom_stimulus=True,
    )
    _write_default(paths, detail)
    window = StimulusWindow(_stimulus_detail(use_custom_stimulus=True), speaker=DEVICE)

    window.default_config_btn_clicked()
    window.ok_btn_clicked()

    assert len(window.stimulus_data) == 48000
    assert window.final_save_data == {**detail, SOURCE_KEY: {}}
    assert paths.warnings == []
    assert not list(paths.stimulus_dir.iterdir())



@pytest.mark.parametrize("duration, expected_notices", [(1.000001, []), (2.0, [96000])])
def test_default_confirmation_notifies_only_if_sample_count_changes(paths, monkeypatch, duration, expected_notices):
    previous = _stimulus_detail(total_time=1.000001, use_custom_stimulus=True)
    window = StimulusWindow(previous, speaker=DEVICE)
    assert len(window.stimulus_data) == 48000
    notices = []
    monkeypatch.setattr(window, "set_ai_popup", lambda: notices.append(len(window.stimulus_data)))
    detail = _stimulus_detail(total_time=duration, use_custom_stimulus=True)
    _write_default(paths, detail)

    window.default_config_btn_clicked()
    window.ok_btn_clicked()

    assert notices == expected_notices
    assert window.final_save_data == {**detail, SOURCE_KEY: {}}
    assert not list(paths.stimulus_dir.iterdir())



@pytest.mark.parametrize("configured_duration", [0.2, 0.637293])
def test_generated_default_previews_actual_duration(paths, configured_duration):
    detail = _stimulus_detail(total_time=configured_duration, use_custom_stimulus=True)
    _write_default(paths, detail)
    window = StimulusWindow(_stimulus_detail(use_custom_stimulus=True), speaker=DEVICE)

    window.default_config_btn_clicked()

    duration = len(window.stimulus_data) / DEVICE["samplerate"]
    assert window.total_time_box.value() == pytest.approx(duration, abs=1e-6)
    assert window.stimulus_info["total_time"] == duration
    window.ok_btn_clicked()
    assert window.final_save_data == {**detail, SOURCE_KEY: {}}

    editor = StimulusWindow(window.final_save_data, speaker=DEVICE)
    editor.total_time_box.setValue(0.6)
    assert editor.total_time_box.minimum() == StimulusWindow.LEGACY_TOTAL_TIME_RANGE[0]
    editor.ok_btn_clicked()
    assert SOURCE_KEY not in editor.final_save_data
    assert editor.final_save_data["stimulus_info"]["total_time"] == 0.6


@pytest.mark.parametrize("edit_voltage_type_first", [False, True])
def test_generated_default_step_count_previews_beyond_manual_range(paths, edit_voltage_type_first):
    detail = _stimulus_detail(stimulus_method="step", stimulus_type="linear", num_steps=120, use_custom_stimulus=True)
    _write_default(paths, detail)
    window = StimulusWindow(_stimulus_detail(use_custom_stimulus=True), speaker=DEVICE)

    window.default_config_btn_clicked()

    assert window.step_box.value() == window.stimulus_info["num_steps"] == 120
    window.ok_btn_clicked()
    assert window.final_save_data == {**detail, SOURCE_KEY: {}}

    editor = StimulusWindow(window.final_save_data, speaker=DEVICE)
    if edit_voltage_type_first:
        editor.voltage_combo_box.setCurrentText("Peak")
        assert editor.step_box.value() == 100
    editor.step_box.setValue(110)
    assert editor.step_box.maximum() == StimulusWindow.LEGACY_STEP_COUNT_RANGE[1]
    editor.ok_btn_clicked()
    assert SOURCE_KEY not in editor.final_save_data
    assert editor.final_save_data["stimulus_info"]["num_steps"] == 100


def test_editing_default_duration_restores_manual_bounds_after_repeat_edit(paths):
    detail = _stimulus_detail(total_time=0.2, use_custom_stimulus=True)
    _write_default(paths, detail)
    items = _option_list(paths)
    items.set_sound_item("播放与录制")
    window = StimulusWindow(items.config[0].detail, speaker=DEVICE)

    assert window.total_time_box.value() == 0.2
    window.repeat_box.setValue(2)
    assert window.total_time_box.value() == 0.5
    assert SOURCE_KEY not in window.save_stimulus_to_json()
    window.total_time_box.setValue(0.3)
    window.ok_btn_clicked()

    assert window.total_time_box.minimum() == StimulusWindow.LEGACY_TOTAL_TIME_RANGE[0]
    assert window.final_save_data["stimulus_info"]["total_time"] == 0.5
    assert len(window.stimulus_data) == 24000
    reopened = StimulusWindow(window.final_save_data, speaker=DEVICE)
    assert reopened.total_time_box.value() == 0.5
    assert len(reopened.stimulus_data) == 24000


def test_voltage_only_edit_saves_manual_step_count_and_matching_waveform(paths):
    detail = _stimulus_detail(
        stimulus_method="step", stimulus_type="linear", num_steps=120, use_custom_stimulus=True
    )
    detail[SOURCE_KEY] = {}
    preview = StimulusWindow(detail, speaker=DEVICE)
    assert preview.step_box.value() == 120

    preview.voltage_combo_box.setCurrentText("Peak")
    preview.ok_btn_clicked()

    assert SOURCE_KEY not in preview.final_save_data
    assert preview.final_save_data["stimulus_info"]["num_steps"] == 100
    assert preview.step_box.maximum() == StimulusWindow.LEGACY_STEP_COUNT_RANGE[1]
    reopened = StimulusWindow(preview.final_save_data, speaker=DEVICE)
    np.testing.assert_array_equal(reopened.stimulus_data, preview.stimulus_data)


def test_play_record_summary_displays_short_default_duration(paths, monkeypatch):
    detail = _stimulus_detail(total_time=0.02, use_custom_stimulus=True)
    _write_default(paths, detail)
    items = _option_list(paths)
    items.set_sound_item("播放与录制")
    default_detail = items.config[0].detail

    initial = operation_sequence.PlayRecordConfigWindow(default_detail, mic=DEVICE, speaker=DEVICE)
    assert initial.time_input.text().split()[0] == "0.02"

    def accept_default(stimulus):
        stimulus.default_config_btn_clicked()
        stimulus.ok_btn_clicked()
        return stimulus.refresh_stimulus_info

    manual_detail = _stimulus_detail(total_time=0.02, use_custom_stimulus=True)
    editor = operation_sequence.PlayRecordConfigWindow(manual_detail, mic=DEVICE, speaker=DEVICE)
    assert editor.time_input.text().split()[0] == "0.0"
    monkeypatch.setattr(StimulusWindow, "on_exec", accept_default)
    editor.open_stimulus_window()
    assert editor.time_input.text().split()[0] == "0.02"



@pytest.mark.parametrize("method", ["chirp", "frequency_stepped"])
def test_default_repeat_preview_and_manual_transition(paths, method):
    detail = _stimulus_detail(stimulus_method=method, repeat_times=12, use_custom_stimulus=True)
    if method == "frequency_stepped":
        detail["stimulus_info"].update(
            stimulus_type="custom_linear",
            frequency_mode="custom_linear",
            min_duration=0.02,
            min_cycles=4.0,
            num_steps=3,
        )
    detail[SOURCE_KEY] = {}
    preview = StimulusWindow(detail, speaker=DEVICE)
    assert preview.repeat_box.value() == 12
    preview.ok_btn_clicked()
    assert preview.final_save_data == detail

    editor = StimulusWindow(detail, speaker=DEVICE)
    default_waveform = editor.stimulus_data.copy()
    editor.voltage_combo_box.setCurrentText("Peak")
    editor.ok_btn_clicked()

    assert SOURCE_KEY not in editor.final_save_data
    assert editor.final_save_data["stimulus_info"]["repeat_times"] == editor.repeat_box.value() == 10
    assert editor.repeat_box.maximum() == 10
    reopened = StimulusWindow(editor.final_save_data, speaker=DEVICE)
    assert not np.array_equal(editor.stimulus_data, default_waveform)
    np.testing.assert_array_equal(editor.stimulus_data, reopened.stimulus_data)


def test_default_legacy_frequency_preview_and_manual_transition(paths):
    detail = _stimulus_detail(start_freq=5, stop_freq=1000.25, use_custom_stimulus=True)
    detail[SOURCE_KEY] = {}
    preview = StimulusWindow(detail, speaker=DEVICE)
    assert preview.start_freq_box.value() == 5
    assert preview.stop_freq_box.value() == 1000.25
    preview.ok_btn_clicked()
    assert preview.final_save_data == detail

    editor = StimulusWindow(detail, speaker=DEVICE)
    default_waveform = editor.stimulus_data.copy()
    editor.voltage_combo_box.setCurrentText("Peak")
    editor.ok_btn_clicked()

    assert SOURCE_KEY not in editor.final_save_data
    assert editor.final_save_data["stimulus_info"]["start_freq"] == editor.start_freq_box.value() == 10
    assert editor.final_save_data["stimulus_info"]["stop_freq"] == editor.stop_freq_box.value() == 1000
    assert editor.start_freq_box.minimum() == 10
    assert editor.stop_freq_box.decimals() == 0
    reopened = StimulusWindow(editor.final_save_data, speaker=DEVICE)
    assert not np.array_equal(editor.stimulus_data, default_waveform)
    np.testing.assert_array_equal(editor.stimulus_data, reopened.stimulus_data)


def test_rejected_stepped_method_switch_restores_default_preview(paths, monkeypatch):
    detail = _stimulus_detail(
        stimulus_method="step", stimulus_type="linear", total_time=0.2,
        num_steps=120, repeat_times=12, use_custom_stimulus=True,
    )
    detail[SOURCE_KEY] = {}
    window = StimulusWindow(detail, speaker=DEVICE)
    prior_info = deepcopy(window.stimulus_info)
    prior_samples = window.stimulus_data.copy()

    def refuse_step_schedule(**kwargs):
        raise ValueError("rejected step schedule")

    monkeypatch.setattr(stimulus_window, "generate_frequency_stepped", refuse_step_schedule)
    window.stimulus_method_combo_box.setCurrentText("步进（sc）")

    assert paths.warnings == ["rejected step schedule"]
    assert window.stimulus_info == prior_info
    assert window.total_time_box.value() == pytest.approx(prior_info["total_time"], abs=1e-6)
    assert window.step_box.value() == 120
    assert window.repeat_box.value() == 12
    np.testing.assert_array_equal(window.stimulus_data, prior_samples)
    window.ok_btn_clicked()
    assert window.final_save_data == detail



def test_invalid_manual_normalization_restores_mirror_log_default(paths):
    detail = _stimulus_detail(stimulus_type="mirror_log", start_freq=5, stop_freq=9, use_custom_stimulus=True)
    detail[SOURCE_KEY] = {}
    window = StimulusWindow(detail, speaker=DEVICE)
    original_waveform = window.stimulus_data.copy()
    assert original_waveform.size > 0
    assert np.all(np.isfinite(original_waveform))

    window.voltage_combo_box.setCurrentText("Peak")

    assert paths.warnings
    assert window.voltage_combo_box.currentText() == "RMS"
    assert window.start_freq_box.value() == 5
    assert window.stop_freq_box.value() == 9
    np.testing.assert_array_equal(window.stimulus_data, original_waveform)

    window.ok_btn_clicked()
    assert window.final_save_data == detail
    assert not list(paths.stimulus_dir.iterdir())



def test_retained_octave_default_without_resolution_previews_read_only(paths, monkeypatch):
    detail = _stimulus_detail(
        stimulus_method="frequency_stepped",
        stimulus_type="octave",
        frequency_mode="octave",
        frequencies=[100, 125, 160],
        min_duration=0.02,
        min_cycles=4,
        sample_rate=48000,
        use_custom_stimulus=True,
    )
    _write_default(paths, detail)
    expected, _, _, _ = stimulus_resolver.resolve_default_stimulus(detail, runtime_sample_rate=48000)
    window = StimulusWindow(_stimulus_detail(use_custom_stimulus=True), speaker=DEVICE)

    window.default_config_btn_clicked()

    np.testing.assert_array_equal(window.stimulus_data, expected)
    assert window.stimulus_info.get("resolution") is None
    assert not window.resolution_combo_box.isEnabled()
    assert not window.start_freq_box.isEnabled()
    assert not window.voltage_combo_box.isEnabled()
    window.ok_btn_clicked()
    assert window.final_save_data == {**detail, SOURCE_KEY: {}}

    editable = StimulusWindow(window.final_save_data, speaker=DEVICE)
    assert editable.resolution_combo_box.currentIndex() == -1
    _write_default(paths, _stimulus_detail(use_custom_stimulus=True))
    editable.default_config_btn_clicked()

    generate = stimulus_window.generate_frequency_stepped
    resolutions = []

    def track_generation(**kwargs):
        resolutions.append(kwargs["resolution"])
        return generate(**kwargs)

    monkeypatch.setattr(stimulus_window, "generate_frequency_stepped", track_generation)
    editable.stimulus_method_combo_box.setCurrentIndex(editable.stimulus_method_combo_box.findData("步进（sc）"))
    assert editable.resolution_combo_box.isEnabled()
    assert editable.resolution_combo_box.currentData() == editable.stimulus_info["resolution"] == "R10"
    assert resolutions == ["R10"]
    assert paths.warnings == []
    assert not list(paths.stimulus_dir.iterdir())


@pytest.mark.parametrize("invalid_rate", [float("inf"), True, 32000.5])
def test_offline_default_with_invalid_definition_rate_uses_native_wav(paths, invalid_rate):
    detail = _stimulus_detail(sample_rate=invalid_rate, stimulus_method="unknown_method")
    detail["load_stimulus_signal_path"] = "native.wav"
    samples = np.linspace(-0.2, 0.2, 2205, dtype=np.float32)
    save_audio_simple(str(paths.queue.parent / "native.wav"), samples, 44100)
    _write_default(paths, detail)
    items = _option_list(paths, use_devices=False)
    items.set_sound_item("导入激励与音频")
    window = StimulusWindow(
        items.config[0].detail,
        offline_reference_authoring=True,
        using_config_path=str(paths.queue),
    )

    np.testing.assert_array_equal(window.stimulus_data, samples)
    assert window.stimulus_info["sample_rate"] == 44100
    assert window.total_time_box.value() == pytest.approx(0.05)
    window.ok_btn_clicked()
    assert window.final_save_data == {**detail, SOURCE_KEY: {}}
    assert paths.warnings == []
    assert not list(paths.stimulus_dir.iterdir())
