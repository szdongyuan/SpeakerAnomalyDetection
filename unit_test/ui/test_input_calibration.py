import os
import math
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication, QGroupBox, QRadioButton, QTabBar, QTabWidget

from base.soundcard_calibration_manager import (
    MicCalibrationFormatError,
    MicCalibrationIOError,
    get_mic_v2pa_factor,
    save_mic_channel_calibration,
)
from ui.calibration_window import CalibrationWindow, InputCalibration
from base.recording_process_protocol import FrozenConfig
from unit_test.ui.test_recording_process_integration import CapturingBridge


DEVICE = {
    "index": 7,
    "name": "Test Microphone",
    "hostapi": 3,
    "max_input_channels": 3,
}


def _edit_coefficient(widget, text, qapp):
    from PyQt5.QtTest import QTest
    widget.show()
    widget.activateWindow()
    qapp.processEvents()
    line = widget.v2pa_factor_lineedit
    line.setFocus()
    line.selectAll()
    QTest.keyClicks(line, text)


def test_direct_coefficient_focus_out_saves_selected_channel(qapp):
    widget = InputCalibration(dict(DEVICE), [1, 0])
    changed = []
    widget.calibration_state_changed.connect(changed.append)
    widget.calibration_popup = mock.Mock()
    with mock.patch("ui.calibration_window.save_mic_channel_factor", create=True) as save:
        _edit_coefficient(widget, "2.5", qapp)
        assert widget.full_scale_spl_lineedit.text() == "—"
        widget.standard_spl_i.setFocus()
        qapp.processEvents()
        save.assert_called_once_with(2.5, DEVICE, 1)
    assert changed == [True]
    assert widget.saved_v2pa_factors == {1: 2.5}
    assert widget.full_scale_spl_lineedit.text() == "98.93"
    assert widget.current_channel == 1
    assert widget.streaming_processor is None
    widget.calibration_popup.assert_not_called()
    widget.close()


@pytest.mark.parametrize("fails", [False, True])
def test_manual_channel_change_preflights_old_context(qapp, fails):
    widget = InputCalibration(dict(DEVICE), [1, 0])
    widget.calibration_popup = mock.Mock()
    with mock.patch("ui.calibration_window.save_mic_channel_factor",
                    side_effect=MicCalibrationIOError("denied") if fails else None) as save:
        _edit_coefficient(widget, "2.5", qapp)
        widget.channel_combo_box.setCurrentIndex(1)
        save.assert_called_once_with(2.5, DEVICE, 1)
        assert widget.current_channel == (1 if fails else 0)
        assert widget.channel_combo_box.currentData() == widget.current_channel
        assert widget.saved_v2pa_factors == ({} if fails else {1: 2.5})
    widget.close()


@pytest.mark.parametrize("entry", ["reject", "done", "close", "button"])
@pytest.mark.parametrize("fails", [False, True])
def test_manual_normal_dialog_close_commits_once(qapp, entry, fails):
    window = CalibrationWindow(dict(DEVICE), [1])
    widget = window.input_cal_wnd
    window.show()
    widget.calibration_popup = mock.Mock()
    with mock.patch("ui.calibration_window.save_mic_channel_factor",
                    side_effect=MicCalibrationIOError("denied") if fails else None) as save:
        _edit_coefficient(widget, "2.5", qapp)
        if entry == "done":
            window.done(0)
        elif entry == "button":
            window.clicked_close_button()
        else:
            getattr(window, entry)()
        assert widget._recording_closed
        save.assert_called_once_with(2.5, DEVICE, 1)
        assert widget.calibration_popup.call_count == int(fails)


def test_manual_forced_bridge_close_discards_without_write(qapp):
    from unit_test.ui.test_vkinging_calibration import CalibrationBridgeFake
    bridge = CalibrationBridgeFake(None)
    widget = InputCalibration(dict(DEVICE), [1], recording_bridge=bridge)
    widget.calibration_popup = mock.Mock()
    with mock.patch("ui.calibration_window.save_mic_channel_factor") as save:
        _edit_coefficient(widget, "2.5", qapp)
        bridge.shutting_down.emit()
        widget.close()
        save.assert_not_called()
    widget.calibration_popup.assert_not_called()


@pytest.mark.parametrize("change", ["busy", "device", "channel", "unavailable"])
def test_manual_admission_change_discards_before_disable(qapp, change):
    from unit_test.ui.test_vkinging_calibration import CalibrationBridgeFake
    bridge = CalibrationBridgeFake(None)
    widget = InputCalibration(dict(DEVICE), [1], recording_bridge=bridge)
    widget.saved_v2pa_factors = {1: 1.25}
    widget._refresh_channel_display()
    widget.calibration_popup = mock.Mock()
    with mock.patch("ui.calibration_window.save_mic_channel_factor") as save:
        _edit_coefficient(widget, "2.5", qapp)
        assert widget.full_scale_spl_lineedit.text() == "92.91"
        if change == "busy":
            bridge.service.busy = True
        elif change == "device":
            widget.input_device["name"] = "Other mic"
        elif change == "channel":
            widget.input_channels = []
        else:
            widget.input_device["available"] = False
        from PyQt5.QtTest import QTest
        QTest.qWait(150)
        assert widget.v2pa_factor_lineedit.isReadOnly()
        widget.standard_spl_i.setFocus()
        qapp.processEvents()
        save.assert_not_called()
        assert widget.v2pa_factor_lineedit.text() == "1.250000"
        assert widget.full_scale_spl_lineedit.text() == ("92.91" if change == "busy" else "—")
    widget.close()


@pytest.mark.parametrize("action", ["calibration", "reset"])
def test_manual_failed_mouse_gesture_cancels_outer_action(qapp, action):
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    window = CalibrationWindow(dict(DEVICE), [1])
    widget = window.input_cal_wnd
    window.show()
    widget.calibration_popup = mock.Mock()
    method = "clicked_calibration" if action == "calibration" else "reset_btn_clicked"
    button = window.cal_btn if action == "calibration" else window.reset_btn
    with mock.patch("ui.calibration_window.save_mic_channel_factor",
                    side_effect=MicCalibrationIOError("denied")) as save, \
            mock.patch.object(widget, method) as perform:
        _edit_coefficient(widget, "2.5", qapp)
        QTest.mouseClick(button, Qt.LeftButton)
        qapp.processEvents()
        save.assert_called_once()
        perform.assert_not_called()
        QTest.mouseClick(button, Qt.LeftButton)
        perform.assert_called_once()
    window.close()


@pytest.mark.parametrize("text", [None, "1.2500", "2.123456789012345", "2.5e-23"])
def test_manual_mic_persistence_preserves_same_value_measurement(qapp, tmp_path, text):
    from base import soundcard_calibration_manager as manager
    path = tmp_path / "mic.json"
    with mock.patch.object(manager.SoundDeviceManager, "get_api_info", return_value={"name": "Test API"}):
        manager.save_mic_channel_calibration(1.25, DEVICE, 1, 94, 44100, 10,
            calibration_path=str(path), calibrated_at="2026-10-07T00:00:00+00:00")
        before = path.read_bytes()
        widget = InputCalibration(dict(DEVICE), [1])
        widget.calibration_popup = mock.Mock()
        widget.saved_v2pa_factors = {1: 1.25}
        widget._refresh_channel_display()
        changed = []
        widget.calibration_state_changed.connect(changed.append)
        with mock.patch("ui.calibration_window.save_mic_channel_factor",
                        side_effect=lambda *args: manager.save_mic_channel_factor(*args, calibration_path=str(path))) as save:
            _edit_coefficient(widget, "" if text is None else text, qapp)
            assert widget.full_scale_spl_lineedit.text() == "92.91"
            widget.standard_spl_ii.setFocus()
            qapp.processEvents()
            record = manager.load_mic_channel_calibrations(DEVICE, str(path))[1]
            if text == "2.123456789012345":
                assert record["v2pa_factor"] == 2.123457
                assert widget.full_scale_spl_lineedit.text() == "97.51"
                assert widget.saved_v2pa_factors[widget.current_channel] == 2.123457
                assert record["standard_spl_db"] is None
                assert record["sample_rate_hz"] is None
                assert record["duration_seconds"] is None
                assert changed == [True]
                save.assert_called_once()
            else:
                assert path.read_bytes() == before
                assert changed == []
                save.assert_not_called()
                assert widget.saved_v2pa_factors == {1: 1.25}
                assert widget.full_scale_spl_lineedit.text() == "92.91"
                assert widget.coefficient_editor._factor == 1.25
                if text == "2.5e-23":
                    assert widget.v2pa_factor_lineedit.text() == "1.250000"
                    assert "六位小数精度下校准系数必须大于零" in str(widget.calibration_popup.call_args)
        widget.close()


@pytest.mark.parametrize("action", ["calibrate", "reset"])
def test_manual_programmatic_action_saves_before_existing_operation(qapp, action):
    widget = InputCalibration(dict(DEVICE), [1, 0])
    widget.calibration_popup = mock.Mock()
    events = []
    with mock.patch("ui.calibration_window.save_mic_channel_factor",
                    side_effect=lambda *args: events.append(("save", args[2]))), \
            mock.patch("ui.calibration_window.clear_mic_channel_calibrations",
                       side_effect=lambda *args: events.append(("reset", args[1])) or True):
        _edit_coefficient(widget, "2.5", qapp)
        if action == "calibrate":
            widget.clicked_calibration()
            assert events == [("save", 1)]
            assert widget.active_capture_channel == 1
            assert widget.v2pa_factor_lineedit.isReadOnly()
        else:
            widget.reset_btn_clicked()
            assert events == [("save", 1), ("reset", [1, 0])]
        widget.close_recording()
        assert widget.v2pa_factor_lineedit.isReadOnly()
    widget.close()


@pytest.mark.parametrize("error", [MicCalibrationFormatError, MicCalibrationIOError])
def test_manual_mic_failed_write_preserves_confirmed_cache_and_signal(qapp, error):
    widget = InputCalibration(dict(DEVICE), [1])
    widget.saved_v2pa_factors = {1: 1.123456789012345}
    widget._refresh_channel_display()
    changed = []
    widget.calibration_state_changed.connect(changed.append)
    widget.calibration_popup = mock.Mock()
    with mock.patch("ui.calibration_window.save_mic_channel_factor", side_effect=error("denied")):
        _edit_coefficient(widget, "2.5", qapp)
        confirmed_spl = f"{20 * math.log10(1.123456789012345 / (math.sqrt(2) * 20e-6)):.2f}"
        assert widget.full_scale_spl_lineedit.text() == confirmed_spl
        widget.standard_spl_i.setFocus()
        qapp.processEvents()
        assert widget.saved_v2pa_factors == {1: 1.123456789012345}
        assert widget.v2pa_factor_lineedit.text() == "1.123457"
        assert widget.full_scale_spl_lineedit.text() == confirmed_spl
        assert changed == []
        widget.calibration_popup.assert_called_once()
    widget.close()


@pytest.mark.parametrize("change", ["busy", "device", "channel", "unavailable", "capture"])
def test_manual_mic_commit_rechecks_admission_without_timer(qapp, change):
    from unit_test.ui.test_vkinging_calibration import CalibrationBridgeFake
    bridge = CalibrationBridgeFake(None)
    widget = InputCalibration(dict(DEVICE), [1], recording_bridge=bridge)
    widget.calibration_popup = mock.Mock()
    with mock.patch("ui.calibration_window.save_mic_channel_factor") as save:
        _edit_coefficient(widget, "2.5", qapp)
        if change == "busy":
            bridge.service.busy = True
        elif change == "device":
            widget.input_device["index"] = 8
        elif change == "channel":
            widget.input_channels = []
        elif change == "capture":
            widget.active_capture_channel = 1
        else:
            widget.input_device = None
        assert not widget.coefficient_editor.commit_pending()
        save.assert_not_called()
        assert widget.saved_v2pa_factors == {}
        assert widget.v2pa_factor_lineedit.text() == ""
    widget.close_recording()
    widget.close()


@pytest.mark.parametrize("confirmed", [False, True])
def test_automatic_capture_keeps_existing_blank_result_display(qapp, confirmed):
    from PyQt5.QtTest import QTest
    widget = InputCalibration(dict(DEVICE), [1])
    widget.saved_v2pa_factors = {1: 1.25} if confirmed else {}
    widget._refresh_channel_display()
    with mock.patch("ui.calibration_window.save_mic_channel_factor") as save:
        assert widget.clicked_calibration()
        QTest.qWait(150)
        assert widget.v2pa_factor_lineedit.text() == ""
        assert widget.v2pa_factor_lineedit.isReadOnly()
        assert widget.full_scale_spl_lineedit.text() == ("92.91" if confirmed else "—")
        save.assert_not_called()
    widget.close_recording()
    widget.close()


@pytest.fixture(scope="session")
def qapp(ui_qapp):
    return ui_qapp


@pytest.fixture(autouse=True)
def isolated_logger(monkeypatch):
    def bridge_for(widget):
        if widget.recording_bridge is None:
            widget.recording_bridge = CapturingBridge()
            widget.recording_bridge.service.cancel = mock.Mock()
        return widget.recording_bridge
    monkeypatch.setattr(InputCalibration, "_get_recording_bridge", bridge_for)
    logger = SimpleNamespace(
        info=mock.Mock(),
        warning=mock.Mock(),
        error=mock.Mock(),
    )
    with mock.patch(
        "ui.calibration_window.LogManager.set_log_handler",
        return_value=logger,
    ), mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        return_value={},
    ):
        yield


class _FakeProcessor:
    def __init__(
        self,
        data=None,
        *,
        target_samples=4,
        error_message="",
    ):
        self.session = SimpleNamespace(state="completed", request=SimpleNamespace(device=FrozenConfig.snapshot(DEVICE)))
        self.data = np.asarray(
            data if data is not None else [0.1, 0.1, 0.1, 0.1],
            dtype=np.float32,
        )
        self.target_samples = target_samples
        self.sample_rate = 2
        self.is_recording = False
        self.error_occurred = bool(error_message)
        self.error_message = error_message
        self.stop_calls = 0

    def get_recorded_data(self):
        if self.error_message:
            raise RuntimeError(self.error_message)
        return self.data

    def stop_streaming(self):
        self.stop_calls += 1
        self.is_recording = False


def _deliver_accepted(widget):
    widget._capture_standard_spl_db = 94.0 if widget.standard_spl_flag else 114.0
    widget._on_streaming_complete()


def _provisional_capture(widget):
    from base.recording_process_protocol import RecordingResult
    from base.recording_result_reader import RecordingAudio
    assert widget.clicked_calibration()
    session = widget.streaming_processor.session
    session.state = "delivering"
    session.service.accept_result = mock.Mock()
    session.service.reject_result = mock.Mock()
    data = np.full((441000, 1), .125, dtype=np.float32)
    request = session.request
    descriptor = RecordingResult(request.request_id, "calibration", request.path,
        44100, request.channels, 441000, 441000, False)
    return session, RecordingAudio(descriptor, data, data[:, 0].copy())


def test_provisional_only_requests_acceptance_and_authoritative_event_saves_once(qapp):
    widget = InputCalibration(DEVICE, [1])
    widget.calibration_popup = mock.Mock()
    widget._calculate_spl_from_data = mock.Mock(return_value=90)
    session, audio = _provisional_capture(widget)
    with mock.patch("ui.calibration_window.save_mic_channel_calibration") as save:
        widget._on_calibration_result_ready(session, audio)
        session.service.accept_result.assert_called_once_with(session.request.request_id)
        save.assert_not_called()
        widget._on_streaming_complete()
        save.assert_not_called()
        session.state = "completed"
        widget._on_calibration_accepted(session, audio)
        widget._on_calibration_accepted(session, audio)
        save.assert_called_once()


@pytest.mark.parametrize("invalid", ["short", "channels", "nan"])
def test_invalid_provisional_result_rejected_without_json(qapp, invalid):
    from dataclasses import replace
    widget = InputCalibration(DEVICE, [1])
    session, audio = _provisional_capture(widget)
    if invalid == "short":
        audio = replace(audio, multi=audio.multi[:-1], mono=audio.mono[:-1])
    elif invalid == "channels":
        audio = replace(audio, descriptor=replace(audio.descriptor, channels=(0,)))
    else:
        audio.multi[0, 0] = np.nan
    with mock.patch("ui.calibration_window.save_mic_channel_calibration") as save:
        widget._on_calibration_result_ready(session, audio)
        session.service.reject_result.assert_called_once()
        session.service.accept_result.assert_not_called()
        save.assert_not_called()
    widget.cancel_calibration()


def test_service_failure_restores_controls_and_reports_once(qapp):
    widget = InputCalibration(DEVICE, [1])
    widget.calibration_popup = mock.Mock()
    session, _audio = _provisional_capture(widget)
    finished = []
    widget.calibration_finished.connect(finished.append)
    with mock.patch("ui.calibration_window.save_mic_channel_calibration") as save:
        session.state = "failed"
        failure = SimpleNamespace(message="device failed")
        widget._on_calibration_failed(session, failure)
        widget._on_calibration_failed(session, failure)
        assert finished == [False]
        assert widget.streaming_processor is None
        assert widget.channel_combo_box.isEnabled()
        widget.calibration_popup.assert_called_once()
        save.assert_not_called()


def test_cleanup_warning_does_not_claim_json_saved_after_save_failure(qapp):
    widget = InputCalibration(DEVICE, [1])
    widget.calibration_popup = mock.Mock()
    widget._calculate_spl_from_data = mock.Mock(return_value=90)
    session, audio = _provisional_capture(widget)
    finished = []
    widget.calibration_finished.connect(finished.append)
    with mock.patch("ui.calibration_window.save_mic_channel_calibration",
            side_effect=MicCalibrationIOError("JSON denied")), mock.patch(
            "ui.calibration_window.QMessageBox.warning") as warning:
        session.state = "completed"
        widget._on_calibration_accepted(session, audio)
        widget._on_calibration_release_failed(session, "temporary cleanup denied")
        assert finished == [False]
        warning.assert_called_once()
        assert "已保存" not in warning.call_args.args[2]


@pytest.mark.parametrize("action", ["cancel", "reset", "close"])
def test_late_calibration_events_cannot_save_or_change_new_ui(qapp, action):
    widget = InputCalibration(DEVICE, [1, 0])
    widget.calibration_popup = mock.Mock()
    session, audio = _provisional_capture(widget)
    with mock.patch("ui.calibration_window.save_mic_channel_calibration") as save, mock.patch(
            "ui.calibration_window.clear_mic_channel_calibrations", return_value=False), mock.patch(
            "ui.calibration_window.QMessageBox.warning") as resource_warning:
        getattr(widget, {"cancel": "cancel_calibration", "reset": "reset_btn_clicked", "close": "close"}[action])()
        if action != "close":
            assert widget.clicked_calibration()
        current = widget.streaming_processor
        channel = widget.current_channel
        widget.calibration_popup.reset_mock()
        session.state = "completed"
        widget._on_calibration_result_ready(session, audio)
        widget._on_calibration_accepted(session, audio)
        widget._on_calibration_failed(session, SimpleNamespace(message="late"))
        session.release_error = "old cleanup failure"
        widget._on_calibration_release_failed(session, session.release_error)
        widget._on_calibration_released(session)
        assert widget.streaming_processor is current
        assert widget.current_channel == channel
        widget.calibration_popup.assert_not_called()
        resource_warning.assert_not_called()
        save.assert_not_called()
    widget.close()


def test_calibration_uses_capture_snapshot_for_device_and_reference_level(qapp):
    device = dict(DEVICE)
    widget = InputCalibration(device, [1])
    widget.calibration_popup = mock.Mock()
    widget._calculate_spl_from_data = mock.Mock(return_value=90)
    session, audio = _provisional_capture(widget)
    widget.standard_spl_flag = False
    device["index"] = 99
    with mock.patch("ui.calibration_window.save_mic_channel_calibration") as save:
        session.state = "completed"
        widget._on_calibration_accepted(session, audio)
        assert save.call_args.kwargs["input_device"] == DEVICE
        assert save.call_args.kwargs["standard_spl_db"] == 94
        assert save.call_args.kwargs["v2pa_factor"] == 1.584893


def test_start_does_not_probe_temp_files_on_gui_thread(qapp):
    widget = InputCalibration(DEVICE, [1])
    with mock.patch("tempfile.gettempdir", side_effect=AssertionError("GUI temp-directory probe")):
        assert widget.clicked_calibration()
    widget.cancel_calibration()


def test_factor_helper_respects_new_selection_after_capture(qapp):
    widget = InputCalibration(DEVICE, [1])
    widget._capture_standard_spl_db = 94
    widget.standard_spl_flag = False
    assert widget.calculate_v2pa_factor(90) == pytest.approx(10 ** (24 / 20))


@pytest.mark.parametrize(
    "input_device,input_channels",
    [
        (None, [0]),
        (DEVICE, []),
        (DEVICE, [-1]),
    ],
)
def test_input_calibration_requires_one_valid_channel(
    qapp,
    input_device,
    input_channels,
):
    widget = InputCalibration(input_device, input_channels)
    widget.calibration_popup = mock.Mock()

    with mock.patch(
        "unit_test.ui.test_recording_process_integration.CapturingBridge.start"
    ) as start_recording:
        started = widget.clicked_calibration()

    assert started is False
    start_recording.assert_not_called()
    widget.calibration_popup.assert_called_once()


def test_selector_lists_physical_channels_and_prefers_first_missing(qapp):
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        return_value={0: 1.25},
    ):
        widget = InputCalibration(DEVICE, [0, 2, 0, -1, "bad", True])

    assert widget.input_channels == [0, 2]
    assert [
        widget.channel_combo_box.itemText(index)
        for index in range(widget.channel_combo_box.count())
    ] == ["In1", "In3"]
    assert [
        widget.channel_combo_box.itemData(index)
        for index in range(widget.channel_combo_box.count())
    ] == [0, 2]
    assert widget.current_channel == 2
    assert widget.channel_status_label.text() == "状态: 未校准"
    assert widget.v2pa_factor_lineedit.isReadOnly() is False


def test_all_calibrated_starts_on_first_channel(qapp):
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        return_value={0: 1.25, 2: 2.5},
    ):
        widget = InputCalibration(DEVICE, [0, 2])

    assert widget.current_channel == 0
    assert widget.channel_status_label.text() == "状态: 已校准"
    assert widget.v2pa_factor_lineedit.text() == "1.250000"


@pytest.mark.parametrize(
    "error",
    [MicCalibrationFormatError("bad"), MicCalibrationIOError("denied")],
)
def test_registry_error_disables_calibration_dialog_actions(qapp, error):
    logger = SimpleNamespace(error=mock.Mock(), info=mock.Mock(), warning=mock.Mock())
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        side_effect=error,
    ), mock.patch(
        "ui.calibration_window.QMessageBox.critical"
    ) as critical, mock.patch(
        "ui.calibration_window.LogManager.set_log_handler",
        return_value=logger,
    ):
        dialog = CalibrationWindow(input_device=DEVICE, input_channels=[0, 1])

    assert dialog.input_cal_wnd.calibration_available is False
    assert dialog.input_cal_wnd.current_channel is None
    assert dialog.input_cal_wnd.channel_combo_box.isEnabled() is False
    assert dialog.input_cal_wnd.channel_status_label.text() == "状态: 输入校准文件错误"
    dialog._sync_calibration_button_state()
    assert dialog.cal_btn.isEnabled() is False
    assert dialog.reset_btn.isEnabled() is False
    with mock.patch.object(
        dialog.input_cal_wnd, "clicked_calibration"
    ) as calibrate, mock.patch.object(
        dialog.input_cal_wnd, "reset_btn_clicked"
    ) as reset:
        dialog.clicked_calibration_button()
        dialog.clicked_reset_button()
    calibrate.assert_not_called()
    reset.assert_not_called()
    assert critical.call_count == 1
    assert critical.call_args.args[2] == "输入校准文件错误，无法进行输入校准"
    assert str(error) in logger.error.call_args.args[0]
    dialog.show()
    qapp.processEvents()
    assert dialog.isVisible() is True
    dialog.clicked_close_button()
    assert dialog.isVisible() is False


def test_calibration_dialog_embeds_input_and_optional_sensitivity_without_tabs(qapp):
    dialog = CalibrationWindow(input_device=DEVICE, input_channels=[0, 1])
    try:
        assert not dialog.findChildren(QTabWidget)
        assert not dialog.findChildren(QTabBar)
        assert dialog.input_cal_wnd.save_sensitivity_btn.text() == "保存"
        panel = dialog.input_cal_wnd.parentWidget()
        assert isinstance(panel, QGroupBox)
        assert panel.title() == ""
        assert panel.parentWidget() is dialog
        assert panel.layout().indexOf(dialog.input_cal_wnd) >= 0
        assert dialog.layout().itemAt(0).widget() is panel
        assert not panel.isAncestorOf(dialog.cal_btn)
        assert not panel.isAncestorOf(dialog.reset_btn)
    finally:
        dialog.reject()


@pytest.mark.parametrize(
    "button_name, child_method",
    [("cal_btn", "clicked_calibration"), ("reset_btn", "reset_btn_clicked")],
)
def test_calibration_dialog_default_actions_reach_input(qapp, button_name, child_method):
    dialog = CalibrationWindow(input_device=DEVICE, input_channels=[0, 1])
    try:
        with mock.patch.object(dialog.input_cal_wnd, child_method) as action, mock.patch(
            "ui.calibration_window.QMessageBox.exec_", return_value=0
        ):
            button = getattr(dialog, button_name)
            assert button.isEnabled()
            button.click()
        action.assert_called_once_with()
    finally:
        dialog.reject()


def test_input_actions_disable_while_recording(qapp):
    dialog = CalibrationWindow(input_device=DEVICE, input_channels=[0, 1])
    processor = _FakeProcessor()

    def start_calibration():
        dialog.input_cal_wnd.streaming_processor = processor
        return True

    dialog.input_cal_wnd.clicked_calibration = mock.Mock(
        side_effect=start_calibration
    )
    dialog.clicked_calibration_button()

    assert dialog.cal_btn.isEnabled() is False
    assert dialog.reset_btn.isEnabled() is False
    dialog.reject()


def test_missing_device_does_not_load_or_start_recording(qapp):
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors"
    ) as load, mock.patch(
        "unit_test.ui.test_recording_process_integration.CapturingBridge.start"
    ) as start_recording:
        widget = InputCalibration(None, [0, 1])
        widget.calibration_popup = mock.Mock()
        started = widget.clicked_calibration()

    load.assert_not_called()
    start_recording.assert_not_called()
    assert started is False
    assert widget.calibration_available is False
    assert widget.input_device_label.text() == "未选择输入设备"
    assert widget.channel_status_label.text() == "未选择输入设备"
    assert widget.channel_combo_box.isEnabled() is False


@pytest.mark.parametrize("input_channels", [[], [-1, "bad", True, 1.5]])
def test_invalid_channels_do_not_load_or_start_recording(qapp, input_channels):
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors"
    ) as load, mock.patch(
        "unit_test.ui.test_recording_process_integration.CapturingBridge.start"
    ) as start_recording:
        widget = InputCalibration(DEVICE, input_channels)
        widget.calibration_popup = mock.Mock()
        started = widget.clicked_calibration()

    load.assert_not_called()
    start_recording.assert_not_called()
    assert started is False
    assert widget.input_channels == []
    assert widget.calibration_available is False
    assert widget.channel_status_label.text() == "未选择有效输入通道"
    assert widget.channel_combo_box.isEnabled() is False


def test_selector_change_refreshes_saved_factor_and_status(qapp):
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        return_value={0: 1.25},
    ):
        widget = InputCalibration(DEVICE, [0, 2])

    widget.channel_combo_box.setCurrentIndex(0)
    assert widget.current_channel == 0
    assert widget.channel_status_label.text() == "状态: 已校准"
    assert widget.v2pa_factor_lineedit.text() == "1.250000"
    assert widget.full_scale_spl_lineedit.text() == "92.91"

    widget.channel_combo_box.setCurrentIndex(1)
    assert widget.current_channel == 2
    assert widget.channel_status_label.text() == "状态: 未校准"
    assert widget.v2pa_factor_lineedit.text() == ""
    assert widget.full_scale_spl_lineedit.text() == "—"


def test_factor_display_is_editable_without_manual_mode_controls(qapp):
    widget = InputCalibration(DEVICE, [0])

    assert widget.v2pa_factor_lineedit.isReadOnly() is False
    assert widget.v2pa_factor_lineedit.isEnabled() is True
    assert [button.text() for button in widget.findChildren(QRadioButton)] == [
        "94  dB",
        "114 dB",
    ]
    assert not hasattr(widget, "manual_mode")
    assert not hasattr(widget, "save_manual_mic")


def test_calibration_uses_selected_device_and_physical_channel(qapp):
    widget = InputCalibration(DEVICE, [1])

    with mock.patch(
        "unit_test.ui.test_recording_process_integration.CapturingBridge.start",
        autospec=True, side_effect=CapturingBridge.start,
    ) as start_recording:
        started = widget.clicked_calibration()

    assert started is True
    request = start_recording.call_args.args[1]
    assert request.device.to_dict() == DEVICE
    assert request.channels == (1,)
    assert request.target_samples == 441000
    assert request.sample_rate == 44100
    widget.cancel_calibration()


def test_non_first_selector_channel_is_pinned_for_capture(qapp):
    widget = InputCalibration(DEVICE, [0, 2])
    widget.channel_combo_box.setCurrentIndex(1)

    with mock.patch(
        "unit_test.ui.test_recording_process_integration.CapturingBridge.start",
        autospec=True, side_effect=CapturingBridge.start,
    ) as start_recording:
        started = widget.clicked_calibration()

    assert started is True
    assert start_recording.call_args.args[1].channels == (2,)
    assert widget.active_capture_channel == 2
    assert widget.current_channel == 2
    assert widget.channel_combo_box.currentData() == 2
    assert widget.channel_combo_box.isEnabled() is False
    widget.channel_combo_box.setCurrentIndex(0)
    assert widget.current_channel == 2
    assert widget.channel_combo_box.currentData() == 2
    widget.cancel_calibration()


def test_completion_saves_pinned_channel_when_current_is_disturbed(qapp):
    widget = InputCalibration(DEVICE, [0, 2])
    widget.channel_combo_box.setCurrentIndex(1)
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 2
    widget.current_channel = 0
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calibration_popup = mock.Mock()

    with mock.patch(
        "ui.calibration_window.save_mic_channel_calibration",
    ) as save:
        _deliver_accepted(widget)

    assert save.call_args.kwargs["input_channel"] == 2
    assert widget.active_capture_channel is None
    assert widget.current_channel == 0
    assert widget.channel_combo_box.currentData() == 0
    assert widget.channel_combo_box.isEnabled() is True


def test_startup_failure_clears_pinned_channel_and_restores_selector(qapp):
    widget = InputCalibration(DEVICE, [0, 2])
    widget.channel_combo_box.setCurrentIndex(1)
    widget.calibration_popup = mock.Mock()

    with mock.patch(
        "unit_test.ui.test_recording_process_integration.CapturingBridge.start",
        side_effect=RuntimeError("device unavailable"),
    ):
        started = widget.clicked_calibration()

    assert started is False
    assert widget.active_capture_channel is None
    assert widget.current_channel == 2
    assert widget.channel_combo_box.currentData() == 2
    assert widget.channel_combo_box.isEnabled() is True


@pytest.mark.parametrize(
    "cleanup,expected_channel",
    [("failure", 2), ("cancel", 2), ("reset", 0)],
)
def test_capture_cleanup_clears_pinned_channel_and_restores_selector(
    qapp,
    cleanup,
    expected_channel,
):
    widget = InputCalibration(DEVICE, [0, 2])
    widget.channel_combo_box.setCurrentIndex(1)
    widget.active_capture_channel = 2
    widget.channel_combo_box.setEnabled(False)
    widget.streaming_processor = _FakeProcessor()
    widget.calibration_popup = mock.Mock()

    if cleanup == "failure":
        widget._finish_failed_calibration("failed")
    elif cleanup == "cancel":
        widget.cancel_calibration()
    else:
        widget.reset_btn_clicked()

    assert widget.active_capture_channel is None
    assert widget.streaming_processor is None
    assert widget.current_channel == expected_channel
    assert widget.channel_combo_box.currentData() == expected_channel
    assert widget.channel_combo_box.isEnabled() is True


def test_only_countdown_timer_remains_for_input_calibration(qapp):
    widget = InputCalibration(DEVICE, [1])

    assert not hasattr(widget, "streaming_poll_timer")
    widget.update_ui_timer.start()
    assert widget.update_ui_timer.isActive() is True

    widget.cancel_calibration()

    assert widget.update_ui_timer.isActive() is False


def test_completed_calibration_saves_before_emitting_success(qapp):
    widget = InputCalibration(DEVICE, [1])
    processor = _FakeProcessor()
    widget.streaming_processor = processor
    widget.active_capture_channel = 1
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calibration_popup = mock.Mock()
    emitted = []
    widget.calibration_finished.connect(emitted.append)
    changes = []
    widget.calibration_state_changed.connect(changes.append)
    events = []

    with mock.patch(
        "ui.calibration_window.save_mic_channel_calibration",
        side_effect=lambda **kwargs: events.append("saved"),
    ) as save:
        widget.calibration_state_changed.connect(
            lambda _changed: events.append("changed")
        )
        _deliver_accepted(widget)

    factor = 10 ** (4.0 / 20.0)
    save.assert_called_once_with(
        v2pa_factor=1.584893,
        input_device=DEVICE,
        input_channel=1,
        standard_spl_db=94.0,
        sample_rate_hz=2,
        duration_seconds=2.0,
    )
    assert emitted == [True]
    assert changes == [True]
    assert events == ["saved", "changed"]
    assert widget.streaming_processor is None
    assert float(widget.v2pa_factor_lineedit.text()) > 0.0
    widget.calibration_popup.assert_called_once_with(
        success_flag=True,
        message=(
            "校准成功\n"
            f"本次校准结果：{factor:.6f} Pa/V"
        ),
    )


def test_failed_calibration_popup_keeps_existing_default_text(qapp):
    widget = InputCalibration(DEVICE, [1])
    with mock.patch("ui.calibration_window.QMessageBox") as message_box_type:
        widget.calibration_popup(success_flag=False)
    message_box = message_box_type.return_value
    message_box.setText.assert_called_once_with("校准失败，请重试")
    message_box.setWindowTitle.assert_called_once_with("校准失败")


def test_completed_calibration_round_trips_through_runtime_resolver(qapp, tmp_path):
    calibration_path = tmp_path / "mic_input_calibration.json"
    widget = InputCalibration(DEVICE, [1])
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 1
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calibration_popup = mock.Mock()

    def save_to_temporary_path(**kwargs):
        return save_mic_channel_calibration(
            **kwargs,
            calibration_path=str(calibration_path),
            calibrated_at="2026-08-12T10:00:00+08:00",
        )

    with mock.patch(
        "base.soundcard_calibration_manager.SoundDeviceManager.get_api_info",
        return_value={"name": "Test API"},
    ), mock.patch(
        "ui.calibration_window.save_mic_channel_calibration",
        side_effect=save_to_temporary_path,
    ):
        _deliver_accepted(widget)
        factor = get_mic_v2pa_factor(
            DEVICE,
            [1],
            str(calibration_path),
        )

        from base.soundcard_calibration_manager import load_mic_channel_v2pa_factors
        with mock.patch("ui.calibration_window.load_mic_channel_v2pa_factors",
                        side_effect=lambda device: load_mic_channel_v2pa_factors(device, str(calibration_path))):
            reopened = InputCalibration(dict(DEVICE), [1])
        try:
            assert reopened.saved_v2pa_factors == {1: factor}
            assert reopened.full_scale_spl_lineedit.text() == widget.full_scale_spl_lineedit.text() == "94.97"
        finally:
            reopened.close_recording()
            reopened.close()

    assert factor == 1.584893
    assert calibration_path.exists()


def test_saved_full_precision_spl_survives_channel_switch_and_reopen(qapp, tmp_path):
    from base import soundcard_calibration_manager as manager
    path = tmp_path / "mic.json"
    with mock.patch.object(manager.SoundDeviceManager, "get_api_info", return_value={"name": "Test API"}):
        manager.save_mic_channel_calibration(.000000019, DEVICE, 1, 94, 44100, 10,
                                             calibration_path=str(path))
        before = path.read_bytes()
        with mock.patch("ui.calibration_window.load_mic_channel_v2pa_factors",
                        side_effect=lambda device: manager.load_mic_channel_v2pa_factors(device, str(path))):
            for _ in range(2):
                widget = InputCalibration(dict(DEVICE), [1, 0])
                changes = []
                widget.calibration_state_changed.connect(changes.append)
                try:
                    assert widget.current_channel == 0
                    assert widget.full_scale_spl_lineedit.text() == "—"
                    widget._select_channel(1)
                    assert widget.v2pa_factor_lineedit.text() == "0.000000"
                    assert widget.full_scale_spl_lineedit.text() == "-63.46"
                    widget._sync_coefficient_editability()
                    assert widget.full_scale_spl_lineedit.text() == "-63.46"
                    widget._select_channel(0)
                    assert widget.full_scale_spl_lineedit.text() == "—"
                    assert changes == []
                    assert path.read_bytes() == before
                finally:
                    widget.close_recording()
                    widget.close()


@pytest.mark.parametrize("processor", [
    _FakeProcessor(data=[0.1, 0.1], target_samples=4),
    _FakeProcessor(error_message="device lost"),
])
def test_failure_never_emits_success_or_replaces_result(
    qapp,
    processor,
):
    widget = InputCalibration(DEVICE, [1])
    widget.streaming_processor = processor
    widget.active_capture_channel = 1
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calibration_popup = mock.Mock()
    emitted = []
    widget.calibration_finished.connect(emitted.append)
    changes = []
    widget.calibration_state_changed.connect(changes.append)

    with mock.patch(
        "ui.calibration_window.save_mic_channel_calibration",
    ) as save:
        _deliver_accepted(widget)

    save.assert_not_called()
    assert emitted == [False]
    assert changes == []
    assert widget.streaming_processor is None
    assert widget.active_capture_channel is None
    assert widget.channel_combo_box.isEnabled() is True
    assert widget.v2pa_factor_lineedit.text() == ""
    assert processor.stop_calls == 1
    assert widget.calibration_popup.call_args.kwargs["success_flag"] is False


def test_dialog_marks_change_only_after_persisted_state_signal(qapp):
    dialog = CalibrationWindow(input_device=DEVICE, input_channels=[1])

    assert dialog.input_calibration_flag is False
    dialog._on_input_calibration_finished(False)
    assert dialog.input_calibration_flag is False
    dialog.input_cal_wnd.calibration_state_changed.emit(True)
    assert dialog.input_calibration_flag is True
    dialog.reject()


def test_cancel_stops_active_recording_without_reporting_failure(qapp):
    widget = InputCalibration(DEVICE, [1])
    processor = _FakeProcessor()
    processor.is_recording = True
    widget.streaming_processor = processor
    emitted = []
    widget.calibration_finished.connect(emitted.append)

    widget.cancel_calibration()

    assert processor.stop_calls == 1
    assert widget.streaming_processor is None
    assert emitted == []


def test_success_saves_current_channel_then_advances_without_starting_next(qapp):
    widget = InputCalibration(DEVICE, [0, 2])
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 0
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calibration_popup = mock.Mock()
    changes = []
    widget.calibration_state_changed.connect(changes.append)

    with mock.patch(
        "ui.calibration_window.save_mic_channel_calibration"
    ) as save, mock.patch(
        "unit_test.ui.test_recording_process_integration.CapturingBridge.start"
    ) as start_next:
        _deliver_accepted(widget)

    assert save.call_args.kwargs["input_channel"] == 0
    assert widget.saved_v2pa_factors[0] == 1.584893
    assert widget.current_channel == 2
    assert widget.full_scale_spl_lineedit.text() == "—"
    assert widget.channel_combo_box.currentData() == 2
    assert widget.streaming_processor is None
    start_next.assert_not_called()
    assert changes == [True]
    factor = 10 ** (4.0 / 20.0)
    widget.calibration_popup.assert_called_once_with(
        success_flag=True,
        message=(
            "校准成功\n"
            f"本次校准结果：{factor:.6f} Pa/V\n"
            "下次校准通道：In3"
        ),
    )


def test_advancement_wraps_in_stable_order_and_excludes_current(qapp):
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        return_value={2: 2.0},
    ):
        widget = InputCalibration(DEVICE, [0, 2, 4])
    widget.channel_combo_box.setCurrentIndex(2)
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 4
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calibration_popup = mock.Mock()

    with mock.patch("ui.calibration_window.save_mic_channel_calibration"):
        _deliver_accepted(widget)

    assert widget.current_channel == 0


def test_final_channel_stays_selected(qapp):
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        return_value={0: 1.25},
    ):
        widget = InputCalibration(DEVICE, [0, 2])
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 2
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calibration_popup = mock.Mock()

    with mock.patch("ui.calibration_window.save_mic_channel_calibration"):
        _deliver_accepted(widget)

    assert widget.current_channel == 2
    assert widget.channel_combo_box.currentData() == 2
    factor = 10 ** (4.0 / 20.0)
    widget.calibration_popup.assert_called_once_with(
        success_flag=True,
        message=(
            "校准成功\n"
            f"本次校准结果：{factor:.6f} Pa/V"
        ),
    )


@pytest.mark.parametrize(
    'channels,completed,saved,selected,next_label',
    [
        ([0, 1, 2, 3], 0, {}, 1, 'In2'),
        ([0, 1, 2, 3], 2, {0: 1.0, 1: 1.0}, 3, 'In4'),
        ([0, 1, 2], 0, {1: 1.0}, 2, 'In3'),
        ([0, 2, 4], 0, {}, 2, 'In3'),
        ([0, 2, 4], 4, {2: 1.0}, 0, 'In1'),
        ([4, 2, 0], 4, {}, 2, 'In3'),
        ([0, 2], 2, {0: 1.0}, 2, None),
        ([0], 0, {}, 0, None),
        ([0, 2], 0, {0: 1.0, 2: 1.0}, 0, None),
    ],
)
def test_success_navigation_matches_popup(
    qapp, channels, completed, saved, selected, next_label
):
    device = {**DEVICE, 'max_input_channels': max(channels) + 1}
    with mock.patch(
        'ui.calibration_window.load_mic_channel_v2pa_factors',
        return_value=saved.copy(),
    ):
        widget = InputCalibration(device, channels)
    try:
        widget._select_channel(completed)
        widget.streaming_processor = _FakeProcessor()
        widget.streaming_processor.session.request.device = FrozenConfig.snapshot(device)
        widget.active_capture_channel = completed
        widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
        widget.calibration_popup = mock.Mock()
        changed, finished = [], []
        widget.calibration_state_changed.connect(changed.append)
        widget.calibration_finished.connect(finished.append)
        with mock.patch('ui.calibration_window.save_mic_channel_calibration') as save, \
             mock.patch.object(widget, 'clicked_calibration') as start_next, \
             mock.patch.object(CapturingBridge, 'start') as bridge_start:
            _deliver_accepted(widget)
        save.assert_called_once()
        assert save.call_args.kwargs['input_channel'] == completed
        assert widget.current_channel == selected
        assert widget.channel_combo_box.currentData() == selected
        assert widget.channel_combo_box.currentText() == f'In{selected + 1}'
        assert widget.streaming_processor is None
        assert widget.active_capture_channel is None
        assert widget.channel_combo_box.isEnabled()
        start_next.assert_not_called()
        bridge_start.assert_not_called()
        assert changed == [True] and finished == [True]
        factor = 10 ** (4.0 / 20.0)
        message = f'校准成功\n本次校准结果：{factor:.6f} Pa/V'
        if next_label is not None:
            message += f'\n下次校准通道：{next_label}'
        else:
            assert widget.v2pa_factor_lineedit.text() == format(factor, ".6f")
        widget.calibration_popup.assert_called_once_with(success_flag=True, message=message)
    finally:
        widget.close()


def test_114_db_selection_is_saved_exactly(qapp):
    widget = InputCalibration(DEVICE, [0])
    widget.standard_spl_ii.setChecked(True)
    widget.set_standard_spl()
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 0
    widget._calculate_spl_from_data = mock.Mock(return_value=110.0)
    widget.calibration_popup = mock.Mock()

    with mock.patch(
        "ui.calibration_window.save_mic_channel_calibration"
    ) as save:
        _deliver_accepted(widget)

    assert save.call_args.kwargs["standard_spl_db"] == 114.0


@pytest.mark.parametrize(
    "error",
    [
        ValueError("invalid"),
        MicCalibrationFormatError("bad"),
        MicCalibrationIOError("denied"),
    ],
)
def test_save_failure_preserves_current_display_and_emits_no_change(qapp, error):
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        return_value={0: 1.25},
    ):
        widget = InputCalibration(DEVICE, [0, 2])
    widget.channel_combo_box.setCurrentIndex(1)
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 2
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calibration_popup = mock.Mock()
    changes = []
    widget.calibration_state_changed.connect(changes.append)

    with mock.patch(
        "ui.calibration_window.save_mic_channel_calibration",
        side_effect=error,
    ):
        _deliver_accepted(widget)

    assert widget.saved_v2pa_factors == {0: 1.25}
    assert widget.current_channel == 2
    assert widget.channel_status_label.text() == "状态: 未校准"
    assert widget.v2pa_factor_lineedit.text() == ""
    assert widget.streaming_processor is None
    assert widget.channel_combo_box.isEnabled() is True
    assert changes == []
    assert widget.calibration_popup.call_args.kwargs["success_flag"] is False


def test_invalid_calculated_result_never_saves_or_emits_change(qapp):
    widget = InputCalibration(DEVICE, [0])
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 0
    widget._calculate_spl_from_data = mock.Mock(return_value=np.nan)
    widget.calibration_popup = mock.Mock()
    changes = []
    widget.calibration_state_changed.connect(changes.append)

    with mock.patch(
        "ui.calibration_window.save_mic_channel_calibration"
    ) as save:
        _deliver_accepted(widget)

    save.assert_not_called()
    assert changes == []
    assert widget.streaming_processor is None


def test_startup_failure_never_saves_or_emits_change(qapp):
    widget = InputCalibration(DEVICE, [0])
    widget.calibration_popup = mock.Mock()
    changes = []
    widget.calibration_state_changed.connect(changes.append)

    with mock.patch(
        "unit_test.ui.test_recording_process_integration.CapturingBridge.start",
        side_effect=RuntimeError("device unavailable"),
    ), mock.patch(
        "ui.calibration_window.save_mic_channel_calibration"
    ) as save:
        assert widget.clicked_calibration() is False

    save.assert_not_called()
    assert changes == []
    assert widget.streaming_processor is None
    assert widget.active_capture_channel is None


def test_cancel_does_not_save_or_emit_change(qapp):
    widget = InputCalibration(DEVICE, [0, 2])
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 0
    changes = []
    widget.calibration_state_changed.connect(changes.append)

    with mock.patch(
        "ui.calibration_window.save_mic_channel_calibration"
    ) as save:
        widget.cancel_calibration()

    save.assert_not_called()
    assert changes == []
    assert widget.streaming_processor is None
    assert widget.active_capture_channel is None
    assert widget.update_ui_timer.isActive() is False
    assert not hasattr(widget, "streaming_poll_timer")


def test_partial_completion_can_close_without_starting_or_saving_remaining(qapp):
    dialog = CalibrationWindow(input_device=DEVICE, input_channels=[0, 2])
    widget = dialog.input_cal_wnd
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 0
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calibration_popup = mock.Mock()

    with mock.patch(
        "ui.calibration_window.save_mic_channel_calibration"
    ) as save, mock.patch(
        "unit_test.ui.test_recording_process_integration.CapturingBridge.start"
    ) as start_next:
        _deliver_accepted(widget)
        dialog.reject()

    assert save.call_count == 1
    start_next.assert_not_called()
    assert widget.current_channel == 2


def test_reset_clears_only_selected_channels_and_emits_change(qapp):
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        side_effect=[{0: 1.25, 2: 2.5}, {}],
    ):
        widget = InputCalibration(DEVICE, [0, 2])
        widget.channel_combo_box.setCurrentIndex(1)
        assert widget.full_scale_spl_lineedit.text() == "98.93"
        changes = []
        widget.calibration_state_changed.connect(changes.append)
        with mock.patch(
            "ui.calibration_window.clear_mic_channel_calibrations",
            return_value=True,
        ) as clear:
            widget.reset_btn_clicked()

    clear.assert_called_once_with(DEVICE, [0, 2])
    assert changes == [True]
    assert widget.saved_v2pa_factors == {}
    assert widget.current_channel == 0
    assert widget.channel_combo_box.currentData() == 0
    assert widget.channel_status_label.text() == "状态: 未校准"
    assert widget.full_scale_spl_lineedit.text() == "—"


def test_reset_stops_capture_before_clearing(qapp):
    widget = InputCalibration(DEVICE, [0, 2])
    processor = _FakeProcessor()
    processor.is_recording = True
    widget.streaming_processor = processor
    widget.active_capture_channel = 2
    events = []
    processor.stop_streaming = mock.Mock(side_effect=lambda: events.append("stop"))

    with mock.patch(
        "ui.calibration_window.clear_mic_channel_calibrations",
        side_effect=lambda *_args: events.append("clear") or False,
    ), mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        return_value={},
    ):
        widget.reset_btn_clicked()

    assert events == ["stop", "clear"]
    assert widget.streaming_processor is None
    assert widget.active_capture_channel is None


def test_idempotent_reset_reloads_but_does_not_emit_change(qapp):
    widget = InputCalibration(DEVICE, [0, 2])
    widget.channel_combo_box.setCurrentIndex(1)
    changes = []
    widget.calibration_state_changed.connect(changes.append)

    with mock.patch(
        "ui.calibration_window.clear_mic_channel_calibrations",
        return_value=False,
    ), mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        return_value={},
    ) as load:
        widget.reset_btn_clicked()

    load.assert_called_once_with(DEVICE)
    assert changes == []
    assert widget.current_channel == 0


@pytest.mark.parametrize(
    "error",
    [
        ValueError("invalid"),
        MicCalibrationFormatError("bad"),
        MicCalibrationIOError("denied"),
    ],
)
def test_reset_failure_preserves_displayed_state_and_restores_controls(qapp, error):
    with mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors",
        return_value={0: 1.25},
    ):
        widget = InputCalibration(DEVICE, [0, 2])
    widget.channel_combo_box.setCurrentIndex(0)
    widget.calibration_popup = mock.Mock()
    changes = []
    widget.calibration_state_changed.connect(changes.append)

    with mock.patch(
        "ui.calibration_window.clear_mic_channel_calibrations",
        side_effect=error,
    ), mock.patch(
        "ui.calibration_window.load_mic_channel_v2pa_factors"
    ) as reload:
        widget.reset_btn_clicked()

    reload.assert_not_called()
    assert widget.saved_v2pa_factors == {0: 1.25}
    assert widget.current_channel == 0
    assert widget.channel_status_label.text() == "状态: 已校准"
    assert widget.v2pa_factor_lineedit.text() == "1.250000"
    assert widget.full_scale_spl_lineedit.text() == "92.91"
    assert widget.channel_combo_box.isEnabled() is True
    assert changes == []
    assert widget.calibration_popup.call_args.kwargs["success_flag"] is False


def test_dialog_marks_persisted_change_after_save_or_effective_reset(qapp):
    dialog = CalibrationWindow(input_device=DEVICE, input_channels=[0, 2])

    dialog.input_cal_wnd.calibration_finished.emit(True)
    assert dialog.input_calibration_flag is False
    dialog.input_cal_wnd.calibration_state_changed.emit(True)
    assert dialog.input_calibration_flag is True
    dialog.input_cal_wnd.calibration_state_changed.emit(False)
    assert dialog.input_calibration_flag is True
    dialog.reject()


@pytest.mark.parametrize("raw,expected,text", [(38.645595158142605, 38.645595, "38.645595"), (9.9999996, 10.0, "10.000000"), (2.5, 2.5, "2.500000")])
def test_auto_precision_is_shared_by_storage_cache_popup_and_completed_channel(qapp, raw, expected, text):
    widget = InputCalibration(DEVICE, [0, 2])
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 0
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calculate_v2pa_factor = mock.Mock(return_value=raw)
    widget.calibration_popup = mock.Mock()
    with mock.patch("ui.calibration_window.save_mic_channel_calibration") as save:
        _deliver_accepted(widget)
    assert save.call_args.kwargs["v2pa_factor"] == expected
    assert widget.saved_v2pa_factors == {0: expected}
    assert widget.current_channel == 2
    assert widget.full_scale_spl_lineedit.text() == "—"
    assert widget.calibration_popup.call_args.kwargs["message"] == f"校准成功\n本次校准结果：{text} Pa/V\n下次校准通道：In3"
    widget._select_channel(0)
    assert widget.v2pa_factor_lineedit.text() == text
    assert widget.coefficient_editor._factor == expected
    level = 20 * math.log10(expected / (math.sqrt(2) * 20e-6))
    assert widget.full_scale_spl_lineedit.text() == f"{level:.2f}"


def test_auto_tiny_factor_never_saves_or_publishes_success(qapp):
    widget = InputCalibration(DEVICE, [0, 2])
    widget.saved_v2pa_factors = {0: 1.23456789}
    widget._select_channel(0)
    widget.streaming_processor = _FakeProcessor()
    widget.active_capture_channel = 0
    widget._calculate_spl_from_data = mock.Mock(return_value=90.0)
    widget.calculate_v2pa_factor = mock.Mock(return_value=0.0000001)
    widget.calibration_popup = mock.Mock()
    changed, finished = [], []
    widget.calibration_state_changed.connect(changed.append)
    widget.calibration_finished.connect(finished.append)
    with mock.patch("ui.calibration_window.save_mic_channel_calibration") as save:
        _deliver_accepted(widget)
    save.assert_not_called()
    assert widget.saved_v2pa_factors == {0: 1.23456789}
    assert widget.coefficient_editor._factor == 1.23456789
    assert widget.current_channel == 0
    assert changed == [] and finished == [False]
    assert widget.calibration_popup.call_args.kwargs["success_flag"] is False
