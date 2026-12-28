from dataclasses import replace
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from PyQt5.QtCore import QPoint

from base.wav_calibration_metadata import append_owned_recording_calibration_metadata_result
from base.workbench_recording_protocol import StationWavChannel
from unit_test.base.vkinging_fakes import wav_metadata

from base.workbench_plot_config import parse_plot_templates
from ui.sequence.workbench_plot_presenter import WorkbenchPlotPresenter
from ui.calibration_window import CalibrationWindow
from base import soundcard_calibration_manager as soundcard
from unit_test.base.workbench_plot_fixtures import template_layout
from unit_test.ui.test_condition_plot_layout import configuration, grid, show
from unit_test.ui.test_vkinging_calibration import setup


def test_vibration_parameters_do_not_start_calibration(setup):
    widget = setup.make()
    assert widget.sensitivity_box.isVisibleTo(widget)
    widget.sensitivity_edit.setText("100")
    widget.save_sensitivity_btn.click()
    assert setup.calibrations.vibration_sensitivities(widget.input_device)[7]["value"] == 100
    assert not setup.bridge.sessions
    widget.channel_combo_box.setCurrentIndex(1)
    assert widget.sensitivity_edit.text() == ""
    widget.channel_combo_box.setCurrentIndex(0)
    assert widget.sensitivity_edit.text() == "100.0"
    widget.sensitivity_edit.clear()
    widget.save_sensitivity_btn.click()
    assert not setup.calibrations.vibration_sensitivities(widget.input_device)
    assert widget.clicked_calibration()
    assert len(setup.bridge.sessions) == 1


def test_ordinary_soundcard_edits_parameters_per_input(qt_app, tmp_path, monkeypatch):
    monkeypatch.setattr(soundcard, "MIC_INPUT_CALIBRATION_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setattr(soundcard.SoundDeviceManager, "get_api_info", lambda _: {"name": "MME"})
    device = dict(index=1, hostapi=0, name="Test input", max_input_channels=2)
    dlg = CalibrationWindow(device, [0, 1])
    try:
        dlg.show()
        panel = dlg.input_cal_wnd
        assert panel.sensitivity_edit.isVisible() and panel.v2pa_factor_lineedit.isVisible()
        assert dlg.cal_btn.text() == "开始校准" and dlg.cal_btn.isEnabled()
        panel.sensitivity_edit.setText("100")
        panel.save_sensitivity_btn.click()
        settings = soundcard.load_soundcard_vibration_channels(device)[0]
        assert settings["full_scale_peak_volts"] is None
        soundcard.save_soundcard_vibration_channel(device, 0, {**settings, "full_scale_peak_volts": 10})
        panel.sensitivity_edit.setText("101")
        panel.save_sensitivity_btn.click()
        assert soundcard.load_soundcard_vibration_channels(device)[0]["full_scale_peak_volts"] == 10
        assert dlg.cal_btn.isEnabled()
        assert panel.sensitivity_edit.text() == "101.0"
        panel.channel_combo_box.setCurrentIndex(1)
        assert panel.sensitivity_edit.text() == ""
        panel.channel_combo_box.setCurrentIndex(0)
        assert float(panel.sensitivity_edit.text()) == 101
        soundcard.save_mic_channel_factor(12, device, 0)
        soundcard.clear_mic_channel_calibrations(device, [0])
        assert 0 in soundcard.load_soundcard_vibration_channels(device)
        soundcard.save_mic_channel_factor(12, device, 0)
        panel.sensitivity_edit.clear()
        panel.save_sensitivity_btn.click()
        assert soundcard.load_soundcard_vibration_channels(device)[0] == {
            "sensitivity": None, "full_scale_peak_volts": 10}

        assert soundcard.load_mic_channel_v2pa_factors(device) == {0: 12}
    finally:
        dlg.close()


def test_channel_role_does_not_override_selected_operation(qt_app, tmp_path, monkeypatch):
    from base.recording_device_state import recording_device_ref
    from ui.sequence.motor_workbench_controller import MotorWorkbenchController

    device = dict(index=1, hostapi=0, name="Test input", max_input_channels=2)
    device["hostapi_name"] = "MME"
    ref = recording_device_ref(device)
    assert ref == "sounddevice-api:MME:Test input"
    def channel(reference, index, kind):
        hardware = SimpleNamespace(device_ref=reference, physical_channel_index=index)
        return SimpleNamespace(hardware_channel=hardware, signal_type=kind)

    first = SimpleNamespace(channels=(channel(ref, 0, "sound_pressure"), channel(ref, 1, "acceleration")))
    second = SimpleNamespace(channels=(channel(ref, 0, "acceleration"), channel("another", 1, "sound_pressure")))
    config = SimpleNamespace(context=SimpleNamespace(stations=(first, second)))
    controller = SimpleNamespace(get_recording_config=lambda: config, _configuration_valid=True)
    inputs = MotorWorkbenchController.vibration_only_inputs(controller, device)
    assert inputs == {1}
    monkeypatch.setattr(soundcard, "MIC_INPUT_CALIBRATION_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setattr(soundcard.SoundDeviceManager, "get_api_info", lambda _: {"name": "MME"})
    dlg = CalibrationWindow(device, [0, 1], vibration_inputs=inputs)
    try:
        dlg.show()
        panel = dlg.input_cal_wnd
        panel.channel_combo_box.setCurrentIndex(1)
        assert dlg.cal_btn.isEnabled()
        assert panel.v2pa_factor_lineedit.isVisible() and panel.sensitivity_edit.isVisible()
        panel.sensitivity_edit.setText("50")
        panel.save_sensitivity_btn.click()
        assert soundcard.load_soundcard_vibration_channels(device)[1]["sensitivity"]["value"] == 50
        panel.channel_combo_box.setCurrentIndex(0)
        assert panel.sensitivity_edit.text() == ""
        assert panel._next_uncalibrated_channel(0) is None
    finally:
        dlg.close()


def test_saving_sensitivity_preserves_window_channel_and_footer_geometry(qt_app, tmp_path, monkeypatch):
    monkeypatch.setattr(soundcard, "MIC_INPUT_CALIBRATION_PATH", str(tmp_path / "registry.json"))
    monkeypatch.setattr(soundcard.SoundDeviceManager, "get_api_info", lambda _: {"name": "MME"})
    device = dict(index=1, hostapi=0, name="Test input", max_input_channels=2)
    dlg = CalibrationWindow(device, [0, 1])
    try:
        dlg.show()
        panel = dlg.input_cal_wnd
        panel.channel_combo_box.setCurrentIndex(1)
        exit_button = dlg.layout().itemAt(1).layout().itemAt(0).widget()
        controls = (panel.channel_combo_box, panel.save_sensitivity_btn, exit_button, dlg.reset_btn, dlg.cal_btn)
        def geometry():
            qt_app.processEvents()
            return dlg.size(), [(w.mapTo(dlg, QPoint()), w.size()) for w in controls]

        for width, height in ((540, 540), (460, 640), (720, 680)):
            dlg.resize(width, height)
            before = geometry()
            panel.sensitivity_edit.setText("100")
            panel.save_sensitivity_btn.click()
            assert geometry() == before
            assert panel.channel_combo_box.currentData() == 1
            assert panel.sensitivity_edit.isVisible() and panel.v2pa_factor_lineedit.isVisible()
            assert dlg.cal_btn.isEnabled()
    finally:
        dlg.close()


@pytest.mark.parametrize(("has_vibration", "selected", "expected_channels", "warning"), [
    (True, [1], [], "请在画板配置中选择振动通道 CH2"),
    (False, [1], [], "未配置振动通道"),
    (True, [2], [2], ""),
    (True, None, [2], ""),
])
def test_vibration_channel_selection_message(configuration, grid, qt_app, has_vibration,
                                           selected, expected_channels, warning):
    layout = template_layout()
    selection = {"show_all_analyzed_channels": selected is None}
    if selected is not None:
        selection["display_wav_channels"] = selected
    layout["plot_templates"]["spl"].update(analysis_type="VIBRATION_WAVEFORM",
        data_source="recording_waveform", channel_display=selection)
    context = configuration.analysis.context
    stations = tuple(replace(s, channels=tuple(
        replace(ch, signal_type="acceleration" if has_vibration and i == 2 else "sound_pressure")
        for i, ch in enumerate(s.channels, 1))) for s in context.stations)
    config = replace(configuration, analysis=replace(configuration.analysis, context=replace(context, stations=stations)),
                     ui=replace(configuration.ui, layout=parse_plot_templates(layout)))
    show(grid, config, qt_app)
    cell = grid._cells[0, 0]
    assert cell.plot_widget.getPlotItem().getAxis("left").labelText == "Amplitude"
    for key, condition in cell.conditions.items():
        assert [number for number, _ in condition.channels] == expected_channels
        assert cell.empty_labels[key].toolTip() == warning
        if warning:
            assert cell.empty_labels[key].text() == warning


@pytest.fixture
def vibration_config(configuration):
    layout = template_layout()
    layout["plot_templates"]["spl"].update(analysis_type="VIBRATION_WAVEFORM", data_source="recording_waveform",
        show_rms=False, channel_display={"show_all_analyzed_channels": True})
    context = configuration.analysis.context
    stations = tuple(replace(s, channels=tuple(replace(ch, signal_type="acceleration")
                     for ch in s.channels)) for s in context.stations)
    return replace(configuration, analysis=replace(configuration.analysis, context=replace(context, stations=stations)),
                   ui=replace(configuration.ui, layout=parse_plot_templates(layout)))


def test_waveform_batch_redraws_once_and_keeps_full_data_and_zoom(vibration_config, grid, qt_app, monkeypatch):
    show(grid, vibration_config, qt_app)
    cell = grid._cells[0, 0]
    first, second = cell.conditions
    x = np.arange(44100 * 3) / 44100
    y = np.sin(2 * np.pi * 31 * x)
    y[4321] = 1.234567890123

    def waveform(samples):
        return [(dict(wav_channel=1, name="CH1", x=x, y=samples), "m/s²", None)]

    cell.set_vibration_data(first, waveform(y))
    cell.open_detail()
    detail = cell._detail_dialog.cell
    qt_app.processEvents()
    zooms = [(cell, (0.2, 1.7)), (detail, (0.5, 1.2))]
    for view, limits in zooms:
        box = view.plot_widget.getViewBox()
        box.setRange(xRange=limits, padding=0)
        box.sigRangeChangedManually.emit([True, False])
        monkeypatch.setattr(view, "_redraw", Mock(wraps=view._redraw))

    notifications = []
    cell.results_changed.connect(lambda: notifications.append(tuple(cell._condition_series)))
    cell.set_vibration_data(second, waveform(-y))
    assert notifications == [(first, second)]
    for view, limits in zooms:
        view._redraw.assert_called_once()
        assert view.plot_widget.getViewBox().viewRange()[0] == pytest.approx(limits)
        for key, samples in ((first, y), (second, -y)):
            series, = view._condition_series[key]
            np.testing.assert_array_equal(series["x"], x)
            np.testing.assert_array_equal(series["y"], samples)
    cell.close_detail()


def test_clear_acceleration_restores_relative_waveform_before_notification(vibration_config, grid, qt_app):
    show(grid, vibration_config, qt_app)
    cell = grid._cells[0, 0]
    first, second = cell.conditions
    series = dict(wav_channel=1, name="CH1", x=[0, 1], y=[0, 0.125])
    cell.set_vibration_data(first, [(series, "FS", None)])
    cell.open_detail()
    detail = cell._detail_dialog.cell
    for view in (cell, detail):
        box = view.plot_widget.getViewBox()
        box.setRange(xRange=(0.5, 4.5), padding=0)
        box.sigRangeChangedManually.emit([True, False])
    cell.set_vibration_data(second, [(dict(series, y=[0, 9.81]), "m/s²", None)])
    for view in (cell, detail):
        x_range, y_range = view.plot_widget.getViewBox().viewRange()
        assert x_range == pytest.approx([0.5, 4.5])
        assert y_range[1] >= 9.81

    def snapshot(view):
        return (view.plot_widget.getPlotItem().getAxis("left").labelText,
                tuple(key for key in view.conditions if view._has_condition_data(key)))

    updates = []
    cell.results_changed.connect(lambda: updates.append((snapshot(cell), snapshot(detail))))
    cell.set_condition_state(second, "待采集", clear=True)
    expected = ("Amplitude", (first,))
    assert updates == [(expected, expected)]
    for view in (cell, detail):
        x_range, y_range = view.plot_widget.getViewBox().viewRange()
        assert x_range == pytest.approx([0.5, 4.5])
        assert 0.125 <= y_range[1] < 9.81
    cell.clear_plot()
    assert updates[-1] == (("Amplitude", ()), ("Amplitude", ()))
    cell.close_detail()


def test_real_plot_without_queue_and_mixed_units(vibration_config, grid, qt_app, tmp_path):
    config = vibration_config
    projection = show(grid, config, qt_app)
    assert "show_rms" not in projection.cells[0][0].condition_plot.settings
    presenter = WorkbenchPlotPresenter(grid)
    presenter.configure(projection, invalidate_requests=True)
    cell = grid._cells[0, 0]
    condition = next(iter(cell.conditions))
    station = cell.display.condition_plot.station_id
    metadata = wav_metadata(("none", "none"))
    channels = []
    for i, entry in enumerate(metadata["recorded_channels"]):
        entry.update(signal_type="acceleration", sensitivity=None if i else
                     {"source": "nominal", "value": 100., "unit": "mV/g"})
        channels.append(StationWavChannel(f"channel-{i}", f"CH{i+1}", "acceleration", "vk",
                                          entry["physical_input_channel"], i))
    path = tmp_path / "wave.wav"
    rate = metadata["acquisition"]["sample_rate"]
    phase = np.arange(rate) * (2 * np.pi * 10 / rate)
    volts = .1 * np.sin(phase)
    sf.write(path, np.column_stack((volts, 2 * volts)) / 10, rate, subtype="PCM_24")
    assert append_owned_recording_calibration_metadata_result(path, metadata).appended
    context = SimpleNamespace(request_id="first", condition_id=condition, analysis=config.analysis)
    presenter.recording_started(context, starts_round=True)
    cell.open_detail()
    for view in (cell, cell._detail_dialog.cell):
        assert view.empty_labels[condition].text() == "采集中"
    presenter.recording_state(context, "保存中")
    for view in (cell, cell._detail_dialog.cell):
        assert view.empty_labels[condition].text() == "保存中"
    presenter.waveforms.submit(SimpleNamespace(request_id="first", condition_id=condition,
        stations=(SimpleNamespace(station_id=station, path=str(path), channels=channels),)))
    assert presenter.waveforms.uses_path(path)
    until = time.monotonic() + 3
    while presenter.waveforms.uses_path(path) and time.monotonic() < until:
        qt_app.processEvents()
        time.sleep(.002)
    assert not presenter.waveforms.uses_path(path)
    for view in (cell, cell._detail_dialog.cell):
        assert view.empty_labels[condition].text() == ""
        assert not view.overall_labels[condition].text()
    assert cell._waveforms[condition][0][2] is None
    identity = dict(station_id=station, condition_id=condition, request_id="first")
    presenter.waveforms.show_rms(identity, {1: ("振动 RMS 1", "0.05259 m/s²")})
    presenter.waveforms.show_rms(dict(identity, request_id="old"), {1: ("旧值", "99 m/s²")})
    detail = cell._detail_dialog.cell
    second_condition = next(key for key in cell.conditions if key != condition)
    values = cell._waveforms[condition]
    calibrated, uncalibrated = values
    for view in (cell, detail):
        assert [item["wav_channel"] for item in view._condition_series[condition]] == [1]
        assert view.overall_labels[condition].text() == "CH1 RMS 0.05259 m/s²"
        assert "CH2" in view.condition_labels[condition].toolTip()
        assert "未配置灵敏度" in view.condition_labels[condition].toolTip()

    # A relative-amplitude channel cannot share the acceleration axis.
    cell.set_vibration_data(condition, [calibrated, (uncalibrated[0], "FS", None)])
    for view in (cell, detail):
        assert view.overall_labels[condition].text() == "CH1 RMS 0.05259 m/s²"
    presenter.waveforms.show_rms(identity, {1: ("振动 RMS 1", "0.05259 m/s²")})
    for view in (cell, detail):
        assert "仅显示相对幅值" not in view.condition_labels[condition].toolTip()

    # The first recording lacks sensitivity. The next has acceleration data.
    cell.set_vibration_data(condition, [uncalibrated])
    cell.set_vibration_rms(second_condition, {1: ("振动 RMS 2", "0.05066 m/s²")})
    cell.set_vibration_data(second_condition, [calibrated])
    for view in (cell, detail):
        assert not view._condition_series[condition]
        assert view.empty_labels[condition].text() == "未配置灵敏度"
        assert not view.empty_labels[second_condition].text()
        assert view.overall_labels[second_condition].text() == "CH1 RMS 0.05066 m/s²"
        assert view.plot_widget.getPlotItem().getAxis("left").labelText == "m/s²"
        assert len(view.plot_widget.listDataItems()) == 1
    cell.set_vibration_data(condition, values)
    cell.set_condition_state(second_condition, "待采集", clear=True)
    for view in (cell, detail):
        tooltip = view.condition_labels[condition].toolTip()
        assert "CH1 · 振动 RMS 1 · 0.05259 m/s²" in tooltip and "未判定" not in tooltip
    presenter.cancel_round({station})
    presenter.waveforms.show_rms(identity, {1: ("迟到", "99 m/s²")})
    cell.close_detail()
    cell.open_detail()
    detail = cell._detail_dialog.cell
    for view in (cell, detail):
        assert "本轮已终止" in view.condition_labels[condition].text()
        tooltip = view.condition_labels[condition].toolTip()
        assert not view.overall_labels[condition].text() and "m/s²" not in tooltip
        assert "请修正配置" in tooltip
    cell.set_vibration_data(condition, [calibrated])
    for view in (cell, detail):
        assert view.condition_labels[condition].toolTip() == view.conditions[condition].name
    # An ordinary sound card with no voltage scale can only report digital amplitude.
    cell.set_vibration_data(condition, [(uncalibrated[0], "FS", None)])
    for view in (cell, detail):
        assert view.plot_widget.getPlotItem().getAxis("left").labelText == "Amplitude"
        assert "仅显示相对幅值" in view.overall_labels[condition].text()
    cell.set_condition_state(condition, "待采集", clear=True)
    assert detail.empty_labels[condition].text() == "待采集"
    for view in (cell, detail):
        assert view.plot_widget.getPlotItem().getAxis("left").labelText == "Amplitude"
    cell.close_detail()

    # Results collected for an old request must never repopulate a newer round.
    presenter.recording_started(SimpleNamespace(request_id="req", condition_id=condition,
        analysis=config.analysis), starts_round=True)
    assert not cell._rms and not cell.overall_labels[condition].text()
    presenter.waveforms.submit(SimpleNamespace(request_id="req", condition_id=condition,
        stations=(SimpleNamespace(station_id=station, path=str(path), channels=channels),)))
    presenter._request_ids[station, condition] = "next"
    cell.set_condition_state(condition, "采集中", clear=True)
    until = time.monotonic() + 3
    while presenter.waveforms.uses_path(path) and time.monotonic() < until:
        qt_app.processEvents()
        time.sleep(.002)
    assert not cell._condition_series
    presenter.waveforms.configure()
    presenter.waveforms.submit(SimpleNamespace(request_id="next", condition_id=condition,
        stations=(SimpleNamespace(station_id=station, path=str(path), channels=channels),)))
    assert not presenter.waveforms.pending


def test_cancel_round_updates_vibration_cells_and_discards_late_jobs(qt_app, monkeypatch):
    from ui.sequence import vibration_waveform

    grid = Mock()
    presenter = WorkbenchPlotPresenter(grid)
    waveforms = presenter.waveforms
    stations = [SimpleNamespace(station_id=name, path=name + ".wav", channels=())
                for name in ("A", "B")]
    waveforms.targets = [(0, col, station.station_id, condition, ((1, "CH1"),))
                         for col, station in enumerate(stations) for condition in ("C1", "C2")]
    pool = Mock()
    monkeypatch.setattr(vibration_waveform, "QThreadPool", SimpleNamespace(globalInstance=lambda: pool))
    monkeypatch.setattr(vibration_waveform, "read_waveforms", lambda *args: {1: "wave"})
    analysis = SimpleNamespace(stations_for=lambda _: stations)

    def start(request):
        context = SimpleNamespace(request_id=request, condition_id="C1", analysis=analysis)
        presenter.recording_started(context, starts_round=True)
        waveforms.submit(SimpleNamespace(request_id=request, condition_id="C1", stations=stations))
        return [call.args[0] for call in pool.start.call_args_list[-2:]]

    old_a, old_b = start("old")
    grid.reset_mock()
    presenter.cancel_round({"A"})
    assert [call.args[:4] for call in grid.set_condition_state.call_args_list] == [
        (0, 0, "C1", "本轮已终止"), (0, 0, "C2", "本轮已终止")]
    old_context = SimpleNamespace(request_id="old", condition_id="C1")
    grid.reset_mock()
    presenter.recording_state(old_context, "保存中")
    grid.set_condition_state.assert_called_once_with(0, 1, "C1", "保存中", "", clear=False)
    old_b.run()
    grid.set_vibration_data.assert_called_once_with(0, 1, "C1", ["wave"])
    waveforms.submit(SimpleNamespace(request_id="old", condition_id="C2", stations=stations[:1]))
    assert pool.start.call_count == 2
    new_a, new_b = start("new")
    grid.reset_mock()
    presenter.recording_state(old_context, "保存中")
    grid.set_condition_state.assert_not_called()
    old_a.run()
    grid.set_vibration_data.assert_not_called()
    new_a.run()
    grid.set_vibration_data.assert_called_once_with(0, 0, "C1", ["wave"])
    new_b.run()
    assert not waveforms.pending
