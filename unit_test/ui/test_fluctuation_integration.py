"""FLUC configuration and real WAV results in the shared workbench plots."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from threadpoolctl import threadpool_limits

from base.analysis.contracts import AnalysisChannel, AnalysisInstance, AnalysisTask
from base.analysis.executor import execute_task
from base.record_analysis_request import RecordAnalysisItem
from ui.sequence.record_analysis_dialog import RecordAnalysisDialog
from ui.sequence.record_analysis_presenter import RecordAnalysisPresenter
from ui.sequence.record_analysis_renderers import RecordAnalysisRenderer
from ui.sequence.record_analysis_results import build_record_analysis_results
from ui.operation_sequence import SUPPORTED_ANALYSIS_TYPES, MULTI_CHANNEL_ANALYSIS_TYPES
from ui.ui_analysis_config.sound_quality_config_dialog import SoundQualityConfigWindow
from ui.sequence.workbench_plot_presenter import WorkbenchPlotPresenter
from ui.sequence.workbench_ui_projection import _plot_unit
from unit_test.ui.test_loudness_config_dialog import _ConfigManager
from unit_test.ui.test_workbench_analysis_thresholds import analysis_configuration
from unit_test.ui.test_condition_plot_layout import configuration, grid, show
from unit_test.base.analysis.test_fluctuation_backend import fluctuation_task


def test_fluc_config_defaults_roundtrip_and_validation(qt_app, main_ui_font, monkeypatch, tmp_path):
    from ui.ui_analysis_config.sound_quality_config_dialog import MessageBox

    messages = []
    monkeypatch.setattr(MessageBox, "warning", lambda *args: messages.append(args))
    manager = _ConfigManager({"FLUC": {"analysis_channels": [0, 2], "analysis_channel": 0}})
    window = SoundQualityConfigWindow(manager, "FLUC", "FLUC", [0, 1, 2], True)
    try:
        assert "FLUC" in SUPPORTED_ANALYSIS_TYPES and "FLUC" in MULTI_CHANNEL_ANALYSIS_TYPES
        assert not hasattr(window, "method_combo")
        assert [window.metric_combo.itemText(i) for i in range(window.metric_combo.count())] == [
            "波动度90百分位值", "平均波动度", "最大波动度", "波动度时间曲线",
        ]
        assert _plot_unit({"type": "FLUC"}) == "vacil"
        graph = window.threshold_widget.limit_graph
        assert graph.getAxis("left").labelText == "FLUC (vacil)"
        assert graph.getAxis("bottom").labelText == "Time (s)"
        assert window.validate_config()
        initial = window.get_default_config()
        assert initial["field_type"] == "free" and initial["method"] == "ecma418_2_2025"
        assert not initial["limit_checked"] and initial["limit_metric"] == "f90_vacil_hms"
        assert initial["display_metrics"] == ["f90_vacil_hms"]
        window.display_metric_checks["f_mean_vacil_hms"].setChecked(True)
        window.display_metric_checks["f_max_vacil_hms"].setChecked(True)
        window.limit_enabled.setChecked(True)
        assert not window.validate_config()  # No fabricated product limit.
        window.scalar_controls["upper"][0].setChecked(True)
        window.scalar_controls["upper"][1].setValue(1.2)
        window.field_combo.setCurrentIndex(window.field_combo.findData("diffuse"))
        assert window.validate_config()
        saved = window.get_default_config()
        assert saved["display_metrics"] == ["f90_vacil_hms", "f_mean_vacil_hms", "f_max_vacil_hms"]
        assert saved["analysis_channels"] == [0, 2]
        manager.save_default_config("FLUC", saved)
        again = SoundQualityConfigWindow(manager, "FLUC", "FLUC", [0, 1, 2], True)
        try:
            assert again.get_default_config() == saved
        finally:
            again.close()
        window.show()
        qt_app.processEvents()
        assert window.grab().save(str(tmp_path / "fluctuation_config.png"))
    finally:
        window.close()


@pytest.mark.parametrize("metric,tip", [
    ("f90_vacil_hms", "第90百分位"), ("f_mean_vacil_hms", "算术平均"),
    ("f_max_vacil_hms", "最大值"), ("curve_y", "时间点"),
])
def test_fluc_metric_selection_survives_reload(qt_app, metric, tip):
    manager = _ConfigManager({"FLUC": {"field_type": "diffuse"}})
    window = SoundQualityConfigWindow(manager, "FLUC", "FLUC")
    try:
        window.metric_combo.setCurrentIndex(window.metric_combo.findData(metric))
        assert tip in window.metric_combo.toolTip()
        saved = window.get_default_config()
        assert saved["limit_metric"] == metric
        assert saved["method"] == "ecma418_2_2025" and saved["field_type"] == "diffuse"
        manager.save_default_config("FLUC", saved)
        window.on_restore_default_btn_clicked()
        assert window.get_default_config() == saved
        assert tip in window.metric_combo.toolTip()
        assert window.is_semantic_section_collapsed("advanced")
    finally:
        window.close()


@pytest.mark.parametrize("settings", [
    {"method": "zwicker"}, {"field_type": "unknown"},
    {"advanced": {"background_noise_processing_enabled": True}},
    {"advanced": {"analysis_time_range_enabled": True,
                  "analysis_start_time_sec": .2, "analysis_end_time_sec": .5}},
])
def test_invalid_fluc_config_is_not_silently_replaced(qt_app, monkeypatch, settings):
    from ui.ui_analysis_config.sound_quality_config_dialog import MessageBox

    monkeypatch.setattr(MessageBox, "warning", lambda *args: None)
    window = SoundQualityConfigWindow(_ConfigManager({"FLUC": settings}), "FLUC", "FLUC")
    try:
        assert not window.validate_config()
    finally:
        window.close()


@pytest.mark.parametrize("end,accepted", [(4.7199, False), (4.72, True), (0, True)])
def test_fluc_time_range_confirmation(qt_app, monkeypatch, end, accepted):
    from ui.ui_analysis_config.sound_quality_config_dialog import MessageBox

    messages = []
    monkeypatch.setattr(MessageBox, "warning", lambda parent, title, text: messages.append(text))
    settings = {"advanced": {"analysis_time_range_enabled": True,
                             "analysis_start_time_sec": 4.0, "analysis_end_time_sec": end}}
    window = SoundQualityConfigWindow(_ConfigManager({"FLUC": settings}), "FLUC", "FLUC")
    try:
        window.on_click_ok_btn()
        assert (window.result() == window.Accepted) == accepted
        if accepted:
            assert not messages
        else:
            message, = messages
            assert "前 36 个" in message and "0.72 秒" in message and "延长" in message
    finally:
        window.close()


def test_real_fluc_curve_reaches_main_detail_and_csv(configuration, grid, qt_app, main_ui_font, tmp_path):
    parameters = {
        "method": "ecma418_2_2025", "field_type": "free", "limit_checked": True,
        "limit_metric": "curve_y", "limit_mode": "manual", "manual_input_mode": "constant",
        "constant_upper_enabled": True, "constant_upper_value": .01,
        "constant_lower_enabled": False,
        "display_metrics": ["f_mean_vacil_hms", "f_max_vacil_hms"],
    }
    config = analysis_configuration(configuration, "FLUC", parameters)
    projection = show(grid, config, qt_app)
    cell = grid._cells[0, 0]
    binding = projection.bindings[0][0][0]
    assert next(iter(cell.conditions.values())).y_unit == "vacil"
    rate = 48000
    time = np.arange(rate * 3) / rate
    wave = .02 / np.sqrt(.75) * (1 + np.cos(2 * np.pi * 4 * time)) * np.sin(2 * np.pi * 1000 * time)
    wav = tmp_path / "am.wav"
    sf.write(wav, wave, rate, subtype="FLOAT")
    task = AnalysisTask(
        "fluc-ui", binding.station_id, "工位1", binding.condition_id, "工况1", str(wav), str(tmp_path),
        (AnalysisChannel(0, "CH1", "sound_pressure", v2pa_factor=1.),),
        (AnalysisInstance(binding.analysis_item, "FLUC", 0, parameters),), {"mode": "none"},
    )
    with threadpool_limits(limits=1):
        result = execute_task(task)
    item, = result["instance_results"]
    assert item["execution_status"] == "分析完成", item
    assert item["judgement"] == "NG"
    from ui.sequence.workbench_result_state import _instance_cell
    text, _ = _instance_cell(item, None)
    assert text == "超限"
    for selection in (parameters["display_metrics"], [], ["f90_vacil_hms"],
                      ["f90_vacil_hms", "f_mean_vacil_hms", "f_max_vacil_hms"], None):
        config_snapshot = dict(parameters)
        if selection is None:
            config_snapshot.pop("display_metrics")
        else:
            config_snapshot["display_metrics"] = selection
        request_item = RecordAnalysisItem(binding.analysis_item, "FLUC", (0,), config_snapshot)
        mapped = build_record_analysis_results((request_item,), result)[binding.analysis_item]
        cards = mapped.channels[0].summary_cards
        assert [c["key"] for c in cards] == (["f90_vacil_hms"] if selection is None else selection)
        content = RecordAnalysisRenderer().render(mapped, config_snapshot)
        try:
            assert len(content.plots) == 1
            summary = content.summary_labels[0].text()
            assert summary == '上限：0.0100 vacil'
            assert [widget.text() for widget in content.card_labels] == [
                f'{c["label"]}：{item["metrics"][c["key"]]:.4f} vacil' for c in cards]
        finally:
            content.dispose()
    presenter = WorkbenchPlotPresenter(grid)
    presenter.configure(projection, invalidate_requests=True)
    presenter.analysis_event(dict(event_type="task_result", is_current=True, payload=result,
                                  task_id=task.task_id, station_id=task.station_id, condition_id=task.condition_id))
    curves = {s["role"]: s for s in cell._condition_series[binding.condition_id]}
    assert set(curves) == {"curve", "upper", "exceedance"}
    np.testing.assert_allclose(curves["curve"]["y"], item["display_payload"]["y"])
    assert curves["curve"]["x"][0] == pytest.approx(.72)
    cell.open_detail()
    qt_app.processEvents()
    detail = cell._detail_dialog.cell
    for main, enlarged in zip(cell.plot_widget.listDataItems(), detail.plot_widget.listDataItems()):
        np.testing.assert_equal(main.getData()[0], enlarged.getData()[0])
        np.testing.assert_equal(main.getData()[1], enlarged.getData()[1])
    assert len(cell.plot_widget.listDataItems()) == len(detail.plot_widget.listDataItems()) == 3
    assert all(a["status"] == "saved" and Path(a["path"]).is_file() for a in item["artifacts"])
    assert cell.grab().save(str(tmp_path / "fluctuation_main.png"))
    assert cell._detail_dialog.grab().save(str(tmp_path / "fluctuation_detail.png"))


@pytest.mark.parametrize('x_enabled,y_enabled', [(True, True), (True, False), (False, True), (False, False)])
def test_fluc_record_detail_initial_axis_ranges(qt_app, x_enabled, y_enabled):
    params = {'display': {'plot_view': {
        'x_enabled': x_enabled, 'x_min': 1., 'x_max': 2.,
        'y_enabled': y_enabled, 'y_min': 0., 'y_max': .1,
    }}}
    item = RecordAnalysisItem('FLUC', 'FLUC', (0,), params)
    instance = {
        'config_key': 'FLUC', 'analysis_type': 'FLUC', 'channel_index': 0,
        'execution_status': '分析完成', 'judgement_status': 'not_enabled', 'metrics': {'unit': 'vacil'},
        'display_payload': {'kind': 'curve', 'x': [0., 1., 2., 3.], 'y': [.2, .5, .8, .3],
                            'x_unit': 's', 'y_unit': 'vacil'},
    }
    dialog = RecordAnalysisDialog()
    presenter = RecordAnalysisPresenter(dialog)
    try:
        presenter.set_items((item,))
        presenter.show_result(build_record_analysis_results((item,), {'instance_results': [instance]}))
        dialog.show()
        qt_app.processEvents()
        view = dialog.content.plots[0].getViewBox()
        assert list(view.autoRangeEnabled()) == [not x_enabled, not y_enabled]
        x_range, y_range = view.viewRange()
        if x_enabled:
            assert x_range == pytest.approx([1., 2.])
        if y_enabled:
            assert y_range == pytest.approx([0., .1])
    finally:
        presenter.dispose()
        dialog.close()


@pytest.mark.parametrize('enabled,upper,expected', [
    (True, .0105, 'NG'), (True, 10., 'OK'), (False, .0105, None),
])
def test_fluc_details_distinguish_threshold_from_selected_statistics(
        qt_app, main_ui_font, fluctuation_task, tmp_path, enabled, upper, expected):
    params = {'display_metrics': ['f_mean_vacil_hms', 'f_max_vacil_hms'],
              'limit_checked': enabled, 'limit_metric': 'f90_vacil_hms',
              'scalar_upper_enabled': True, 'scalar_upper_value': upper,
              'scalar_lower_enabled': True, 'scalar_lower_value': .0001}
    instance = AnalysisInstance('FLUC', 'FLUC', 0, params)
    with threadpool_limits(limits=1):
        result = execute_task(replace(fluctuation_task, instances=(instance,)))
    item = RecordAnalysisItem('FLUC', 'FLUC', (0,), params)
    mapped = build_record_analysis_results((item,), result)
    channel, = mapped['FLUC'].channels
    assert channel.judgement == expected
    dialog = RecordAnalysisDialog()
    presenter = RecordAnalysisPresenter(dialog)
    presenter.set_items((item,))
    presenter.show_result(mapped)
    try:
        dialog.show()
        qt_app.processEvents()
        content = dialog.content
        assert (expected or '未判定') in dialog.current_result.text()
        assert [label.text().split('：')[0] for label in content.card_labels] == ['平均波动度', '最大波动度']
        if enabled:
            summary, = content.summary_labels
            assert f'波动度90百分位值：{channel.metrics["f90_vacil_hms"]:.4f} vacil' in summary.text()
            assert f'上限：{upper:.4f} vacil' in summary.text()
            assert '下限：0.0001 vacil' in summary.text()
            assert dialog.grab().save(str(tmp_path / 'fluc_judgement.png'))
        else:
            assert not content.summary_labels
    finally:
        presenter.dispose()
        dialog.close()


@pytest.mark.parametrize("width", [300, 340, 600])
def test_fluc_judged_metric_renders_in_station_table(qt_app, main_ui_font, tmp_path, width):
    from PyQt5.QtTest import QTest
    from PyQt5.QtGui import QColor
    from PyQt5.QtWidgets import QPushButton, QTableWidget
    from consts.ui_style_const import MOTOR_STATION_STATUS_COLORS
    from ui.sequence.motor_station_test_panel import MotorStationTestPanel
    from ui.sequence.workbench_result_state import _instance_cell

    item = {"analysis_type": "FLUC", "execution_status": "分析完成", "judgement_status": "completed", "metrics": {
        "limit_metric": "f_max_vacil_hms",
        "f90_vacil_hms": .96, "f_mean_vacil_hms": .85, "f_max_vacil_hms": .97,
        "unit": "vacil", "display_metrics": ["f90_vacil_hms", "f_mean_vacil_hms", "f_max_vacil_hms"],
    }}
    basis = {"metric": "f_max_vacil_hms", "bounds": {"upper": (.0105, .0105)}}
    ok, _ = _instance_cell(dict(item, judgement="OK", judgement_basis=dict(basis, measured=.0104)), None)
    text, _ = _instance_cell(dict(item, judgement="NG", judgement_basis=dict(basis, measured=.0106)), None)
    assert ok == "0.0104 vacil" and text == "0.0106 vacil"
    panel = MotorStationTestPanel()
    try:
        panel.resize(width, 650)
        panel.show_workbench_stations([("工位1", ["波动度 (FLUC) 1"])])
        panel.show()
        qt_app.processEvents()
        panel.findChild(QPushButton, "stationHeader1").click()
        panel.show_condition_result(1, ("NG", "OK"), "NG", [["波动度 (FLUC) 1", text, ok]],
                                    ng_ranges={(0, 1): ((0, len(text)),)})
        QTest.qWait(20)
        qt_app.processEvents()
        table = panel.findChild(QTableWidget, "stationTable1")
        assert table.item(0, 1).text() == text
        ng_color = QColor(MOTOR_STATION_STATUS_COLORS["NG"])
        assert table.item(0, 1).foreground().color() == ng_color
        assert table.item(0, 2).foreground().color() != ng_color
        assert table.rowHeight(0) >= table.sizeHintForRow(0)
        assert panel.grab().save(str(tmp_path / f"fluc_statistics_{width}.png"))
    finally:
        panel.close()
