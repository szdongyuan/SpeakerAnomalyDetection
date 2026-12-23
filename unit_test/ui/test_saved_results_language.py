"""English display must not change persisted references, measurements or verdicts."""

from dataclasses import replace
from unittest.mock import Mock

import pytest
from PyQt5.QtWidgets import QComboBox

from base.analysis_artifact_names import SPECIFIC_LOUDNESS_HEADER
from base.saved_analysis_csv_reader import describe_saved_csv, read_saved_csv
from base.workbench_plot_config import parse_plot_templates
from ui.ai.model_manager_dialog import AiModelDetailsDialog, AiModelManagerDialog, AiModelEvaluationDialog
from ui.ai.result_presentation import score_text
from ui.archive_audio_analysis_dialog import ArchiveAudioAnalysisDialog
from ui.i18n.display import plot_title
from ui.i18n.saved_analysis import saved_condition, saved_item_name, saved_message, saved_segment
from ui.product_test.condition_editor import ConditionEditor
from ui.product_test_project_config_dialog import ProductTestProjectConfigDialog
from ui.queue_display import queue_display_options
from unit_test.base.test_audio_analysis_result_source import recording, write_csv
from unit_test.base.workbench_plot_fixtures import template_layout
from unit_test.product_config_fixtures import make_manager, make_project
from unit_test.ui.test_ai_model_manager_dialog import model_record
from unit_test.ui.test_archive_audio_analysis_dialog import close_view, wait_until
from unit_test.ui.test_condition_plot_layout import configuration, grid, show
from unit_test.ui.test_language_switching import language


def test_device_and_default_queue_keep_the_saved_keys(language, tmp_path):
    language("en_US")
    manager = make_manager(tmp_path)
    project = make_project(tmp_path)
    hardware = {"device_ref": "other:original", "device_name": "原设备", "physical_channel_index": 0}
    project["stations"][0]["channels"][0]["hardware_channel"] = hardware
    manager.input_device_provider = lambda: {
        "name": "新设备", "hostapi": 0, "hostapi_name": "MME", "max_input_channels": 2,
    }
    dialog = ProductTestProjectConfigDialog(manager)
    try:
        dialog._show_project(project, None)
        combo = dialog.station_editor.table.cellWidget(0, 3).findChild(QComboBox)
        assert combo.currentText() == "原设备 / Input 1 (Not selected)"
        assert combo.currentData() == hardware
        assert dialog.collect_project() == project
    finally:
        dialog.close()
    catalog = {key: {"path": str(tmp_path / "user.json")} for key in ("默认配置", "客户队列")}
    assert queue_display_options(catalog, catalog, "默认配置") == [
        ("Default Configuration", "默认配置"), ("客户队列", "客户队列"),
    ]


@pytest.mark.parametrize("locale", ["zh_CN", "en_US"])
def test_default_alias_with_separate_builtin_queue(language, tmp_path, monkeypatch, locale):
    language(locale)
    monkeypatch.setattr("ui.queue_display.DEFAULT_DIR", str(tmp_path))
    catalog = {
        "默认配置": {"path": str(tmp_path / "custom.json")},
        "sequence_config": {"path": str(tmp_path / "ui/ui_config/sequence_config.json")},
    }
    labels = {key: label for label, key in queue_display_options(catalog, catalog, "默认配置")}
    if locale == "en_US":
        assert labels == {"默认配置": "Default (custom.json)", "sequence_config": "Default Configuration"}
    else:
        assert labels == {"默认配置": "默认配置", "sequence_config": "默认配置"}


@pytest.mark.parametrize("locale", ["zh_CN", "en_US"])
def test_queue_label_fits_and_follows_selection(language, qt_app, tmp_path, locale):
    language(locale)
    project = make_project(tmp_path)
    project["conditions"][0]["test_queue"] = "默认配置"
    catalog = {key: {"path": str(tmp_path / f"{key}.json"), "available": True,
                     "analysis_items": ["声压级 (SPL) 1"]} for key in ("默认配置", "Sample")}
    editor = ConditionEditor()
    try:
        editor.resize(1242, 300)
        editor.set_project(project, catalog)
        editor.show()
        qt_app.processEvents()
        table = editor.table
        queue = table.cellWidget(0, 4).findChild(QComboBox)
        assert queue.currentData() == "默认配置"
        if locale == "en_US":
            assert queue.currentText() == queue.toolTip() == "Default Configuration"
            assert queue.width() >= queue.sizeHint().width()
            assert table.item(0, 6).toolTip() == "Sound Pressure Level (SPL) 1"
            queue.setCurrentIndex(queue.findData("Sample"))
            assert queue.toolTip() == "Sample"
        else:
            assert table.columnWidth(4) == 240
            assert queue.currentText() == "默认配置"
    finally:
        editor.close()
        editor.deleteLater()


def test_archived_vibration_item_keeps_its_key(language, tmp_path):
    language("en_US")
    wav, _, data = recording(tmp_path)
    write_csv(data / "振动_振动波形.csv", [["时间 (s)", "CH1_振动加速度 m/s²"], [0, 0], [1, 0.3]])
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        wait_until(lambda: dialog._selection is not None)
        assert dialog.item_combo.currentText() == "Vibration Waveform"
        assert dialog.item_combo.currentData().key == "振动"
        assert saved_item_name("振动", "SPL") == "振动"
    finally:
        close_view(dialog)


def test_vibration_title_and_empty_panel(language, configuration, grid, qt_app):
    language("en_US")
    layout = template_layout()
    layout["plot_templates"]["spl"].update(
        analysis_type="VIBRATION_WAVEFORM", data_source="recording_waveform",
        channel_display={"show_all_analyzed_channels": True},
    )
    show(grid, replace(configuration, ui=replace(configuration.ui, layout=parse_plot_templates(layout))), qt_app)
    assert plot_title("振动时域波形") == "Vibration Waveform"
    assert plot_title("自定义振动时域波形") == "自定义振动时域波形"
    for label in grid._cells[0, 0].empty_labels.values():
        assert label.text() == label.toolTip() == "No vibration channel configured"


def test_missing_recording_folder_message(language, tmp_path):
    language("en_US")
    dialog = ArchiveAudioAnalysisDialog(str(tmp_path / "录音.wav"))
    try:
        dialog.show()
        wait_until(lambda: dialog.results is not None)
        assert dialog.status_label.text() == "Cannot locate the analysis results folder for this recording."
        assert dialog.status_label.toolTip() == dialog.status_label.text()
    finally:
        close_view(dialog)


def test_status_text_preserves_filenames_and_precise_limits(language):
    language("en_US")
    assert saved_message("结果读取失败：录音.csv（CSV 缺少表头）") == (
        "Failed to read results: 录音.csv (Missing CSV header)")
    assert saved_message("结果读取失败：录音.csv（第 3 行“分数”不是有效数值）") == (
        "Failed to read results: 录音.csv (Row 3, column “分数” contains an invalid number)")
    assert saved_message("结果文件识别失败：a.csv（第 4 行列数与表头不一致）").endswith(
        "a.csv (Row 4: Column count does not match the header)")
    assert saved_segment("输出负载5A") == "Output Load 5A"
    assert saved_condition("OK 得票率 ≥ 75.001%") == "OK Vote Share ≥ 75.001%"
    assert saved_condition("决策分数 ≤ -0.1") == "Decision Score ≤ -0.1"
    assert score_text(dict(score_kind="vote_count", score=2, n_models=3, threshold=0.5)) == "2/3 votes"


@pytest.mark.parametrize("filename,rows,reason", [
    ("响度_CH1_特征响度曲线.csv", [SPECIFIC_LOUDNESS_HEADER[:2], [0.1, 0.2]],
     "Specific loudness profile header mismatch"),
    ("响度_CH1_特征响度曲线.csv", [SPECIFIC_LOUDNESS_HEADER, [0.1, 0.2, 0.1, ""]],
     "Reference limits and exceedance contributions do not match"),
    ("波动度_波动度汇总.csv", [["通道", "判定结果"], ["CH1", "OK"]],
     "Measurement columns and judgment information are missing"),
])
def test_english_saved_csv_errors(language, tmp_path, filename, rows, reason):
    language("en_US")
    path = tmp_path / filename
    write_csv(path, rows)
    descriptor, _, issues = describe_saved_csv(path)
    assert not issues
    issue, = read_saved_csv(descriptor).issues
    assert saved_message(issue) == f"Failed to read results: {filename} ({reason})"


def test_english_archive_keeps_csv_and_model_name(language, tmp_path):
    language("en_US")
    wav, _, data = recording(tmp_path)
    path = data / "AI_分析_1_AI判定汇总.csv"
    write_csv(path, [
        ["通道", "判定结果", "模型名称", "分数", "通过条件"],
        ["CH1", "NG", "客户模型", "0.4999997615814209", "OK 概率 ≥ 0.5"],
    ])
    original = path.read_bytes()
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        wait_until(dialog.ai_table.isVisible)
        assert dialog.item_combo.currentText() == "AI Analysis 1"
        assert dialog.item_combo.currentData().name == "AI_分析_1"
        assert [dialog.ai_table.item(0, i).text() for i in range(5)] == [
            "Channel", "Verdict", "Model Name", "Score", "Pass Criteria"]
        assert [dialog.ai_table.item(1, i).text() for i in range(5)] == [
            "CH1", "NG", "客户模型", "<50.00%", "OK Probability ≥ 50.00%"]
    finally:
        close_view(dialog)
    assert path.read_bytes() == original
    assert saved_item_name("客户_分析_1") == "客户_分析_1"
    assert saved_condition("OK 票数 ≥ 3（共 5 票）") == "OK Votes ≥ 3 (out of 5)"


def test_english_saved_spl(language, tmp_path):
    language("en_US")
    wav, _, data = recording(tmp_path)
    write_csv(data / "声压级_(SPL)_1_CH1_曲线.csv", [
        ["时间(s)", "声压级dB(A)"], [0, 20], [1, 21]])
    write_csv(data / "声压级_(SPL)_1_总体声压级.csv", [
        ["通道", "总体声压级dB(A)", "result"], ["CH1", "20.71", "未启用"]])
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        wait_until(lambda: dialog._selection is not None)
        assert dialog.item_combo.currentText() == "Sound Pressure Level (SPL) 1"
        assert dialog.plot_view.plots[0].getAxis("bottom").labelText == "Time (s)"
        assert dialog.plot_view._legends[0][1][0][1] == "Analysis Curve"
        assert dialog.scalar_table.item(0, 0).text() == "Overall SPL (dB(A))"
        assert dialog.scalar_table.item(1, 0).text() == "20.71"
    finally:
        close_view(dialog)


@pytest.mark.parametrize("locale", ["zh_CN", "en_US"])
def test_model_table_geometry_and_summary(language, qt_app, locale):
    language(locale)
    summary = "44100 Hz · 3 s · 工作台单通道 · 评估默认混音，可选单通道"
    record = model_record(input_summary=summary, model_file_exists=True, config_file_exists=True,
                          technical_status="已导入，执行前校验")
    manager = AiModelManagerDialog(Mock(list_records=lambda: (record,)))
    evaluation = AiModelEvaluationDialog(record)
    details = AiModelDetailsDialog(record)
    try:
        for dialog in (manager, evaluation):
            dialog.resize(dialog.minimumSize())
            dialog.show()
        qt_app.processEvents()
        table = evaluation.result_table
        assert manager.table.item(0, 0).text() == record.model_name
        if locale == "en_US":
            assert manager.count_label.text() == "1 model"
            assert "mixdown" in manager.table.item(0, 2).text()
            assert details.field_labels["Input Requirements"].text() == manager.table.item(0, 2).text()
            assert details.field_labels["Model status"].text() == "Imported. Checked before use."
            assert all(b.width() >= b.sizeHint().width() for b in manager.row_actions[0])
            for col in range(1, table.columnCount()):
                assert table.columnWidth(col) >= table.horizontalHeader().sectionSizeHint(col)
        else:
            assert manager.count_label.text() == "1 个模型"
            assert manager.table.item(0, 2).text() == summary
            assert manager.table.columnWidth(4) == 168
            assert [table.columnWidth(i) for i in range(1, 6)] == [112, 90, 90, 120, 90]
    finally:
        details.close()
        manager.close()
        evaluation.close()
