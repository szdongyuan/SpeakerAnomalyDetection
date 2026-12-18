"""Exercise generated UI text with the actual Qt translation catalog."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel, QMessageBox, QPushButton, QWidget

from base.analysis_config_validation import ai_execution_issue
from base.video.config import VideoConfig
from ui import workbench_recording_archive_bridge as archive_bridge
from ui.archive_audio_data_dialog import ConfigDialogBase, confirm_audio_manager_open
from ui.i18n.recording import archive_error, deletion_error, recording_message
from ui.operation_sequence import AnalysisModelSelect
from ui.sequence.motor_station_test_panel import _DetailTable
from ui.sequence.record_analysis_dialog import RecordAnalysisDialog
from ui.sequence.record_analysis_presenter import RecordAnalysisPresenter
from ui.sequence.record_analysis_results import RecordAnalysisChannelResult, RecordAnalysisItemResult
from ui.sequence.sequence_widget import SequenceWindow
from ui.sequence.workbench_result_state import _station_cells
from ui.ui_analysis_config.curve_color_config_widget import CurveColorConfigWidget
from ui.video_settings_dialog import VideoSettingsDialog
from unit_test.ui.test_language_switching import language


def _metrics(**values):
    return dict(model_name="测试：A", model_version="1", threshold=0.5, comparison="ge", **values)


@pytest.mark.parametrize("locale", ["zh_CN", "en_US"])
def test_station_votes_keep_source_and_color_ranges(language, locale):
    language(locale)
    key = "AI 分析 1"
    results = [
        dict(analysis_type="AI", config_key=key, channel_index=index, execution_status="分析完成",
             judgement_status="completed", judgement=verdict,
             metrics=_metrics(score=score, score_kind="vote_count", n_models=3))
        for index, (score, verdict) in enumerate(((2, "OK"), (1, "NG")))
    ]
    cell = _station_cells({"instance_results": results}, None, {}, [])[key]
    table = _DetailTable(1, ("正转", "反转"))
    try:
        table.show_rows([(key, cell.text, "--")], {(0, 1): cell.tooltip},
                        {(0, 1): cell.ng_ranges}, {(0, 1): cell.ok_ranges})
        item = table.item(0, 1)
        assert cell.text == "CH1: 2/3 票\nCH2: 1/3 票"
        assert table.horizontalHeaderItem(1).text() == "正转"
        assert "测试：A @ 1" in item.toolTip()
        for role, score in ((Qt.UserRole, 1), (Qt.UserRole + 1, 2)):
            (start, end), = item.data(role)
            unit = "votes" if locale == "en_US" else "票"
            assert item.text()[start:end] == f"{score}/3 {unit}"
        if locale == "en_US":
            assert "CH1: Verdict: OK" in item.toolTip()
            assert "OK Votes: 2" in item.toolTip()
            assert "Pass Criteria: ≥ 3 × 0.5" in item.toolTip()
        else:
            assert item.toolTip() == cell.tooltip
    finally:
        table.deleteLater()


@pytest.mark.parametrize("kind,key,metrics,expected", [
    ("AI", "AI 分析 1", _metrics(score=0.75, score_kind="probability"),
     "Model: 测试：A @ 1\nAnalysis Channel: In1\nOK Probability: 75.00%\nPass Criteria: ≥ 50.00%"),
    ("SPL", "声压级 (SPL) 1", dict(overall_spl=20.71, unit="dB(A)"), "Overall SPL: 20.71 dB(A)"),
    ("FFT", "快速傅里叶变换 (FFT) 1", dict(peak_value=52.2, unit="dB", peak_frequency_hz=1000),
     "Peak: 52.20 dB  ·  Peak frequency: 1000.00 Hz"),
])
def test_record_analysis_translates_summary_without_recomputing(language, kind, key, metrics, expected):
    language("en_US")
    dialog = RecordAnalysisDialog()
    presenter = RecordAnalysisPresenter(dialog)
    original = deepcopy(metrics)
    try:
        presenter.set_items([SimpleNamespace(config_key=key, analysis_type=kind, available_channels=(0,),
                                             missing_channels=(), parameters={"show_overall_spl": True})])
        channel = RecordAnalysisChannelResult(0, 1, "CH1", "分析完成", metrics=metrics,
                                               judgement_status="completed", judgement="OK")
        presenter.show_result({key: RecordAnalysisItemResult(key, kind, (channel,), "分析完成")})
        assert dialog.status.text() == "Analysis complete"
        assert dialog.content.summary_labels[0].text() == expected
        assert dialog.navigation.currentItem().data(Qt.UserRole) == key
        assert metrics == original
    finally:
        dialog.close()


def test_curve_style_translation_preserves_saved_enum(language):
    language("en_US")
    colors = CurveColorConfigWidget({}, wav_channels=(1,))
    combo = colors._channel_combos[1]
    assert [(combo.itemText(i), combo.itemData(i)) for i in range(combo.count())] == [
        ("Solid", "solid"), ("Dashed", "dashed"), ("Dotted", "dotted"), ("Dash-dot", "dash_dot")]
    colors.deleteLater()


def test_recording_admission_messages_and_warning(language):
    language("en_US")
    window = QWidget()
    window._ai_error_dialog = None
    window._show_pending_ai_error = Mock()
    window.player_btn = QPushButton(window)
    window.toolsbar = Mock()
    try:
        SequenceWindow.set_workbench_recording_state(window, False, "工位甲：正在预热 AI 模型…")
        assert window.player_btn.toolTip() == window.player_btn.accessibleDescription() == (
            "工位甲: Warming up the AI model…")
        assert not window.player_btn.isEnabled()
        message = "AI 模型预热失败，请检查模型和录音参数。"
        SequenceWindow.show_ai_error(window, message)
        box = window._ai_error_dialog
        SequenceWindow.show_ai_error(window, message)
        assert window._ai_error_dialog is box
        assert box.informativeText() == "AI model warm-up failed. Check the model and recording settings."
        assert recording_message("AI 分析检查未通过：正转 · 队列 测试 · AI 分析 1：模型要求采样率 44100 Hz") == (
            "AI validation failed: 正转 · Queue 测试 · AI Analysis 1: The model requires a sample rate of 44100 Hz")
    finally:
        window.deleteLater()


def test_queue_and_incomplete_round_prompts(language, monkeypatch):
    language("en_US")
    texts = []
    monkeypatch.setattr(QMessageBox, "exec_", lambda box: texts.extend([box.text(), box.informativeText()]))
    parent = QWidget()
    AnalysisModelSelect._show_missing_queue_channels(parent, {"产品甲": {2: {"工位乙"}}}, [])
    assert "产品甲" in texts[0] and "工位乙" in texts[0] and "missing CH2" in texts[0]
    assert "Product Test Configuration" in texts[1]
    monkeypatch.setattr(ConfigDialogBase, "exec_", lambda dialog: texts.append(dialog.findChild(QLabel).text()))
    assert not confirm_audio_manager_open(parent, True)
    assert texts[-1].startswith("This round is unfinished.")
    parent.deleteLater()


def test_archive_diagnostics_preserve_names_and_system_errors(language):
    language("en_US")
    assert archive_error("分类目标已存在：测试.wav。录音已保留在原路径：D:/录音/测试.wav") == (
        "Destination already exists: 测试.wav. Recording kept at its original location: D:/录音/测试.wav")
    assert deletion_error("测试.wav：录音文件已删除，数据库记录删除失败，可重试。DB busy") == (
        "测试.wav: Recording file deleted. Could not delete the database record. Please retry. DB busy")
    assert archive_error("WinError 32") == "WinError 32"


@pytest.mark.parametrize("locale", ["zh_CN", "en_US"])
def test_nested_recording_errors(language, locale):
    language(locale)
    examples = [
        ("已归档路径的录制信息冲突：乙.wav", "Conflicting recording information at the archived path: 乙.wav"),
        ("无效的归档恢复记录：甲.json", "Invalid archive recovery record: 甲.json"),
        ("无效的迁移恢复文件", "Invalid relocation recovery file"),
        ("录音路径已更新，请刷新列表。", "The recording path has changed. Refresh the list."),
        ("工况「正转」音频已保存，入库失败：写入已尝试 5 次：录音标签已变化：甲.wav",
         "Recording saved for condition “正转”, but database registration failed: "
         "Write attempts: 5. Recording label changed: 甲.wav"),
        ("DB busy。无法核对数据库路径：OS error。WAV 移动目标：测试.wav",
         "DB busy. Could not verify the database path: OS error. WAV destination: 测试.wav"),
        ("DB busy。恢复原位置失败：原位置已有其他录音：甲.wav\n录音路径尚未同步。WAV 当前位置：无法确认",
         "DB busy. Could not restore the original location: Another recording exists at the original location: "
         "甲.wav\nRecording path not synced. Current WAV location: Unknown"),
    ]
    for source, translated in examples:
        assert archive_error(ValueError(source)) == (translated if locale == "en_US" else source)
    issue = "工位乙：AI 模型预热失败：ONNX 推理组件未安装或无法加载"
    expected = "工位乙: AI model warm-up failed: The ONNX inference component is missing or could not be loaded"
    assert recording_message(issue) == (expected if locale == "en_US" else issue)
    issue = "正转 · 队列 测试 · AI 分析 1：分析结束时间超过 WAV 实际时长"
    expected = "正转 · Queue 测试 · AI Analysis 1: The analysis end time exceeds the WAV duration"
    assert recording_message(issue) == (expected if locale == "en_US" else issue)
    issue = "正转 · 队列 测试 · AI 分析 1：" + ai_execution_issue({})[1]
    expected = "正转 · Queue 测试 · AI Analysis 1: No AI model selected. Configure an available model first."
    assert recording_message(issue) == (expected if locale == "en_US" else issue)


@pytest.mark.parametrize("locale", ["zh_CN", "en_US"])
def test_csv_error_preserves_registration(language, locale, monkeypatch):
    language(locale)
    archive = Mock()
    bridge = archive_bridge.WorkbenchRecordingArchiveBridge(archive)
    warnings = []
    bridge.csv_failed.connect(warnings.append)
    monkeypatch.setattr(archive_bridge, "save_vibration_csv", Mock(side_effect=ValueError("CH2 包含无效样本")))
    station = SimpleNamespace(station_id=1, path="test.wav")
    completion = SimpleNamespace(request_id="req", stations=[station])
    bridge._write(completion, "产品", None)
    archive.save.assert_called_once_with(completion, "产品", None)
    assert warnings == [
        "Station 1 failed to save the vibration CSV: CH2 contains invalid samples"
        if locale == "en_US" else "工位 1 振动 CSV 保存失败：CH2 包含无效样本"]


@pytest.mark.parametrize("locale", ["zh_CN", "en_US"])
def test_enable_preview_without_camera(language, monkeypatch, locale):
    language(locale)
    dialog = VideoSettingsDialog(VideoConfig())
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    try:
        dialog.set_devices([])
        dialog.enabled.setChecked(True)
        dialog.submit()
        assert warning.call_args.args[2] == (
            "Select a camera. If the list is empty, connect a USB camera and click Refresh."
            if locale == "en_US" else "请选择摄像头；如果列表为空，请连接USB摄像头后点击“刷新”。")
    finally:
        dialog.deleteLater()
