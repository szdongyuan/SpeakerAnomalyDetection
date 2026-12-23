"""Recording failures show operator guidance without internal diagnostics."""

import sys

import pytest
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QLabel, QMessageBox, QPushButton, QTextEdit, QWidget

from base.workbench_recording_request import WorkbenchRecordingRequestError
from ui.workbench_recording_error_dialog import (
    RecordingMoveNotice, confirm_plot_warning, confirm_vibration_warning, recording_error_dialog,
)


@pytest.mark.parametrize('action', ['继续测试', '取消测试', Qt.Key_Escape, Qt.Key_Return])
@pytest.mark.parametrize("prompt", [confirm_plot_warning, confirm_vibration_warning])
def test_start_prompt_only_explicit_continue_accepts(ui_qapp, action, prompt):
    from consts.ui_style_const import main_window_base_style

    parent = QWidget()
    parent.setStyleSheet(main_window_base_style)
    seen = []
    message = ("工位1   AIN2, AIN4" if prompt is confirm_vibration_warning
               else "「响度」请统一响度显示单位\n工况1 sone，工况2 phon")

    def decide():
        dialog = ui_qapp.activeModalWidget()
        seen.append(dialog.findChild(QTextEdit).toPlainText())
        if isinstance(action, str):
            next(b for b in dialog.findChildren(QPushButton) if b.text() == action).click()
        else:
            QTest.keyClick(dialog, action)

    QTimer.singleShot(0, decide)
    assert prompt(parent, message) == (action == '继续测试')
    assert seen == [message]
    parent.close()


def test_archive_notice_uses_workbench_warning_style_and_scrolls_long_batches(ui_qapp):
    from consts.ui_style_const import UI_FONT_FAMILY_NAME, main_window_base_style

    parent = QWidget()
    parent.setStyleSheet(main_window_base_style)
    notice = RecordingMoveNotice(parent)
    notice.setAttribute(Qt.WA_DontShowOnScreen)
    message = "检测结果为 OK，音频标签保留为未标记。\n文件名：工位3_工况2.wav"
    notice.append_failure(message)
    notice.show()
    ui_qapp.processEvents()
    try:
        heading = next(label for label in notice.findChildren(QLabel) if label.text() == "录音归档失败")
        assert any(label.pixmap() is not None for label in notice.findChildren(QLabel))
        assert notice.windowModality() == Qt.NonModal
        assert notice.details.verticalScrollBar().maximum() == 0
        assert notice.details.isReadOnly()
        for widget in (heading, notice.details):
            assert widget.font().family() == UI_FONT_FAMILY_NAME
            assert widget.font().pixelSize() == 16
        for i in range(12):
            notice.append_failure(f"工位{i}_" + "ABC123" * 24 + ".wav")
        ui_qapp.processEvents()
        assert notice.details.toPlainText().startswith(message)
        assert "工位11_" in notice.details.toPlainText()
        assert notice.details.horizontalScrollBar().maximum() == 0
        assert notice.details.verticalScrollBar().maximum() > 0
        assert notice.height() < notice.screen().availableGeometry().height()
    finally:
        notice.close()
        parent.close()


@pytest.fixture
def dialog_app(ui_qapp):
    if sys.platform == "win32" and ui_qapp.platformName() == "offscreen":
        pytest.skip("Windows Qt message boxes require QT_QPA_PLATFORM=windows for rendering tests")
    return ui_qapp


def test_config_error_only_shows_guidance_and_acknowledge_button(dialog_app):
    ui_qapp = dialog_app
    diagnostic = "产品 b10234c3-7035-4c4a-adbb-2e9eca90a877 录制配置错误：物理索引 2 不可用。"
    message = "硬件输入不可用（输入通道 3）。\n请检查连接，或在产品配置中重选通道并保存。\n位置：工位2 / CH1"
    error = WorkbenchRecordingRequestError(diagnostic, user_message=message)
    dialog = recording_error_dialog(None, error)
    dialog.show()
    ui_qapp.processEvents()
    try:
        assert dialog.text() == "无法开始录制"
        assert dialog.informativeText() == message
        assert dialog.textFormat() == Qt.PlainText
        assert dialog.detailedText() == ""
        assert dialog.findChild(QTextEdit) is None
        assert [button.text() for button in dialog.buttons()] == ["确定"]
        assert "b10234c3" not in dialog.informativeText()
        assert "物理索引" not in dialog.informativeText()
        dialog.button(QMessageBox.Ok).click()
        assert not dialog.isVisible()
    finally:
        dialog.close()


@pytest.mark.parametrize("error", ["", "设备断开，请重新连接。", "底层诊断 " * 200])
def test_plain_runtime_error_has_no_details_entry(ui_qapp, error):
    dialog = recording_error_dialog(None, error)
    try:
        assert dialog.detailedText() == ""
        assert [button.text() for button in dialog.buttons()] == ["确定"]
        assert len(dialog.informativeText()) <= 240
        assert "详情" not in dialog.informativeText()
    finally:
        dialog.close()


def test_long_names_wrap_inside_dialog(dialog_app):
    ui_qapp = dialog_app
    message = "硬件输入不可用（输入通道 3）。\n请检查连接，或在产品配置中重选通道并保存。\n位置：" + "长工位名称" * 12 + " / CH1"
    dialog = recording_error_dialog(None, WorkbenchRecordingRequestError("diagnostic", user_message=message))
    dialog.show()
    ui_qapp.processEvents()
    try:
        label = next(label for label in dialog.findChildren(QLabel) if label.text() == message)
        assert label.wordWrap()
        assert label.width() <= 520
        assert label.height() >= label.heightForWidth(label.width())
        assert dialog.width() <= ui_qapp.primaryScreen().availableGeometry().width()
    finally:
        dialog.close()


def test_mapping_guidance_fits_each_sentence_with_workbench_style(dialog_app):
    from consts.ui_style_const import UI_FONT_FAMILY_NAME, main_window_base_style

    parent = QWidget()
    parent.setStyleSheet(main_window_base_style)
    message = "产品测试配置中的通道映射与当前硬件选择不匹配。\n请重新选择通道并保存。"
    dialog = recording_error_dialog(parent, WorkbenchRecordingRequestError("diagnostic", user_message=message))
    dialog.setAttribute(Qt.WA_DontShowOnScreen)
    dialog.show()
    dialog_app.processEvents()
    try:
        label = dialog.findChild(QLabel, "qt_msgbox_informativelabel")
        reference = QMessageBox(QMessageBox.Warning, "工作台产品配置", "请检查配置。", QMessageBox.Ok, parent)
        reference.ensurePolished()
        widgets = [
            dialog.findChild(QLabel, "qt_msgbox_label"), label, dialog.button(QMessageBox.Ok),
            reference.findChild(QLabel, "qt_msgbox_label"), reference.button(QMessageBox.Ok),
        ]
        for widget in widgets:
            widget.ensurePolished()
            font = widget.font()
            assert (font.family(), font.pixelSize(), font.bold()) == (UI_FONT_FAMILY_NAME, 16, False)
        assert max(label.fontMetrics().horizontalAdvance(line) for line in message.splitlines()) <= label.contentsRect().width()
    finally:
        dialog.close()
        parent.close()
