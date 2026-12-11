"""Recording failures show operator guidance without internal diagnostics."""

import sys

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel, QMessageBox, QTextEdit, QWidget

from base.workbench_recording_request import WorkbenchRecordingRequestError
from ui.workbench_recording_error_dialog import recording_error_dialog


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
