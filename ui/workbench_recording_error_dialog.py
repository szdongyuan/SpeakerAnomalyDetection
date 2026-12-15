"""Operator-facing recording guidance; technical diagnostics stay in the log."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog, QHBoxLayout, QLabel, QMessageBox, QPushButton, QTextEdit, QVBoxLayout

from base.workbench_recording_request import WorkbenchRecordingRequestError
from consts import ui_style_const


def _message_width_limit(dialog):
    return min(520, dialog.screen().availableGeometry().width() * 3 // 4)


def confirm_plot_warning(parent, message):
    dialog = QDialog(parent)
    dialog.setWindowTitle("绘图配置提示")
    dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
    dialog.setStyleSheet(
        ui_style_const.qdialog_style
        + f"QLabel, QPushButton, QTextEdit {{ font-family: {ui_style_const.UI_FONT_FAMILY}; "
          f"font-size: 16px; color: {ui_style_const.COLOR_TEXT}; }}"
          f"QTextEdit {{ border: 1px solid {ui_style_const.COLOR_BORDER}; border-radius: 4px; }}"
    )
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(20, 18, 20, 18)
    layout.setSpacing(14)
    details = QTextEdit(dialog)
    details.setReadOnly(True)
    details.setPlainText(message)
    details.setFocusPolicy(Qt.NoFocus)
    details.ensurePolished()
    width = _message_width_limit(dialog)
    details.setMinimumWidth(width)
    details.document().setDocumentMargin(10)
    details.document().setTextWidth(width - 4)
    height = int(details.document().size().height()) + 6
    details.setFixedHeight(min(height, dialog.screen().availableGeometry().height() // 2))
    layout.addWidget(details)
    explanation = QLabel("继续测试将跳过以上图表的绘制，不影响各工况的分析和判定。", dialog)
    explanation.setWordWrap(True)
    layout.addWidget(explanation)
    actions = QHBoxLayout()
    actions.addStretch()
    cancel = QPushButton("取消测试")
    proceed = QPushButton("继续测试")
    cancel.clicked.connect(dialog.reject)
    proceed.clicked.connect(dialog.accept)
    actions.addWidget(cancel)
    actions.addWidget(proceed)
    layout.addLayout(actions)
    cancel.setDefault(True)
    cancel.setFocus()
    dialog.adjustSize()
    try:
        return dialog.exec_() == QDialog.Accepted
    finally:
        dialog.deleteLater()


def recording_error_dialog(parent, error):
    dialog = QMessageBox(parent)
    dialog.setWindowTitle("工作台录制")
    dialog.setIcon(QMessageBox.Warning)
    dialog.setTextFormat(Qt.PlainText)
    dialog.setTextInteractionFlags(Qt.TextSelectableByMouse)
    dialog.setText("无法开始录制" if isinstance(error, WorkbenchRecordingRequestError) else "录制未完成")
    if isinstance(error, WorkbenchRecordingRequestError):
        dialog.setInformativeText(error.user_message)
    else:
        dialog.setInformativeText(str(error) if len(str(error)) <= 240 else "录制发生错误，请检查录制设备及设置后重试。")
    dialog.setStandardButtons(QMessageBox.Ok)
    confirm = dialog.button(QMessageBox.Ok)
    confirm.setText("确定")
    dialog.setDefaultButton(confirm)
    dialog.setEscapeButton(confirm)

    # Keep each authored line intact when it fits, using the workbench's font.
    body = dialog.findChild(QLabel, "qt_msgbox_informativelabel")
    if body is None:
        return dialog
    body.ensurePolished()
    metrics = body.fontMetrics()
    line_width = max((metrics.horizontalAdvance(line) for line in body.text().splitlines()), default=0)
    width_limit = _message_width_limit(dialog)
    body.setMinimumWidth(min(line_width + 2, width_limit))
    body.setMaximumWidth(width_limit)
    body.setWordWrap(True)
    return dialog
