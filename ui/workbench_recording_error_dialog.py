"""Operator-facing recording guidance; technical diagnostics stay in the log."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QLabel, QMessageBox

from base.workbench_recording_request import WorkbenchRecordingRequestError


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
    width_limit = min(520, dialog.screen().availableGeometry().width() * 3 // 4)
    body.setMinimumWidth(min(line_width + 2, width_limit))
    body.setMaximumWidth(width_limit)
    body.setWordWrap(True)
    return dialog
