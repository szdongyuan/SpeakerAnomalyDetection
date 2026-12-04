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
    dialog.button(QMessageBox.Ok).setText("知道了")
    dialog.setStyleSheet(
        "QLabel { font-family: 'Microsoft YaHei UI'; font-size: 14px; }"
        "QLabel#qt_msgbox_label { font-size: 16px; font-weight: bold; }"
    )
    for label in dialog.findChildren(QLabel):
        label.setWordWrap(True)
        label.setMaximumWidth(520)
    for button in dialog.buttons():
        button.setStyleSheet("font-family: 'Microsoft YaHei UI'; font-size: 14px; min-height: 28px;")
    return dialog
