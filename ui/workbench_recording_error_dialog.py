"""Operator-facing recording guidance; technical diagnostics stay in the log."""

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import (
    QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QStyle, QTextEdit, QVBoxLayout,
)

from ui.i18n import tr
from base.workbench_recording_request import WorkbenchRecordingRequestError
from consts import ui_style_const


def _message_width_limit(dialog):
    return min(520, dialog.screen().availableGeometry().width() * 3 // 4)


def confirm_plot_warning(parent, message):
    return _confirm_start_warning(
        parent, tr("绘图配置提示"), message, tr("继续测试将跳过以上图表的绘制，不影响各工况的分析和判定。"),
    )


def confirm_vibration_warning(parent, message):
    return _confirm_start_warning(
        parent, tr("振动灵敏度未配置"), message,
        tr("以上通道无加速度波形和 RMS 结果，是否继续录音？"),
    )


def _confirm_start_warning(parent, title, message, guidance):
    dialog = QDialog(parent)
    dialog.setWindowTitle(title)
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
    explanation = QLabel(guidance, dialog)
    explanation.setWordWrap(True)
    layout.addWidget(explanation)
    actions = QHBoxLayout()
    actions.addStretch()
    cancel = QPushButton(tr("取消测试"))
    proceed = QPushButton(tr("继续测试"))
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


class RecordingMoveNotice(QDialog):
    """Keep simultaneous archive failures in one non-modal workbench warning."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("recordingMoveNotice")
        self.setWindowTitle(tr("录音归档提示"))
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        icon = QLabel(self)
        size = self.style().pixelMetric(QStyle.PM_MessageBoxIconSize)
        icon.setPixmap(self.style().standardIcon(QStyle.SP_MessageBoxWarning).pixmap(size))
        heading = QLabel(tr("录音归档失败"), self)
        self.details = QTextEdit(self)
        self.details.setReadOnly(True)
        self.details.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.details.document().setDocumentMargin(0)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok, self)
        confirm = buttons.button(QDialogButtonBox.Ok)
        confirm.setText(tr("确定"))
        confirm.setDefault(True)
        buttons.accepted.connect(self.accept)

        layout = QGridLayout(self)
        layout.setHorizontalSpacing(14)
        layout.setVerticalSpacing(10)
        layout.addWidget(icon, 0, 0, 2, 1, Qt.AlignTop)
        layout.addWidget(heading, 0, 1)
        layout.addWidget(self.details, 1, 1)
        layout.addWidget(buttons, 2, 0, 1, 2)

    def append_failure(self, message):
        self.ensurePolished()
        document = self.details.document()
        cursor = QTextCursor(document)
        cursor.movePosition(QTextCursor.End)
        if not document.isEmpty():
            cursor.insertText("\n\n")
        cursor.insertText(message)

        # Fit short notices to the text. A long batch scrolls within the same window.
        metrics = self.details.fontMetrics()
        width = max((metrics.horizontalAdvance(line) for line in message.splitlines()), default=0)
        width = min(_message_width_limit(self), max(self.details.minimumWidth(), width + 4))
        self.details.setFixedWidth(width)
        document.setTextWidth(width)
        height_limit = self.screen().availableGeometry().height() // 2
        height = int(document.size().height()) + 4
        if height > height_limit:
            document.setTextWidth(width - self.details.verticalScrollBar().sizeHint().width())
        self.details.setFixedHeight(min(height, height_limit))
        self.adjustSize()
        self.details.setTextCursor(cursor)


def recording_error_dialog(parent, error):
    if isinstance(error, WorkbenchRecordingRequestError):
        return workbench_warning_dialog(parent, tr("工作台录制"), tr("无法开始录制"), error.user_message)
    message = str(error) if len(str(error)) <= 240 else tr("录制发生错误，请检查录制设备及设置后重试。")
    return workbench_warning_dialog(parent, tr("工作台录制"), tr("录制未完成"), message)


def workbench_warning_dialog(parent, title, summary, message):
    dialog = QMessageBox(parent)
    dialog.setWindowTitle(title)
    dialog.setIcon(QMessageBox.Warning)
    dialog.setTextFormat(Qt.PlainText)
    dialog.setTextInteractionFlags(Qt.TextSelectableByMouse)
    dialog.setText(summary)
    dialog.setInformativeText(message)
    dialog.setStandardButtons(QMessageBox.Ok)
    confirm = dialog.button(QMessageBox.Ok)
    confirm.setText(tr("确定"))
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
