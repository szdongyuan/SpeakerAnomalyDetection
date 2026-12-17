"""Explicit confirmation of a complete recording deletion."""

from PyQt5.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ui.i18n import tr
from ui.config_dialog_base import ConfigDialogBase
from ui.dialog_enter_policy import install_dialog_enter_policy


class ArchiveAudioDeleteDialog(ConfigDialogBase):
    def __init__(self, file_counts, recording_count, parent=None):
        super().__init__(parent)
        missing_files = not any(file_counts.values())
        self.setWindowTitle(tr('从列表移除') if missing_files else tr('确认删除录音'))
        width, height = (470, 145) if missing_files else (510, 330)
        self.resize(width, height)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(14)
        if missing_files:
            text = (
                tr('找不到这个音频文件，是否从列表中移除？') if recording_count == 1
                else tr('找不到所选的 {value0} 个音频文件，是否从列表中移除？').format(value0=recording_count)
            )
        else:
            text = tr('将删除所选 {value0} 条录音及其配套文件：').format(value0=recording_count)
        title = QLabel(text)
        title.setWordWrap(True)
        layout.addWidget(title)
        if not missing_files:
            for kind, label in (
                ("wav", tr('录音 WAV')),
                ("raw_csv", tr('录音采样数据（CSV）')),
                ("images", tr('分析图片')),
                ("analysis_csv", tr('分析结果数据（CSV）')),
            ):
                layout.addWidget(QLabel(tr('{value0}：{value1} 个文件').format(value0=label, value1=file_counts[kind])))
            layout.addWidget(QLabel(tr('同时移除 {value0} 条对应数据库记录。').format(value0=recording_count)))
            warning = QLabel(tr('此操作不可恢复。'))
            font = warning.font()
            font.setBold(True)
            warning.setFont(font)
            layout.addWidget(warning)
        layout.addStretch()
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.cancel_button = QPushButton(tr('取消'))
        self.delete_button = QPushButton(tr('从列表移除') if missing_files else tr('确认删除'))
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.delete_button)
        layout.addLayout(buttons)
        self.cancel_button.clicked.connect(self.reject)
        self.delete_button.clicked.connect(self.accept)
        install_dialog_enter_policy(self, self.delete_button)
