"""Choose which existing files to export for the selected recordings."""

from PyQt5.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from ui.i18n import tr
from ui.config_dialog_base import ConfigDialogBase
from ui.dialog_enter_policy import install_dialog_enter_policy


class ArchiveAudioPackageDialog(ConfigDialogBase):
    def __init__(self, file_counts, recording_count, parent=None, *, missing_wav_count=0):
        super().__init__(parent)
        self.setWindowTitle(tr('选择打包内容'))
        self.resize(460, 280)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(12)
        summary = tr('已选{value0}条录音').format(value0=recording_count)
        if missing_wav_count:
            summary += tr('，{value0}个 WAV 未找到').format(value0=missing_wav_count)
        summary_label = QLabel(summary)
        summary_label.setWordWrap(True)
        layout.addWidget(summary_label)
        self.checkboxes = {}
        for kind, label, description in (
            ("wav", tr('录音 WAV'), tr('保存的原始录音文件')),
            ("raw_csv", tr('录音采样数据 CSV'), tr('对应“WAV＋CSV”保存的逐点采样值')),
            ("images", tr('分析图片'), tr('分析产生的图像')),
            ("analysis_csv", tr('分析结果数据 CSV'), tr('分析产生的数值或曲线，例如声压级、频谱')),
        ):
            count = file_counts[kind]
            checkbox = QCheckBox(tr('{value0}（{value1}个）').format(value0=label, value1=count))
            checkbox.setEnabled(count > 0)
            checkbox.setChecked(kind == "wav" and count > 0)
            checkbox.setToolTip(description)
            self.checkboxes[kind] = checkbox
            layout.addWidget(checkbox)
        layout.addStretch()
        layout.addWidget(QLabel(tr('附带完整音频数据库')))
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.cancel_button = QPushButton(tr('取消'))
        self.continue_button = QPushButton(tr('继续'))
        self.continue_button.setDefault(True)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.continue_button)
        layout.addLayout(buttons)
        self.cancel_button.clicked.connect(self.reject)
        self.continue_button.clicked.connect(self.accept)
        for checkbox in self.checkboxes.values():
            checkbox.toggled.connect(self._update_continue_button)
        self._update_continue_button()
        install_dialog_enter_policy(self, self.continue_button)

    def selected_kinds(self):
        return {kind for kind, checkbox in self.checkboxes.items() if checkbox.isChecked()}

    def _update_continue_button(self):
        self.continue_button.setEnabled(bool(self.selected_kinds()))
