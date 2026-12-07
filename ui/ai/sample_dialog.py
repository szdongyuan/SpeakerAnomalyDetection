"""AI sample selection adapters over the existing audio library widgets."""

from PyQt5.QtWidgets import QComboBox, QFormLayout, QSpinBox, QWidget

from ui.ai import tr
from base.log_manager import LogManager
from ui.archive_audio_data_dialog import ArchiveAudioDataDialog
from ui.ai.model_dialog_base import AiModelDialogBase, model_button
from ui.dialog_enter_policy import install_dialog_enter_policy


class AiLibrarySelection(ArchiveAudioDataDialog):
    def __init__(self):
        super().__init__(LogManager.set_log_handler("ai_samples"))
        self.setWindowTitle(tr('选择评估音频（标签需另行人工确认）'))
        self.package_btn.hide()
        self.delete_btn.hide()
        cancel = model_button(tr('取消'), self)
        confirm = model_button(tr('使用已选音频'), self)
        cancel.clicked.connect(self.reject)
        confirm.clicked.connect(self.accept)
        self.bottom_layout.addWidget(cancel)
        self.bottom_layout.addWidget(confirm)
        install_dialog_enter_policy(self, confirm)

    def accept(self):
        self._stop_playback_if_needed()
        super().accept()


class AiSampleSettings(AiModelDialogBase):
    def __init__(self, parent=None, initial=None, *, batch=False, mixdown=False):
        super().__init__(tr('修改标签'), parent)
        self.mixdown = mixdown
        self.resize(480, 250)
        self.add_heading(tr('修改标签'), tr('按音频的实际情况填写，用于核对模型是否判断正确。'))
        panel = QWidget(self)
        layout = QFormLayout(panel)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(12)
        self.channel = QSpinBox(panel)
        self.channel.setRange(0 if batch else 1, 256)
        self.channel.setVisible(not mixdown)
        self.label = QComboBox(panel)
        if batch:
            self.channel.setSpecialValueText(tr('保留各自通道'))
            self.label.addItem(tr('保留各自标签'), "keep")
        self.label.addItem(tr('暂不确定（不计入准确率）'), None)
        self.label.addItem(tr('正常（OK）'), "OK")
        self.label.addItem(tr('异常（NG）'), "NG")
        if not mixdown:
            layout.addRow(tr('WAV 通道（从 1 开始）'), self.channel)
        layout.addRow(tr('实际情况'), self.label)
        if initial:
            self.channel.setValue(initial["channel"] + 1)
            self.label.setCurrentIndex(self.label.findData(initial["label"]))
        self.root_layout.addWidget(panel)
        footer = self.add_footer()
        footer.addStretch()
        confirm = model_button(tr('确定'), self, primary=True)
        cancel = model_button(tr('取消'), self)
        confirm.clicked.connect(self.accept)
        cancel.clicked.connect(self.reject)
        footer.addWidget(confirm)
        footer.addWidget(cancel)
        install_dialog_enter_policy(self, confirm)

    def values(self):
        changes = {}
        if not self.mixdown and self.channel.value():
            changes["channel"] = self.channel.value() - 1
        label = self.label.currentData()
        if label != "keep":
            changes.update(label=label, label_source="human_confirmed" if label else "unlabeled")
        return changes
