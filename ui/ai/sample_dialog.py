"""AI sample selection adapters over the existing audio library widgets."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import soundfile as sf
from PyQt5.QtCore import QTimer, pyqtSignal
from PyQt5.QtWidgets import QComboBox, QFormLayout, QWidget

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


def _scan_channels(load_entries, cancelled):
    entries = load_entries()
    counts = Counter()
    mono_paths = set()
    for path, _ in entries:
        if cancelled.is_set():
            break
        try:
            channels = sf.info(path).channels
            counts[channels] += 1
            if channels == 1:
                mono_paths.add(path)
        except (OSError, RuntimeError):
            # Unreadable files still get individual diagnostics during evaluation.
            counts[0] += 1
    return entries, counts, mono_paths


class EvaluationChannelBox(QComboBox):
    ready = pyqtSignal(bool)

    def __init__(self, parent, *, mixdown, batch=False, initial=None):
        super().__init__(parent)
        self._mixdown = mixdown
        self._batch = batch
        self._initial = initial
        self._cancelled = Event()
        self._poll = QTimer(self)
        self._poll.timeout.connect(self._finish_scan)
        self.window().finished.connect(self.stop_scan)
        self.currentIndexChanged.connect(lambda index: self.ready.emit(self.isEnabled() and index >= 0))
        self.setMaxVisibleItems(12)
        self.reset_scan()

    def stop_scan(self):
        self._poll.stop()
        self._cancelled.set()

    def reset_scan(self, message=None):
        self.stop_scan()
        self.entries = []
        self._mono_paths = set()
        self.setEnabled(False)
        self.clear()
        self.setPlaceholderText(message or tr('请先选择文件夹'))
        self.setToolTip(self.placeholderText())
        self.ready.emit(False)

    def scan(self, load_entries):
        self.reset_scan(tr('正在读取音频通道…'))
        self._cancelled = Event()
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='wav-channels')
        self._future = executor.submit(_scan_channels, load_entries, self._cancelled)
        executor.shutdown(wait=False)
        self._poll.start(30)

    def _finish_scan(self):
        if not self._future.done():
            return
        self._poll.stop()
        try:
            entries, counts, mono_paths = self._future.result()
        except (ValueError, OSError) as error:
            self.reset_scan(str(error))
            return
        maximum = max(counts, default=0)
        if not maximum:
            self.reset_scan(tr('无法读取 WAV 通道，请检查音频文件'))
            return
        self.entries = entries
        self._mono_paths = mono_paths
        self.setToolTip('')
        self.setPlaceholderText('')
        if self._batch:
            self.addItem(tr('保留各自通道'), 'keep')
        if self._mixdown and maximum > 1:
            self.addItem(tr('混合全部通道'), 'mixdown')
        available = len(entries)
        for index in range(maximum):
            available -= counts[index]
            title = f"CH{index + 1}"
            if available < len(entries):
                title += tr('（{n}/{total} 条可用）').format(n=available, total=len(entries))
            self.addItem(title, index)
        self.setCurrentIndex(0 if self._initial is None else self.findData(self._initial))
        if self.currentIndex() < 0:
            self.setPlaceholderText(tr('CH{n} 不可用，请重选').format(n=self._initial + 1))
        self.setEnabled(True)
        self.ready.emit(self.currentIndex() >= 0)

    def selection(self, path=None):
        choice = self.currentData()
        if choice == 'keep':
            return {}
        if choice == 'mixdown':
            if path in self._mono_paths:
                return dict(channel_policy='selected', channel=0)
            return dict(channel_policy='mixdown', channel=0)
        return dict(channel_policy='selected', channel=choice)


class AiSampleSettings(AiModelDialogBase):
    def __init__(self, parent=None, initial=None, *, batch=False, mixdown=False, paths=()):
        super().__init__(tr('通道与标签'), parent)
        self.resize(480, 250)
        self.add_heading(tr('通道与标签'), tr('选择评估使用的 WAV 通道，并确认人工标签。'))
        panel = QWidget(self)
        layout = QFormLayout(panel)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(12)
        selected = None
        if initial and initial.get("channel_policy", "mixdown" if mixdown else "selected") == "selected":
            selected = initial["channel"]
        self.channel = EvaluationChannelBox(panel, mixdown=mixdown, batch=batch, initial=selected)
        self.label = QComboBox(panel)
        if batch:
            self.label.addItem(tr('保留各自标签'), "keep")
        self.label.addItem(tr('暂不确定（不计入准确率）'), None)
        self.label.addItem(tr('正常（OK）'), "OK")
        self.label.addItem(tr('异常（NG）'), "NG")
        layout.addRow(tr('评估通道'), self.channel)
        layout.addRow(tr('实际情况'), self.label)
        if initial:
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
        self.channel.ready.connect(confirm.setEnabled)
        self.channel.scan(lambda: [(path, None) for path in paths])

    def values(self, path=None):
        changes = self.channel.selection(path)
        label = self.label.currentData()
        if label != "keep":
            changes.update(label=label, label_source="human_confirmed" if label else "unlabeled")
        return changes
