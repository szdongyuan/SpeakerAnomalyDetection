"""Batch inference on unlabeled audio files selected in the AI window."""

import csv
from pathlib import Path

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QColor, QStandardItem, QStandardItemModel
from PyQt5.QtWidgets import QDialog, QFileDialog, QHeaderView, QHBoxLayout, QVBoxLayout

from base.language_manager import translate
from base.load_audio import load_audio_preserve_rate
from base.onnx_audio import OnnxAudioPredictor
from ui.custom_ui_widget.widgets import Label, MessageBox, PushButton, TableView
from ui.industrial_theme import EDITOR, size_editor, title_bar


class InferenceWorker(QThread):
    result = pyqtSignal(str, str, object, str)
    failed = pyqtSignal(str)

    def __init__(self, paths, files, parent):
        super().__init__(parent)
        self.paths = paths
        self.files = files

    def run(self):
        try:
            model = OnnxAudioPredictor(*self.paths)
        except Exception as exc:
            self.failed.emit(str(exc))
            return
        for path in self.files:
            if self.isInterruptionRequested():
                break
            try:
                signal, rate = load_audio_preserve_rate(path)
                labels, scores = model.predict([signal], [rate])
                self.result.emit(path, "OK" if labels[0] else "NG", float(scores[0]), "")
            except Exception as exc:
                self.result.emit(path, "", None, str(exc))


class OnnxResultsDialog(QDialog):
    def __init__(self, model_name, paths, files, parent=None):
        super().__init__(parent)
        self.model_name = model_name
        self.worker = InferenceWorker(paths, files, self)
        self.worker.result.connect(self.add_result)
        self.worker.failed.connect(self.show_error)
        self.worker.finished.connect(self.finished_inference)
        self.rows = []
        self.counts = {"OK": 0, "NG": 0, "": 0}
        self.setWindowTitle(translate("ONNX 音频推理"))
        self.setStyleSheet(EDITOR)
        self.setMinimumSize(620, 320)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(12)
        title_bar(self, maximize=True)

        model = Label(translate("模型名称:") + " " + model_name)
        model.setWordWrap(True)
        layout.addWidget(model)
        self.table = TableView()
        self.results = QStandardItemModel(self.table)
        self.headers = [translate("文件名称"), translate("结果"), "OK", "NG", translate("错误")]
        self.results.setHorizontalHeaderLabels(self.headers)
        self.table.setModel(self.results)
        self.table.setEditTriggers(TableView.NoEditTriggers)
        self.table.setSelectionBehavior(TableView.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().setDefaultSectionSize(38)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table.setColumnHidden(4, True)
        layout.addWidget(self.table, 1)

        bar = QHBoxLayout()
        self.status = Label()
        self.update_counts()
        bar.addWidget(self.status, 1)
        self.export_btn = PushButton(translate("导出CSV"))
        self.export_btn.setProperty("primary", True)
        self.export_btn.setEnabled(False)
        self.export_btn.clicked.connect(self.export_csv)
        bar.addWidget(self.export_btn)
        self.stop_btn = PushButton(translate("停止"))
        self.stop_btn.clicked.connect(self.reject)
        bar.addWidget(self.stop_btn)
        layout.addLayout(bar)
        size_editor(self, 920, 520)

    def add_result(self, path, label, score, error):
        ok, ng = ("", "") if score is None else (f"{score:.2%}", f"{1 - score:.2%}")
        result = label or translate("失败")
        self.rows.append([path, result, ok, ng, error])
        items = [QStandardItem(value) for value in (Path(path).name, result, ok, ng, error)]
        items[0].setToolTip(path)
        for item in items[1:4]:
            item.setTextAlignment(Qt.AlignCenter)
        items[1].setForeground(QColor("#087859" if label == "OK" else "#bf3042"))
        if error:
            self.table.setColumnHidden(4, False)
            items[4].setToolTip(error)
        self.results.appendRow(items)
        self.counts[label] += 1
        self.update_counts()

    def update_counts(self):
        self.status.setText(f"{len(self.rows)} / {len(self.worker.files)}     "
                            f"OK  {self.counts['OK']}     NG  {self.counts['NG']}     "
                            f"{translate('失败')}  {self.counts['']}")

    def show_error(self, message):
        MessageBox.warning(self, translate("警告"), translate("AI 推理失败：{0}").format(message))

    def finished_inference(self):
        self.export_btn.setEnabled(bool(self.rows))
        self.stop_btn.setText(translate("关闭"))
        self.stop_btn.setEnabled(True)

    def reject(self):
        if self.worker.isRunning():
            self.worker.requestInterruption()
            self.stop_btn.setEnabled(False)
            return
        super().reject()

    def export_csv(self):
        filename, _ = QFileDialog.getSaveFileName(self, translate("导出CSV"), f"{self.model_name}.csv", "CSV (*.csv)")
        if not filename:
            return
        try:
            with open(filename, "w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([translate("模型名称"), *self.headers])
                for row in self.rows:
                    writer.writerow([self.model_name, *row])
        except OSError as exc:
            MessageBox.warning(self, translate("保存失败"), translate("导出CSV失败：{0}").format(exc))
