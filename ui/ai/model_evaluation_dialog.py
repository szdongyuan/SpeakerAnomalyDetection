"""Offline evaluation UI; numerical execution belongs to the spawned worker."""

from pathlib import Path
from uuid import uuid4
import copy

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QHBoxLayout, QLabel, QVBoxLayout, QWidget, QFileDialog,
                            QMessageBox, QTableWidgetItem, QAbstractItemView, QProgressBar, QHeaderView, QAction, QMenu)

from ui.ai import tr
from ui.appearance.typography import english_ui
from base.ai.model_catalog import ModelRecord
from ui.ai.model_dialog_base import AiModelDialogBase, model_button, model_table
from ui.ai.job_controller import AiJobController
from ui.ai.result_presentation import ResultLabelDelegate, color_result, report_summary, score_text


def _sample_key(sample):
    channel = None if sample["channel_policy"] == "mixdown" else sample["channel"]
    return sample["path"], channel, sample["start"], sample["end"]


class AiModelEvaluationDialog(AiModelDialogBase):
    def __init__(self, record: ModelRecord, parent=None, *, service=None):
        super().__init__(tr('模型评估'), parent)
        self.record = record
        self.service = service
        self.samples = []
        self._closing = False
        self.job = AiJobController(service, self) if service else None
        if self.job:
            self.job.progress.connect(self._progress)
            self.job.completed.connect(self._completed)
        self.resize(1040, 740)
        self.setMinimumSize(820, 600)
        heading = self.add_heading(tr('模型评估'), tr('选择样本，验证模型输出与人工标注的一致性'))
        self.model_label = QLabel(record.model_name, self)
        self.model_label.setObjectName("aiModelMuted")
        self.model_label.setTextFormat(Qt.PlainText)
        self.model_label.setWordWrap(True)
        self.model_label.setMaximumWidth(340)
        self.model_label.setMaximumHeight(46)
        self.model_label.setToolTip(record.model_name)
        heading.addWidget(self.model_label)
        content = QWidget(self)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(20, 18, 20, 16)
        layout.setSpacing(12)

        summary = QWidget(content)
        summary.setObjectName("aiSummary")
        summary.setAttribute(Qt.WA_StyledBackground, True)
        metrics = QHBoxLayout(summary)
        metrics.setContentsMargins(18, 14, 18, 14)
        metrics.setSpacing(24)
        self.metric_labels = {}
        for key, title in (
            ("miss", tr('异常漏检率')),
            ("false_alarm", tr('正常误报率')),
            ("accuracy", tr('总体准确率')),
        ):
            column = QVBoxLayout()
            column.setSpacing(4)
            name_label = QLabel(title, summary)
            name_label.setObjectName("aiModelMuted")
            value = QLabel("—", summary)
            value.setObjectName("aiModelMetric")
            value.setAccessibleName(title)
            self.metric_labels[key] = value
            column.addWidget(name_label)
            column.addWidget(value)
            metrics.addLayout(column, 1)
        layout.addWidget(summary)

        sample_heading = QHBoxLayout()
        title = QLabel(tr('评估样本与结果'), content)
        title.setObjectName("aiSectionTitle")
        sample_heading.addWidget(title)
        self.sample_count_label = QLabel(tr('已选 0 条音频'), content)
        self.sample_count_label.setObjectName("aiModelMuted")
        sample_heading.addWidget(self.sample_count_label)
        sample_heading.addStretch()
        self.counts_label = QLabel(tr('正常 0 条    异常 0 条    未标注 0 条'), content)
        self.counts_label.setObjectName("aiModelMuted")
        sample_heading.addWidget(self.counts_label)
        layout.addLayout(sample_heading)

        samples = QHBoxLayout()
        self.select_audio_button = model_button(tr('添加音频'), content)
        self.select_audio_button.clicked.connect(self.select_files)
        self.folder_button = model_button(tr('从文件夹添加'), content)
        self.folder_button.clicked.connect(self.select_folders)
        self.library_button = model_button(tr('从音频库选择'), content)
        self.library_button.clicked.connect(self.select_library)
        self.edit_button = model_button(tr('通道与标签'), content)
        self.edit_button.setToolTip(tr('选择一条或多条音频，修改评估通道和人工标签'))
        self.edit_button.clicked.connect(self.edit_samples)
        self.clear_button = model_button(tr('清空'), content)
        self.clear_button.clicked.connect(self.clear_samples)
        for button in (self.select_audio_button, self.folder_button, self.library_button, self.edit_button, self.clear_button):
            samples.addWidget(button)
        samples.addStretch()
        layout.addLayout(samples)
        self.result_table = model_table([tr('音频'), tr('评估通道'), tr('人工标注'), tr('模型判断'), tr('模型分数'), tr('结果')], content)
        for column in (2, 3, 5):
            self.result_table.setItemDelegateForColumn(column, ResultLabelDelegate(self.result_table))
        header = self.result_table.horizontalHeader()
        if english_ui():
            header.ensurePolished()
        for column, width in ((1, 112), (2, 90), (3, 90), (4, 120), (5, 90)):
            header.setSectionResizeMode(column, QHeaderView.Interactive)
            if english_ui():
                width = max(width, header.sectionSizeHint(column) + 6)
            self.result_table.setColumnWidth(column, width)
            self.result_table.horizontalHeaderItem(column).setTextAlignment(Qt.AlignCenter)
        self.result_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.result_table.setMinimumHeight(150)
        self.edit_action = QAction(tr('通道与标签…'), self.result_table)
        self.edit_action.triggered.connect(self.edit_samples)
        self.result_table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.result_table.customContextMenuRequested.connect(self._show_sample_menu)
        self.result_table.itemSelectionChanged.connect(self._sample_selection_changed)
        layout.addWidget(self.result_table, 1)
        self.empty_label = QLabel(tr('添加 WAV 或从音频库选择样本。人工标签需另行确认，未标注样本只进行推理。'), content)
        self.empty_label.setObjectName("aiModelMuted")
        self.empty_label.setWordWrap(True)
        layout.addWidget(self.empty_label)

        self.status_label = QLabel(tr('尚未开始评估'), content)
        self.status_label.setObjectName("aiModelMuted")
        self.status_label.setTextFormat(Qt.PlainText)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        self.progress_bar = QProgressBar(content)
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.hide()
        layout.addWidget(self.progress_bar)
        self.root_layout.addWidget(content, 1)
        footer = self.add_footer()
        footer.addStretch()
        close_button = model_button(tr('关闭'), self)
        close_button.clicked.connect(self.reject)
        footer.addWidget(close_button)
        self.cancel_button = model_button(tr('取消评估'), self)
        self.cancel_button.clicked.connect(lambda: self.job.cancel() if self.job else None)
        footer.addWidget(self.cancel_button)
        self.start_button = model_button(tr('开始评估'), self, primary=True)
        self.start_button.clicked.connect(self.start_evaluation)
        footer.addWidget(self.start_button)
        self._set_busy(False)

    def _sample_selection_changed(self):
        busy = bool(self.job and self.job.busy)
        enabled = self.service is not None and not busy and self.result_table.selectionModel().hasSelection()
        self.edit_action.setEnabled(enabled)
        self.edit_button.setEnabled(enabled)

    def _show_sample_menu(self, position):
        index = self.result_table.indexAt(position)
        if not index.isValid() or self.service is None or (self.job and self.job.busy):
            return
        if not self.result_table.selectionModel().isSelected(index):
            self.result_table.selectRow(index.row())
        menu = QMenu(self.result_table)
        menu.addAction(self.edit_action)
        menu.exec(self.result_table.viewport().mapToGlobal(position))

    def select_files(self):
        paths, _ = QFileDialog.getOpenFileNames(self, tr('选择评估 WAV'), "", "WAV (*.wav)")
        self.add_paths(paths, "local_file")

    def select_library(self):
        from ui.ai.sample_dialog import AiLibrarySelection
        dialog = AiLibrarySelection()
        try:
            if dialog.exec() == dialog.Accepted:
                paths = [str((self.service.model_root / row[1]).resolve()) for row in dialog.select_wave_data.values()]
                self.add_paths(paths, "audio_library")
        finally:
            dialog.deleteLater()

    def select_folders(self):
        from ui.ai.folder_import_dialog import AiFolderImportDialog
        dialog = AiFolderImportDialog(self, mixdown=self.record.channel_policy == 'mixdown')
        try:
            if dialog.exec() == dialog.Accepted:
                candidates = [dict(dialog.channel.selection(path), path=path, label=label,
                                   start=0, end=0, label_source='human_confirmed', source='labeled_folder')
                              for path, label in dialog.entries]
                self._append_samples(candidates)
        finally:
            dialog.deleteLater()

    def add_paths(self, paths, source):
        if not paths:
            return
        from ui.ai.sample_dialog import AiSampleSettings
        dialog = AiSampleSettings(self, mixdown=self.record.channel_policy == "mixdown", paths=paths)
        try:
            if dialog.exec() != dialog.Accepted:
                return
            candidates = [dict(dialog.values(path), path=path, source=source, start=0, end=0) for path in paths]
        finally:
            dialog.deleteLater()
        self._append_samples(candidates)

    def _append_samples(self, candidates):
        existing = {_sample_key(s): s for s in self.samples}
        added = []
        for candidate in candidates:
            sample = dict(candidate, path=str(Path(candidate['path']).resolve()), sample_id=uuid4().hex)
            sample.setdefault("channel_policy", self.record.channel_policy)
            key = _sample_key(sample)
            if key in existing:
                if existing[key]['label'] != sample['label']:
                    QMessageBox.warning(self, tr('样本标签冲突'),
                                        tr('同一音频的该通道已有不同标签，请先在“通道与标签”中确认。') + '\n' + sample['path'])
                    return
                continue
            existing[key] = sample
            added.append(sample)
        if added:
            self.samples.extend(added)
            self._reset_results()
        self.status_label.setText(tr('已添加 {added} 条，跳过重复样本 {skipped} 条。').format(
            added=len(added), skipped=len(candidates) - len(added)))

    def edit_samples(self):
        if self.job and self.job.busy:
            return
        rows = sorted({index.row() for index in self.result_table.selectedIndexes()})
        if not rows:
            return
        from ui.ai.sample_dialog import AiSampleSettings
        dialog = AiSampleSettings(self, self.samples[rows[0]] if len(rows) == 1 else None,
                                  paths=[self.samples[row]["path"] for row in rows],
                                  batch=len(rows) > 1, mixdown=self.record.channel_policy == "mixdown")
        try:
            if dialog.exec() != dialog.Accepted:
                return
            candidate = self.samples.copy()
            for row in rows:
                sample = self.samples[row]
                candidate[row] = {**sample, **dialog.values(sample["path"])}
        finally:
            dialog.deleteLater()
        if candidate == self.samples:
            return
        identities = [_sample_key(s) for s in candidate]
        if len(set(identities)) != len(identities):
            QMessageBox.warning(self, tr('样本设置无效'), tr('修改后存在重复样本'))
            return
        self.samples = candidate
        self._reset_results()

    def clear_samples(self):
        self.samples = []
        self._reset_results()

    def _reset_results(self):
        for value in self.metric_labels.values():
            value.setText("—")
        self.result_table.setRowCount(len(self.samples))
        count = len(self.samples)
        self.sample_count_label.setText(tr('已选 1 条音频') if count == 1 else tr('已选 {value0} 条音频').format(value0=count))
        ok = sum(s["label"] == "OK" for s in self.samples)
        ng = sum(s["label"] == "NG" for s in self.samples)
        self.counts_label.setText(tr('正常 {value0} 条    异常 {value1} 条    未标注 {value2} 条').format(value0=ok, value1=ng, value2=len(self.samples) - ok - ng))
        for row, sample in enumerate(self.samples):
            policy = sample.setdefault("channel_policy", self.record.channel_policy)
            channel = tr('混合全部通道') if policy == "mixdown" else f"CH{sample['channel'] + 1}"
            tooltip = f"{sample['path']}\n{channel}"
            values = [Path(sample['path']).name, channel, sample["label"] or tr('未标注'), "—", "—", "—"]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(tooltip)
                self.result_table.setItem(row, column, item)
                if column:
                    item.setTextAlignment(Qt.AlignCenter)
            color_result(self.result_table.item(row, 2), sample['label'])
            self.result_table.setRowHeight(row, 44)
        self.progress_bar.setRange(0, max(1, len(self.samples)))
        self.progress_bar.setValue(0)
        self.progress_bar.hide()
        self.empty_label.setVisible(not self.samples)
        self.status_label.setText(tr('样本已准备，确认通道和人工标签后开始评估。') if self.samples else tr('尚未开始评估'))
        self._set_busy(False)

    def _set_busy(self, busy):
        enabled = self.service is not None and not busy
        for button in (self.select_audio_button, self.folder_button, self.library_button, self.clear_button):
            button.setEnabled(enabled)
        self.start_button.setEnabled(enabled and bool(self.samples))
        self.cancel_button.setEnabled(busy)
        self.cancel_button.setVisible(busy)
        self.clear_button.setEnabled(enabled and bool(self.samples))
        self._sample_selection_changed()

    def start_evaluation(self):
        if not self.job or not self.samples or self.job.busy:
            return
        self._reset_results()
        try:
            self.job.start("evaluate", {"model_id": self.record.model_id, "samples": copy.deepcopy(self.samples)})
            self._set_busy(True)
            self.progress_bar.show()
            self.status_label.setText(tr('正在加载模型并执行评估…'))
        except (OSError, RuntimeError) as error:
            self.status_label.setText(str(error))

    def _progress(self, result):
        if not isinstance(result, dict):
            return
        row = next((i for i, sample in enumerate(self.samples) if sample["sample_id"] == result["sample"]["sample_id"]), None)
        if row is None:
            return
        prediction = result["prediction"]
        judgement = self.result_table.item(row, 3)
        judgement.setText(prediction["label"] if prediction else tr('执行失败'))
        color_result(judgement, prediction['label'] if prediction else None)
        if prediction:
            truth = result["sample"]["label"]
            outcome = tr('未标注') if truth is None else (tr('正确') if truth == prediction["label"] else tr('误判'))
            self.result_table.item(row, 4).setText(score_text(prediction))
            tooltip = tr('原始分数：{score}\n类型：{kind}\n显示精度不影响阈值判定。').format(
                score=repr(prediction['score']), kind=prediction['score_kind'])
            if 'threshold' in prediction:
                tooltip += tr('\n阈值：{threshold}；比较：{comparison}').format(
                    threshold=prediction['threshold'], comparison=prediction.get('comparison', ''))
            self.result_table.item(row, 4).setToolTip(tooltip)
            self.result_table.item(row, 5).setText(outcome)
            color_result(self.result_table.item(row, 5), None if truth is None else
                         ('OK' if truth == prediction['label'] else 'NG'))
        else:
            self.result_table.item(row, 4).setText('—')
            self.result_table.item(row, 5).setText(tr('失败'))
            color_result(self.result_table.item(row, 5), 'NG')
            self.result_table.item(row, 5).setToolTip(result['error']['message'])
            judgement.setToolTip(result['error']['message'])
        processed = self.progress_bar.value() + 1
        self.progress_bar.setValue(processed)
        self.status_label.setText(tr('已处理 {value0} / {value1}').format(value0=processed, value1=len(self.samples)))

    def _show_report(self, report):
        metrics = report["metrics"]
        for key, label in self.metric_labels.items():
            label.setText("—" if metrics[key] is None else f"{metrics[key]:.2%}")
        self.status_label.setText(report_summary(report))

    def _completed(self, kind, value):
        self._set_busy(False)
        self.progress_bar.hide()
        if kind == "finished":
            self._show_report(value)
        else:
            self.status_label.setText(value["message"] if kind == "failed" else tr('评估已取消'))
        if self._closing:
            super().reject()

    def reject(self):
        if self.job and self.job.busy:
            self._closing = True
            self.job.cancel()
            self.status_label.setText(tr('正在停止评估并释放资源…'))
        else:
            super().reject()

    def closeEvent(self, event):
        if self.job and self.job.busy:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)
