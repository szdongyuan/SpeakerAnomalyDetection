"""Offline evaluation UI; numerical execution belongs to the spawned worker."""

from pathlib import Path
from uuid import uuid4
import copy

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (QHBoxLayout, QLabel, QVBoxLayout, QWidget, QFileDialog,
                            QMessageBox, QTableWidgetItem, QAbstractItemView, QProgressBar, QHeaderView, QAction, QMenu)

from ui.ai import tr
from base.ai.model_catalog import ModelRecord
from ui.ai.model_dialog_base import AiModelDialogBase, model_button, model_table
from ui.ai.job_controller import AiJobController
from ui.ai.result_presentation import ResultLabelDelegate, color_result, report_summary, score_text


class AiModelEvaluationDialog(AiModelDialogBase):
    def __init__(self, record: ModelRecord, parent=None, *, service=None):
        super().__init__(tr('模型评估'), parent)
        self.record = record
        self.service = service
        self.samples = []
        self.report = None
        self.results = []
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
        self.clear_button = model_button(tr('清空'), content)
        self.clear_button.clicked.connect(self.clear_samples)
        for button in (self.select_audio_button, self.folder_button, self.library_button, self.clear_button):
            samples.addWidget(button)
        samples.addStretch()
        layout.addLayout(samples)
        self.result_table = model_table([tr('音频'), tr('人工标注'), tr('模型判断'), tr('模型分数'), tr('结果')], content)
        for column in (1, 2, 4):
            self.result_table.setItemDelegateForColumn(column, ResultLabelDelegate(self.result_table))
        for column, width in ((1, 90), (2, 90), (3, 120), (4, 90)):
            self.result_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.Interactive)
            self.result_table.setColumnWidth(column, width)
            self.result_table.horizontalHeaderItem(column).setTextAlignment(Qt.AlignCenter)
        self.result_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.result_table.setMinimumHeight(150)
        self.edit_action = QAction(tr('修改标签…'), self.result_table)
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
        self.edit_action.setEnabled(self.service is not None and not busy and bool(self.result_table.selectedIndexes()))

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
                candidates = [dict(path=path, label=label, channel=dialog.channel.value() - 1,
                                   start=0, end=0, label_source='human_confirmed', source='labeled_folder')
                              for path, label in dialog.entries]
                self._append_samples(candidates)
        finally:
            dialog.deleteLater()

    def add_paths(self, paths, source):
        if not paths:
            return
        from ui.ai.sample_dialog import AiSampleSettings
        dialog = AiSampleSettings(self, mixdown=self.record.channel_policy == "mixdown")
        if dialog.exec() != dialog.Accepted:
            return
        settings = dialog.values()
        settings.setdefault("channel", 0)
        settings.update(start=0, end=0)
        self._append_samples([dict(settings, path=str(Path(path).resolve()), source=source) for path in paths])

    def _append_samples(self, candidates):
        def identity(sample):
            channel = 0 if self.record.channel_policy == 'mixdown' else sample['channel']
            return str(Path(sample['path']).resolve()), channel, sample['start'], sample['end']

        existing = {identity(s): s for s in self.samples}
        added = []
        for sample in candidates:
            key = identity(sample)
            if key in existing:
                if existing[key]['label'] != sample['label']:
                    QMessageBox.warning(self, tr('样本标签冲突'),
                                        tr('同一音频已存在不同标签，本次未添加。请先右键该音频，选择“修改标签”确认。') + '\n' + sample['path'])
                    return
                continue
            sample = dict(sample, path=key[0], channel=key[1], sample_id=uuid4().hex)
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
                                  batch=len(rows) > 1, mixdown=self.record.channel_policy == "mixdown")
        if dialog.exec() == dialog.Accepted:
            changes = dialog.values()
            if not changes or all(all(self.samples[row].get(k) == v for k, v in changes.items()) for row in rows):
                return
            candidate = copy.deepcopy(self.samples)
            for row in rows:
                candidate[row].update(changes)
            identities = [(s["path"], s["channel"], s["start"], s["end"]) for s in candidate]
            if len(set(identities)) != len(identities) or any(s["end"] and s["end"] <= s["start"] for s in candidate):
                QMessageBox.warning(self, tr('样本设置无效'), tr('存在重复样本或无效区间'))
                return
            self.samples = candidate
            self._reset_results()

    def clear_samples(self):
        self.samples = []
        self._reset_results()

    def _reset_results(self):
        self.report = None
        self.results = []
        for value in self.metric_labels.values():
            value.setText("—")
        self.result_table.setRowCount(len(self.samples))
        self.sample_count_label.setText(tr('已选 {value0} 条音频').format(value0=len(self.samples)))
        ok = sum(s["label"] == "OK" for s in self.samples)
        ng = sum(s["label"] == "NG" for s in self.samples)
        self.counts_label.setText(tr('正常 {value0} 条    异常 {value1} 条    未标注 {value2} 条').format(value0=ok, value1=ng, value2=len(self.samples) - ok - ng))
        for row, sample in enumerate(self.samples):
            segment = (tr('历史区间 {value0:g}–{value1} s').format(value0=sample['start'], value1=sample['end'] or tr('结尾'))
                       if sample["start"] or sample["end"] else tr('按模型配置'))
            channel = tr('混合全部通道') if self.record.channel_policy == "mixdown" else f"CH{sample['channel'] + 1}"
            values = [Path(sample['path']).name, sample["label"] or tr('未标注'), "—", "—", "—"]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(f"{sample['path']}\n{channel}，{segment}")
                self.result_table.setItem(row, column, item)
                if column:
                    item.setTextAlignment(Qt.AlignCenter)
            color_result(self.result_table.item(row, 1), sample['label'])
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
        self.results.append(result)
        prediction = result["prediction"]
        judgement = self.result_table.item(row, 2)
        judgement.setText(prediction["label"] if prediction else tr('执行失败'))
        color_result(judgement, prediction['label'] if prediction else None)
        if prediction:
            truth = result["sample"]["label"]
            outcome = tr('未标注') if truth is None else (tr('正确') if truth == prediction["label"] else tr('误判'))
            self.result_table.item(row, 3).setText(score_text(prediction))
            tooltip = tr('原始分数：{score}\n类型：{kind}\n显示精度不影响阈值判定。').format(
                score=repr(prediction['score']), kind=prediction['score_kind'])
            if 'threshold' in prediction:
                tooltip += tr('\n阈值：{threshold}；比较：{comparison}').format(
                    threshold=prediction['threshold'], comparison=prediction.get('comparison', ''))
            self.result_table.item(row, 3).setToolTip(tooltip)
            self.result_table.item(row, 4).setText(outcome)
            color_result(self.result_table.item(row, 4), None if truth is None else
                         ('OK' if truth == prediction['label'] else 'NG'))
        else:
            self.result_table.item(row, 3).setText('—')
            self.result_table.item(row, 4).setText(tr('失败'))
            color_result(self.result_table.item(row, 4), 'NG')
            self.result_table.item(row, 4).setToolTip(result['error']['message'])
            judgement.setToolTip(result['error']['message'])
        self.progress_bar.setValue(len(self.results))
        self.status_label.setText(tr('已处理 {value0} / {value1}').format(value0=len(self.results), value1=len(self.samples)))

    def _show_report(self, report):
        self.report = report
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
