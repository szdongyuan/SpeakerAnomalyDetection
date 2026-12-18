"""Model registry UI; file mutations and inference run in an isolated worker."""

from dataclasses import replace
import sqlite3

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QScrollArea,
    QSizePolicy,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
    QFileDialog,
    QInputDialog,
    QLineEdit,
    QAbstractItemView,
    QStyledItemDelegate,
)

from ui.ai import tr
from base.ai.model_catalog import ModelCatalogError, ModelRecord, ModelRegistryReader
from ui.ai.model_dialog_base import AiModelDialogBase, model_button, model_table
from ui.ai.model_evaluation_dialog import AiModelEvaluationDialog
from base.ai.ai_model_contract import AiModelError, package_files, read_model_config
from ui.ai.job_controller import AiJobController
from ui.appearance.typography import english_ui


def _input_summary(summary):
    """Localize the catalog's generated channel policy, keeping rate and units."""
    if not summary or not english_ui():
        return summary
    parts = summary.split(" · ", 2)
    if len(parts) != 3:
        return summary
    rate, duration, policy = parts
    unit = " (Pa)" if policy.endswith("（Pa）") else ""
    return f"{rate} · {duration} · {tr(policy.removesuffix('（Pa）'))}{unit}"


class ModelNameDelegate(QStyledItemDelegate):
    def __init__(self, dialog):
        super().__init__(dialog.table)
        self.dialog = dialog

    def createEditor(self, parent, option, index):
        if self.dialog.service is None or (self.dialog.job and self.dialog.job.busy):
            return None
        return super().createEditor(parent, option, index)

    def setModelData(self, editor, model, index):
        name = self.dialog.save_model_name(index.row(), editor.text())
        if name is not None:
            model.setData(index, name, Qt.EditRole)
            model.setData(index, name + '\n' + tr('双击重命名；Enter 保存，Esc 取消'), Qt.ToolTipRole)


class AiModelDetailsDialog(AiModelDialogBase):
    note_saved = pyqtSignal()

    def __init__(self, record: ModelRecord, parent=None, *, service=None):
        super().__init__(tr('模型详情'), parent)
        self.record = record
        self.service = service
        self.resize(600, 520)
        self.setMinimumSize(480, 420)
        self.add_heading(tr('模型详情'))
        scroll = QScrollArea(self)
        scroll.setObjectName("aiModelDetailsScroll")
        scroll.setWidgetResizable(True)
        panel = QWidget(scroll)
        panel.setObjectName("aiModelDetailsBody")
        panel.setAttribute(Qt.WA_StyledBackground, True)
        body = QVBoxLayout(panel)
        body.setContentsMargins(24, 22, 24, 22)
        body.setSpacing(18)
        fields = QGridLayout()
        fields.setHorizontalSpacing(24)
        fields.setVerticalSpacing(18)
        fields.setColumnStretch(1, 1)
        fields.setAlignment(Qt.AlignTop)
        status = tr(record.technical_status) if record.technical_status else tr('未校验')
        if not record.model_file_exists:
            status = tr('模型文件缺失')
        elif not record.config_file_exists:
            status = tr('配置文件缺失')
        pairs = (
            (tr('模型名称'), record.model_name),
            (tr('模型版本'), record.version),
            (tr('输入要求'), _input_summary(record.input_summary) or tr('未提供音频要求')),
            (tr('模型文件'), tr('存在') if record.model_file_exists else tr('缺失')),
            (tr('配套配置'), tr('存在') if record.config_file_exists else tr('缺失')),
            (tr('模型状态'), status),
            (tr('导入时间'), (record.update_date or "").replace("T", " ")),
        )
        self.field_labels = {}
        for row, (name, value) in enumerate(pairs):
            key = QLabel(name, panel)
            key.setObjectName("aiModelMuted")
            label = QLabel(value or "—", panel)
            label.setTextFormat(Qt.PlainText)
            label.setToolTip(value or "—")
            label.setTextInteractionFlags(Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard)
            label.setWordWrap(True)
            label.setMinimumWidth(0)
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            fields.addWidget(key, row, 0, Qt.AlignTop)
            fields.addWidget(label, row, 1)
            self.field_labels[name] = label
        body.addLayout(fields)
        hint = QLabel(tr('列表显示文件和配置状态；开始评估时检查模型、配置及输入输出是否匹配。识别效果需通过离线评估确认。'), panel)
        hint.setObjectName("aiModelMuted")
        hint.setWordWrap(True)
        body.addWidget(hint)
        body.addStretch()
        notes_heading = QHBoxLayout()
        caption = QLabel(tr('备注（选填）'), panel)
        caption.setObjectName("aiModelMuted")
        notes_heading.addWidget(caption)
        notes_heading.addStretch()
        self.note_button = model_button(tr('编辑'), panel)
        self.note_button.setObjectName("aiModelDetails")
        self.note_button.setEnabled(service is not None)
        self.note_button.clicked.connect(self.edit_note)
        notes_heading.addWidget(self.note_button)
        body.addLayout(notes_heading)
        self.note_label = QLabel(record.model_description or "", panel)
        self.note_label.setTextFormat(Qt.PlainText)
        self.note_label.setWordWrap(True)
        self.note_label.setMinimumWidth(0)
        self.note_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.note_label.setVisible(bool(record.model_description))
        body.addWidget(self.note_label)
        scroll.setWidget(panel)
        self.root_layout.addWidget(scroll, 1)
        footer = self.add_footer()
        footer.addStretch()
        close_button = model_button(tr('关闭'), self)
        close_button.clicked.connect(self.reject)
        footer.addWidget(close_button)

    def edit_note(self):
        if self.service is None:
            return
        note, accepted = QInputDialog.getMultiLineText(
            self, tr('模型备注'), tr('备注（选填）：'), self.record.model_description or ""
        )
        if not accepted:
            return
        try:
            self.service.update_note(self.record.model_id, note)
        except (ModelCatalogError, OSError, ValueError, sqlite3.Error) as error:
            QMessageBox.warning(self, tr('备注保存失败'), str(error))
            return
        self.record = replace(self.record, model_description=note)
        self.note_label.setText(note)
        self.note_label.setVisible(bool(note))
        self.note_saved.emit()


class AiModelManagerDialog(AiModelDialogBase):
    def __init__(self, model_registry: ModelRegistryReader, parent=None, *, service=None, deletion_guard=None):
        super().__init__(tr('AI模型管理'), parent)
        self.model_registry = model_registry
        self.service = service
        self.deletion_guard = deletion_guard or (lambda: "")
        self.job = AiJobController(service, self) if service else None
        self._closing = False
        self._deleting = False
        if self.job:
            self.job.progress.connect(self._progress)
            self.job.completed.connect(self._completed)
        self.records: tuple[ModelRecord, ...] = ()
        self.row_actions = []
        self.resize(1100, 680)
        self.setMinimumSize(860, 540)
        heading = self.add_heading(tr('AI 模型管理'), tr('管理模型版本、输入要求与离线评估'))
        self.count_label = QLabel(tr('0 个模型'), self)
        self.count_label.setObjectName("aiModelMuted")
        heading.addWidget(self.count_label)
        self._build_toolbar()
        content = QWidget(self)
        layout = QVBoxLayout(content)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)
        self.error_label = QLabel(content)
        self.error_label.setObjectName("aiModelError")
        self.error_label.setWordWrap(True)
        self.error_label.hide()
        layout.addWidget(self.error_label)
        self.table = model_table([tr('模型名称'), tr('版本'), tr('输入要求'), tr('导入时间'), tr('操作')], content)
        header = self.table.horizontalHeader()
        for column, width in ((1, 80), (2, 230), (3, 180)):
            header.setSectionResizeMode(column, QHeaderView.Interactive)
            header.resizeSection(column, width)
            self.table.horizontalHeaderItem(column).setTextAlignment(Qt.AlignCenter)
        header.setSectionResizeMode(4, QHeaderView.Fixed)
        header.resizeSection(4, 168)
        if english_ui():
            header.resizeSection(2, 248)
            header.resizeSection(3, 160)
        self.table.horizontalHeaderItem(4).setTextAlignment(Qt.AlignCenter)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.table.setItemDelegateForColumn(0, ModelNameDelegate(self))
        self.table.cellDoubleClicked.connect(lambda row, column: self.show_details(row) if column in (1, 2, 3) else None)
        layout.addWidget(self.table, 1)
        self.empty_label = QLabel(tr('尚无模型。点击“导入模型”添加 ONNX 模型包。'), content)
        self.empty_label.setObjectName("aiModelMuted")
        self.empty_label.setWordWrap(True)
        layout.addWidget(self.empty_label)
        self.root_layout.addWidget(content, 1)
        footer = self.add_footer()
        self.selection_label = QLabel("—", self)
        self.selection_label.setTextFormat(Qt.PlainText)
        self.selection_label.setObjectName("aiModelMuted")
        self.selection_label.setMinimumWidth(0)
        self.selection_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footer.addWidget(self.selection_label, 1)
        close_button = model_button(tr('关闭'), self)
        close_button.clicked.connect(self.reject)
        footer.addWidget(close_button)
        self.ensurePolished()
        self.load_records()

    def _build_toolbar(self):
        toolbar = QWidget(self)
        toolbar.setObjectName("aiModelToolbar")
        layout = QHBoxLayout(toolbar)
        layout.setContentsMargins(20, 12, 20, 12)
        layout.setSpacing(8)
        self.import_button = model_button(tr("导入模型"), toolbar, primary=True)
        self.import_button.clicked.connect(self.import_model)
        layout.addWidget(self.import_button)
        self.search_edit = QLineEdit(toolbar)
        self.search_edit.setPlaceholderText(tr('搜索模型名称或版本'))
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setMaximumWidth(340)
        self.search_edit.textChanged.connect(self._filter_records)
        layout.addWidget(self.search_edit, 1)
        layout.addStretch()
        self.cancel_button = model_button(tr('取消任务'), toolbar)
        self.cancel_button.clicked.connect(lambda: self.job.cancel() if self.job else None)
        self.cancel_button.hide()
        layout.addWidget(self.cancel_button)
        self.refresh_button = model_button(tr('刷新'), toolbar)
        self.refresh_button.clicked.connect(self.load_records)
        layout.addWidget(self.refresh_button)
        self.root_layout.addWidget(toolbar)

    def _build_row_actions(self, row):
        panel = QWidget(self.table)
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(8, 0, 8, 0)
        layout.setSpacing(4)
        buttons = []
        for text, action in (
            (tr('评估'), self.show_evaluation),
            (tr('详情'), self.show_details),
            (tr('删除'), self.delete_model),
        ):
            button = model_button(text, panel)
            button.setProperty('modelRowAction', True)
            button.setProperty('destructive', action == self.delete_model)
            button.clicked.connect(lambda checked=False, target=row, callback=action: callback(target))
            layout.addWidget(button)
            buttons.append(button)
        self.row_actions.append(tuple(buttons))
        self.table.setCellWidget(row, 4, panel)
        if english_ui() and row == 0:
            for button in buttons:
                button.ensurePolished()
            # Reserve both the button padding and the table cell's horizontal insets.
            self.table.setColumnWidth(4, layout.sizeHint().width() + 24)

    def _filter_records(self):
        query = self.search_edit.text().strip().casefold()
        visible = []
        for row, record in enumerate(self.records):
            match = query in f"{record.model_name} {record.version}".casefold()
            self.table.setRowHidden(row, not match)
            if match:
                visible.append(row)
        if self.table.currentRow() not in visible:
            self.table.clearSelection()
            if visible:
                self.table.selectRow(visible[0])
        self.empty_label.setVisible(not visible)
        self.empty_label.setText(tr('没有匹配的模型，请调整搜索。') if self.records else tr('尚无模型。点击“导入模型”添加 ONNX 模型包。'))
        self._selection_changed()

    def load_records(self):
        old_id = self.selected_record().model_id if hasattr(self, "table") and self.selected_record() else None
        try:
            records = self.model_registry.list_records()
        except ModelCatalogError as error:
            self.records = ()
            self.error_label.setText(str(error))
            self.error_label.show()
            self.count_label.setText(tr('读取失败'))
        else:
            self.records = tuple(records)
            self.error_label.clear()
            self.error_label.hide()
            count = len(self.records)
            self.count_label.setText(tr('1 个模型') if count == 1 else tr('{value0} 个模型').format(value0=count))
        self.row_actions.clear()
        self.table.clearContents()
        self.table.setRowCount(len(self.records))
        for row, record in enumerate(self.records):
            values = (
                record.model_name,
                record.version or "—",
                _input_summary(record.input_summary) or tr('未提供'),
                (record.update_date or "—").replace("T", " "),
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setToolTip(value)
                if column == 0 and self.service is not None:
                    item.setToolTip(value + '\n' + tr('双击重命名；Enter 保存，Esc 取消'))
                else:
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                if column != 0:
                    item.setTextAlignment(Qt.AlignCenter)
                self.table.setItem(row, column, item)
            self.table.setRowHeight(row, 54)
            self._build_row_actions(row)
        if self.records:
            self.table.selectRow(next((i for i, r in enumerate(self.records) if r.model_id == old_id), 0))
        self._filter_records()

    def _selection_changed(self):
        row = self.table.currentRow()
        selected = self.table.selectionModel().hasSelection() and 0 <= row < len(self.records)
        busy = bool(self.job and self.job.busy)
        for evaluate, details, delete in self.row_actions:
            evaluate.setEnabled(not busy)
            details.setEnabled(not busy)
            delete.setEnabled(self.service is not None and not busy)
        self.import_button.setEnabled(self.service is not None and not busy)
        self.refresh_button.setEnabled(not busy)
        self.cancel_button.setVisible(busy and not self._deleting)
        name = self.records[row].model_name if selected else "—"
        self.selection_label.setText(tr('已选：{value0}').format(value0=name) if selected else "—")
        self.selection_label.setToolTip(name)

    def show_details(self, row):
        if not 0 <= row < len(self.records) or (self.job and self.job.busy):
            return
        self.table.selectRow(row)
        dialog = AiModelDetailsDialog(self.records[row], self, service=self.service)
        dialog.note_saved.connect(self.load_records)
        dialog.exec()
        dialog.deleteLater()

    def show_evaluation(self, row):
        if not 0 <= row < len(self.records) or (self.job and self.job.busy):
            return
        self.table.selectRow(row)
        dialog = AiModelEvaluationDialog(self.records[row], self, service=self.service)
        dialog.exec()
        dialog.deleteLater()

    def selected_record(self):
        row = self.table.currentRow()
        return self.records[row] if self.table.selectionModel().hasSelection() and 0 <= row < len(self.records) else None

    def save_model_name(self, row, name):
        if self.service is None or (self.job and self.job.busy):
            return
        record = self.records[row]
        name = name.strip()
        if name == record.model_name:
            return name
        try:
            self.service.rename_model(record.model_id, name)
        except (AiModelError, ModelCatalogError, OSError, sqlite3.Error) as error:
            QMessageBox.warning(self, tr('重命名失败'), str(error))
            return
        self.records = tuple(replace(item, model_name=name) if item.model_id == record.model_id else item
                             for item in self.records)
        self.search_edit.clear()
        self._selection_changed()
        return name

    def _start(self, action, payload):
        try:
            self.job.start(action, payload)
            self._deleting = action == 'delete'
            self.error_label.setText(tr('正在删除模型…') if self._deleting else tr('正在处理…'))
            self.error_label.show()
            self._selection_changed()
        except (OSError, RuntimeError) as error:
            QMessageBox.warning(self, tr('模型操作失败'), str(error))

    def import_model(self):
        if not self.service:
            return
        source = QFileDialog.getExistingDirectory(self, tr('选择包含 model.onnx 和 config.yml 的模型包目录'))
        if not source:
            return
        try:
            from pathlib import Path
            directory = Path(source)
            manifest, _ = read_model_config(directory / package_files(directory)[0])
            description = tr('导入：{value0} @ {value1}\n模型和配套配置将复制到本软件模型库，源文件保留。').format(value0=manifest.get('display_name', tr('未命名')), value1=manifest.get('version', tr('未指定')))
        except (AiModelError, OSError, AttributeError) as error:
            QMessageBox.warning(self, tr('模型包无法读取'), str(error))
            return
        if QMessageBox.question(self, tr('导入模型'), description) == QMessageBox.Yes:
            self._start("import", {"source": source})

    def delete_model(self, row):
        if not 0 <= row < len(self.records) or self.service is None or (self.job and self.job.busy):
            return
        record = self.records[row]
        self.table.selectRow(row)
        try:
            reason = self.deletion_guard()
            if reason:
                raise AiModelError("usage", reason)
            usage = self.service.usage(record.model_id)
            if usage:
                raise AiModelError("usage", tr('模型被队列引用：') + "、".join(usage))
            name = record.model_name
            if record.version and not name.endswith(f' @ {record.version}'):
                name = f'{name} @ {record.version}'
            effect = (tr('将同时删除该模型的数据库记录和本地模型文件。') if self.service.is_managed_copy(record)
                      else tr('仅删除该模型的数据库记录，保留本地模型文件。'))
            message = tr('确定删除「{name}」？').format(name=name) + '\n' + effect
            if QMessageBox.question(self, tr('删除模型'), message,
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
            reason = self.deletion_guard()
            if reason:
                raise AiModelError("usage", reason)
            self._start("delete", {"model_id": record.model_id})
        except (AiModelError, OSError) as error:
            QMessageBox.warning(self, tr('不能删除模型'), str(error))

    def _progress(self, value):
        self.error_label.setText(str(value))

    def _completed(self, kind, value):
        if self._deleting and kind == "failed":
            self._closing = False
        self._deleting = False
        self.load_records()
        if kind == "failed":
            self.error_label.setText(value["message"])
            self.error_label.show()
        elif kind == "cancelled":
            self.error_label.setText(tr('操作已取消'))
            self.error_label.show()
        elif kind == "finished" and value.get("duplicate") and not self.error_label.text():
            self.error_label.setText(tr('该模型已导入，无需重复导入。'))
            self.error_label.show()
        if self._closing:
            self._closing = False
            super().reject()

    def reject(self):
        if self.job and self.job.busy:
            self._closing = True
            if self._deleting:
                return
            self.job.cancel()
            self.error_label.setText(tr('正在停止任务并释放资源…'))
        else:
            super().reject()

    def closeEvent(self, event):
        if self.job and self.job.busy:
            event.ignore()
            self.reject()
        else:
            super().closeEvent(event)
