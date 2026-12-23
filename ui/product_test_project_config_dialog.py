"""Product configuration front end; all persistence belongs to the manager."""

from ui.appearance.typography import font_family, font_pixels, stylesheet
import copy
import os

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QFont, QIcon
from PyQt5.QtWidgets import (
    QVBoxLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton,
    QFileDialog, QInputDialog, QMessageBox,
)
from ui.i18n import tr
from base.product_test_project_config import ProductTestProjectConfigManager
from base.sequence_queue_references import QueueReferenceDraft
from base.config_deletion import ConfigDeletionService
from consts import error_code
from consts import ui_style_const
from consts.running_consts import DEFAULT_DIR
from ui.config_dialog_base import ConfigDialogBase
from ui.config_delete_dialog import ConfigDeleteDialog
from ui.product_test.station_editor import StationEditor
from ui.product_test.condition_editor import ConditionEditor
from ui.product_test.execution_settings_dialog import ExecutionSettingsDialog
from base.product_test.config_model import execution_settings
from ui.product_test.style import DIALOG_STYLE
from ui.dialog_enter_policy import install_dialog_enter_policy


def _channel_issue_summary(issues):
    groups = {}
    for kind, channel, station in issues:
        names = groups.setdefault((kind, channel), [])
        if station and station not in names:
            names.append(station)

    templates = {
        "needs_mic": tr("{stations}：CH{channel} 是振动通道，声学分析需要麦克风通道。"),
        "needs_vibration": tr("{stations}：CH{channel} 需要配置为振动通道。"),
        "missing_vibration": tr("{stations}：缺少振动通道 CH{channel}。"),
        "missing": tr("{stations}：缺少通道 CH{channel}。"),
        "mixed": tr("CH{channel} 在各工位的信号类型不一致。"),
    }
    lines = []
    for (kind, channel), names in groups.items():
        if kind == "mixed" and (("needs_mic", channel) in groups or ("needs_vibration", channel) in groups):
            continue
        stations = tr("、").join(names)
        if len(stations) > 28:
            stations = stations[:27] + "…"
        lines.append(templates[kind].format(stations=stations, channel=channel))
    return lines


def _show_save_error(parent, title, message, issues):
    if not issues:
        QMessageBox.warning(parent, title, str(message))
        return

    lines = _channel_issue_summary(issues)
    if len(lines) > 4 or len(message.splitlines()) > len(issues):
        lines = lines[:4]
        hint = tr("还有其他问题，请先修正以上配置再保存。")
    else:
        hint = tr("请检查通道映射或测试队列配置。")
    box = QMessageBox(QMessageBox.Warning, tr("配置检查"), "", QMessageBox.Ok, parent)
    box.setTextFormat(Qt.PlainText)
    box.setText(tr("通道映射与测试队列不匹配"))
    box.setInformativeText("\n".join(lines) + "\n\n" + hint)
    box.setStyleSheet(stylesheet(
        "QLabel#qt_msgbox_label { min-width: 420px; font-size: 18px; font-weight: bold; color: #203654; }"
    ))
    box.button(QMessageBox.Ok).setText(tr("确定"))
    box.exec_()
    box.deleteLater()


class ProductTestProjectConfigDialog(ConfigDialogBase):
    projects_changed = pyqtSignal()

    def __init__(self, manager=None, queue_editor_callback=None, parent=None, *,
                 contextual_queue_editor_callback=None, deletion_busy=None, deletion_completed=None,
                 deletion_failed=None, deletion_error=None, input_device_provider=None, input_state_provider=None):
        super().__init__(parent)
        self.manager = manager or ProductTestProjectConfigManager(
            input_device_provider=input_device_provider, input_state_provider=input_state_provider,
        )
        self.queue_editor_callback = queue_editor_callback
        self.contextual_queue_editor_callback = contextual_queue_editor_callback
        self.deletion_busy, self.deletion_completed = deletion_busy, deletion_completed
        self.deletion_failed, self.deletion_error = deletion_failed, deletion_error
        self.current_file = None
        self._dirty = False
        self._deletion_error_message = ""
        self._queue_reference_draft = None
        self.initial_load_error = ""
        self.setObjectName("productTestProjectDialog")
        font = QFont(font_family(ui_style_const.UI_FONT_FAMILY_NAME))
        font.setPixelSize(font_pixels(16))
        self.setFont(font)
        self.setWindowTitle(tr('产品测试配置'))
        self.setWindowIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/logo_pic/ting.ico"))
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setMinimumSize(1020, 740)
        self.resize(1250, 820)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 10, 0, 10)
        layout.setSpacing(8)
        layout.addWidget(self._section(tr('项目基础信息')))
        name = QHBoxLayout()
        name.setContentsMargins(12, 2, 12, 2)
        name.addWidget(QLabel(tr('项目名称：')))
        self.project_name_input = QLineEdit()
        self.project_name_input.setPlaceholderText(tr('请输入项目名称'))
        name.addWidget(self.project_name_input)
        layout.addLayout(name)
        self.station_editor = StationEditor(self.manager.get_hardware_state)
        layout.addWidget(self.station_editor)
        self.condition_editor = ConditionEditor()
        layout.addWidget(self.condition_editor, 1)
        layout.addWidget(self._section(tr('测试结果保存')))
        root = QHBoxLayout()
        root.setContentsMargins(12, 4, 12, 4)
        root.addWidget(QLabel(tr('保存目录：')))
        self.result_root_input = QLineEdit()
        self.result_root_input.setReadOnly(True)
        self.result_root_input.setPlaceholderText(tr('请选择测试结果根目录'))
        root.addWidget(self.result_root_input)
        self.select_result_root_btn = QPushButton(tr('选择'))
        root.addWidget(self.select_result_root_btn)
        layout.addLayout(root)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)
        buttons = QHBoxLayout()
        buttons.setContentsMargins(10, 20, 10, 0)
        buttons.setSpacing(8)
        for attr, label, callback in (
            ("new_project_btn", tr('新建配置'), self._new_project),
            ("import_project_btn", tr('导入配置'), self._import_project),
            ("save_as_btn", tr('另存为配置'), self._save_project_as),
            ("delete_project_btn", tr('删除配置'), self._delete_project),
        ):
            button = QPushButton(label)
            setattr(self, attr, button)
            button.clicked.connect(callback)
            buttons.addWidget(button)
        buttons.addStretch()
        self.set_default_btn = QPushButton(tr("设为默认"))
        self.set_default_btn.setToolTip(tr("将当前参数用于新建产品测试配置"))
        buttons.addWidget(self.set_default_btn)
        self.cancel_btn, self.save_btn = QPushButton(tr("取消")), QPushButton(tr("保存"))
        self.save_btn.setObjectName("productProgramPrimaryButton")
        self.save_btn.setStyleSheet(
            stylesheet("QPushButton:disabled {"
            f"background-color: {ui_style_const.COLOR_DISABLED_BG};"
            f"color: {ui_style_const.COLOR_DISABLED_TEXT};"
            f"border-color: {ui_style_const.COLOR_BORDER};"
            "}")
        )
        buttons.addWidget(self.cancel_btn)
        buttons.addWidget(self.save_btn)
        layout.addLayout(buttons)
        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)
        for button in (self.new_project_btn, self.import_project_btn, self.save_as_btn,
                       self.delete_project_btn, self.set_default_btn, self.cancel_btn, self.save_btn):
            button.setMinimumHeight(36)
        self.apply_config_dialog_theme(DIALOG_STYLE)
        self.project_name_input.textEdited.connect(lambda _: self._set_dirty())
        self.result_root_input.textEdited.connect(lambda _: self._set_dirty())
        self.station_editor.changed.connect(self._stations_changed)
        self.condition_editor.changed.connect(self._set_dirty)
        self.condition_editor.edit_queue.connect(self._edit_queue)
        self.condition_editor.edit_execution.connect(self._edit_execution)
        self.select_result_root_btn.clicked.connect(self._select_result_root)
        self.cancel_btn.clicked.connect(self.reject)
        self.set_default_btn.clicked.connect(self._set_as_default)
        self.save_btn.clicked.connect(lambda: self._save_project())
        install_dialog_enter_policy(self, self.save_btn)
        self._show_project(self._new_project_draft(), None)
        self.initial_load_succeeded = True
        try:
            active = self.manager.load_registry().get("active_file")
            if active:
                self.initial_load_succeeded = self._load_project(active)
        except ValueError as error:
            self.initial_load_succeeded = False
            self.initial_load_error = str(error)
            self.status_label.setText(str(error))
            self.save_btn.setEnabled(False)
            self.set_default_btn.setEnabled(False)

    @staticmethod
    def _section(text):
        label = QLabel(text)
        label.setObjectName("productProjectSectionHeader")
        return label

    def refresh_hardware_state(self):
        self.station_editor.refresh_hardware_state()

    def _show_project(self, project, file_name):
        self._current_project_deleted = False
        self.project_data = copy.deepcopy(project)
        self.current_file = file_name
        self._queue_reference_draft = None
        self.queue_catalog = self.manager.load_queue_catalog()
        self.project_name_input.setText(project["project_name"])
        self.result_root_input.setText(project["result_root_directory"])
        self.station_editor.set_project(self.project_data)
        self.condition_editor.set_project(self.project_data, self.queue_catalog)
        self.save_btn.setEnabled(True)
        self.set_default_btn.setEnabled(True)
        self.save_as_btn.setEnabled(True)
        self._dirty = False
        self.status_label.clear()

    def _load_project(self, file_name):
        code, data = self.manager.load_project(file_name)
        if code != error_code.OK:
            self.initial_load_error = str(data)
            self.status_label.setText(str(data))
            return False
        self._show_project(data, file_name)
        return True

    def collect_project(self):
        result = copy.deepcopy(self.project_data)
        result["project_name"] = self.project_name_input.text().strip()
        result["result_root_directory"] = self.result_root_input.text().strip()
        return result

    def _set_dirty(self, dirty=True):
        self._dirty = dirty

    def _edit_execution(self):
        dialog = ExecutionSettingsDialog(execution_settings(self.project_data), self)
        if dialog.exec_() == dialog.Accepted:
            self.project_data["execution"] = dialog.settings()
            self.condition_editor.refresh_execution_summary()
            self._set_dirty()
        dialog.deleteLater()

    def _stations_changed(self):
        self.condition_editor.set_project(self.project_data, self.queue_catalog)
        self._set_dirty()

    def _queue_reference_drafts(self, condition_id=None):
        path = os.path.join(self.manager.program_dir, self.current_file) if self.current_file else None
        if self._queue_reference_draft is None or self._queue_reference_draft.editing_condition_id != condition_id:
            self._queue_reference_draft = QueueReferenceDraft({}, path, condition_id)
        self._queue_reference_draft.data.clear()
        self._queue_reference_draft.data.update(self.collect_project())
        return (self._queue_reference_draft,)

    def _edit_queue(self, name, condition_id=None):
        path = self.queue_catalog.get(name, {}).get("path")
        previous = set(self.queue_catalog)
        if self.contextual_queue_editor_callback:
            saved_name = self.contextual_queue_editor_callback(
                path, lambda: self._queue_reference_drafts(condition_id)
            )
        elif self.queue_editor_callback:
            saved_name = self.queue_editor_callback(path)
        else:
            self.status_label.setText(tr('当前窗口未连接测试队列编辑器'))
            return
        self.queue_catalog = self.manager.load_queue_catalog()
        if not name and saved_name in self.queue_catalog and saved_name not in previous:
            for condition in self.project_data["conditions"]:
                if condition["condition_id"] == condition_id and not condition["test_queue"]:
                    condition["test_queue"] = saved_name
                    self._set_dirty()
                    break
        self.condition_editor.set_project(self.project_data, self.queue_catalog)

    def _select_result_root(self):
        path = QFileDialog.getExistingDirectory(self, tr('选择测试结果根目录'), self.result_root_input.text())
        if path:
            self.result_root_input.setText(path)
            self._set_dirty()

    def _confirm_leave_changes(self):
        if self._deletion_error_message or (self.deletion_error and self.deletion_error()):
            return True
        return not self._dirty or QMessageBox.question(
            self, tr('未保存的修改'), tr('放弃未保存的修改？'), QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No) == QMessageBox.Yes

    def _new_project(self):
        if self._confirm_leave_changes():
            project, message = self.manager.new_project_from_defaults()
            self._show_project(project, None)
            self.status_label.setText(tr(message) if message else "")
            self.project_name_input.setFocus()

    def _set_as_default(self):
        if self._blocked():
            return
        saved, message = self.manager.save_new_project_defaults(self.collect_project())
        if saved:
            QMessageBox.information(self, tr("设为默认"), message)
            return
        QMessageBox.warning(self, tr("设置失败"), message)

    def _new_project_draft(self):
        project = self.manager.default_project()
        for number, station in enumerate(project["stations"], start=1):
            station["station_name"] = tr('工位{value0}').format(value0=number)
        for number, condition in enumerate(project["conditions"], start=1):
            condition["condition_name"] = tr('工况{value0}').format(value0=number)
        return project

    def _import_project(self):
        if not self._confirm_leave_changes():
            return
        path, _ = QFileDialog.getOpenFileName(self, tr('导入产品测试配置'), self.manager.program_dir, "JSON (*.json)")
        if not path:
            return
        success, data = self.manager.import_project(path)
        if success:
            self._show_project(data, None)
            self._set_dirty()
        else:
            QMessageBox.warning(self, tr('导入失败'), str(data))

    def _blocked(self, *, include_deleted=True):
        if include_deleted and self._current_project_deleted:
            return True
        message = self._deletion_error_message or (self.deletion_error() if self.deletion_error else "")
        if message:
            self.status_label.setText(message)
            self.save_btn.setEnabled(False)
            self.save_as_btn.setEnabled(False)
            self.set_default_btn.setEnabled(False)
            return True
        return bool(self.deletion_busy and self.deletion_busy())

    def _save_project(self, close_dialog=True):
        if self._blocked():
            return False
        project = self.collect_project()
        target = self.current_file
        if target is None:
            try:
                existing = self.manager.existing_project_file(project["project_id"])
            except ValueError as error:
                QMessageBox.warning(self, tr('保存失败'), str(error))
                return False
            if existing:
                if QMessageBox.question(self, tr('覆盖配置'), tr('该项目 ID 已存在，是否覆盖？也可取消后另存为新项目。'),
                                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                    return False
                target = existing
        issues = []
        success, message = self.manager.save_project(target, project, channel_issues=issues)
        if not success:
            _show_save_error(self, tr('保存失败'), message, issues)
            return False
        self._show_project(project, message)
        self.projects_changed.emit()
        self.status_label.setText(tr('配置已保存。新配置的测试执行流程尚未接通。'))
        if close_dialog:
            self.accept()
        return True

    def _save_project_as(self):
        if self._blocked():
            return
        name, accepted = QInputDialog.getText(self, tr('另存为配置'), tr('新项目名称：'), text=self.project_name_input.text())
        if not accepted:
            return
        issues = []
        success, message = self.manager.save_as(self.collect_project(), name, channel_issues=issues)
        if not success:
            _show_save_error(self, tr('另存为失败'), message, issues)
            return
        self.projects_changed.emit()
        self.status_label.setText(tr('已另存为“{value0}”，当前编辑草稿保持不变。').format(value0=name))

    def _delete_project(self):
        edited_file = self.current_file
        dialog = ConfigDeleteDialog(
            ConfigDeletionService(self.manager), "product", self,
            busy=lambda: self._blocked(include_deleted=False),
            unsaved=lambda target: target.key == self.current_file and self._dirty,
            completed=self._project_deleted, failed=self._project_deletion_failed,
            current_product_file=self.current_file)
        try:
            result = dialog.exec_()
            if result == ConfigDeleteDialog.Accepted and any(t.key == edited_file for t in dialog.completed_targets):
                self.accept()
        finally:
            dialog.deleteLater()

    def _project_deleted(self, target):
        if target.key == self.current_file:
            self._show_project(self._new_project_draft(), None)
            self._current_project_deleted = True
            self.save_btn.setEnabled(False)
            self.set_default_btn.setEnabled(False)
            self.save_as_btn.setEnabled(False)
        if self.deletion_completed:
            self.deletion_completed(target)
        self.projects_changed.emit()

    def _project_deletion_failed(self, message):
        self._deletion_error_message = message
        self.set_default_btn.setEnabled(False)
        self.status_label.setText(message)
        self.save_btn.setEnabled(False)
        self.save_as_btn.setEnabled(False)
        if self.deletion_failed:
            self.deletion_failed(message)

    def reject(self):
        if self._confirm_leave_changes():
            super().reject()

    def closeEvent(self, event):
        if self._confirm_leave_changes():
            event.accept()
        else:
            event.ignore()
