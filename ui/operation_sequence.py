
from ui.appearance.typography import stylesheet
from collections.abc import Mapping
import copy
import json
import os
import re
import sys

from PyQt5.QtCore import Qt, QModelIndex, QSize, pyqtSignal
from PyQt5.QtGui import QIcon, QStandardItemModel, QStandardItem
from PyQt5.QtWidgets import (
    QDialog,
    QLabel,
    QListView,
    QVBoxLayout,
    QCheckBox,
    QHBoxLayout,
    QPushButton,
    QStyle,
    QTreeView,
)
from PyQt5.QtWidgets import QApplication, QMenu, QAction, QFileDialog, QMessageBox
from time import time

from ui.i18n import tr
from ui.i18n.display import AnalysisItemDelegate, analysis_item_name
from base.data_struct.data_deal_struct import DataDealStruct
from base.analysis_config_validation import validate_sequence_config
from base.ai.model_catalog import AiModelCatalog
from base.data_struct.sequence_data import SequenceData
from base.product_test.queue_context import queue_signal_channels, wav_positions, validate_queue_save
from base.load_config import ConfigManager, LoadUiConfig
from base.log_manager import LogManager
from base.recording_defaults import RecordingDefaultsStore, recording_profile_key
from base.sequence_queue_references import SequenceQueueReferenceScanner, queue_path_key
from base.test_queue_catalog import resolve_queue_path
from base.config_deletion import ConfigDeletionService
from base.product_test_project_config import ProductTestProjectConfigManager
from consts.vkinging_consts import VE_BACKEND, VE_RANGE_INDEX_CONFIG_KEY
from ui.confirmation_message_box import ConfirmationMessageBox
from ui.shared_queue_save_dialog import SharedQueueSaveDialog
from base.recording_preview_config import resolve_recording_preview_time_mode
from consts.acoustic_analysis.common_consts import (
    SUPPORTED_ANALYSIS_ITEMS,
    VIBRATION_RMS_ITEM,
    VIBRATION_SPEC_ITEM,
)
from consts import model_consts, ui_style_const
from consts.recording_preview_consts import (
    PREVIEW_TIME_MODE_RELATIVE_LATEST,
    RECORDING_PREVIEW_TIME_MODE_CONFIG_KEY,
)
from consts.running_consts import DEFAULT_DIR
from ui.config_dialog_base import ConfigDialogBase
from ui.config_delete_dialog import ConfigDeleteDialog
from ui.dialog_enter_policy import install_dialog_enter_policy
from ui.queue_display import is_default_queue_path, queue_display_name
from ui.acquisition_config_window import RecordConfigWindow

from ui.ui_analysis_config.common_widgets import ChannelSelectorWidget, MultiChannelSelectorWidget
from ui.ui_analysis_config.config_normalization import normalize_analysis_channels
from ui.ui_analysis_config.lp_config_dialog import LPConfigWindow
from ui.ui_analysis_config.ai_config_dialog import AIConfigWindow
from ui.ui_analysis_config.reference_spectrum_config_dialog import ReferenceSpectrumConfigWindow
from ui.ui_analysis_config.spec_config_dialog import SpecConfigWindow
from ui.ui_analysis_config.spl_config_dialog import SplConfigWindow
from ui.ui_analysis_config.fba_config_dialog import FbaConfigWindow
from ui.ui_analysis_config.fft_config_dialog import FftConfigWindow
from ui.ui_analysis_config.loudness_config_dialog import LoudnessConfigWindow
from ui.ui_analysis_config.sound_quality_config_dialog import SoundQualityConfigWindow
from ui.ui_analysis_config.vibration_rms_config_dialog import VibrationRmsConfigWindow, validate_vibration_config


SUPPORTED_ACQ_ITEMS = ["录制音频"]
SUPPORTED_ACQ_MODES = {"RECORD_ONLY"}
PENDING_ANALYSIS_ITEMS = []
SUPPORTED_ANALYSIS_TYPES = {
    "VIBRATION_RMS",
    "VIBRATION_SPEC",
    "AI",
    "SPL",
    "Spec",
    "RSC",
    "LP",
    "FBA",
    "FFT",
    "LOUD",
    "SHRP",
    "ROUGH",
    "FLUC",
}
MULTI_CHANNEL_ANALYSIS_TYPES = {
    "VIBRATION_RMS",
    "VIBRATION_SPEC",
    "SPL",
    "Spec",
    "FBA",
    "FFT",
    "LP",
    "LOUD",
    "SHRP",
    "ROUGH",
    "FLUC",
}


def _recording_preview_validation_error(config_data):
    for item in config_data:
        if item.mode != "RECORD_ONLY":
            continue
        try:
            resolve_recording_preview_time_mode(item.detail)
            for key in item.display_sequence:
                analysis = item.analysis_list.get(key, {})
                if isinstance(analysis, dict) and analysis.get("type") == "VIBRATION_RMS":
                    validate_vibration_config(analysis, item.detail)
            if "sample_rate" in item.detail:
                rate = item.detail["sample_rate"]
                if type(rate) is not int or rate <= 0:
                    raise ValueError("sample_rate 必须是正整数")
        except ValueError as exc:
            return tr(str(exc))
    return None


def _item_type(item_text):
    if item_text == VIBRATION_RMS_ITEM:
        return "VIBRATION_RMS"
    if item_text == VIBRATION_SPEC_ITEM:
        return "VIBRATION_SPEC"
    return "".join(re.findall(r"[A-Za-z]", item_text))


def _signal_type(kind):
    return "acceleration" if kind in {"VIBRATION_RMS", "VIBRATION_SPEC"} else "sound_pressure"


def _available_channels(options, kind):
    """Return channel indices and whether they refer to WAV positions."""
    provider = getattr(options, "channel_provider", None)
    if provider:
        channels = provider(_signal_type(kind))
        if channels is not None:
            return channels, True
    if options.wav_channels is not None:
        return list(options.wav_channels), True
    if options.config and options.config[0].analysis_channel_basis == "wav":
        return list(range(128)), True
    return list(options.mic_channels or [0]), False


def _show_wav_channel_labels(dialog, saved):
    selector = getattr(dialog, "channel_selector", None)
    if isinstance(selector, MultiChannelSelectorWidget):
        selected = normalize_analysis_channels(saved) if saved else selector.selected_channels()
        needs_reselection = not set(selected).issubset(selector.available_channels)

        def bind_selector():
            current = dialog.channel_selector
            if not needs_reselection:
                for channel, checkbox in current.channel_checkboxes.items():
                    checkbox.setText(f"CH{channel + 1}")
                return

            current.show_wav_selection(selected)

            def update_selection():
                selected[:] = current.selected_channels()
                valid = not current.has_unavailable_selection()
                dialog.semantic_ok_btn.setEnabled(valid)
                dialog.semantic_default_btn.setEnabled(valid)

            current.selection_changed.connect(update_selection)
            update_selection()

    elif isinstance(selector, ChannelSelectorWidget):
        def bind_selector():
            current = dialog.channel_selector
            combo = current.combo_box
            for row in range(combo.count()):
                channel = combo.itemData(row)
                suffix = "" if channel in current.available_channels else tr("（不可用）")
                combo.setItemText(row, f"CH{channel + 1}{suffix}")
    else:
        return

    # Restoring defaults rebuilds the selector, but keeps the WAV mapping.
    bind_selector()
    dialog.semantic_restore_btn.clicked.connect(bind_selector)


def _missing_channels(parent, kind):
    message = (tr("无可用的振动通道，请检查适用工位的通道映射。") if _signal_type(kind) == "acceleration"
               else tr("无可用的麦克风通道，请检查适用工位的通道映射。"))
    QMessageBox.warning(parent, tr("提示"), message)


class AnalysisModelSelect(ConfigDialogBase):
    queue_committed = pyqtSignal()

    def __init__(self, using_config_path, mic=None, speaker=None, mic_channels=None, speaker_channels=None, *, reference_scanner=None, parent_draft_provider=None, confirm_shared_save=None, ve_profile_provider=None,
                 deletion_busy=None, deletion_completed=None, deletion_failed=None, deletion_error=None):
        super().__init__()
        # speaker arguments are inert compatibility inputs.
        # No selection remains empty, including after deleting the current queue.
        self.using_config_path = using_config_path or None
        # When user selects a target path via “新建”, confirm should save to that path
        # without touching main window's using_config_path registry.
        self._new_target_path_selected = False
        self.reference_scanner = reference_scanner or SequenceQueueReferenceScanner()
        self.parent_draft_provider = parent_draft_provider
        self.confirm_shared_save = confirm_shared_save or self._confirm_shared_save
        self._saved_queue_name = None
        self.last_persisted_payload = None
        self._last_recording_only_notice = None
        self.dirty = False
        self._allow_close = False
        self._saving = False
        self._pending_registration = set()
        self.deletion_busy = deletion_busy
        self.deletion_completed = deletion_completed
        self.deletion_failed = deletion_failed
        self.deletion_error = deletion_error
        self._deletion_blocked = False

        self.analysis_list = QTreeView()
        self.analysis_list.setSelectionMode(QTreeView.SingleSelection)
        self.default_logger = LogManager.set_log_handler("core")
        self.select_list = OptionList(
            self.default_logger,
            using_config_path,
            mic=mic,
            mic_channels=mic_channels,
            ve_profile_provider=ve_profile_provider,
        )
        self.select_list.wav_channels = wav_positions(self.parent_draft_provider()) if self.parent_draft_provider else None
        self.select_list.channel_provider = self._channel_choices
        self.select_list.set_change_notifier(self._persist_current_config_silently)
        self.analysis_list.setEditTriggers(QTreeView.NoEditTriggers)
        self.select_list.setEditTriggers(QTreeView.NoEditTriggers)

        self.drag_drop_function()
        self.init_ui()
        self.auto_analysis_box.toggled.connect(self._persist_current_config_silently)
        self._deletion_is_blocked()

    def _channel_choices(self, signal_type):
        drafts = self.parent_draft_provider() if self.parent_draft_provider else ()
        return queue_signal_channels(self.using_config_path, self.reference_scanner, drafts, signal_type)

    def _get_using_config_display_name(self) -> str:
        """
        Prefer the registry key that maps to current using_config_path.
        Fallback to filename (without extension) when not found.
        """
        try:
            using_path = (self.using_config_path or "").replace("\\", "/")
            if is_default_queue_path(using_path):
                return tr("默认配置")
            registry = LoadUiConfig._load_sequence_config_registry() or {}
            if using_path:
                directory = os.path.dirname(self.reference_scanner.queue_registry_path)
                selected = queue_path_key(using_path, directory)
                for k, v in registry.items():
                    if k == "using_config_path" or not isinstance(v, str):
                        continue
                    if queue_path_key(resolve_queue_path(v, directory), directory) == selected:
                        return queue_display_name(str(k), using_path)
            if using_path:
                base = os.path.splitext(os.path.basename(using_path))[0]
                return base or using_path
        except Exception:
            pass
        return tr("未选择配置")

    def _update_current_config_label(self):
        if not hasattr(self, "current_config_label") or self.current_config_label is None:
            return
        name = self._get_using_config_display_name()
        self.current_config_label.setText(tr('当前配置：{value0}').format(value0=name))

    def _can_persist_current_config(self) -> bool:
        if self._deletion_is_blocked():
            return False
        if self._new_target_path_selected:
            return False
        path = str(self.using_config_path or "").strip()
        if not path:
            return False
        normalized_path = path.replace("\\", "/").lower()
        if not normalized_path.endswith(".json"):
            return False
        if normalized_path.endswith("/none_path.json"):
            return False
        return True

    def _persist_current_config_silently(self) -> None:
        self.dirty = True
        validation_error = _recording_preview_validation_error(self.select_list.config)
        if validation_error:
            self.default_logger.warning(validation_error)
            return
        if self._can_persist_current_config():
            self._save_queue(self.using_config_path, explicit=False)

    def _confirm_shared_save(self, target_path, result):
        return SharedQueueSaveDialog(target_path, result, self).exec_() == QMessageBox.Ok

    def _save_queue(self, target_path, *, explicit, activate_default=False):
        """The only queue write boundary; cancellation leaves the draft intact."""
        if self._deletion_is_blocked():
            return "failed"
        if self._saving:
            return "deferred"
        self._saving = True
        try:
            retry_registration = target_path in self._pending_registration
            result = self._save_queue_once(
                target_path, explicit=explicit, activate_default=activate_default
            )
            if result == "saved" or (retry_registration and result == "unchanged"):
                self.queue_committed.emit()
            if explicit and result in {"saved", "unchanged"}:
                sequence = next(iter(self.last_persisted_payload[0].values()))
                notice_key = (
                    os.path.normcase(os.path.abspath(target_path)),
                    self.last_persisted_payload,
                )
                if (not sequence["analysis_list"]["display_sequence"]
                        and notice_key != self._last_recording_only_notice):
                    QMessageBox.information(
                        self,
                        tr('提示'),
                        tr('测试队列已保存。当前未配置分析项，可作为仅录音队列在产品测试配置中选择使用。'),
                    )
                    self._last_recording_only_notice = notice_key
            return result
        finally:
            self._saving = False

    @staticmethod
    def _validate_queue_suffix(path):
        if not os.fspath(path).lower().endswith(".json"):
            raise ValueError("测试队列配置文件必须使用 .json 扩展名")

    def _save_queue_once(self, target_path, *, explicit, activate_default=False):
        self.dirty = True
        error = _recording_preview_validation_error(self.select_list.config)
        if error:
            if explicit:
                QMessageBox.warning(self, tr('警告'), error)
            return "failed"
        payload = self.format_config_data(self.select_list.config)
        if not payload:
            if explicit:
                QMessageBox.warning(self, tr('警告'), tr('没有配置测试内容'))
            return "failed"
        try:
            self._validate_queue_suffix(target_path)
            try:
                with open(target_path, encoding="utf-8") as stream:
                    persisted = json.load(stream)
            except FileNotFoundError:
                persisted = None
            changed = payload != persisted
            if changed or explicit:
                drafts = self.parent_draft_provider() if self.parent_draft_provider else ()
                result = self.reference_scanner.find_references(target_path, drafts=drafts)
                if (changed and any(seq.get("analysis_channel_basis") == "wav"
                        for group in payload for seq in group.values())
                        and any(issue.blocks_deletion for issue in result.issues)):
                    raise ValueError("无法完整检查产品引用，请先处理损坏或旧格式产品配置")
                if drafts or result.references:
                    manager = ProductTestProjectConfigManager(self.reference_scanner.product_dir,
                        self.reference_scanner.product_registry_path, self.reference_scanner.queue_registry_path)
                    missing_by_product = {}
                    problems = validate_queue_save(payload, target_path, manager, drafts,
                                                   missing_by_product=missing_by_product)
                    if any(missing_by_product.values()):
                        self.default_logger.error("Failed to save queue %s: %s", target_path, "\n".join(problems))
                        if explicit:
                            self._show_missing_queue_channels(missing_by_product, result.references)
                        return "failed"
                    if problems:
                        raise ValueError("\n".join(problems))
                if changed and (len(result.references) >= 2 or result.issues):
                    if not explicit:
                        return "deferred"
                    if not self.confirm_shared_save(target_path, result):
                        return "cancelled"
            if changed and not LoadUiConfig.save_sequence_config_to_json(payload, target_path):
                raise OSError(tr("保存配置文件失败"))
            if changed or explicit or target_path in self._pending_registration:
                self._pending_registration.add(target_path)
                self._register_saved_queue(target_path, activate_default=activate_default)
            self.last_persisted_payload = copy.deepcopy(payload)
            self.dirty = False
            return "saved" if changed else "unchanged"
        except (OSError, UnicodeError, ValueError, TypeError) as error:
            # File/serialization boundary; retain draft and never report success.
            self.default_logger.error(f"Failed to save queue {target_path}: {error}")
            if explicit:
                QMessageBox.warning(self, tr('保存失败'), str(error))
            return "failed"

    def _show_missing_queue_channels(self, missing_by_product, references):
        shared = len({ref.product_identity for ref in references}) > 1
        prefix = tr("共用此队列的产品") if shared else tr("产品")
        lines = []
        for product, channels in missing_by_product.items():
            for channel, stations in sorted(channels.items()):
                if len(stations) == 1:
                    line = tr("{prefix}「{product}」的工位「{station}」缺少 CH{channel}。").format(
                        prefix=prefix, product=product, station=next(iter(stations)), channel=channel)
                else:
                    line = tr("{prefix}「{product}」有 {count} 个工位缺少 CH{channel}。").format(
                        prefix=prefix, product=product, count=len(stations), channel=channel)
                lines.append(line)
        summary = lines[:3]
        if len(lines) > len(summary):
            summary.append(tr("另有 {count} 组通道冲突。").format(count=len(lines) - len(summary)))
        if shared:
            hint = tr("请将队列「另存为」，再到「产品测试配置」中为需要更改的工况选择新队列。")
        else:
            hint = tr("请取消勾选缺少的通道，或先在「产品测试配置」中为相应工位添加通道。")
        box = QMessageBox(QMessageBox.Warning, tr("测试队列未保存"), "", QMessageBox.Ok, self)
        box.setTextFormat(Qt.PlainText)
        box.setText("\n".join(summary))
        box.setInformativeText(hint)
        box.button(QMessageBox.Ok).setText(tr("返回队列"))
        box.exec_()
        box.deleteLater()

    def _register_saved_queue(self, target_path, *, activate_default=False):
        # Retry an incomplete registration without rewriting an unchanged queue.
        if self._deletion_is_blocked():
            raise ValueError("删除后的配置状态异常，请检查后重启软件")
        self._validate_queue_suffix(target_path)
        registry_path = self.reference_scanner.queue_registry_path
        try:
            with open(registry_path, encoding="utf-8") as stream:
                registry = json.load(stream)
        except FileNotFoundError:
            registry = {}
        if not isinstance(registry, dict):
            raise ValueError("测试队列注册表必须是对象")
        updated = dict(registry)
        registry_dir = os.path.dirname(registry_path)
        stored_path = str(target_path) if os.path.isabs(target_path) else os.path.abspath(target_path)
        target_key = queue_path_key(stored_path, registry_dir)
        alias = None
        for name, path in registry.items():
            if not isinstance(path, str) or not path:
                continue
            if queue_path_key(resolve_queue_path(path, registry_dir), registry_dir) == target_key:
                updated[name] = stored_path
                if name != "using_config_path" and alias is None:
                    alias = name
        if alias is None:
            base_name = os.path.splitext(os.path.basename(target_path))[0]
            alias = base_name
            suffix = 2
            # Existing aliases belong to their original files and conditions.
            # The selection key is reserved even in a first-use registry.
            while alias in updated or alias == "using_config_path":
                alias = f"{base_name} ({suffix})"
                suffix += 1
            updated[alias] = stored_path
        if activate_default:
            updated.setdefault("默认配置", stored_path)
            updated["using_config_path"] = stored_path
        if updated != registry and not LoadUiConfig.save_data_to_json(updated, registry_path):
            raise OSError(tr("队列已保存，但更新测试队列注册表失败"))
        self._pending_registration.discard(target_path)
        self._saved_queue_name = alias

    @property
    def saved_queue_name(self):
        if self.dirty or self.last_persisted_payload is None:
            return None
        return self._saved_queue_name

    def _resolve_unsaved_changes(self):
        if self._deletion_is_blocked():
            return True
        if not self.dirty:
            return True
        choice = ConfirmationMessageBox.question(
            self, tr('未保存的测试队列'), tr('测试队列有未保存的修改，是否保存？'),
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Cancel,
        )
        if choice == QMessageBox.Cancel:
            return False
        if choice == QMessageBox.Save:
            return self._save_current_config_explicitly()
        return True

    def _explicit_target_path(self):
        current_path = str(self.using_config_path or "").replace("\\", "/")
        if current_path and current_path.rsplit("/", 1)[-1] != "none_path.json":
            return self.using_config_path
        default_dir = os.path.normpath(
            os.path.join(DEFAULT_DIR, "ui", "ui_config", "analysis_sequence_config")
        )
        try:
            os.makedirs(default_dir, exist_ok=True)
        except OSError as error:
            self.default_logger.error(f"Failed to prepare queue save directory {default_dir}: {error}")
            QMessageBox.warning(self, tr('保存失败'), str(error))
            return None
        dialog = QFileDialog(self, tr("保存测试队列"))
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        dialog.setFileMode(QFileDialog.AnyFile)
        dialog.setNameFilter("JSON Files (*.json)")
        dialog.setDefaultSuffix("json")
        dialog.setDirectory(default_dir)
        if dialog.exec_() != QDialog.Accepted:
            return None
        selected = dialog.selectedFiles()
        return selected[0] if selected else None

    def _save_current_config_explicitly(self):
        validation_error = _recording_preview_validation_error(self.select_list.config)
        if validation_error:
            QMessageBox.warning(self, tr('警告'), validation_error)
            return False
        if not self.format_config_data(self.select_list.config):
            QMessageBox.warning(self, tr('警告'), tr('没有配置测试内容'))
            return False
        target_path = self._explicit_target_path()
        if not target_path:
            return False
        if self._save_queue(
            target_path, explicit=True,
            activate_default=(not self._new_target_path_selected and target_path != self.using_config_path),
        ) not in {"saved", "unchanged"}:
            return False
        if target_path != self.using_config_path:
            self._new_target_path_selected = False
        self.using_config_path = target_path
        self._update_current_config_label()
        return True

    def closeEvent(self, event):
        if self._allow_close or self._resolve_unsaved_changes():
            event.accept()
        else:
            event.ignore()

    def reject(self):
        if self._allow_close or self._resolve_unsaved_changes():
            super().reject()

    def init_ui(self):
        self.setWindowIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/logo_pic/ting.ico"))
        self.setWindowTitle(tr('测试队列'))

        self.current_config_label = QLabel()
        self.current_config_label.setText(tr('当前配置：'))
        self.current_config_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        current_config_layout = QHBoxLayout()
        current_config_layout.addWidget(self.current_config_label)
        current_config_layout.addStretch()

        analysis_list_layout = self.create_analysis_list_layout()
        select_list_layout = self.create_select_list_layout()
        btn_layout = self.create_btn_layout()
        move_btn_layout = self.move_item_btn_layout()

        add_analysis_btn = QPushButton()
        self.analysis_list.selectionModel().currentChanged.connect(
            lambda index, _: add_analysis_btn.setEnabled(index.parent().isValid())
        )
        add_analysis_btn.setEnabled(False)
        add_analysis_btn.setToolTip(tr('添加分析'))
        add_analysis_btn.setStyleSheet(stylesheet(ui_style_const.toolbar_button_style))
        arrow = DEFAULT_DIR + "ui/ui_pic/select_analysis_model/right_arrow.svg"
        add_analysis_btn.setIcon(
            QIcon(arrow) if os.path.isfile(arrow) else self.style().standardIcon(QStyle.SP_ArrowRight)
        )
        add_analysis_btn.setFixedSize(50, 50)
        add_analysis_btn.setIconSize(QSize(50, 50))
        add_analysis_btn.clicked.connect(self.add_analysis_btn_clicked)

        analysis_layout = QHBoxLayout()
        analysis_layout.addLayout(analysis_list_layout)
        analysis_layout.addWidget(add_analysis_btn)
        analysis_layout.addLayout(select_list_layout)
        analysis_layout.addLayout(move_btn_layout)

        layout = QVBoxLayout()
        layout.addLayout(current_config_layout)
        layout.addLayout(analysis_layout)
        layout.addLayout(btn_layout)

        self.setLayout(layout)

        self.apply_config_dialog_theme()
        self._update_current_config_label()
        self.resize(740, 540)

    def add_analysis_btn_clicked(self):
        if self.analysis_list.currentIndex().row() != -1:
            index = self.analysis_list.currentIndex()
            if not index.parent().isValid():
                QMessageBox.information(self, tr('提示'), tr('请选择要添加的子项'))
                return
            text = index.data(Qt.UserRole) or index.data(Qt.DisplayRole)
            if text in PENDING_ANALYSIS_ITEMS:
                return
            self.select_list.add_queue_item(text)

    def drag_drop_function(self):
        self.analysis_list.setDragEnabled(True)
        self.analysis_list.setAcceptDrops(False)
        self.analysis_list.setDragDropMode(QTreeView.DragOnly)
        self.analysis_list.setDefaultDropAction(Qt.CopyAction)

        self.select_list.setDragEnabled(True)
        self.select_list.setDragDropMode(QListView.DragDrop)
        self.select_list.setDefaultDropAction(Qt.MoveAction)
        self.select_list.setDropIndicatorShown(True)
        self.select_list.setDragDropOverwriteMode(False)
        self.select_list.setMovement(QListView.Snap)
        self.select_list.setFlow(QListView.TopToBottom)

    def up_btn_clicked(self):
        self.select_list.itemmove("up")

    def down_btn_clicked(self):
        self.select_list.itemmove("down")

    def top_btn_clicked(self):
        self.select_list.itemmove("top")

    def bottom_btn_clicked(self):
        self.select_list.itemmove("bottom")

    def create_analysis_list_layout(self):
        analysis_label = QLabel(tr('测试项目'))

        self.analysis_model = AnalysisModel()
        sound_item = QStandardItem(tr("音频设置"))
        sound_items = SUPPORTED_ACQ_ITEMS
        for item in sound_items:
            list_item = QStandardItem(item.lstrip())
            list_item.setData(tr(item), Qt.DisplayRole)
            list_item.setData(item, Qt.UserRole)
            sound_item.appendRow(list_item)
        self.analysis_model.appendRow(sound_item)

        acoustic = QStandardItem(tr("声学分析"))
        vibration = QStandardItem(tr("振动分析"))
        for item in SUPPORTED_ANALYSIS_ITEMS + PENDING_ANALYSIS_ITEMS:
            list_item = QStandardItem(tr(item))
            list_item.setData(item, Qt.UserRole)
            group = vibration if item in {VIBRATION_RMS_ITEM, VIBRATION_SPEC_ITEM} else acoustic
            group.appendRow(list_item)
        self.analysis_model.appendRow(acoustic)
        self.analysis_model.appendRow(vibration)
        self.analysis_list.setModel(self.analysis_model)
        self.analysis_list.expandAll()
        self.analysis_list.header().hide()
        index = self.analysis_model.index(0, 0)
        self.analysis_list.setCurrentIndex(index)

        layout = QVBoxLayout()
        layout.addWidget(analysis_label)
        layout.addWidget(self.analysis_list)

        return layout

    def move_item_btn_layout(self):
        up_btn = QPushButton()
        down_btn = QPushButton()
        top_btn = QPushButton()
        bottom_btn = QPushButton()
        up_btn.setFixedSize(30, 30)
        down_btn.setFixedSize(30, 30)
        top_btn.setFixedSize(30, 30)
        bottom_btn.setFixedSize(30, 30)

        up_btn.setIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/select_analysis_model/up.svg"))
        up_btn.setIconSize(QSize(30, 30))
        down_btn.setIcon(
            QIcon(DEFAULT_DIR + "ui/ui_pic/select_analysis_model/down.svg")
        )
        down_btn.setIconSize(QSize(30, 30))
        top_btn.setIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/select_analysis_model/top.svg"))
        top_btn.setIconSize(QSize(30, 30))
        bottom_btn.setIcon(
            QIcon(DEFAULT_DIR + "ui/ui_pic/select_analysis_model/bottom.svg")
        )
        bottom_btn.setIconSize(QSize(30, 30))

        up_btn.clicked.connect(self.up_btn_clicked)
        down_btn.clicked.connect(self.down_btn_clicked)
        top_btn.clicked.connect(self.top_btn_clicked)
        bottom_btn.clicked.connect(self.bottom_btn_clicked)

        clear_btn = QPushButton()
        clear_btn.setToolTip(tr('清空'))
        clear_btn.setFixedSize(30, 30)
        clear_btn.setIcon(
            QIcon(DEFAULT_DIR + "ui/ui_pic/select_analysis_model/clear_icon.png")
        )
        clear_btn.setIconSize(QSize(26, 26))
        clear_btn.clicked.connect(lambda: self.select_list.clear_option_list(notify=True))

        layout = QVBoxLayout()
        layout.addWidget(top_btn)
        layout.addWidget(up_btn)
        layout.addWidget(down_btn)
        layout.addWidget(bottom_btn)
        layout.addStretch()
        layout.addWidget(clear_btn)
        layout.setContentsMargins(0, 30, 0, 0)

        return layout

    def create_select_list_layout(self):
        select_analysis_label = QLabel(tr('测试序列'))
        self.auto_analysis_box = QCheckBox(tr('自动分析'))
        self.auto_analysis_box.setChecked(True)
        if self.select_list.config:
            self.auto_analysis_box.setChecked(self.select_list.config[0].auto_analysis)
        self.auto_analysis_box.setLayoutDirection(Qt.RightToLeft)

        analysis_title_layout = QHBoxLayout()
        analysis_title_layout.addWidget(select_analysis_label)
        analysis_title_layout.addStretch()
        analysis_title_layout.addWidget(self.auto_analysis_box)

        layout = QVBoxLayout()
        layout.addLayout(analysis_title_layout)
        layout.addWidget(self.select_list)

        return layout

    def create_btn_layout(self):
        new_btn = QPushButton(tr('新建'))
        new_btn.clicked.connect(self.new_btn_clicked)
        new_btn.setMinimumWidth(100)

        load_btn = QPushButton(tr('导入'))
        load_btn.clicked.connect(self.load_btn_clicked)
        save_btn = QPushButton(tr('另存为'))
        save_btn.clicked.connect(self.save_btn_clicked)
        self.delete_config_btn = QPushButton(tr('删除'))
        self.delete_config_btn.clicked.connect(self._delete_queue_config)
        self.delete_config_btn.setMinimumWidth(100)
        ok_btn = QPushButton(tr('保存'))
        ok_btn.clicked.connect(self.ok_btn_clicked)
        install_dialog_enter_policy(self, ok_btn)
        load_btn.setMinimumWidth(100)
        save_btn.setMinimumWidth(100)
        ok_btn.setMinimumWidth(100)
        self._queue_action_buttons = (new_btn, load_btn, save_btn, ok_btn, self.delete_config_btn)

        layout = QHBoxLayout()
        layout.addStretch()
        layout.addWidget(new_btn)
        layout.addWidget(load_btn)
        layout.addWidget(save_btn)
        layout.addWidget(self.delete_config_btn)
        layout.addWidget(ok_btn)
        layout.setSpacing(20)

        return layout

    def _deletion_targets_current_queue(self, target):
        return bool(self.using_config_path) and queue_path_key(
            self.using_config_path, os.path.dirname(self.reference_scanner.queue_registry_path)
        ) == queue_path_key(target.path, os.path.dirname(self.reference_scanner.queue_registry_path))

    def _delete_queue_config(self):
        manager = ProductTestProjectConfigManager(
            self.reference_scanner.product_dir, self.reference_scanner.product_registry_path,
            self.reference_scanner.queue_registry_path,
        )
        dialog = ConfigDeleteDialog(
            ConfigDeletionService(manager), "queue", self,
            drafts=self.parent_draft_provider,
            busy=lambda: self._saving or self._deletion_is_blocked() or bool(self.deletion_busy and self.deletion_busy()),
            unsaved=lambda target: self._deletion_targets_current_queue(target) and self.dirty,
            completed=self._queue_config_deleted,
            failed=self._queue_deletion_failed,
        )
        try:
            dialog.exec_()
        finally:
            dialog.deleteLater()

    def _queue_config_deleted(self, target):
        if self._deletion_targets_current_queue(target):
            self.using_config_path = None
            self._new_target_path_selected = False
            self._pending_registration.clear()
            self.last_persisted_payload = None
            self._last_recording_only_notice = None
            self.select_list.clear_option_list(notify=False)
            self.dirty = False
            self.current_config_label.setText(tr('当前配置：未选择配置'))
        if self.deletion_completed:
            self.deletion_completed(target)

    def _deletion_is_blocked(self):
        if not self._deletion_blocked and self.deletion_error:
            message = self.deletion_error()
            if message:
                self._queue_deletion_failed(message)
        return self._deletion_blocked

    def _queue_deletion_failed(self, message):
        self._deletion_blocked = True
        for button in self._queue_action_buttons:
            button.setEnabled(False)
            button.setToolTip(message)
        if self.deletion_failed:
            self.deletion_failed(message)


    def load_btn_clicked(self):
        if not self._resolve_unsaved_changes():
            return
        default_dir = os.path.normpath(
            os.path.join(DEFAULT_DIR, "ui", "ui_config", "analysis_sequence_config")
        )
        try:
            os.makedirs(default_dir, exist_ok=True)
        except Exception:
            pass
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            tr('导入配置文件'),
            default_dir,
            filter="JSON Files (*.json)",
        )
        if file_path:
            try:
                self._validate_queue_suffix(file_path)
            except ValueError as error:
                QMessageBox.warning(self, tr('导入失败'), str(error))
                return
            try:
                file_path = file_path.replace("\\", "/")
                self.select_list.load_model_config(file_path)
                signals_blocked = self.auto_analysis_box.blockSignals(True)
                self.auto_analysis_box.setChecked(
                    self.select_list.config[0].auto_analysis if self.select_list.config else True
                )
                self.auto_analysis_box.blockSignals(signals_blocked)
                # Make "当前配置" reflect the real save target for 保存/确定.
                self.using_config_path = file_path
                self._new_target_path_selected = False
                self.dirty = False
                self.last_persisted_payload = None
                self._pending_registration.add(file_path)
                try:
                    self._register_saved_queue(file_path)
                except (OSError, UnicodeError, ValueError) as error:
                    # The imported queue is already on disk. Retain its draft
                    # and retry registration on Save without rewriting it.
                    self.dirty = True
                    self.default_logger.error(f"Failed to register imported queue {file_path}: {error}")
                    QMessageBox.warning(self, tr('导入队列注册失败'), str(error))
                self._update_current_config_label()
            except Exception as e:
                self.default_logger.error(
                    f"Unable to parse JSON data in {file_path}. {e}"
                )

    def new_btn_clicked(self):
        if not self._resolve_unsaved_changes():
            return
        default_dir = os.path.normpath(
            os.path.join(DEFAULT_DIR, "ui", "ui_config", "analysis_sequence_config")
        )
        try:
            os.makedirs(default_dir, exist_ok=True)
        except Exception:
            pass
        # Use a non-native dialog so we can control button text ("确认").
        dialog = QFileDialog(self, tr("新建配置文件"))
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        dialog.setFileMode(QFileDialog.AnyFile)
        dialog.setNameFilter("JSON Files (*.json)")
        dialog.setDefaultSuffix("json")
        dialog.setDirectory(default_dir)
        dialog.setLabelText(QFileDialog.Accept, tr("确认"))
        dialog.setLabelText(QFileDialog.Reject, tr("取消"))

        if dialog.exec_() != QDialog.Accepted:
            return
        selected = dialog.selectedFiles()
        file_path = selected[0] if selected else ""
        if not file_path:
            return
        # If user didn't type extension, default to .json
        if not os.path.splitext(file_path)[1]:
            file_path = file_path + ".json"
        try:
            self._validate_queue_suffix(file_path)
        except ValueError as error:
            QMessageBox.warning(self, tr('无法新建配置'), str(error))
            return
        file_path = file_path.replace("\\", "/")

        # Do NOT update main window registry here; only affect this dialog's save target.
        self.using_config_path = file_path
        self._new_target_path_selected = True
        self._update_current_config_label()

        # Start from empty config
        self.select_list.clear_option_list()
        self.dirty = False
        self.last_persisted_payload = None

    def format_config_data(self, config_data):
        config_data = copy.deepcopy(config_data)
        for item in config_data:
            item.auto_analysis = self.auto_analysis_box.isChecked()
            item.detail.pop(VE_RANGE_INDEX_CONFIG_KEY, None)

            item.analysis_list.pop("golden_sample_result_path", None)
            filtered_analysis = {}
            for k, v in item.analysis_list.items():
                if not isinstance(v, dict):
                    continue
                t = v.get("type")
                if t not in SUPPORTED_ANALYSIS_TYPES:
                    continue
                clean = dict(v)
                clean.pop("golden_sample_checked", None)
                clean.pop("golden_sample_result_path", None)
                filtered_analysis[k] = clean

            item.analysis_list.clear()
            item.analysis_list.update(filtered_analysis)
            item.display_sequence = [name for name in item.display_sequence if name in filtered_analysis]

        save_config = [x.config_info for x in config_data]
        return save_config

    def save_btn_clicked(self):
        validation_error = _recording_preview_validation_error(
            self.select_list.config
        )
        if validation_error:
            QMessageBox.warning(self, tr('警告'), validation_error)
            return
        save_config = self.format_config_data(self.select_list.config)
        if not save_config:
            QMessageBox.warning(self, tr('警告'), tr('没有配置测试内容'))
            return

        default_dir = os.path.normpath(
            os.path.join(DEFAULT_DIR, "ui", "ui_config", "analysis_sequence_config")
        )
        try:
            os.makedirs(default_dir, exist_ok=True)
        except Exception:
            pass
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            tr('另存为'),
            default_dir,
            filter="JSON Files (*.json)",
        )
        if file_path:
            if self._save_queue(file_path, explicit=True) in {"saved", "unchanged"}:
                self.using_config_path = file_path
                self._new_target_path_selected = False
                self._update_current_config_label()

    def ok_btn_clicked(self):
        if not self._save_current_config_explicitly():
            return
        self._allow_close = True
        self.close()
        self._allow_close = False

class OptionList(QListView):

    def __init__(self, logger, using_config_path, mic=None, speaker=None, mic_channels=None, speaker_channels=None, *, ve_profile_provider=None):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.select_analysis_model = QStandardItemModel()
        self.setModel(self.select_analysis_model)
        self.setItemDelegate(AnalysisItemDelegate(self))
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self.show_context_menu)
        self.select_analysis_model.dataChanged.connect(self.is_edit_model_item)

        self.default_logger = logger
        # speaker arguments are inert compatibility inputs.
        self.mic = mic
        self.ve_profile_provider = ve_profile_provider
        self.mic_channels = self._normalize_channels(mic_channels)
        self.wav_channels = None
        self.channel_provider = None
        self.row_num = None
        self.darpflag = None
        self.sound_item_type = None
        self.start_row_number = None
        self.old_name = None
        self.press_time = None
        self.is_edit_item = True
        self.index_num = None
        self.config = list()
        self.drop_is_accept = True
        self.signal_len = 0
        self._on_config_changed = None
        self.load_model_config(using_config_path)

        self.mousePressEvent = self.mousepressevent
        self.mouseReleaseEvent = self.mousereleaseevent
        self.dragEnterEvent = self.dragenterevent
        self.dragMoveEvent = self.dragmoveevent
        self.dropEvent = self.dropevent

    @staticmethod
    def _normalize_channels(channels):
        out = []
        try:
            for ch in (channels or []):
                out.append(int(ch))
        except Exception:
            out = []
        out = sorted(set(out))
        if not out:
            out = [0]
        return out

    def set_change_notifier(self, on_config_changed):
        self._on_config_changed = on_config_changed

    def _notify_config_changed(self):
        if not callable(self._on_config_changed):
            return
        try:
            self._on_config_changed()
        except Exception as exc:
            self.default_logger.warning(f"Failed to notify config change. {exc}")

    def itemmove(self, index):
        if self.index_num is None or not index:
            return
        item_index = self.model().index(self.index_num, 0)
        text = self.model().itemFromIndex(item_index).text()
        new_item = QStandardItem(text)
        new_item.setIcon(
            QIcon(DEFAULT_DIR + "ui/ui_pic/select_analysis_model/blank_icon.png")
        )
        if index == "top":
            if self.index_num == 0:
                return
            self.update_at_itemmove(
                1,
                new_item,
                self.index_num + 1,
                self.config[0].display_sequence,
                self.index_num,
                1,
            )
            self.index_num = 1
        elif index == "bottom" and self.index_num != 0:
            self.update_at_itemmove(
                self.model().rowCount(),
                new_item,
                self.index_num,
                self.config[0].display_sequence,
                self.index_num,
                self.model().rowCount() - 1,
            )
            self.index_num = self.model().rowCount() - 1
        elif index == "up" and self.index_num != 1 and self.index_num != 0:
            self.update_at_itemmove(
                self.index_num - 1,
                new_item,
                self.index_num + 1,
                self.config[0].display_sequence,
                self.index_num,
                self.index_num - 1,
            )
            self.index_num -= 1
        elif (
            index == "down"
            and self.index_num != self.model().rowCount() - 1
            and self.index_num != 0
        ):
            self.update_at_itemmove(
                self.index_num + 2,
                new_item,
                self.index_num,
                self.config[0].display_sequence,
                self.index_num,
                self.index_num + 1,
            )
            self.index_num += 1
        self._notify_config_changed()
        self.setCurrentIndex(self.model().index(self.index_num, 0))

    def update_at_itemmove(
        self, insert_index, new_item, pop_index, list: list, old_item_num, new_item_num
    ):
        self.model().insertRow(insert_index, new_item)
        self.model().removeRow(pop_index)
        self.swap_list_index(list, old_item_num, new_item_num)

    def show_context_menu(self, pos):
        index = self.indexAt(pos)
        if index.isValid():
            menu = QMenu(self)
            menu.setStyleSheet(stylesheet(ui_style_const.main_window_menubar_style))
            open_action = QAction(tr('打开'), self)
            open_action.triggered.connect(lambda: self.show_dialog(index.data()))
            delete_action = QAction(tr('删除'), self)
            delete_action.triggered.connect(lambda: self.delete_item(index))
            rename_action = QAction(tr('重命名'), self)
            rename_action.triggered.connect(lambda: self.rename_item(index))

            self.old_name = index.data()
            self.disabled_rename_action(index, rename_action)

            menu.addAction(open_action)
            menu.addAction(delete_action)
            menu.addAction(rename_action)
            menu.exec_(self.mapToGlobal(pos))

    def disabled_rename_action(self, index, action):
        if index.row() == 0:
            action.setEnabled(False)
        else:
            action.setEnabled(True)




    def show_dialog(self, name):
        model = QDialog(self)
        if not self.config:
            return

        if name == self.config[0].name:
            if self.config[0].mode == "RECORD_ONLY":
                model = RecordConfigWindow(
                    self.config[0].detail,
                    mic=self.mic,
                    ve_profile_provider=self.ve_profile_provider,
                )
            else:
                return

            result = model.exec()
            if result is not None:
                self.config[0].detail = result
                self.signal_len = int(result["total_time"] * result["sample_rate"])
                self._notify_config_changed()
            return

        if name in self.config[0].display_sequence:
            prev_config_file = DEFAULT_DIR + "ui/ui_config/sequence_config.json"
            if name not in self.config[0].analysis_list:
                return
            cfg = self.config[0].analysis_list.get(name) or {}
            analysis_type = cfg.get("type")
            if analysis_type not in SUPPORTED_ANALYSIS_TYPES:
                return
            config_manager = ConfigManager(prev_config_file)
            config_manager.config = self.config[0].analysis_list
            model = self.create_config_dialog(model, config_manager, name, analysis_type, self.signal_len)
            if model is None:
                return
            model.setWindowTitle(analysis_item_name(name))
            if model.exec_() == QDialog.Accepted:
                config_data = model.get_accepted_config()
                self.add_config(name, config_data)

    def create_config_dialog(
        self, model: QDialog, config_manager: ConfigManager, name, type, signal_len
    ):
        available_channels, uses_wav_channels = _available_channels(self, type)
        if not available_channels:
            _missing_channels(self, type)
            return None
        acquisition_config = getattr(self, "config", ())
        mode = getattr(acquisition_config[0], "mode", None) if acquisition_config else None
        allow_multiple_channels = (
            mode == "RECORD_ONLY" and type in MULTI_CHANNEL_ANALYSIS_TYPES
        )
        restrict_analysis_channel = False
        if type in {"SPL", "Spec", "VIBRATION_SPEC", "FBA"}:
            if mode == "RECORD_ONLY":
                restrict_analysis_channel = True
            else:
                self.default_logger.warning(
                    f"Cannot open {type} config for unsupported acquisition mode: {mode}"
                )
                return None
        if type == "VIBRATION_RMS":
            dialog = VibrationRmsConfigWindow(
                config_manager, name, available_channels, self.config[0].detail,
            )
        elif type == "AI":
            dialog = AIConfigWindow(
                config_manager, name,
                model_catalog=AiModelCatalog(model_consts.DATABASE_PATH, DEFAULT_DIR),
                available_channels=available_channels,
            )
        elif type == "SPL":
            dialog = SplConfigWindow(
                config_manager,
                name,
                available_channels=available_channels,
                restrict_analysis_channel=restrict_analysis_channel,
                allow_multiple_channels=allow_multiple_channels,
            )
        elif type in {"Spec", "VIBRATION_SPEC"}:
            dialog = SpecConfigWindow(
                config_manager,
                name,
                available_channels=available_channels,
                restrict_analysis_channel=restrict_analysis_channel,
                allow_multiple_channels=allow_multiple_channels,
                analysis_type=type,
            )
        elif type == "RSC":
            dialog = ReferenceSpectrumConfigWindow(
                config_manager,
                name,
                available_channels=available_channels,
            )
        elif type == "LP":
            dialog = LPConfigWindow(
                config_manager, name, available_channels=available_channels,
                allow_multiple_channels=allow_multiple_channels,
            )
        elif type == "FBA":
            dialog = FbaConfigWindow(
                config_manager,
                name,
                available_channels=available_channels,
                restrict_analysis_channel=restrict_analysis_channel,
                allow_multiple_channels=allow_multiple_channels,
            )
        elif type == "FFT":
            dialog = FftConfigWindow(
                config_manager,
                name,
                available_channels=available_channels,
                allow_multiple_channels=allow_multiple_channels,
            )
        elif type in {"SHRP", "ROUGH", "FLUC"}:
            dialog = SoundQualityConfigWindow(
                config_manager, name, type,
                available_channels=available_channels,
                allow_multiple_channels=allow_multiple_channels,
            )
        elif type == "LOUD":
            dialog = LoudnessConfigWindow(
                config_manager,
                name,
                available_channels=available_channels,
                allow_multiple_channels=allow_multiple_channels,
            )
        else:
            return None
        if uses_wav_channels:
            _show_wav_channel_labels(dialog, self.config[0].analysis_list.get(name))
        return dialog

    def init_config_info(self, config_file):
        code, config_info = LoadUiConfig.load_data_from_json(config_file)
        if code != 0:
            self.default_logger.error(
                f"Failed to load the default config file. {config_info}"
            )
            return
        if not config_info:
            return

        try:
            validate_sequence_config(config_info)
        except ValueError as exc:
            self.default_logger.error(str(exc))
            QMessageBox.warning(self, tr('不支持的测试队列'), str(exc))
            return

        for i in config_info:
            key, value = next(iter(i.items()))
            sequence_config = SequenceData(key)
            sequence_config.analysis_channel_basis = value.get("analysis_channel_basis")
            sequence_config.name = value.get("acq", {}).get("name", None)
            sequence_config.mode = value.get("acq", {}).get("mode", None)
            sequence_config.detail = value.get("acq", {}).get("detail", {})

            if sequence_config.mode in {"PLAY_AND_RECORD", "IMPORT_STIMULUS_AUDIO"}:
                sequence_config.name = SUPPORTED_ACQ_ITEMS[0]
                sequence_config.mode = "RECORD_ONLY"
            if sequence_config.mode not in SUPPORTED_ACQ_MODES:
                sequence_config.name = SUPPORTED_ACQ_ITEMS[0]
                sequence_config.mode = "RECORD_ONLY"
                sequence_config.detail = {
                    "total_time": 4.0,
                    "sample_rate": 44100,
                    "use_streaming_recording": False,
                    RECORDING_PREVIEW_TIME_MODE_CONFIG_KEY: PREVIEW_TIME_MODE_RELATIVE_LATEST,
                    model_consts.RECORDING_ROOT_CONFIG_KEY: "",
                }
            else:
                try:
                    preview_time_mode = resolve_recording_preview_time_mode(
                        sequence_config.detail
                    )
                except ValueError as exc:
                    if not isinstance(sequence_config.detail, Mapping):
                        self.default_logger.error(
                            f"Failed to load the default config file. {exc}"
                        )
                        self.clear_option_list()
                        return
                    preview_time_mode = sequence_config.detail.get(
                        RECORDING_PREVIEW_TIME_MODE_CONFIG_KEY
                    )
                # Own the loaded detail and retain fields belonging to other
                # recording features. Invalid explicit values remain repairable.
                detail = copy.deepcopy(sequence_config.detail)
                detail.setdefault("total_time", 4.0)
                if (self.mic or {}).get("backend") != VE_BACKEND:
                    detail.setdefault("sample_rate", 44100)
                detail.setdefault("use_streaming_recording", False)
                detail[RECORDING_PREVIEW_TIME_MODE_CONFIG_KEY] = preview_time_mode
                detail.setdefault(model_consts.RECORDING_ROOT_CONFIG_KEY, "")
                for key in tuple(detail):
                    if key.startswith("monitor_"):
                        del detail[key]
                sequence_config.detail = detail

            self.sound_item_type = sequence_config.name.lstrip()

            i_analysis_list = value.get("analysis_list", {})
            i_analysis_list.pop("default_ai", None)
            i_analysis_list.pop("golden_sample_result_path", None)
            sequence_config.auto_analysis = bool(i_analysis_list.pop("auto_analysis", True))

            raw_display = i_analysis_list.pop("display_sequence", [])

            filtered_analysis_list = {}
            for item_name, item_cfg in i_analysis_list.items():
                if not isinstance(item_cfg, dict):
                    continue
                item_type = item_cfg.get("type")
                if item_type not in SUPPORTED_ANALYSIS_TYPES:
                    continue
                clean_cfg = dict(item_cfg)
                clean_cfg.pop("golden_sample_checked", None)
                clean_cfg.pop("golden_sample_result_path", None)
                filtered_analysis_list[item_name] = clean_cfg

            filtered_display = [
                name for name in raw_display if name in filtered_analysis_list
            ]

            sequence_config.analysis_list.update(filtered_analysis_list)
            sequence_config.display_sequence = filtered_display
            self.config.append(sequence_config)

            rate = sequence_config.detail.get("sample_rate", 44100)
            duration = sequence_config.detail.get("total_time", 4.0)
            if type(rate) is int and isinstance(duration, (int, float)):
                self.signal_len = duration * rate
            else:
                self.signal_len = 0

    def clear_option_list(self, *, notify=False):
        self.config = list()
        self.index_num = None
        self.data_struct.clear_fft_and_stft_flag()
        self.model().clear()
        self.sound_item_type = None
        self.drop_is_accept = True
        if notify:
            self._notify_config_changed()

    def load_model_config(self, config_path):
        if not config_path:
            self.clear_option_list()
            return
        if not isinstance(config_path, (str, bytes, os.PathLike)):
            self.default_logger.warning(
                f"Invalid config_path for OptionList.load_model_config: {config_path!r}"
            )
            self.clear_option_list()
            return
        if os.path.exists(config_path):
            self.clear_option_list()
            self.init_config_info(config_path)
        else:
            self.default_logger.warning(f"Config file does not exist: {config_path!r}")
            self.clear_option_list()
            return
        for config in self.config:
            if config.mode:
                mode_item = QStandardItem(config.name)
                mode_item.setIcon(
                    QIcon(
                        DEFAULT_DIR + "ui/ui_pic/select_analysis_model/blank_icon.png"
                    )
                )
                self.model().appendRow(mode_item)
            else:
                continue
            model_item_list = self.config[0].display_sequence
            for item_name in model_item_list:
                self.data_struct.add_stft_or_fft_count(
                    self.config[0].analysis_list[item_name]["type"]
                )
                list_item = QStandardItem(item_name)
                list_item.setIcon(
                    QIcon(
                        DEFAULT_DIR
                        + "ui/ui_pic/select_analysis_model/blank_icon.png"
                    )
                )
                self.model().appendRow(list_item)

    def add_config(self, class_name, config_data):
        if class_name in self.config[0].analysis_list:
            current = self.config[0].analysis_list[class_name]
            if current.get("type") == "AI":
                for field in ("analysis_channels", "model_id", "model_version", "model_digest"):
                    current.pop(field, None)
            current.update(config_data)
        else:
            self.config[0].analysis_list[class_name] = config_data
        self._notify_config_changed()

    def delete_item(self, index):
        if index.data().lstrip() == self.sound_item_type:
            self.clear_option_list(notify=True)
            return
        self.config[0].display_sequence.remove(index.data())
        self.data_struct.minus_stft_or_fft_count(
            self.config[0].analysis_list[index.data()]["type"]
        )
        self.delete_item_config(index.data())
        model = self.model()
        model.removeRow(index.row())
        self.index_num = None
        self._notify_config_changed()


    def delete_item_config(self, name):
        if not name:
            return
        if name in self.config[0].analysis_list:
            del self.config[0].analysis_list[name]

    def rename_item(self, index):
        self.is_update_config = True
        self.edit(index)

    def update_model_list(
        self,
        config: dict,
        new_item: QStandardItem,
        old_index,
        new_index,
        step_index: bool,
    ):
        if not new_item or old_index == 0:
            self.setCurrentIndex(self.model().index(0, 0))
            return
        else:
            if new_index == 0:
                self.model().insertRow(1, new_item)
                new_index = 1
                self.start_row_number = 1
            else:
                self.model().insertRow(new_index, new_item)
            if step_index:
                self.model().removeRow(old_index)
                self.swap_list_index(
                    config["display_sequence"], old_index, new_index - 1
                )
                self.start_row_number = new_index - 1
            else:
                self.model().removeRow(old_index + 1)
                self.swap_list_index(config["display_sequence"], old_index, new_index)
                if new_index != 0:
                    self.start_row_number = new_index
        self.setCurrentIndex(self.model().index(self.start_row_number, 0))
        self._notify_config_changed()


    def set_model_data(self, index: QModelIndex, name):
        self.is_edit_item = False
        self.model().setData(index, name)

    def update_config_data(self, old_name, new_name, list):
        if not new_name in list:
            if old_name in self.config[0].analysis_list:
                value = self.config[0].analysis_list.pop(old_name)
                self.config[0].analysis_list[new_name] = value
            index = list.index(old_name)
            list[index] = new_name

    def is_edit_model_item(self, topLeft, bottomRight, roles):
        if Qt.EditRole in roles:
            for row in range(topLeft.row(), bottomRight.row() + 1):
                index = self.model().index(row, topLeft.column())
            self.on_data_changed(index, self.is_edit_item)

    def on_data_changed(self, index: QModelIndex, is_edit_item):
        if is_edit_item is False:
            self.is_edit_item = True
            return
        new_name = self.model().data(index)
        really_new_name = new_name.replace(" ", "")
        if new_name != self.old_name and really_new_name:
            if new_name in self.config[0].display_sequence:
                QMessageBox.warning(self, tr('警告'), tr('项目名称重复，请重新输入！'))
                self.set_model_data(index, self.old_name)
                return
            if self.is_update_config:
                self.update_config_data(
                    self.old_name, new_name, self.config[0].display_sequence
                )
                self.is_update_config = False
            self.old_name = new_name
            self._notify_config_changed()
        else:
            if new_name == self.old_name:
                return
            self.set_model_data(index, self.old_name)

    def swap_list_index(self, list: list, old_index, new_index):
        if old_index == new_index or not list:
            return
        old_index -= 1
        new_index -= 1
        old_name = list[old_index]
        list.pop(old_index)
        list.insert(new_index, old_name)

    def mousepressevent(self, e):
        index = self.indexAt(e.pos())
        if Qt.LeftButton == e.button():
            if index.isValid():
                self.darpflag = True
                self.start_index = index
                self.start_row_number = index.row()
        if Qt.RightButton == e.button():
            self.setCurrentIndex(self.indexAt(e.pos()))
            self.index_num = index.row()
        e.accept()

    def mousereleaseevent(self, e):
        if Qt.LeftButton != e.button():
            return
        t1 = time()
        if self.press_time != None:
            time_area = t1 - self.press_time
            if time_area > 0.3:
                self.row_num = None
        self.press_time = t1
        index = self.indexAt(e.pos())
        self.setCurrentIndex(index)
        row_number = index.row()
        if row_number == -1:
            self.index_num = None
        if self.darpflag:
            text = self.start_index.data()
            new_item = QStandardItem(text)
            new_item.setIcon(
                QIcon(
                    DEFAULT_DIR + "ui/ui_pic/select_analysis_model/blank_icon.png"
                )
            )
            if row_number == -1:
                self.update_model_list(
                    self.config[0].analysis_list,
                    new_item,
                    self.start_row_number,
                    self.model().rowCount(),
                    True,
                )
            else:
                if row_number > self.start_row_number:
                    self.update_model_list(
                        self.config[0].analysis_list,
                        new_item,
                        self.start_row_number,
                        row_number,
                        True,
                    )
                elif row_number < self.start_row_number:
                    self.update_model_list(
                        self.config[0].analysis_list,
                        new_item,
                        self.start_row_number,
                        row_number,
                        False,
                    )
            # Update the starting item name and index number, and end the drag-and-drop state
            self.start_item_name = new_item.text()
            self.index_num = self.start_row_number
            self.darpflag = False
        if self.row_num == row_number & row_number != -1:
            name_str = self.model().itemFromIndex(index).text()
            self.show_dialog(name_str)
            self.row_num = None
        else:
            self.row_num = row_number
        e.accept()

    def dragenterevent(self, event):
        if not event.mimeData().hasText():
            event.ignore()
            return

        text = event.mimeData().text().lstrip()
        allowed_texts = set(SUPPORTED_ACQ_ITEMS + SUPPORTED_ANALYSIS_ITEMS)

        self.drop_is_accept = True
        if text not in allowed_texts:
            self.drop_is_accept = False
        elif text in SUPPORTED_ACQ_ITEMS and self.sound_item_type:
            self.drop_is_accept = False
        elif not self.sound_item_type and text not in SUPPORTED_ACQ_ITEMS:
            self.drop_is_accept = False

        event.accept()

    def dragmoveevent(self, event):
        if event.mimeData().hasText():
            event.accept()
        else:
            event.ignore()

    def dropevent(self, event):
        if not event.mimeData().hasText():
            event.ignore()
            return

        text = event.mimeData().text().lstrip()
        if self.drop_is_accept is False:
            if text in SUPPORTED_ACQ_ITEMS:
                QMessageBox.warning(self, tr('警告'), tr('已选择测试模式'))
            elif not self.config:
                QMessageBox.warning(self, tr('警告'), tr('请选择测试模式'))
            else:
                QMessageBox.warning(self, tr('警告'), tr('当前模式不支持此功能'))
            self.drop_is_accept = True
            return

        self.add_queue_item(text)
        event.accept()

    def add_queue_item(self, text):
        if text in SUPPORTED_ACQ_ITEMS:
            if self.config:
                QMessageBox.warning(self, tr('警告'), tr('已选择测试模式'))
                return
            self.set_sound_item(text)
        elif text in SUPPORTED_ANALYSIS_ITEMS:
            if not self.config:
                QMessageBox.warning(self, tr('警告'), tr('请选择测试模式'))
                return
            self.set_new_analysis_config(text)

    def set_sound_item(self, item_text):
        if item_text not in SUPPORTED_ACQ_ITEMS:
            return

        list_item = QStandardItem(item_text)
        list_item.setIcon(
            QIcon(DEFAULT_DIR + "ui/ui_pic/select_analysis_model/blank_icon.png")
        )

        if self.config:
            seq_name_list = [seq.seq_name for seq in self.config]
            count = len(seq_name_list)
            while True:
                seq_name = "seq" + str(count)
                if seq_name not in seq_name_list:
                    break
                count += 1
        else:
            seq_name = "seq1"

        seq_item = SequenceData(seq_name)
        seq_item.name = item_text

        seq_item.mode = "RECORD_ONLY"
        seq_item.detail = {
            "total_time": 4.0,
            "sample_rate": 44100,
            "use_streaming_recording": False,
            RECORDING_PREVIEW_TIME_MODE_CONFIG_KEY: PREVIEW_TIME_MODE_RELATIVE_LATEST,
            model_consts.RECORDING_ROOT_CONFIG_KEY: "",
        }
        profile_key = recording_profile_key(self.mic)
        if profile_key is not None:
            try:
                defaults = RecordingDefaultsStore().load(profile_key)
            except (OSError, UnicodeError, ValueError) as exc:
                self.default_logger.warning(
                    f"Failed to load recording defaults for {profile_key}: {exc}"
                )
                QMessageBox.warning(self, tr('设置警告'), tr('默认配置读取失败，已使用原有默认参数'))
            else:
                seq_item.detail.update(defaults)
        self.signal_len = seq_item.detail.get(
            "total_time", 4.0
        ) * seq_item.detail.get("sample_rate", 44100)

        self.config.append(seq_item)
        self.sound_item_type = item_text
        self.model().insertRow(0, list_item)
        self._notify_config_changed()

    def set_new_analysis_config(self, item_text):
        kind = _item_type(item_text)
        channels, _ = _available_channels(self, kind)
        if not channels:
            _missing_channels(self, kind)
            return
        count = 1
        item_exist = self.model().findItems(item_text + f"{count}")
        while item_exist:
            count += 1
            item_exist = self.model().findItems(item_text + f"{count}")
        list_item = QStandardItem(item_text + f"{count}")
        list_item.setIcon(
            QIcon(DEFAULT_DIR + "ui/ui_pic/select_analysis_model/blank_icon.png")
        )
        self.model().insertRow(self.model().rowCount(), list_item)
        list_item_text = list_item.text()
        self.config[0].display_sequence.append(list_item_text)
        self.get_item_default_config(item_text, list_item_text, channels)
        self.data_struct.add_stft_or_fft_count(item_text)
        self._notify_config_changed()

    def get_item_default_config(self, item_text, list_item_text, channels=None):
        if not item_text or not list_item_text:
            return

        analysis_type = _item_type(item_text)
        if analysis_type not in SUPPORTED_ANALYSIS_TYPES:
            return

        default_config_file = DEFAULT_DIR + "ui/ui_config/analysis_default_config.json"
        code, data = LoadUiConfig.load_data_from_json(default_config_file)
        if code != 0:
            self.default_logger.error(f"Failed to load the default config file. {data}")
            if analysis_type not in {
                "SPL", "Spec", "FBA", "FFT", "LOUD", "SHRP", "ROUGH", "FLUC", "AI",
                "VIBRATION_RMS", "VIBRATION_SPEC",
            }:
                return
            data = {}

        default_of_type = dict(data.get(analysis_type, {}))
        if analysis_type == "VIBRATION_RMS":
            default_of_type = {**VibrationRmsConfigWindow.DEFAULT_CONFIG, **default_of_type}
        elif analysis_type == "AI":
            default_of_type = {**AIConfigWindow.DEFAULT_CONFIG, **default_of_type}
            default_of_type.pop("analysis_channels", None)
            if channels:
                default_of_type["analysis_channel"] = channels[0]
        elif analysis_type == "SPL":
            default_of_type = SplConfigWindow.new_item_default_config(
                default_of_type
            )
        elif analysis_type == "VIBRATION_SPEC":
            default_of_type = {
                **SpecConfigWindow.VIBRATION_DEFAULT_CONFIG,
                **default_of_type,
                "freq_scale_type": "linear",
                "limit_checked": False,
            }
        elif analysis_type == "Spec":
            default_of_type = {
                **SpecConfigWindow.DEFAULT_CONFIG,
                **default_of_type,
            }
        elif analysis_type == "FBA":
            default_of_type = {
                **FbaConfigWindow.DEFAULT_CONFIG,
                **default_of_type,
            }
        elif analysis_type == "FFT":
            default_of_type = {
                **FftConfigWindow.DEFAULT_CONFIG,
                **default_of_type,
            }
        elif analysis_type in {"SHRP", "ROUGH", "FLUC"}:
            default_of_type = SoundQualityConfigWindow.merge_with_defaults(analysis_type, default_of_type)
        elif analysis_type == "LOUD":
            default_of_type = LoudnessConfigWindow.merge_with_defaults(
                default_of_type
            )
        if (
            getattr(self.config[0], "mode", None) == "RECORD_ONLY"
            and analysis_type in MULTI_CHANNEL_ANALYSIS_TYPES
        ):
            selected_channels = channels if channels is not None else _available_channels(self, analysis_type)[0]
            if self.wav_channels is not None or self.config[0].analysis_channel_basis == "wav":
                selected_channels = selected_channels[:1]
            if selected_channels:
                default_of_type["analysis_channel"] = selected_channels[0]
                default_of_type["analysis_channels"] = selected_channels
        default_of_type.pop("golden_sample_checked", None)
        default_of_type.pop("golden_sample_result_path", None)
        self.config[0].analysis_list[list_item_text] = default_of_type
        self.config[0].analysis_list[list_item_text]["type"] = analysis_type


class AnalysisModel(QStandardItemModel):

    def mimeTypes(self):
        return ["text/plain"]

    def mimeData(self, indexes):
        mime_data = super().mimeData(indexes)
        texts = [index.data(Qt.UserRole) or index.data(Qt.DisplayRole)
                 for index in indexes if index.isValid()]
        mime_data.setText("\n".join(texts))
        return mime_data

    def flags(self, index):
        default_flags = super().flags(index)

        if not index.isValid():
            return default_flags

        item_name = index.data(Qt.UserRole) or index.data(Qt.DisplayRole)
        if not index.parent().isValid() or item_name in PENDING_ANALYSIS_ITEMS:
            return default_flags & ~Qt.ItemIsDragEnabled

        return default_flags | Qt.ItemIsDragEnabled


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AnalysisModelSelect()
    window.show()
    sys.exit(app.exec_())
