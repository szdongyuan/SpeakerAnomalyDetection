import os
import re
import sys
import json
import copy
from datetime import datetime

from PyQt5.QtCore import Qt, QModelIndex, QSize
from PyQt5.QtGui import QColor, QIcon, QStandardItemModel, QStandardItem
from PyQt5.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QApplication, QFileDialog, QStyledItemDelegate
from time import time

from base.language_manager import english_active, translate
from base.data_struct.data_deal_struct import DataDealStruct
from base.data_struct.golden_sample_context import create_golden_analysis_input, create_golden_context
from base.data_struct.sequence_data import SequenceData
from base.file_ops import FileOps
from base.load_config import ConfigManager, LoadUiConfig
from base.log_manager import LogManager
from base.output_calibration import resolve_output_amplitude
from base.recording_calibration_snapshot import build_recording_wav_calibration_metadata
from base.soundcard_calibration_manager import (
    AnalysisV2paBatch,
    resolve_analysis_v2pa_factor_for_channel,
)
from base.acquisition_recording_defaults import (
    load_acquisition_defaults,
    normalize_play_record_detail,
    normalize_record_only_detail,
)
from base.audio_sample_rate import resolve_duplex_sample_rate, resolve_input_sample_rate
from base.stimulus_resolver import (
    required_stimulus_wav_key,
    resolve_stimulus_wav_path,
    set_data_struct_stimulus_signal as _safe_set_data_struct_stimulus_signal,
)
from base.soundcard_audio_processor import SoundcardAudioProcessor
from consts import ui_style_const
from consts.acoustic_analysis.common_consts import (
    GOLDEN_SAMPLE_CHECKED_KEY,
    GOLDEN_SAMPLE_RESULT_PATH_KEY,
)
from consts.excel_export_consts import SAVE_ITEM_OUTPUTS_KEY
from consts.running_consts import DEFAULT_DIR
from ui.industrial_theme import EDITOR, panel, size_editor, title_bar
from ui.acquisition_config_window import (
    RecordConfigWindow,
    PlayRecordConfigWindow,
    ImportAudioConfigWindow,
    ImportStimulusAudioConfigWindow,
)

from ui.custom_ui_widget.context_menu import ContextMenu, queue_icon
from ui.custom_ui_widget.widgets import Label, CheckBox, ListView, TreeView, PushButton, MessageBox
from ui.sequence.item_labels import ACQUISITION_LABELS, ANALYSIS_LABELS, analysis_display_name
from ui.ui_analysis_config.ai_config_dialog import AIConfigWindow
from ui.ui_analysis_config.fr_config_dialog import FrConfigWindow
from ui.ui_analysis_config.hd_config_dialog import HdConfigWindow
from ui.ui_analysis_config.lp_config_dialog import LPConfigWindow
from ui.ui_analysis_config.pattern_match_config_dialog import PatternMatchConfigWindow
from ui.ui_analysis_config.pd_config_dialog import PDConfigWindow
from ui.ui_analysis_config.perceptual_rb_config_dialog import PerceptualRbConfigWindow
from ui.ui_analysis_config.pipeline_pd_pm_config import PipelinePdPmConfigWindow
from ui.ui_analysis_config.rb_config_dialog import RbConfigWindow
from ui.ui_analysis_config.reference_spectrum_config_dialog import ReferenceSpectrumConfigWindow
from ui.ui_analysis_config.spec_config_dialog import SpecConfigWindow
from ui.ui_analysis_config.spl_config_dialog import SplConfigWindow
from ui.ui_analysis_config.fba_config_dialog import FbaConfigWindow
from ui.ui_analysis_config.fft_config_dialog import FftConfigWindow
from ui.ui_analysis_config.loudness_config_dialog import LoudnessConfigWindow
from ui.signal_analysis_window import get_class_mapping
from ui.ui_analysis_config.excel_config_dialog import ExcelConfigWindow
from ui.ui_analysis_config.polarity_config_dialog import PolarityConfigWindow
from base.core_algorithm.polarity import DEFAULT_POLARITY_CONFIG
from base.polarity_messages import POLARITY_ITEM_LABEL, reason_text
from base.polarity_reference import (
    create_reference_metadata, is_supported_polarity_stimulus, reference_wav_path_for_json,
)
from ui.ui_src import ui_resources

GOLDEN_SAMPLE_ANALYSIS_TYPES_REQUIRING_V2PA = {"SPLF", "PRB"}


def _delete_excel_selection_item(analysis_list, name):
    if not isinstance(analysis_list, dict):
        return
    for config in analysis_list.values():
        if not isinstance(config, dict) or config.get("type") != "Excel":
            continue
        save_items = config.get("save_items")
        if isinstance(save_items, list):
            config["save_items"] = [item for item in save_items if item != name]
        save_item_outputs = config.get(SAVE_ITEM_OUTPUTS_KEY)
        if isinstance(save_item_outputs, dict):
            save_item_outputs.pop(name, None)


def _rename_excel_selection_item(analysis_list, old_name, new_name):
    if not isinstance(analysis_list, dict):
        return
    for config in analysis_list.values():
        if not isinstance(config, dict) or config.get("type") != "Excel":
            continue
        save_items = config.get("save_items")
        if isinstance(save_items, list):
            config["save_items"] = [
                new_name if item == old_name else item for item in save_items
            ]
        save_item_outputs = config.get(SAVE_ITEM_OUTPUTS_KEY)
        if isinstance(save_item_outputs, dict) and old_name in save_item_outputs:
            outputs = save_item_outputs.pop(old_name)
            save_item_outputs[new_name] = outputs


def _safe_dialog_attr(obj, name, default=None):
    try:
        return getattr(obj, name, default)
    except RuntimeError as exc:
        if "super-class __init__()" in str(exc):
            return default
        raise


def _resolve_golden_sample_runtime_sample_rate(dialog, data_struct):
    select_list = _safe_dialog_attr(dialog, "select_list", None)
    mic = _safe_dialog_attr(dialog, "mic", None)
    speaker = _safe_dialog_attr(dialog, "speaker", None)
    if mic is None and select_list is not None:
        mic = _safe_dialog_attr(select_list, "mic", None)
    if speaker is None and select_list is not None:
        speaker = _safe_dialog_attr(select_list, "speaker", None)
    return resolve_duplex_sample_rate(mic, speaker)


def _detail_total_time(detail):
    if not isinstance(detail, dict):
        return 0
    stimulus_info = detail.get("stimulus_info")
    if isinstance(stimulus_info, dict) and stimulus_info.get("total_time") is not None:
        value = stimulus_info.get("total_time")
    else:
        value = detail.get("total_time", 0)
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0


def _signal_len_from_rate(detail, sample_rate):
    try:
        resolved_rate = int(sample_rate)
    except (TypeError, ValueError):
        return 0
    if resolved_rate <= 0:
        return 0
    total_time = _detail_total_time(detail)
    if total_time <= 0:
        return 0
    return int(total_time * resolved_rate)


def _operation_sequence_signal_len(mode, detail, mic=None, speaker=None):
    if mode == "RECORD_ONLY":
        if bool((detail or {}).get("monitor_playback", False)):
            result = resolve_duplex_sample_rate(mic, speaker)
        else:
            result = resolve_input_sample_rate(mic)
    elif mode == "PLAY_AND_RECORD":
        result = resolve_duplex_sample_rate(mic, speaker)
    else:
        return 0
    if not result.ok:
        return 0
    return _signal_len_from_rate(detail, result.sample_rate)


class AnalysisModelSelect(QDialog):

    def __init__(self, using_config_path, mic=None, speaker=None, mic_channels=None):
        super().__init__()
        # When main window has no active config selected ("无配置"), using_config_path can be None.
        # Fall back to the built-in default sequence config so the test-queue window can still open.
        if not using_config_path:
            using_config_path = DEFAULT_DIR + "ui/ui_config/none_path.json"
        self.using_config_path = using_config_path
        # When user selects a target path via “新建”, confirm should save to that path
        # without touching main window's using_config_path registry.
        self._new_target_path_selected = False
        self.config_saved = False
        self.mic = mic
        self.speaker = speaker

        self.analysis_list = TreeView()
        self.analysis_list.setSelectionMode(TreeView.SingleSelection)
        self.default_logger = LogManager.set_log_handler("core")
        self.select_list = OptionList(
            self.default_logger,
            using_config_path,
            mic=mic,
            speaker=speaker,
            mic_channels=mic_channels,
        )
        self.analysis_list.setEditTriggers(TreeView.NoEditTriggers)
        self.select_list.setEditTriggers(TreeView.NoEditTriggers)

        self.drag_drop_function()
        self.init_ui()

    def _get_using_config_display_name(self) -> str:
        """
        Prefer the registry key that maps to current using_config_path.
        Fallback to filename (without extension) when not found.
        """
        try:
            using_path = (self.using_config_path or "").replace("\\", "/")
            registry = LoadUiConfig._load_sequence_config_registry() or {}
            if using_path:
                for k, v in registry.items():
                    if k == "using_config_path":
                        continue
                    if isinstance(v, str) and v.replace("\\", "/") == using_path:
                        return translate(k) if k == "默认配置" else str(k)
            if using_path:
                base = os.path.splitext(os.path.basename(using_path))[0]
                return base or using_path
        except Exception:
            pass
        return translate("无配置")

    def _update_current_config_label(self):
        if not hasattr(self, "current_config_label") or self.current_config_label is None:
            return
        name = self._get_using_config_display_name()
        self.current_config_label.setText(translate("当前配置：{0}").format(name))

    def init_ui(self):
        self.setObjectName("OperationSequenceDialog")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setWindowTitle(translate("测试队列"))

        self.setStyleSheet(EDITOR + """
            TreeView, ListView { border: none; background: white; outline: none; }
            TreeView::item, ListView::item { height: 38px; padding: 0 4px; }
            TreeView::item:selected, ListView::item:selected {
                background: #e8f1ff; color: #125bcf; border-radius: 5px;
            }
            TreeView::item:hover:!selected, ListView::item:hover:!selected { background: #f3f7fc; }
            PushButton[move="true"] { border: none; padding: 0; }
            PushButton[move="true"]:hover { background: #e8f1ff; }
        """)
        self.current_config_label = Label()
        self.current_config_label.setTextFormat(Qt.PlainText)
        self._update_current_config_label()
        source = self.create_analysis_list_layout()
        target = self.create_select_list_layout()
        target.addLayout(self.move_item_btn_layout())
        for column in (source, target):
            column.setContentsMargins(14, 12, 14, 12)
            column.setSpacing(8)
        self.add_button = PushButton("→")
        self.add_button.setObjectName("AddAnalysisBtn")
        self.add_button.setProperty("primary", True)
        self.add_button.setToolTip(translate("添加分析"))
        self.add_button.setFixedWidth(48)
        self.add_button.clicked.connect(self.add_analysis_btn_clicked)
        self.analysis_list.expandAll()
        self.analysis_list.selectionModel().currentChanged.connect(self._sync_actions)
        self.select_list.selectionModel().currentChanged.connect(self._sync_actions)
        model = self.select_list.model()
        model.rowsInserted.connect(self._sync_actions)
        model.rowsRemoved.connect(self._sync_actions)
        model.modelReset.connect(self._sync_actions)
        self._sync_actions()
        columns = QHBoxLayout()
        columns.setContentsMargins(14, 14, 14, 14)
        columns.addWidget(panel(source), 1)
        columns.addWidget(self.add_button)
        columns.addWidget(panel(target), 1)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        title_bar(self, self.current_config_label)
        root.addLayout(columns, 1)
        root.addWidget(panel(self.create_btn_layout(), bar=True))
        size_editor(self, 1140 if english_active() else 1080)

    def _sync_actions(self, *_):
        index = self.select_list.currentIndex()
        count = self.select_list.model().rowCount()
        self.remove_button.setEnabled(index.isValid())
        self.clear_button.setEnabled(count > 0)
        self.sequence_count.setText(str(count))
        for pos, button in enumerate(self.move_buttons):
            button.setEnabled(index.row() > 1 if pos < 2 else 0 < index.row() < count - 1)
        self.add_button.setEnabled(self.analysis_list.currentIndex().parent().isValid())

    def add_analysis_btn_clicked(self):
        index = self.analysis_list.currentIndex()
        if index.parent().isValid() and self.select_list.add_item(index.data(Qt.UserRole)):
            model = self.select_list.model()
            self.select_list.setCurrentIndex(model.index(model.rowCount() - 1, 0))

    def drag_drop_function(self):
        self.analysis_list.setDragEnabled(True)
        self.analysis_list.setAcceptDrops(False)
        self.analysis_list.setDragDropMode(TreeView.DragOnly)
        self.analysis_list.setDefaultDropAction(Qt.CopyAction)

        self.select_list.setDragEnabled(True)
        self.select_list.setDragDropMode(ListView.DragDrop)
        self.select_list.setDefaultDropAction(Qt.MoveAction)
        self.select_list.setDropIndicatorShown(True)
        self.select_list.setDragDropOverwriteMode(False)
        self.select_list.setMovement(ListView.Snap)
        self.select_list.setFlow(ListView.TopToBottom)

    def create_analysis_list_layout(self):
        analysis_label = Label(translate("测试项目"), heading=True)
        analysis_label.setProperty("heading", True)
        analysis_label.setMinimumHeight(34)

        self.analysis_model = AnalysisModel()
        sound_item = QStandardItem(translate("音频设置"))
        for item in ACQUISITION_LABELS:
            list_item = QStandardItem(translate(item))
            list_item.setData(item, Qt.UserRole)
            sound_item.appendRow(list_item)
        self.analysis_model.appendRow(sound_item)

        analysis_item_item = QStandardItem(translate("音频分析"))
        for item in ANALYSIS_LABELS.values():
            list_item = QStandardItem(translate(item))
            list_item.setData(item, Qt.UserRole)
            analysis_item_item.appendRow(list_item)
        self.analysis_model.appendRow(analysis_item_item)
        self.analysis_list.setModel(self.analysis_model)
        self.analysis_list.header().hide()
        index = self.analysis_model.index(0, 0)
        self.analysis_list.setCurrentIndex(index)

        layout = QVBoxLayout()
        layout.addWidget(analysis_label)
        layout.addWidget(self.analysis_list)

        return layout

    def move_item_btn_layout(self):
        layout = QHBoxLayout()
        layout.setSpacing(4)
        self.move_buttons = []
        actions = (
            ("top", "top", translate("置顶")),
            ("up", "up", translate("上移")),
            ("down", "down", translate("下移")),
            ("bottom", "bottom", translate("置底")),
        )
        for action, icon, text in actions:
            button = PushButton()
            button.setProperty("move", True)
            button.setToolTip(text)
            button.setAccessibleName(text)
            button.setIcon(QIcon(f":/ui/icon/{icon}.png"))
            button.setFixedWidth(32)
            button.clicked.connect(lambda checked, step=action: self._move_current(step))
            self.move_buttons.append(button)
            layout.addWidget(button)
        self.remove_button = PushButton(translate("移除所选"))
        self.remove_button.setAutoDefault(False)
        self.remove_button.clicked.connect(lambda: self.select_list.delete_item(self.select_list.currentIndex()))
        layout.addWidget(self.remove_button)
        layout.addStretch()
        self.clear_button = PushButton(translate("清空队列"))
        self.clear_button.setAutoDefault(False)
        self.clear_button.setProperty("danger", True)
        self.clear_button.clicked.connect(self.select_list.confirm_clear)
        layout.addWidget(self.clear_button)
        return layout

    def _move_current(self, step):
        self.select_list.index_num = self.select_list.currentIndex().row()
        self.select_list.itemmove(step)
        self._sync_actions()

    def create_select_list_layout(self):
        select_analysis_label = Label(translate("测试序列"), heading=True)
        self.auto_analysis_box = CheckBox(translate("自动分析"))
        if self.select_list.config:
            self.auto_analysis_box.setChecked(self.select_list.config[0].auto_analysis)
        select_analysis_label.setProperty("heading", True)
        self.sequence_count = Label()

        analysis_title_layout = QHBoxLayout()
        analysis_title_layout.addWidget(select_analysis_label)
        analysis_title_layout.addWidget(self.sequence_count)
        analysis_title_layout.addStretch()
        analysis_title_layout.addWidget(self.auto_analysis_box)

        layout = QVBoxLayout()
        layout.addLayout(analysis_title_layout)
        layout.addWidget(self.select_list)

        return layout

    def create_btn_layout(self):
        new_btn = PushButton(translate("新建"))
        new_btn.clicked.connect(self.new_btn_clicked)
        new_btn.setMinimumWidth(100)

        record_golden_btn = PushButton(translate("录制黄金样本"))
        record_golden_btn.clicked.connect(self.record_golden_sample_btn_clicked)
        record_golden_btn.setMinimumWidth(140)

        load_btn = PushButton(translate("导入"))
        load_btn.clicked.connect(self.load_btn_clicked)
        save_btn = PushButton(translate("另存为"))
        save_btn.clicked.connect(self.save_btn_clicked)
        ok_btn = PushButton(translate("保存"))
        ok_btn.setProperty("primary", True)
        ok_btn.clicked.connect(self.ok_btn_clicked)
        ok_btn.setDefault(True)
        load_btn.setMinimumWidth(100)
        save_btn.setMinimumWidth(100)
        ok_btn.setMinimumWidth(100)

        layout = QHBoxLayout()
        layout.addWidget(record_golden_btn)
        layout.addStretch()
        layout.addWidget(new_btn)
        layout.addWidget(load_btn)
        layout.addWidget(save_btn)
        layout.addWidget(ok_btn)
        layout.setSpacing(10)
        layout.setContentsMargins(16, 11, 16, 11)

        return layout

    def record_golden_sample_btn_clicked(self):
        """
        Record a golden sample (baseline) for the currently selected sequence config:
        - Play configured stimulus and record once (blocking)
        - Run analysis ONLY for items with golden_sample_checked=True
        - Save analysis results into a JSON file
        - Store that JSON path into analysis_list['golden_sample_result_path'] (persisted on confirm/save)
        """
        if not self.select_list.config:
            MessageBox.warning(self, translate("提示"), translate("请先配置测试序列"))
            return

        mic = _safe_dialog_attr(self, "mic", None)
        if mic is None:
            mic = _safe_dialog_attr(self.select_list, "mic", None)
        speaker = _safe_dialog_attr(self, "speaker", None)
        if speaker is None:
            speaker = _safe_dialog_attr(self.select_list, "speaker", None)
        if speaker is None:
            MessageBox.warning(
                self,
                translate("提示"),
                translate("未选择扬声器，请在【硬件-硬件选择】中选择扬声器。"),
            )
            return

        def normalized_device_record(device):
            raw_index = device.get("index") if isinstance(device, dict) else None
            if isinstance(raw_index, bool):
                return None
            if isinstance(raw_index, int):
                device_index = raw_index
            elif isinstance(raw_index, str):
                try:
                    device_index = int(raw_index.strip(), 10)
                except ValueError:
                    return None
            else:
                return None
            if device_index < 0:
                return None
            normalized = dict(device)
            normalized["index"] = device_index
            return normalized

        selected_mic = normalized_device_record(mic)
        if selected_mic is None:
            MessageBox.warning(
                self,
                translate("提示"),
                translate("输入设备信息无效，请在硬件管理中重新选择设备。"),
            )
            return
        selected_speaker = normalized_device_record(speaker)
        if selected_speaker is None:
            MessageBox.warning(
                self,
                translate("提示"),
                translate("输出设备信息无效，请在硬件管理中重新选择设备。"),
            )
            return

        seq = self.select_list.config[0]

        detail = normalize_play_record_detail(getattr(seq, "detail", None) or {})
        data_struct = self.select_list.data_struct

        # 录音前预检查：未勾选“使用黄金样本”的分析项则直接提示，避免白录一遍
        analysis_cfg = getattr(seq, "analysis_list", {}) or {}
        item_sort_list = analysis_cfg.get("display_sequence", [])
        polarity_keys = [key for key in item_sort_list if analysis_cfg.get(key, {}).get("type") == "POL"]
        if polarity_keys:
            if seq.mode != "PLAY_AND_RECORD":
                MessageBox.warning(self, translate("极性检测"), translate(reason_text("unsupported_mode")))
                return
            stimulus_method = (detail.get("stimulus_info") or {}).get("stimulus_method", "")
            if not is_supported_polarity_stimulus(stimulus_method):
                MessageBox.warning(self, translate("极性检测"), translate(reason_text("unsupported_stimulus")))
                return
            answer = MessageBox.question(self, translate("确认极性黄金样品"),
                translate("请确认黄金样品已知正接，且麦克风位置、功放和采集链路固定。是否开始录制？"),
                defaultButton=MessageBox.No)
            if answer != MessageBox.Yes:
                return
        if not item_sort_list:
            MessageBox.warning(self, translate("提示"), translate("当前序列没有可分析项目"))
            return
        has_any_golden_checked = False
        for key in item_sort_list:
            key_config = analysis_cfg.get(key)
            if not isinstance(key_config, dict):
                continue
            if not key_config.get(GOLDEN_SAMPLE_CHECKED_KEY, False):
                continue
            item_type = key_config.get("type")
            if item_type not in {"SPLF", "FR", "HD", "RB", "PRB", "POL"}:
                continue
            has_any_golden_checked = True
            break
        if not has_any_golden_checked:
            MessageBox.warning(self, translate("提示"), translate("没有勾选任何“使用黄金样本”的分析项"))
            return

        sample_rate_result = _resolve_golden_sample_runtime_sample_rate(self, data_struct)
        if not sample_rate_result.ok:
            MessageBox.warning(self, translate("提示"), sample_rate_result.message)
            return
        runtime_sample_rate = sample_rate_result.sample_rate

        golden_context = create_golden_context(runtime_sample_rate)
        stimulus_info = detail.get("stimulus_info") or {}
        output_preparation = resolve_output_amplitude(
            selected_speaker, stimulus_info.get("voltage"), stimulus_info.get("voltage_type")
        )
        if output_preparation.error:
            MessageBox.warning(self, translate("提示"), output_preparation.error)
            return

        try:
            # Prepare this golden operation's paired stimulus.
            self.set_data_struct_stimulus_signal(
                golden_context,
                detail,
                using_config_path=self.using_config_path,
                runtime_sample_rate=runtime_sample_rate,
                logger=self.default_logger,
            )
        except Exception as e:
            MessageBox.warning(self, translate("提示"), translate("加载激励失败: {0}").format(str(e)[:200]))
            return

        try:
            stimulus_dict, recorded_dict = LoadUiConfig.get_rec_and_play_dict_base_sequence_dict(
                golden_context,
                recording_start_delay_ms=detail["recording_start_delay_ms"],
                output_amplitude=output_preparation.amplitude,
            )
        except Exception as e:
            MessageBox.warning(self, translate("提示"), translate("生成播放/录制参数失败: {0}").format(str(e)[:200]))
            return

        # Prepare default save locations
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        golden_dir = os.path.join(DEFAULT_DIR, "audio_data", "stored_sample", "golden")
        try:
            os.makedirs(golden_dir, exist_ok=True)
        except Exception:
            pass

        recorded_wav_path = os.path.join(golden_dir, f"golden_record_{ts}.wav").replace("\\", "/")

        # Blocking play+record (also saves wav)
        try:
            sap = SoundcardAudioProcessor()
            hardware_id = selected_mic.get("hardware_id")
            input_channels = _safe_dialog_attr(self.select_list, "mic_channels", None) or [0]
            input_channels = [int(channel) for channel in input_channels]
            input_channels = [input_channels[0]] if input_channels else [0]
            calibration_metadata = build_recording_wav_calibration_metadata(
                input_channels,
                hardware_id=hardware_id,
                logger=self.default_logger,
            )
            recorded_dict["input_device"] = selected_mic
            recorded_dict["output_device"] = selected_speaker
            recorded_dict["input_channels"] = input_channels
            recorded_dict["wav_calibration_metadata"] = calibration_metadata
            record_code, golden_recording = sap.sd_play_rec(
                recorded_dict,
                stimulus_dict,
                recorded_wav_path,
                calibration_metadata=calibration_metadata,
            )
            if record_code != 0 or golden_recording is None:
                MessageBox.warning(self, translate("提示"), translate("录制黄金样本失败"))
                return
            golden_context.golden_recording = golden_recording
            golden_context.wav_calibration_metadata = calibration_metadata
        except Exception as e:
            MessageBox.warning(self, translate("提示"), translate("录制黄金样本失败: {0}").format(str(e)[:200]))
            return

        golden_analysis_input = create_golden_analysis_input(golden_context)

        # Prepare only checked items and collect calibration warnings before calculation.
        items_out = {}
        class_mapping = get_class_mapping()
        prepared_items = []
        calibration_batch = AnalysisV2paBatch(
            resolver=resolve_analysis_v2pa_factor_for_channel,
        )
        for key in item_sort_list:
            key_config = analysis_cfg.get(key)
            if not isinstance(key_config, dict):
                continue
            if not key_config.get(GOLDEN_SAMPLE_CHECKED_KEY, False):
                continue
            item_type = key_config.get("type")
            if item_type not in {"SPLF", "FR", "HD", "RB", "PRB"}:
                continue

            cls_map = class_mapping.get(item_type)
            if cls_map is None:
                continue

            raw_channel = 0
            try:
                raw_channel = int(key_config.get("analysis_channel", 0) or 0)
            except (TypeError, ValueError, OverflowError):
                raw_channel = 0
            if raw_channel < 0:
                raw_channel = 0

            preparation = None
            if (
                item_type in GOLDEN_SAMPLE_ANALYSIS_TYPES_REQUIRING_V2PA
                and item_type not in {"HD", "RB"}
            ):
                preparation = calibration_batch.resolve(raw_channel)
            prepared_items.append(
                (key, item_type, key_config, cls_map, raw_channel, preparation)
            )

        calibration_warning = calibration_batch.warning_text()
        if calibration_warning:
            MessageBox.warning(self, translate("提示"), calibration_warning)

        for key, item_type, key_config, cls_map, raw_channel, preparation in prepared_items:
            if preparation is not None and preparation.factor is None:
                continue
            try:
                params = copy.deepcopy(key_config)
                # When generating baseline, always disable golden/threshold influence
                params[GOLDEN_SAMPLE_CHECKED_KEY] = False
                params.pop(GOLDEN_SAMPLE_RESULT_PATH_KEY, None)
                params["limit_checked"] = False
                params["limit_data"] = None

                instance = cls_map(key)
                instance.data_struct = golden_analysis_input
                instance.analysis_config = params
                if preparation is not None:
                    instance.v2pa_factor = preparation.factor
                    if hasattr(instance, "_resolve_v2pa_factor_for_analysis"):
                        instance._v2pa_raw_analysis_channel = raw_channel
                        instance._use_pre_resolved_v2pa_factor = True

                result = None
                if hasattr(instance, "calculate_spl"):
                    result = instance.calculate_spl()
                elif hasattr(instance, "calculate_fr"):
                    result = instance.calculate_fr()
                elif hasattr(instance, "calculate_thd"):
                    result = instance.calculate_thd()
                    result.pop("harmonic", None)
                else:
                    continue

                items_out[key] = {"type": item_type, "result": result}
            except Exception as e:
                self.default_logger.error(f"Golden sample analysis failed for {key}: {e}")
                continue

        default_json_path = os.path.join(golden_dir, f"golden_baseline_{ts}.json").replace("\\", "/")
        json_path, _ = QFileDialog.getSaveFileName(
            self,
            translate("保存黄金样本分析结果"),
            default_json_path,
            filter="JSON Files (*.json)",
        )
        if not json_path:
            return

        payload = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "stimulus_info": golden_context.stimulus_info,
            "sample_rate": golden_context.sample_rate,
            "recorded_wav_path": recorded_wav_path,
            "items": items_out,
        }

        if polarity_keys:
            try:
                metadata = create_reference_metadata(recorded_wav_path, golden_context.stimulus_data,
                    golden_context.sample_rate, input_channels[0])
                metadata["wav_path"] = reference_wav_path_for_json(recorded_wav_path, json_path)
                payload["polarity_reference"] = metadata
            except (ValueError, OSError, RuntimeError) as error:
                MessageBox.warning(self, translate("极性检测"), translate(reason_text(error)))
                return

        try:
            FileOps.ensure_directory_exists(json_path)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            MessageBox.warning(self, translate("提示"), translate("保存黄金样本文件失败: {0}").format(str(e)[:200]))
            return

        # Store path into sequence analysis config; persisted when user clicks 保存/确定
        analysis_cfg[GOLDEN_SAMPLE_RESULT_PATH_KEY] = json_path.replace("\\", "/")

    def load_btn_clicked(self):
        default_dir = os.path.normpath(os.path.join(DEFAULT_DIR, "ui", "ui_config", "analysis_sequence_config"))
        try:
            os.makedirs(default_dir, exist_ok=True)
        except Exception:
            pass
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            translate("导入配置文件"),
            default_dir,
            filter="JSON Files (*.json)",
        )
        if file_path:
            try:
                file_path = file_path.replace("\\", "/")
                self.select_list.load_model_config(file_path)
                # Make "当前配置" reflect the real save target for 保存/确定.
                self.using_config_path = file_path
                self._new_target_path_selected = False
                self._update_current_config_label()
                LoadUiConfig.append_sequence_config_registry_entry(file_path)
            except Exception as e:
                self.default_logger.error(f"Unable to parse JSON data in {file_path}. {e}")

    def new_btn_clicked(self):
        default_dir = os.path.normpath(os.path.join(DEFAULT_DIR, "ui", "ui_config", "analysis_sequence_config"))
        try:
            os.makedirs(default_dir, exist_ok=True)
        except Exception:
            pass
        # Use a non-native dialog so we can control button text ("确认").
        dialog = QFileDialog(self, translate("新建配置文件"))
        dialog.setAcceptMode(QFileDialog.AcceptSave)
        dialog.setFileMode(QFileDialog.AnyFile)
        dialog.setNameFilter("JSON Files (*.json)")
        dialog.setDefaultSuffix("json")
        dialog.setDirectory(default_dir)
        dialog.setLabelText(QFileDialog.Accept, translate("确认"))
        dialog.setLabelText(QFileDialog.Reject, translate("取消"))

        if dialog.exec_() != QDialog.Accepted:
            return
        selected = dialog.selectedFiles()
        file_path = selected[0] if selected else ""
        if not file_path:
            return
        # If user didn't type extension, default to .json
        if not os.path.splitext(file_path)[1]:
            file_path = file_path + ".json"
        file_path = file_path.replace("\\", "/")

        # Do NOT update main window registry here; only affect this dialog's save target.
        self.using_config_path = file_path
        self._new_target_path_selected = True
        self._update_current_config_label()

        # Start from empty config
        self.select_list.clear_option_list()

    def format_config_data(self, config_data):
        for item in config_data:
            item.auto_analysis = self.auto_analysis_box.isChecked()
        save_config = [x.config_info for x in config_data]
        return save_config

    def save_btn_clicked(self):
        save_config = self.format_config_data(self.select_list.config)
        if not save_config:
            MessageBox.warning(self, translate("警告"), translate("没有配置测试内容"))
            return

        default_dir = os.path.normpath(os.path.join(DEFAULT_DIR, "ui", "ui_config", "analysis_sequence_config"))
        try:
            os.makedirs(default_dir, exist_ok=True)
        except Exception:
            pass
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            translate("另存为"),
            default_dir,
            filter="JSON Files (*.json)",
        )
        if file_path:
            if not LoadUiConfig.save_sequence_config_to_json(save_config, file_path):
                MessageBox.warning(self, translate("警告"), translate("保存配置文件失败"))
                self.close()
                return
            # Append the saved config path into registry json (filename as key)
            LoadUiConfig.append_sequence_config_registry_entry(file_path)

    def ok_btn_clicked(self):
        save_config = self.format_config_data(self.select_list.config)

        if not save_config:
            MessageBox.warning(self, translate("警告"), translate("没有配置测试内容"))
            return

        if not self._new_target_path_selected:
            # If registry contains only using_config_path (no saved/imported entries),
            # add the built-in default config mapping on confirm.
            registry = LoadUiConfig._load_sequence_config_registry()
            other_keys = [k for k in (registry or {}).keys() if k != "using_config_path"]

            if len(other_keys) == 0:
                if self.select_list.config:
                    LoadUiConfig.ensure_sequence_config_registry_field(
                        "默认配置",
                        DEFAULT_DIR + "ui/ui_config/sequence_config.json",
                    )
                    LoadUiConfig.update_using_config_path(DEFAULT_DIR + "ui/ui_config/sequence_config.json")
                    self.using_config_path = DEFAULT_DIR + "ui/ui_config/sequence_config.json"
        if not LoadUiConfig.save_sequence_config_to_json(save_config, self.using_config_path):
            MessageBox.warning(self, translate("警告"), translate("保存配置文件失败"))
            self.close()
            return
        # If the target path was chosen via “新建”, register it for future selection,
        # but do NOT switch main window's current using_config_path.
        if self._new_target_path_selected:
            LoadUiConfig.append_sequence_config_registry_entry(self.using_config_path)

        # No forced mode switch / model sync here.
        # Main window will refresh the active config after this dialog closes.
        self.config_saved = True
        self.accept()

    @staticmethod
    def set_data_struct_stimulus_signal(
        data_struct,
        detail,
        using_config_path: str = None,
        *,
        runtime_sample_rate: int,
        logger=None,
    ):
        return _safe_set_data_struct_stimulus_signal(
            data_struct,
            detail,
            using_config_path=using_config_path,
            runtime_sample_rate=runtime_sample_rate,
            logger=logger,
        )

    # NOTE: removed update_test_file_current_model (no current model field in test log anymore)


class _SequenceItemDelegate(QStyledItemDelegate):
    """Keep original model keys during drag, reorder and editing."""

    @staticmethod
    def _display_name(index):
        name = index.data()
        if index.row() == 0:
            return translate(name) if name in ACQUISITION_LABELS else name
        return analysis_display_name(name, index.data(Qt.UserRole))

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.text = self._display_name(index)
        option.decorationSize = QSize(36, 22)

    def paint(self, painter, option, index):
        # Use the existing blank icon gutter without changing editable item names.
        super().paint(painter, option, index)
        painter.save()
        gutter = option.rect.adjusted(2, 0, 0, 0)
        gutter.setWidth(30)
        painter.setPen(QColor("#627895"))
        painter.drawText(gutter, Qt.AlignCenter, str(index.row() + 1))
        painter.restore()

    def setEditorData(self, editor, index):
        editor.setText(self._display_name(index))

    def setModelData(self, editor, model, index):
        # Opening and closing the editor must never store the translated label.
        if editor.text() != self._display_name(index):
            super().setModelData(editor, model, index)


class OptionList(ListView):

    def __init__(self, logger, using_config_path, mic=None, speaker=None, mic_channels=None):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.select_analysis_model = QStandardItemModel()
        self.setModel(self.select_analysis_model)
        self.setItemDelegate(_SequenceItemDelegate(self))
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self.show_context_menu)
        self.select_analysis_model.dataChanged.connect(self.is_edit_model_item)

        self.default_logger = logger
        self.mic = mic
        self.speaker = speaker
        self.mic_channels = self._normalize_channels(mic_channels)
        self.row_num = None
        self.darpflag = None
        self.sound_item_type = None
        self.start_row_number = None
        self.old_name = None
        self.press_time = None
        self.is_edit_item = True
        self.index_num = None
        self.config = list()
        self.signal_len = 0
        self.config_path = using_config_path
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
            for ch in channels or []:
                out.append(int(ch))
        except Exception:
            out = []
        out = sorted(set(out))
        if not out:
            out = [0]
        return out

    def itemmove(self, index):
        if not index or self.index_num is None or not 0 < self.index_num < self.model().rowCount():
            return
        item_index = self.model().index(self.index_num, 0)
        new_item = self.model().itemFromIndex(item_index).clone()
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
        elif index == "down" and self.index_num != self.model().rowCount() - 1 and self.index_num != 0:
            self.update_at_itemmove(
                self.index_num + 2,
                new_item,
                self.index_num,
                self.config[0].display_sequence,
                self.index_num,
                self.index_num + 1,
            )
            self.index_num += 1
        self.setCurrentIndex(self.model().index(self.index_num, 0))

    def update_at_itemmove(self, insert_index, new_item, pop_index, list: list, old_item_num, new_item_num):
        self.model().insertRow(insert_index, new_item)
        self.model().removeRow(pop_index)
        self.swap_list_index(list, old_item_num, new_item_num)

    def show_context_menu(self, pos):
        index = self.indexAt(pos)
        if index.isValid():
            menu = ContextMenu()
            open_action = menu.addAction(queue_icon("open"), translate("打开"))
            open_action.triggered.connect(lambda: self.show_dialog(index.data()))
            rename_action = menu.addAction(queue_icon("rename"), translate("重命名"))
            rename_action.triggered.connect(lambda: self.rename_item(index))
            self.old_name = index.data()
            self.disabled_rename_action(index, rename_action)

            menu.addSeparator()
            delete_text = translate("清空队列") if index.row() == 0 else translate("删除")
            delete_action = menu.addAction(queue_icon("delete"), delete_text)
            delete_action.triggered.connect(lambda: self.delete_item(index))
            menu.exec_(self.viewport().mapToGlobal(pos))

    def disabled_rename_action(self, index, action):
        if index.row() == 0:
            action.setEnabled(False)
        else:
            action.setEnabled(True)

    # NOTE: removed “设为评判模型”逻辑（default_ai 不再作为测试模式依赖源）

    def store_ai_item(self, ai_list: list, name):
        if not name or name in ai_list:
            return
        ai_list.append(name)

    def show_dialog(self, name):
        model = None
        if name == self.config[0].name:
            detail = self.config[0].detail
            if self.config[0].mode in ("PLAY_AND_RECORD", "IMPORT_STIMULUS_AUDIO"):
                key = required_stimulus_wav_key(detail)
                if key or detail.get("stimulus_signal_path"):
                    # Resolve old queue-relative WAVs on a copy for the editor.
                    key = key or "stimulus_signal_path"
                    detail = dict(detail)
                    detail[key] = resolve_stimulus_wav_path(detail[key], self.config_path)
            if "播放与录制" in self.config[0].name:
                model = PlayRecordConfigWindow(detail, mic=self.mic, speaker=self.speaker)
            elif "录制音频" in self.config[0].name:
                model = RecordConfigWindow(
                    self.config[0].detail,
                    mic=self.mic,
                    speaker=self.speaker,
                    available_channels=self.mic_channels,
                )
            elif "导入音频" in self.config[0].name:
                model = ImportAudioConfigWindow(self.config[0].detail, mic=self.mic)
            elif "导入激励与音频" in self.config[0].name:
                model = ImportStimulusAudioConfigWindow(detail, mic=self.mic, speaker=self.speaker)
            if model is None:
                return
            result = model.exec()
            if result is not None:
                self.config[0].detail = result
                self.signal_len = _operation_sequence_signal_len(
                    self.config[0].mode, result, mic=self.mic, speaker=self.speaker
                )

        elif name in self.config[0].display_sequence:
            prev_config_file = DEFAULT_DIR + "ui/ui_config/sequence_config.json"
            model_type = None
            config_manager = None
            if name in self.config[0].analysis_list:
                config_manager = ConfigManager(prev_config_file)
            type = self.config[0].analysis_list.get(name)["type"]
            if self.config[0].analysis_list.get(name):
                config_manager.config = self.config[0].analysis_list
                model_type = name
            model = self.create_config_dialog(model, config_manager, model_type, type, self.signal_len)
            model.setWindowTitle(analysis_display_name(name, type))
            if model.exec_() == QDialog.Accepted:
                config_data = model.on_click_ok_btn()
                self.add_config(name, config_data)

    def load_stimulus_config(self):
        default_config_file = DEFAULT_DIR + "ui/ui_config/default_stimulus.json"
        code, data = LoadUiConfig.load_data_from_json(default_config_file)
        if code == 0:
            return True, data
        else:
            self.default_logger.error(f"load default stimulus config error {data}")
            return False, {}

    @staticmethod
    def _normalize_record_only_detail(detail):
        return normalize_record_only_detail(detail)

    def create_config_dialog(self, model: QDialog, config_manager: ConfigManager, name, type, signal_len):
        available_channels = None
        if getattr(self.config[0], "mode", None) == "RECORD_ONLY":
            available_channels = list(self.mic_channels or [0])
        if type == "SPL":
            model = SplConfigWindow(config_manager, name, available_channels=available_channels)
        elif type == "SPLF":
            model = SplConfigWindow(config_manager, name)
        elif type == "FR":
            model = FrConfigWindow(config_manager, name)
        elif type == "FFT":
            model = FftConfigWindow(config_manager, name, available_channels=available_channels)
        elif type == "HD":
            model = HdConfigWindow(config_manager, name)
        elif type == "RB":
            model = RbConfigWindow(config_manager, name)
        elif type == "PRB":
            model = PerceptualRbConfigWindow(config_manager, name)
        elif type == "AI":
            model = AIConfigWindow(config_manager, name, signal_len, available_channels=available_channels)
        elif type == "Spec":
            model = SpecConfigWindow(config_manager, name, available_channels=available_channels)
        elif type == "RSC":
            model = ReferenceSpectrumConfigWindow(config_manager, name, available_channels=available_channels)
        elif type == "LP":
            model = LPConfigWindow(config_manager, name, available_channels=available_channels)
        elif type == "PD":
            model = PDConfigWindow(config_manager, name)
        elif type == "ED":
            model = PipelinePdPmConfigWindow(config_manager, name)
        elif type == "PM":
            model = PatternMatchConfigWindow(config_manager, name)
        elif type == "FBA":
            model = FbaConfigWindow(config_manager, name, available_channels=available_channels)
        elif type == "LOUD":
            model = LoudnessConfigWindow(config_manager, name, available_channels=available_channels)
        elif type == "Excel":
            model = ExcelConfigWindow(config_manager, name)
        elif type == "POL":
            model = PolarityConfigWindow(config_manager, name)
        return model

    def init_config_info(self, config_file):
        self.config_path = config_file
        code, config_info = LoadUiConfig.load_data_from_json(config_file)
        if code != 0:
            self.default_logger.error(f"Failed to load the default config file. {config_info}")
            return
        if config_info:
            for i in config_info:
                key, value = next(iter(i.items()))
                sequence_config = SequenceData(key)
                sequence_config.name = value.get("acq", {}).get("name", None)
                sequence_config.mode = value.get("acq", {}).get("mode", None)
                self.sound_item_type = sequence_config.name.lstrip()
                sequence_config.detail = value.get("acq", {}).get("detail", {})
                if sequence_config.mode == "RECORD_ONLY":
                    sequence_config.detail = self._normalize_record_only_detail(sequence_config.detail)
                elif sequence_config.mode == "PLAY_AND_RECORD":
                    sequence_config.detail = normalize_play_record_detail(sequence_config.detail)
                elif sequence_config.mode == "IMPORT_AUDIO":
                    sequence_config.detail = {
                        "sample_rate": int(sequence_config.detail.get("sample_rate", 44100))
                    }

                self.sound_item_type = sequence_config.name.lstrip()

                i_analysis_list = value.get("analysis_list", {})
                sequence_config.display_sequence = i_analysis_list.pop("display_sequence", [])
                sequence_config.auto_analysis = i_analysis_list.pop("auto_analysis", False)

                sequence_config.analysis_list.update(i_analysis_list)
                self.config.append(sequence_config)
                self.signal_len = _operation_sequence_signal_len(
                    sequence_config.mode,
                    sequence_config.detail,
                    mic=self.mic,
                    speaker=self.speaker,
                )

    def clear_option_list(self):
        self.index_num = self.row_num = None
        self.config = list()
        self.data_struct.clear_fft_and_stft_flag()
        self.model().clear()
        self.sound_item_type = None

    def load_model_config(self, config_path):
        if not config_path or not isinstance(config_path, (str, bytes, os.PathLike)):
            # Keep the dialog usable even when no config is currently selected in main window.
            self.default_logger.warning(f"Invalid config_path for OptionList.load_model_config: {config_path!r}")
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
                mode_item.setIcon(QIcon(":/ui/icon/blank_icon.png"))
                self.model().appendRow(mode_item)
            else:
                continue

            model_item_list = self.config[0].display_sequence
            for item_name in model_item_list:
                self.data_struct.add_stft_or_fft_count(self.config[0].analysis_list[item_name]["type"])
                list_item = QStandardItem(item_name)
                list_item.setData(config.analysis_list[item_name]["type"], Qt.UserRole)
                list_item.setIcon(QIcon(":/ui/icon/blank_icon.png"))
                self.model().appendRow(list_item)

    def add_config(self, class_name, config_data):
        if class_name in self.config[0].analysis_list:
            self.config[0].analysis_list[class_name].update(config_data)
        else:
            self.config[0].analysis_list[class_name] = config_data

    def confirm_clear(self):
        count = self.model().rowCount()
        if not count:
            return
        reply = MessageBox.question(
            self, translate("清空队列"),
            translate("将移除采集设置和所有分析项目，共 {0} 项。确定清空队列吗？").format(count),
            MessageBox.Yes | MessageBox.No, MessageBox.No,
        )
        if reply == MessageBox.Yes:
            self.clear_option_list()

    def delete_item(self, index):
        if not index.isValid():
            return
        if index.row() == 0:
            self.confirm_clear()
            return
        self.row_num = None
        self.config[0].display_sequence.remove(index.data())
        self.data_struct.minus_stft_or_fft_count(self.config[0].analysis_list[index.data()]["type"])
        self.delete_item_config(index.data())
        model = self.model()
        model.removeRow(index.row())

    def delete_item_config(self, name):
        if not name:
            return
        # Remove deleted items from any Excel export selection list to avoid stale references
        _delete_excel_selection_item(self.config[0].analysis_list, name)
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
                self.swap_list_index(config["display_sequence"], old_index, new_index - 1)
                self.start_row_number = new_index - 1
            else:
                self.model().removeRow(old_index + 1)
                self.swap_list_index(config["display_sequence"], old_index, new_index)
                if new_index != 0:
                    self.start_row_number = new_index
        self.setCurrentIndex(self.model().index(self.start_row_number, 0))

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

        # Keep Excel export item's selection in sync when other items are renamed
        _rename_excel_selection_item(
            self.config[0].analysis_list,
            old_name,
            new_name,
        )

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
                MessageBox.warning(self, translate("警告"), translate("项目名称重复，请重新输入！"))
                self.set_model_data(index, self.old_name)
                return
            if self.is_update_config:
                self.update_config_data(self.old_name, new_name, self.config[0].display_sequence)
                self.is_update_config = False
            self.old_name = new_name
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
            new_item = self.model().itemFromIndex(self.start_index).clone()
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
        if index.isValid() and self.row_num == row_number:
            name_str = self.model().itemFromIndex(index).text()
            self.show_dialog(name_str)
            self.row_num = None
        else:
            self.row_num = row_number
        e.accept()

    def dragenterevent(self, event):
        self.dragmoveevent(event)

    def dragmoveevent(self, event):
        if event.mimeData().hasText():
            event.accept()
        else:
            event.ignore()

    def dropevent(self, event):
        if event.mimeData().hasText() and self.add_item(event.mimeData().text().lstrip()):
            event.accept()
        else:
            event.ignore()

    def add_item(self, text):
        """Apply the same acquisition and analysis constraints to drops and clicks."""
        if text in ACQUISITION_LABELS:
            if self.config:
                MessageBox.warning(self, translate("警告"), translate("已选择测试模式"))
                return False
            self.set_sound_item(text)
            if not self.config:
                return False
            self.sound_item_type = text
            return True
        if text not in ANALYSIS_LABELS.values():
            return False
        if not self.config:
            MessageBox.warning(self, translate("警告"), translate("请选择测试模式"))
            return False
        if self.sound_item_type in ("录制音频", "导入音频") and text in (
            ANALYSIS_LABELS[key] for key in ("SPLF", "FR", "HD", "RB", "PRB")
        ):
            MessageBox.warning(self, translate("警告"), translate("当前模式不支持此功能"))
            return False
        count = self.model().rowCount()
        self.set_new_analysis_config(text)
        if self.model().rowCount() == count:
            return False
        self.data_struct.add_stft_or_fft_count(text)
        return True

    def set_sound_item(self, item_text):
        list_item = QStandardItem(item_text)
        list_item.setIcon(QIcon(":/ui/icon/blank_icon.png"))
        if self.config:
            seq_name_list = list()
            for key, value in self.config.items():
                seq_name_list.append(key)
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
        if item_text == "播放与录制":
            flag, config = self.load_stimulus_config()
            if flag:
                try:
                    default_logger = self.default_logger
                except (AttributeError, RuntimeError):
                    default_logger = None
                if default_logger is None:
                    acquisition_defaults = load_acquisition_defaults()
                else:
                    acquisition_defaults = load_acquisition_defaults(logger=default_logger)
                play_record_defaults = acquisition_defaults.get("PLAY_AND_RECORD", {})
                normalized_play_record_defaults = normalize_play_record_detail(play_record_defaults)
                seq_item.mode = "PLAY_AND_RECORD"
                seq_item.detail = normalize_play_record_detail(config)
                seq_item.detail["recording_start_delay_ms"] = normalized_play_record_defaults.get(
                    "recording_start_delay_ms", 100.0
                )
                seq_item.detail["use_streaming_recording"] = bool(
                    normalized_play_record_defaults.get("use_streaming_recording", False)
                )
                seq_item.detail["monitor_playback"] = False
                self.signal_len = _operation_sequence_signal_len(
                    seq_item.mode, seq_item.detail, mic=self.mic, speaker=self.speaker
                )
            else:
                MessageBox.warning(self, translate("提示"), translate("窗口配置错误，请检查配置!"))
                return
        elif item_text == "录制音频":
            seq_item.mode = "RECORD_ONLY"
            try:
                default_logger = self.default_logger
            except (AttributeError, RuntimeError):
                default_logger = None
            if default_logger is None:
                acquisition_defaults = load_acquisition_defaults()
            else:
                acquisition_defaults = load_acquisition_defaults(logger=default_logger)
            seq_item.detail = normalize_record_only_detail(acquisition_defaults.get("RECORD_ONLY", {}))
            self.signal_len = _operation_sequence_signal_len(
                seq_item.mode, seq_item.detail, mic=self.mic, speaker=self.speaker
            )
        elif item_text == "导入音频":
            seq_item.mode = "IMPORT_AUDIO"
            seq_item.detail = {"sample_rate": 44100}
            self.signal_len = 0
        elif item_text == "导入激励与音频":
            flag, config = self.load_stimulus_config()
            if flag:
                seq_item.mode = "IMPORT_STIMULUS_AUDIO"
                seq_item.detail = config
                self.signal_len = 0
            else:
                MessageBox.warning(self, translate("提示"), translate("窗口配置错误，请检查配置!"))
                return
        self.config.append(seq_item)

        self.model().insertRow(0, list_item)

    def set_new_analysis_config(self, item_text):
        if item_text == POLARITY_ITEM_LABEL and self.config[0].mode != "PLAY_AND_RECORD":
            MessageBox.warning(self, translate("极性检测"), translate(reason_text("unsupported_mode")))
            return
        count = 1
        item_exist = self.model().findItems(item_text + f"{count}")
        while item_exist:
            count += 1
            item_exist = self.model().findItems(item_text + f"{count}")
        list_item = QStandardItem(item_text + f"{count}")
        list_item.setIcon(QIcon(":/ui/icon/blank_icon.png"))
        list_item_text = list_item.text()

        self.config[0].display_sequence.append(list_item_text)
        self.get_item_default_config(item_text, list_item_text)
        item_type = self.config[0].analysis_list.get(list_item_text, {}).get("type")
        list_item.setData(item_type, Qt.UserRole)
        self.model().appendRow(list_item)

    def get_item_default_config(self, item_text, list_item_text):
        if not item_text or not list_item_text:
            return
        type = "POL" if item_text == POLARITY_ITEM_LABEL else "".join(re.findall(r"[A-Za-z]", item_text))
        default_config_file = DEFAULT_DIR + "ui/ui_config/analysis_default_config.json"
        code, data = LoadUiConfig.load_data_from_json(default_config_file)
        if type == "POL":
            values = dict(DEFAULT_POLARITY_CONFIG)
            if code == 0 and isinstance(data, dict):
                values.update(data.get("POL", {}))
            self.config[0].analysis_list[list_item_text] = dict(values, type="POL", golden_sample_checked=True)
            return
        if code != 0:
            self.default_logger.error(f"Failed to load the default config file. {data}")
            return

        default_of_type = copy.deepcopy(data.get(type, {}))
        self.config[0].analysis_list[list_item_text] = default_of_type
        self.config[0].analysis_list[list_item_text]["type"] = type


class AnalysisModel(QStandardItemModel):

    def mimeTypes(self):
        return ["text/plain"]

    def mimeData(self, indexes):
        mime_data = super().mimeData(indexes)
        texts = [index.data(Qt.UserRole) for index in indexes if index.isValid() and index.data(Qt.UserRole)]
        mime_data.setText("\n".join(texts))
        return mime_data

    def flags(self, index):
        default_flags = super().flags(index)

        if not index.isValid():
            return default_flags

        if not index.parent().isValid():
            return default_flags & ~Qt.ItemIsDragEnabled

        return default_flags | Qt.ItemIsDragEnabled


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AnalysisModelSelect()
    window.show()
    sys.exit(app.exec_())
