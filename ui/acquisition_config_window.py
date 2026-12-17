
import math
import sys
from collections.abc import Mapping
from copy import deepcopy

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon, QIntValidator
from PyQt5.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout
from PyQt5.QtWidgets import QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPushButton, QVBoxLayout
from PyQt5.QtWidgets import QSpinBox, QWidget

from ui.i18n import tr
from base.log_manager import LogManager
from base.sound_device_manager import SoundDeviceManager
from base.config_number_format import config_number_decimals
from base.recording_defaults import RecordingDefaultsStore, recording_profile_key
from base.recording_settings import resolve_startup_trim_ms
from base.vkinging_input import validate_range_index
from base.vkinging_recording_config import resolve_ve_recording_config
from base.recording_preview_config import (
    resolve_recording_preview_time_mode,
    validate_recording_preview_time_mode,
)
from consts.recording_preview_consts import (
    PREVIEW_TIME_MODE_CUMULATIVE,
    PREVIEW_TIME_MODE_RELATIVE_LATEST,
    RECORDING_PREVIEW_TIME_MODE_CONFIG_KEY,
)
from consts.running_consts import DEFAULT_DIR
from consts.vkinging_consts import (
    VE_BACKEND, VE_RANGE_INDEX_CONFIG_KEY, VE_RANGE_LABELS,
    VE_SAMPLE_RATE_MIN, VE_SAMPLE_RATE_MAX, VE_SAMPLE_RATES,
)
from ui.config_dialog_base import ConfigDialogBase
from ui.dialog_enter_policy import install_dialog_enter_policy
from ui.vkinging_presentation import device_display_name, ve_failure_text


class BaseConfigWindow(ConfigDialogBase):
    def __init__(self, mic=None):
        super().__init__()
        self.final_data = None
        if mic is not None:
            self.mic = mic
        else:
            _, self.mic = SoundDeviceManager().get_default_device("mic", refresh=False)
        self.setup_ui()

    def setup_ui(self):
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setWindowIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/logo_pic/ting.ico"))
        self.setMinimumSize(350, 350)
        self.resize(350, 350)
        self.main_layout = QVBoxLayout(self)

        self.apply_config_dialog_theme()

    def create_cancel_ok_buttons(self):
        btn_layout = QHBoxLayout()
        cancel_btn = QPushButton(tr(' 取 消'))
        cancel_btn.clicked.connect(self.on_click_cancel_btn)
        ok_btn = QPushButton(tr(' 确 认'))
        ok_btn.clicked.connect(self.on_click_ok_btn)
        self.ok_btn = ok_btn

        btn_layout.addWidget(cancel_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(ok_btn)
        return btn_layout

    def on_click_ok_btn(self):
        pass

    def on_click_cancel_btn(self):
        self.close()

    def exec(self):
        super().exec()
        return self.final_data


class RecordConfigWindow(BaseConfigWindow):
    def __init__(self, input_data, mic=None, speaker=None, speaker_channels=None, *, ve_profile_provider=None):
        super().__init__(mic=mic)
        self.default_logger = LogManager.set_log_handler("core")
        self.setWindowTitle(tr('录制音频'))
        self.setMinimumWidth(560)
        self.resize(560, 420)
        self.input_data = input_data or {}
        self._is_vk = (self.mic or {}).get("backend") == VE_BACKEND
        self.ve_profile_provider = ve_profile_provider
        # speaker arguments are retained only for legacy callers.
        self.init_ui()

    def init_ui(self):
        in_group_box = self.create_in_group()
        btn_layout = self.create_cancel_ok_buttons()
        self.default_btn = QPushButton(tr(' 设为默认 '))
        self.default_btn.setAutoDefault(False)
        self.default_btn.setDefault(False)
        self.default_btn.clicked.connect(self.on_click_default_btn)
        cancel_btn = btn_layout.takeAt(0).widget()
        btn_layout.insertWidget(0, self.default_btn)
        btn_layout.insertWidget(btn_layout.count() - 1, cancel_btn)
        self.main_layout.addWidget(in_group_box)
        # Capture child-layout defaults only after the group joins the dialog.
        self._input_group_margins = in_group_box.layout().contentsMargins()
        margins = self._input_group_margins
        in_group_box.layout().setContentsMargins(
            margins.left(), margins.top(), margins.right(), margins.bottom() + 3)
        self.main_layout.addStretch()
        self.main_layout.addLayout(btn_layout)
        install_dialog_enter_policy(self, self.ok_btn)

    def create_in_group(self):
        in_group_box = QGroupBox(tr('输入'))
        grid_layout = QGridLayout()
        grid_layout.setHorizontalSpacing(20)
        grid_layout.setVerticalSpacing(15)

        label_time = QLabel(tr('音频时长:'))
        self.time_input = QDoubleSpinBox()
        total_time = float(self.input_data.get("total_time", 4.0))
        self.time_input.setDecimals(config_number_decimals(total_time, 1))
        self.time_input.setRange(min(0.1, total_time), max(1200, total_time))
        self.time_input.setValue(total_time)
        self.time_input.setSingleStep(0.1)
        self.time_input.setSuffix(tr(' 秒'))

        label_samplerate = QLabel(tr('采样率:'))
        self.samplerate_combo = QComboBox()
        self.samplerate_combo.addItems(["44100", "48000"])
        self.samplerate_combo.setCurrentText(str(self.input_data.get("sample_rate", 44100)))
        self._sample_rate_load_error = None
        if self._is_vk:
            self.samplerate_combo.clear()
            self.samplerate_combo.setEditable(True)
            self.samplerate_combo.setInsertPolicy(QComboBox.NoInsert)
            self.samplerate_combo.addItems([str(rate) for rate in VE_SAMPLE_RATES])
            self.samplerate_combo.setValidator(QIntValidator(
                VE_SAMPLE_RATE_MIN, VE_SAMPLE_RATE_MAX, self.samplerate_combo))
            rate_detail = ({"sample_rate": self.input_data["sample_rate"]}
                           if "sample_rate" in self.input_data else {})
            profile = self.mic.get("input_config")
            try:
                # Discovery supplies identity, not the persisted queue fallback.
                # Explicit values stay in this dialog's independent repair flow.
                if not rate_detail and self.ve_profile_provider is not None:
                    profile = None
                    profile = self.ve_profile_provider(self.mic)
                rate = resolve_ve_recording_config(
                    rate_detail, fallback_profile=profile)["sample_rate"]
            except (ValueError, OSError) as exc:
                self._sample_rate_load_error = str(exc)
                self.default_logger.warning(
                    "VE acquisition profile failed machine_id=%s: %s", self.mic.get("machine_id"), exc)
                rate = (self.input_data["sample_rate"] if "sample_rate" in self.input_data
                        else profile.get("sample_rate", tr('配置不可用'))
                        if isinstance(profile, Mapping) else tr('配置不可用'))
                self.samplerate_combo.setToolTip(ve_failure_text("configuration"))
            self.samplerate_combo.setEditText(str(rate))
            self.samplerate_combo.editTextChanged.connect(self._on_sample_rate_edited)
            self.samplerate_combo.lineEdit().textEdited.connect(self._on_sample_rate_edited)
            self.samplerate_combo.activated.connect(self._on_sample_rate_edited)
        else:
            loaded_rate = str(self.input_data.get("sample_rate", 44100))
            if self.samplerate_combo.findText(loaded_rate) == -1:
                self.samplerate_combo.addItem(loaded_rate)
                index = self.samplerate_combo.count() - 1
                self.samplerate_combo.setCurrentIndex(index)
                self.samplerate_combo.model().item(index).setEnabled(False)

        label_input_device = QLabel(tr('输入设备:'))
        self.input_device_display = QLineEdit()
        self.input_device_display.setReadOnly(True)
        if self.mic is None:
            QMessageBox.warning(self, tr('设置警告'), tr('请先连接输入设备!'))
        else:
            self.input_device_display.setPlaceholderText(
                device_display_name(self.mic) if self._is_vk else f"{self.mic.get('name')}")

        self.recording_advanced_toggle = QPushButton()
        self.recording_advanced_toggle.setObjectName("recording_advanced_toggle")
        self.recording_advanced_toggle.setText(tr('▼ 高级设置'))
        self.recording_advanced_toggle.setCheckable(True)
        self.recording_advanced_toggle.setAutoDefault(False)
        self.recording_advanced_panel = QWidget()
        self.recording_advanced_panel.setObjectName("recording_advanced_panel")
        advanced_layout = QGridLayout(self.recording_advanced_panel)
        advanced_layout.setContentsMargins(0, 0, 0, 0)
        advanced_layout.setHorizontalSpacing(20)
        advanced_layout.setVerticalSpacing(15)
        self.recording_advanced_panel.hide()
        self.recording_advanced_toggle.toggled.connect(self._set_advanced_visible)

        label_startup_trim = QLabel(tr('延迟启动:'))
        self.startup_trim_input = QSpinBox()
        self.startup_trim_input.setObjectName("recording_startup_trim_ms")
        startup_trim_ms = int(resolve_startup_trim_ms(self.input_data))
        self.startup_trim_input.setRange(0, max(600000, startup_trim_ms))
        self.startup_trim_input.setSingleStep(10)
        self.startup_trim_input.setSuffix(" ms")
        self.startup_trim_input.setValue(startup_trim_ms)
        self.startup_trim_input.setToolTip(
            tr('录音开始后的这段时间不计入有效音频，最终音频时长保持不变；设为 0 时保留开头音频。')
        )

        label_streaming_recording = QLabel(tr('实时波形:'))
        self.streaming_recording_checkbox = QCheckBox(tr('启用'))
        self.streaming_recording_checkbox.setChecked(
            bool(self.input_data.get("use_streaming_recording", False))
        )
        self.preview_time_mode_label = QLabel(tr('预览显示方式:'))
        self.preview_time_mode_combo = QComboBox()
        self.preview_time_mode_combo.addItem(
            tr('最新 10 秒'), PREVIEW_TIME_MODE_RELATIVE_LATEST
        )
        self.preview_time_mode_combo.addItem(
            tr('累计显示'), PREVIEW_TIME_MODE_CUMULATIVE
        )
        self.preview_time_mode_error_label = QLabel()
        self.preview_time_mode_error_label.setWordWrap(True)
        self._invalid_preview_time_mode = None
        self._preview_time_mode_needs_repair = False
        try:
            preview_time_mode = resolve_recording_preview_time_mode(self.input_data)
        except ValueError as exc:
            self._preview_time_mode_needs_repair = True
            self._invalid_preview_time_mode = self.input_data.get(
                RECORDING_PREVIEW_TIME_MODE_CONFIG_KEY
            )
            self.preview_time_mode_combo.setCurrentIndex(-1)
            self.preview_time_mode_error_label.setText(str(exc))
        else:
            self.preview_time_mode_combo.setCurrentIndex(
                self.preview_time_mode_combo.findData(preview_time_mode)
            )
        self.preview_time_mode_combo.currentIndexChanged.connect(
            self._on_preview_time_mode_changed
        )
        self.streaming_recording_checkbox.toggled.connect(self._on_streaming_recording_toggled)

        grid_layout.addWidget(label_time, 0, 0)
        grid_layout.addWidget(self.time_input, 0, 1)
        grid_layout.addWidget(label_samplerate, 1, 0)
        grid_layout.addWidget(self.samplerate_combo, 1, 1)
        grid_layout.addWidget(label_input_device, 2, 0)
        grid_layout.addWidget(self.input_device_display, 2, 1)
        advanced_layout.addWidget(label_streaming_recording, 0, 0)
        advanced_layout.addWidget(self.streaming_recording_checkbox, 0, 1)
        advanced_layout.addWidget(self.preview_time_mode_label, 1, 0)
        advanced_layout.addWidget(self.preview_time_mode_combo, 1, 1)
        advanced_layout.addWidget(self.preview_time_mode_error_label, 2, 0, 1, 2)
        self._on_streaming_recording_toggled(self.streaming_recording_checkbox.isChecked())
        self.ve_range_combo = QComboBox()
        self.ve_range_combo.setObjectName("ve_range_combo")
        for index, label in enumerate(VE_RANGE_LABELS):
            self.ve_range_combo.addItem(label, index)
        range_label = QLabel(tr('输入量程:'))
        if self._is_vk:
            try:
                range_index = validate_range_index(self.input_data.get(VE_RANGE_INDEX_CONFIG_KEY, 0))
            except ValueError as exc:
                self.ve_range_combo.setCurrentIndex(-1)
                self.ve_range_combo.setToolTip(str(exc))
            else:
                self.ve_range_combo.setCurrentIndex(self.ve_range_combo.findData(range_index))
        advanced_layout.addWidget(range_label, 3, 0)
        advanced_layout.addWidget(self.ve_range_combo, 3, 1)
        range_label.setVisible(self._is_vk)
        self.ve_range_combo.setVisible(self._is_vk)
        advanced_layout.addWidget(label_startup_trim, 4, 0)
        advanced_layout.addWidget(self.startup_trim_input, 4, 1)
        grid_layout.addWidget(self.recording_advanced_toggle, 3, 0, 1, 2, Qt.AlignLeft)
        grid_layout.addWidget(self.recording_advanced_panel, 4, 0, 1, 2)

        in_group_box.setLayout(grid_layout)
        return in_group_box

    def _collect_validated_values(self):
        total_time = self.time_input.value()
        if type(total_time) not in (int, float) or not math.isfinite(total_time) or total_time <= 0:
            self.time_input.setFocus()
            QMessageBox.warning(self, tr('设置警告'), tr('音频时长必须为有限正数。'))
            return
        startup_trim_ms = self.startup_trim_input.value()
        if type(startup_trim_ms) is not int or startup_trim_ms < 0:
            self._focus_advanced_field(self.startup_trim_input)
            QMessageBox.warning(self, tr('设置警告'), tr('延迟启动必须为非负整数。'))
            return
        try:
            if self._sample_rate_load_error:
                raise ValueError(self._sample_rate_load_error)
            text = self.samplerate_combo.currentText()
            if not text.isascii() or not text.isdecimal():
                raise ValueError(tr('sample_rate 必须为整数，范围 {value0}–{value1} Hz。').format(value0=VE_SAMPLE_RATE_MIN, value1=VE_SAMPLE_RATE_MAX))
            sample_rate = int(text)
            if self._is_vk:
                sample_rate = resolve_ve_recording_config({"sample_rate": sample_rate})["sample_rate"]
            elif text not in ("44100", "48000"):
                raise ValueError(tr('当前声卡不支持此采样率，请重新选择。'))
        except ValueError as exc:
            self.samplerate_combo.setFocus()
            message = (ve_failure_text("configuration")
                       if self._is_vk and self._sample_rate_load_error else str(exc))
            QMessageBox.warning(self, tr('设置警告'), message)
            return
        if self._is_vk:
            try:
                range_index = validate_range_index(self.ve_range_combo.currentData())
                resolve_ve_recording_config({
                    "sample_rate": sample_rate, VE_RANGE_INDEX_CONFIG_KEY: range_index})
            except ValueError as exc:
                self._focus_advanced_field(self.ve_range_combo)
                QMessageBox.warning(self, tr('设置警告'), str(exc))
                return
        try:
            preview_time_mode = validate_recording_preview_time_mode(
                self.preview_time_mode_combo.currentData()
            )
        except ValueError as exc:
            self.preview_time_mode_error_label.setText(str(exc))
            self._preview_time_mode_needs_repair = True
            self._invalid_preview_time_mode = self.input_data.get(
                RECORDING_PREVIEW_TIME_MODE_CONFIG_KEY
            )
            self._refresh_preview_time_mode_visibility()
            self._focus_advanced_field(self.preview_time_mode_combo)
            QMessageBox.warning(self, tr('设置警告'), str(exc))
            return
        values = {
            "total_time": total_time,
            "sample_rate": sample_rate,
            "startup_trim_ms": startup_trim_ms,
            "use_streaming_recording": bool(self.streaming_recording_checkbox.isChecked()),
            RECORDING_PREVIEW_TIME_MODE_CONFIG_KEY: preview_time_mode,
        }
        if self._is_vk:
            values[VE_RANGE_INDEX_CONFIG_KEY] = range_index
        return values

    def on_click_ok_btn(self):
        values = self._collect_validated_values()
        if values is None:
            return
        result = deepcopy(self.input_data)
        for key in tuple(result):
            if key.startswith("monitor_"):
                del result[key]
        result.update(values)
        self.final_data = result
        self.accept()

    def on_click_default_btn(self):
        values = self._collect_validated_values()
        if values is None:
            return
        profile_key = recording_profile_key(self.mic)
        if profile_key is None:
            QMessageBox.warning(self, tr('设置警告'), tr('无法保存当前设备默认配置，请先连接输入设备。'))
            return
        try:
            RecordingDefaultsStore().save(profile_key, values)
        except (OSError, UnicodeError, ValueError) as exc:
            self.default_logger.warning("Failed to save recording defaults for %s: %s", profile_key, exc)
            QMessageBox.warning(self, tr('设置警告'), tr('默认配置保存失败，请查看日志。'))
            return
        QMessageBox.information(self, tr('设置提示'), tr('默认配置已保存，仅用于新建录音项'))

    def _on_sample_rate_edited(self, _value):
        self._sample_rate_load_error = None
        self.samplerate_combo.setToolTip("")

    def _set_advanced_visible(self, visible):
        self.recording_advanced_panel.setVisible(visible)
        self.recording_advanced_toggle.setText(tr('▲ 高级设置') if visible else tr('▼ 高级设置'))
        margins = self._input_group_margins
        self.recording_advanced_panel.parentWidget().layout().setContentsMargins(
            margins.left(), margins.top(), margins.right(),
            margins.bottom() + (0 if visible else 3))
        self._resize_for_advanced_settings()

    def _resize_for_advanced_settings(self):
        self.recording_advanced_panel.parentWidget().layout().activate()
        self.main_layout.activate()
        self.resize(self.width(), self.sizeHint().expandedTo(self.minimumSize()).height())

    def _focus_advanced_field(self, field):
        self.recording_advanced_toggle.setChecked(True)
        field.setFocus()

    def _on_streaming_recording_toggled(self, checked: bool):
        self._refresh_preview_time_mode_visibility()

    def _on_preview_time_mode_changed(self, _index):
        try:
            validate_recording_preview_time_mode(
                self.preview_time_mode_combo.currentData()
            )
        except ValueError:
            return
        self._preview_time_mode_needs_repair = False
        self._invalid_preview_time_mode = None
        self.preview_time_mode_error_label.clear()
        self._refresh_preview_time_mode_visibility()

    def _refresh_preview_time_mode_visibility(self):
        if not hasattr(self, "preview_time_mode_combo"):
            return
        needs_repair = self._preview_time_mode_needs_repair
        has_effective_preview = self.streaming_recording_checkbox.isChecked()
        visible = needs_repair or has_effective_preview
        self.preview_time_mode_label.setVisible(visible)
        self.preview_time_mode_combo.setVisible(visible)
        self.preview_time_mode_error_label.setVisible(needs_repair)
        if self.recording_advanced_panel.isVisible():
            self._resize_for_advanced_settings()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = RecordConfigWindow({"total_time": 4.0, "sample_rate": 44100})
    window.show()
    app.exec_()
