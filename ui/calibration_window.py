
import math
import os
import sys
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from numbers import Integral, Real

import numpy as np
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (
    QApplication,
    QComboBox,
    QGroupBox,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QLabel,
)
from PyQt5.QtWidgets import QMessageBox, QVBoxLayout, QPushButton
from PyQt5.QtWidgets import QWidget, QRadioButton

from ui.config_dialog_base import ConfigDialogBase
from ui.i18n import tr
from base.calibration_precision import format_calibration_factor, normalize_calibration_factor
from base.log_manager import LogManager
from base.core_algorithm.response.spl_analyzer import spl_calculation
from base.recording_process_protocol import FrozenConfig, RecordingRequest
from base.recording_service import RecordingCallbacks, RecordingService
from base.vkinging_calibration import verify_ve_calibration_result
from base.vkinging_calibration_settings import (
    VECalibrationSettingsError, build_ve_calibration_device, load_ve_calibration_settings,
)
from base.vkinging_input import (
    calibration_applicability_key, calibration_fingerprint, validate_device_snapshot,
    validate_voltage_range,
)
from base.vkinging_stores import VEStoreIOError
from ui.recording_service_bridge import RecordingProcessorFacade, RecordingServiceBridge
from base.soundcard_audio_processor import SoundcardAudioProcessor
from base.soundcard_calibration_manager import (
    MicCalibrationFormatError,
    MicCalibrationIOError,
    clear_mic_channel_calibrations,
    load_mic_channel_v2pa_factors,
    load_soundcard_vibration_channels,
    save_soundcard_vibration_channel,
    save_mic_channel_calibration,
    save_mic_channel_factor,
)
from ui.calibration_coefficient_editor import CalibrationCoefficientEditor
from ui.config_dialog_base import ConfigDialogBase
from consts import ui_style_const, error_code
from consts.acoustic_analysis.common_consts import REFERENCE_PRESSURE_PA
from consts.running_consts import DEFAULT_DIR
from consts.vkinging_consts import (
    VE_CALIBRATION_SETTINGS_RELATIVE_PATH, VE_CALIBRATION_DEFAULT_SAMPLE_RATE,
    VE_CALIBRATION_DEFAULT_RANGE_VOLTS,
)
from ui.vkinging_presentation import device_display_name, ve_failure_text
from ui.dialog_enter_policy import install_dialog_enter_policy


class CalibrationWindow(ConfigDialogBase):

    def __init__(self, input_device=None, input_channels=None, *, recording_bridge=None,
                 ve_profile_store=None, ve_calibration_store=None, test_full_scale_peak_volts=None, vibration_inputs=()):
        super().__init__()
        self.recording_bridge = recording_bridge
        self.ve_profile_store = ve_profile_store
        self.ve_calibration_store = ve_calibration_store
        self.test_full_scale_peak_volts = test_full_scale_peak_volts
        self.input_device = input_device
        self.vibration_inputs = vibration_inputs
        self.input_channels = list(input_channels or [])
        self.init_ui()
        install_dialog_enter_policy(self, None)

    def init_ui(self):
        """
        Initialize the user interface for the calibration window.
        This function sets up the window icon, title, size, and layout,
        and creates the embedded input calibration panel.
        """
        self.setWindowIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/logo_pic/ting.ico"))
        self.setWindowTitle(tr('校准窗口'))
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setMinimumWidth(460)
        self.resize(540, 540)
        cal_wnd_layout = QVBoxLayout()
        cal_wnd_layout.setContentsMargins(14, 12, 14, 12)
        cal_wnd_layout.setSpacing(20)

        self.input_calibration_flag = False

        self.input_cal_wnd = InputCalibration(
            input_device=self.input_device,
            input_channels=self.input_channels,
            recording_bridge=self.recording_bridge,
            ve_profile_store=self.ve_profile_store,
            ve_calibration_store=self.ve_calibration_store,
            test_full_scale_peak_volts=self.test_full_scale_peak_volts,
            vibration_inputs=self.vibration_inputs,
        )
        input_panel = QGroupBox(self)
        input_panel.setObjectName("calibrationPanel")
        panel_layout = QVBoxLayout(input_panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.addWidget(self.input_cal_wnd)
        self.input_cal_wnd.calibration_finished.connect(
            self._on_input_calibration_finished
        )
        self.input_cal_wnd.calibration_state_changed.connect(
            self._on_input_calibration_state_changed
        )
        self.input_cal_wnd.calibration_availability_changed.connect(self._sync_calibration_button_state)

        btn_layout = self.create_btn_box()
        self._sync_calibration_button_state()

        cal_wnd_layout.addWidget(input_panel)
        cal_wnd_layout.addLayout(btn_layout)
        self.setLayout(cal_wnd_layout)
        self.apply_config_dialog_theme(f"""
            QGroupBox {{
                background: {ui_style_const.COLOR_CARD_BG};
                border: 1px solid {ui_style_const.COLOR_BORDER};
                border-radius: 6px;
                padding: 29px 3px 3px;
            }}
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 12px;
                top: 8px;
                color: {ui_style_const.COLOR_PRIMARY};
            }}
            QGroupBox#calibrationPanel {{ border: none; padding: 0; background: transparent; }}
            QPushButton#calibrate, QPushButton#resetCalibration {{
                min-width: 5em; max-width: 5em;
            }}
            QLabel#calibrationTime {{ color: {ui_style_const.COLOR_PRIMARY}; }}
            QPushButton#calibrate:enabled {{
                color: white; background: {ui_style_const.COLOR_PRIMARY};
            }}
            QPushButton#calibrate:enabled:hover {{ background: {ui_style_const.COLOR_PRIMARY_HOVER}; }}
        """)
        for surface in (self, input_panel):
            self.input_cal_wnd.coefficient_editor.register_confirmation_surface(surface)

    def create_btn_box(self):
        """
        Create a button box

        This method creates a horizontal layout containing calibration, reset, and cancel buttons.
        Spacers are used to adjust the spacing between the buttons in the layout.
        """
        btn_layout = QHBoxLayout()
        self.cal_btn = QPushButton(tr("开始校准"))
        self.cal_btn.clicked.connect(self.clicked_calibration_button)
        self.reset_btn = QPushButton(tr("重置"))
        self.reset_btn.clicked.connect(self.clicked_reset_button)
        cancel_btn = QPushButton(tr(' 退  出 '))
        cancel_btn.clicked.connect(self.clicked_close_button)
        for button, action in ((self.cal_btn, "calibrate"), (self.reset_btn, "reset"),
                               (cancel_btn, "exit")):
            self.input_cal_wnd.coefficient_editor.register_action(button, action)
        self.cal_btn.setObjectName("calibrate")
        self.reset_btn.setObjectName("resetCalibration")
        btn_layout.addWidget(cancel_btn)
        btn_layout.addStretch()
        btn_layout.addWidget(self.reset_btn)
        btn_layout.addWidget(self.cal_btn)
        return btn_layout

    def clicked_calibration_button(self):
        """Start input calibration when its controls are available."""
        if not self.input_cal_wnd.coefficient_editor.before_action("calibrate"):
            return
        if not self._input_calibration_controls_available():
            self._sync_calibration_button_state()
            return
        self.cal_btn.setDisabled(True)
        self.input_cal_wnd.clicked_calibration()
        self._sync_calibration_button_state()

    def _on_input_calibration_finished(self, _success):
        self._sync_calibration_button_state()

    def _on_input_calibration_state_changed(self, changed):
        if changed:
            self.input_calibration_flag = True
        self._sync_calibration_button_state()

    def _input_calibration_controls_available(self):
        bridge = self.input_cal_wnd.recording_bridge
        if (bridge is not None
                and not self.input_cal_wnd._can_start_recording_workflow()):
            return False
        return (
            self.input_cal_wnd.calibration_available
            and not self.input_cal_wnd._recording_closed
            and self.input_cal_wnd.current_channel is not None
            and self.input_cal_wnd.streaming_processor is None
        )

    def _sync_calibration_button_state(self, _index=None):
        enabled = self._input_calibration_controls_available()
        panel = self.input_cal_wnd
        self.cal_btn.setEnabled(enabled)
        self.reset_btn.setEnabled(enabled)
        panel.sensitivity_box.setEnabled(enabled and panel.vibration_readable)
        if self.input_cal_wnd._ve_input:
            self.input_cal_wnd.channel_combo_box.setEnabled(enabled)
            self.input_cal_wnd.standard_spl_i.setEnabled(enabled)
            self.input_cal_wnd.standard_spl_ii.setEnabled(enabled)

    def clicked_reset_button(self):
        """Reset input calibration when its controls are available."""
        if not self.input_cal_wnd.coefficient_editor.before_action("reset"):
            return
        if not self._input_calibration_controls_available():
            self._sync_calibration_button_state()
            return
        self.input_cal_wnd.reset_btn_clicked()
        self._sync_calibration_button_state()

    def clicked_close_button(self):
        """Close the window and release input recording resources."""
        self.reject()

    def reject(self):
        self.input_cal_wnd.coefficient_editor.before_action("exit")
        self.input_cal_wnd.close_recording()
        super().reject()

    def closeEvent(self, event):
        self.input_cal_wnd.coefficient_editor.before_action("exit")
        self.input_cal_wnd.close_recording()
        super().closeEvent(event)

    def done(self, result):
        self.input_cal_wnd.coefficient_editor.before_action("exit")
        self.input_cal_wnd.close_recording()
        super().done(result)


@dataclass(frozen=True)
class _VECalibrationContext:
    request: RecordingRequest
    standard_spl: float
    calibrated_at: str
    hardware_fingerprint: FrozenConfig


class InputCalibration(QWidget):
    calibration_finished = pyqtSignal(bool)
    calibration_state_changed = pyqtSignal(bool)
    calibration_availability_changed = pyqtSignal()

    def __init__(self, input_device=None, input_channels=None, *, recording_bridge=None,
                 ve_profile_store=None, ve_calibration_store=None, test_full_scale_peak_volts=None, vibration_inputs=()):
        super().__init__()
        self.vibration_inputs = frozenset(vibration_inputs)
        self.recording_bridge = recording_bridge
        self.ve_profile_store = ve_profile_store
        self.ve_calibration_store = ve_calibration_store
        self._ve_input = (input_device or {}).get("backend") == "vkinging"
        self.test_full_scale_peak_volts = test_full_scale_peak_volts
        self._test_input_ranges = None
        if self._ve_input and isinstance(test_full_scale_peak_volts, dict):
            self._test_input_ranges = dict(test_full_scale_peak_volts)
            self.test_full_scale_peak_volts = None
        elif self._ve_input:
            if type(test_full_scale_peak_volts) not in (int, float):
                self.test_full_scale_peak_volts = None
            else:
                try:
                    _, self.test_full_scale_peak_volts = validate_voltage_range(
                        -test_full_scale_peak_volts, test_full_scale_peak_volts)
                except ValueError:
                    self.test_full_scale_peak_volts = None
        self._ve_capture_context = None
        self._ve_accepted_audio = None
        self._ve_calibration_records = {}
        self._ve_display_device = None
        self._owns_recording_bridge = False
        self._recording_closed = False
        self._release_notice_session = None
        if recording_bridge is not None:
            recording_bridge.shutting_down.connect(self.close_recording)
        self.input_device = input_device
        self.input_channels = self._normalize_input_channels(input_channels)
        self.saved_v2pa_factors = {}
        self.current_channel = None
        self.calibration_available = False
        self.calibration_unavailable_message = None
        self.default_logger = LogManager.set_log_handler("core")  # Configures and retrieves the logger
        self.stop_timer = False  # Initializes the stop timer flag to False
        self.update_ui_timer = QTimer()
        self.update_ui_timer.setInterval(1000)
        self.update_ui_timer.timeout.connect(self.update_recorded_time)

        # Streaming recording state (no waveform display needed)
        self.streaming_processor = None
        self.active_capture_channel = None

        self.init_ui()
        self.coefficient_editor = CalibrationCoefficientEditor(
            self.v2pa_factor_lineedit, self._save_coefficient,
            lambda message: self.calibration_popup(success_flag=False, message=message),
            parent=self,
        )
        self.coefficient_editor.register_action(self.channel_combo_box, "channel")
        for surface in (self, *self.findChildren(QGroupBox), *self.findChildren(QLabel)):
            self.coefficient_editor.register_confirmation_surface(surface)
        self._display_coefficient_context = None
        self._initialize_calibration_state()
        # The shared bridge has no busy-change signal. Poll only panel admission;
        # persistence still rechecks live state synchronously at every commit.
        self.coefficient_state_timer = QTimer(self)
        self.coefficient_state_timer.setInterval(100)
        self.coefficient_state_timer.timeout.connect(self._sync_coefficient_editability)
        self.coefficient_state_timer.start()

    def _coefficient_context(self, device=None):
        device = self.input_device if device is None else device
        if not isinstance(device, Mapping) or self.current_channel is None:
            return None
        if self._ve_input:
            device = self._ve_hardware_device(device)
            return calibration_applicability_key(calibration_fingerprint(
                device, self.current_channel, device["input_config"]))
        return (tuple(device.get(key) for key in
                      ("backend", "index", "name", "hostapi", "max_input_channels")),
                self.current_channel)

    def _coefficient_available(self):
        device = self.input_device
        available = (not self._recording_closed and self.calibration_available
                and isinstance(device, Mapping) and device.get("available", True)
                and self.current_channel in self.input_channels
                and self.streaming_processor is None and self.active_capture_channel is None
                and self._can_start_recording_workflow())
        if not available:
            return False
        if self._ve_input:
            return self.current_channel in device.get("physical_channels", ())
        count = device.get("max_input_channels")
        return isinstance(count, Integral) and 0 <= self.current_channel < count

    def _display_context_is_current(self):
        device = self.input_device
        if (self._recording_closed or not self.calibration_available
                or not isinstance(device, Mapping) or not device.get("available", True)
                or self.current_channel is None or self.current_channel not in self.input_channels):
            return False
        if self._ve_input:
            if self.current_channel not in device.get("physical_channels", ()):
                return False
        else:
            count = device.get("max_input_channels")
            if not isinstance(count, Integral) or not 0 <= self.current_channel < count:
                return False
        try:
            return self._coefficient_context() == self._display_coefficient_context
        except ValueError:
            # Live VE config may become unsupported; disable/discard until the
            # existing explicit refresh path can report its domain diagnostic.
            return False

    def _sync_coefficient_editability(self):
        context_is_current = self._display_context_is_current()
        enabled = self._coefficient_available() and context_is_current
        was_editable = not self.v2pa_factor_lineedit.isReadOnly()
        if enabled != was_editable:
            self.coefficient_editor.set_editable(enabled)
            self.calibration_availability_changed.emit()
        self._refresh_full_scale_spl_display(context_is_current=context_is_current)

    @staticmethod
    def _full_scale_spl_from_factor(factor, peak=1.0):
        for value in (factor, peak):
            if isinstance(value, bool) or not isinstance(value, Real):
                return None
            try:
                if not math.isfinite(value) or value <= 0:
                    return None
            except OverflowError:
                # A non-representable numeric input cannot produce a display value.
                return None
        return (20 * (math.log10(factor) + math.log10(peak)
                      - math.log10(REFERENCE_PRESSURE_PA))
                - 10 * math.log10(2))

    def _refresh_full_scale_spl_display(self, *, context_is_current=None):
        if context_is_current is None:
            context_is_current = self._display_context_is_current()
        factor = self.saved_v2pa_factors.get(self.current_channel) if context_is_current else None
        peak = 1.0
        if self._ve_input:
            record = self._ve_calibration_records.get(self.current_channel)
            if record is None or record["status"] != "valid":
                factor = None
            if self._test_input_ranges is not None:
                self.test_full_scale_peak_volts = self._test_input_ranges.get(self.current_channel)
                self._update_full_scale_tooltip()
            peak = self.test_full_scale_peak_volts
        level = self._full_scale_spl_from_factor(factor, peak)
        self.full_scale_spl_lineedit.setText("—" if level is None else f"{level:.2f}")

    def _save_coefficient(self, context, factor):
        try:
            if not self._coefficient_available() or context != self._coefficient_context():
                raise ValueError(tr('输入设备、通道或录音状态已变更，请重新打开校准窗口'))
            if self._ve_input:
                device = self._current_ve_device()
                if (not device["available"] or self.current_channel not in device["physical_channels"]
                        or context != self._coefficient_context(device)):
                    raise ValueError(tr('VE 输入设备或通道已变更'))
                record = self.ve_calibration_store.save_factor(
                    device, self.current_channel, v2pa_factor=factor,
                    calibrated_at=datetime.now(timezone.utc).isoformat())
            else:
                save_mic_channel_factor(factor, self.input_device, self.current_channel)
        except (ValueError, MicCalibrationFormatError, MicCalibrationIOError, VEStoreIOError) as exc:
            self.default_logger.error(f"Failed to save input calibration coefficient: {exc}")
            self.calibration_popup(success_flag=False, message=(ve_failure_text("calibration")
                if self._ve_input else tr('输入校准系数保存失败，请重试。')))
            return False
        if self._ve_input:
            self._ve_calibration_records[self.current_channel] = record
        self.saved_v2pa_factors[self.current_channel] = factor
        self._refresh_channel_display(refresh_sensitivity=False)
        self.calibration_state_changed.emit(True)
        return True

    def _can_start_recording_workflow(self):
        bridge = self.recording_bridge
        return bridge is None or not bridge.service.busy

    @staticmethod
    def _normalize_input_channels(input_channels):
        normalized = []
        seen = set()
        for channel in input_channels or []:
            if isinstance(channel, bool) or not isinstance(channel, Integral):
                continue
            physical_channel = int(channel)
            if physical_channel < 0 or physical_channel in seen:
                continue
            seen.add(physical_channel)
            normalized.append(physical_channel)
        return normalized

    def _initialize_calibration_state(self):
        if self._ve_input:
            self.refresh_ve_calibration_state()
            return
        if self.input_device is None:
            self._set_calibration_unavailable(tr('未选择输入设备'))
            return
        if not self.input_channels:
            self._set_calibration_unavailable(tr('未选择有效输入通道'))
            return

        try:
            self.saved_v2pa_factors = load_mic_channel_v2pa_factors(
                self.input_device
            )
        except (MicCalibrationFormatError, MicCalibrationIOError) as exc:
            self.default_logger.error(
                f"Failed to load input calibration registry: {exc}"
            )
            self._set_calibration_unavailable(tr('状态: 输入校准文件错误'))
            QMessageBox.critical(
                self,
                tr('输入校准错误'),
                tr('输入校准文件错误，无法进行输入校准'),
            )
            return

        self.calibration_available = True
        self.calibration_unavailable_message = None
        self.channel_combo_box.setEnabled(True)
        initial_channel = next(
            (
                channel
                for channel in self.input_channels
                if channel not in self.saved_v2pa_factors
            ),
            self.input_channels[0],
        )
        self.channel_combo_box.setCurrentIndex(
            self.channel_combo_box.findData(initial_channel)
        )
        self._on_channel_changed(self.channel_combo_box.currentIndex())

    def _ve_hardware_device(self, device):
        """Project live hardware with legal calibration-owned acquisition values."""
        if not isinstance(device, Mapping):
            raise ValueError(tr('VE 输入设备身份无效'))
        if not isinstance(device.get("input_config"), Mapping):
            raise ValueError(tr('VE 输入硬件配置无效'))
        config = dict(device["input_config"])
        config.update(sample_rate=VE_CALIBRATION_DEFAULT_SAMPLE_RATE,
                      range_min=-VE_CALIBRATION_DEFAULT_RANGE_VOLTS,
                      range_max=VE_CALIBRATION_DEFAULT_RANGE_VOLTS)
        return {**device, "input_config": config}

    def _current_ve_device(self):
        if self.ve_calibration_store is None:
            raise ValueError(tr('VE 校准需要共享校准存储'))
        device = self._ve_hardware_device(self.input_device)
        identity = calibration_fingerprint(device, 0, device["input_config"])
        try:
            # Observe actual mode/unit before acquisition validation so changed
            # hardware invalidates saved coefficients even when unsupported.
            self.ve_calibration_store.observe(device)
        except ValueError:
            previous = self._ve_display_device
            if previous is not None and identity["machine_id"] == previous["machine_id"]:
                self._set_ve_records(self.ve_calibration_store.observe(previous))
            raise
        return validate_device_snapshot(device)

    def _set_ve_records(self, records):
        self._ve_calibration_records = records
        self.saved_v2pa_factors = {
            channel: record["v2pa_factor"] for channel, record in records.items()
            if record["status"] == "valid"
        }

    def refresh_ve_calibration_state(self):
        """Refresh live hardware and shared coefficients without reading capture settings."""
        if (not self._ve_input or self._recording_closed or self.streaming_processor is not None
                or not self._can_start_recording_workflow()):
            return False
        try:
            device = self._current_ve_device()
            if (not device["available"] or not self.input_channels
                    or not set(self.input_channels).issubset(device["physical_channels"])):
                raise ValueError(tr('VE 输入设备或物理通道不可用'))
            records = self.ve_calibration_store.observe(device)
        except (ValueError, VEStoreIOError) as exc:
            machine_id = self.input_device.get("machine_id") if isinstance(self.input_device, Mapping) else None
            self.default_logger.error(
                f"VE input calibration unavailable machine_id={machine_id}: {exc}")
            self._set_calibration_unavailable(ve_failure_text("unavailable"))
            return False
        self._ve_display_device = device
        self._set_ve_records(records)
        self.calibration_available = True
        self.calibration_unavailable_message = None
        self.channel_combo_box.setEnabled(True)
        self.standard_spl_i.setEnabled(True)
        self.standard_spl_ii.setEnabled(True)
        selected = self.current_channel
        if selected not in self.input_channels:
            selected = next((channel for channel in self.input_channels
                             if channel not in self.saved_v2pa_factors), self.input_channels[0])
        self._select_channel(selected)
        return True

    def _set_calibration_unavailable(self, message):
        self.calibration_available = False
        self.calibration_unavailable_message = message
        self.current_channel = None
        self.channel_combo_box.blockSignals(True)
        self.channel_combo_box.setCurrentIndex(-1)
        self.channel_combo_box.blockSignals(False)
        self.channel_combo_box.setEnabled(False)
        self.channel_status_label.setText(message)
        self.sensitivity_edit.clear()
        self.vibration_readable = False
        self._display_coefficient_context = None
        self.coefficient_editor.show_value(None, None)
        self.coefficient_editor.set_editable(False)
        if self._ve_input:
            self.standard_spl_i.setEnabled(False)
            self.standard_spl_ii.setEnabled(False)
        self._refresh_full_scale_spl_display()

    def _on_channel_changed(self, index):
        if not self.coefficient_editor.before_action("channel"):
            self.channel_combo_box.blockSignals(True)
            self.channel_combo_box.setCurrentIndex(self.channel_combo_box.findData(self.current_channel))
            self.channel_combo_box.blockSignals(False)
            return
        if not self.calibration_available or index < 0:
            self.current_channel = None
            self._refresh_full_scale_spl_display()
            return
        if self.active_capture_channel is not None:
            pinned_index = self.channel_combo_box.findData(
                self.active_capture_channel
            )
            if index != pinned_index:
                self.channel_combo_box.blockSignals(True)
                self.channel_combo_box.setCurrentIndex(pinned_index)
                self.channel_combo_box.blockSignals(False)
            self.current_channel = self.active_capture_channel
            return
        self.current_channel = self.channel_combo_box.itemData(index)
        self._refresh_channel_display()

    def _begin_capture(self, physical_channel):
        self.coefficient_editor.set_editable(False)
        self.active_capture_channel = physical_channel
        self.channel_combo_box.setEnabled(False)
        self.channel_status_label.setText(tr('状态: 录制中'))
        if self._ve_input:
            self.standard_spl_i.setEnabled(False)
            self.standard_spl_ii.setEnabled(False)

    def _clear_active_capture(self, refresh_display=True):
        captured_channel = self.active_capture_channel
        self.active_capture_channel = None
        if self._ve_input:
            self._ve_capture_context = None
            self._ve_accepted_audio = None
            enabled = self.calibration_available and not self._recording_closed
            enabled = enabled and self._can_start_recording_workflow()
            self.standard_spl_i.setEnabled(enabled)
            self.standard_spl_ii.setEnabled(enabled)
        if not self.calibration_available:
            return
        if captured_channel is not None:
            captured_index = self.channel_combo_box.findData(captured_channel)
            if captured_index >= 0:
                self.channel_combo_box.blockSignals(True)
                self.channel_combo_box.setCurrentIndex(captured_index)
                self.channel_combo_box.blockSignals(False)
                self.current_channel = captured_channel
        self.channel_combo_box.setEnabled(enabled if self._ve_input else True)
        if refresh_display:
            self._refresh_channel_display()

    def _refresh_channel_display(self, *, refresh_sensitivity=True):
        if self._recording_closed:
            self._refresh_full_scale_spl_display()
            return
        factor = self.saved_v2pa_factors.get(self.current_channel)
        self._display_coefficient_context = self._coefficient_context(
            self._ve_display_device if self._ve_input else None)
        self.coefficient_editor.show_value(self._display_coefficient_context, factor)
        self.coefficient_editor.set_editable(self._coefficient_available())
        self._refresh_full_scale_spl_display()
        if refresh_sensitivity:
            self._refresh_vibration_fields()
        self.calibration_availability_changed.emit()
        if self._ve_input:
            record = self._ve_calibration_records.get(self.current_channel)
            status = record["status"] if record is not None else "none"
            text = {"none": tr("未校准，仅电压数据"), "valid": tr("校准有效"),
                    "invalidated": tr("配置已变更，需重新校准")}[status]
            self.channel_status_label.setText(tr('状态: ') + text)
            return
        factor = self.saved_v2pa_factors.get(self.current_channel)
        if factor is None:
            self.channel_status_label.setText(tr('状态: 未校准'))
            return
        self.channel_status_label.setText(tr('状态: 已校准'))

    def _select_channel(self, physical_channel):
        index = self.channel_combo_box.findData(physical_channel)
        self.channel_combo_box.blockSignals(True)
        self.channel_combo_box.setCurrentIndex(index)
        self.channel_combo_box.blockSignals(False)
        self.current_channel = physical_channel if index >= 0 else None
        self._refresh_channel_display()

    def _next_uncalibrated_channel(self, completed_channel):
        current_index = self.input_channels.index(completed_channel)
        search_order = (
            self.input_channels[current_index + 1 :]
            + self.input_channels[:current_index]
        )
        return next(
            (
                channel
                for channel in search_order
                if channel not in self.saved_v2pa_factors and channel not in self.vibration_inputs
            ),
            None,
        )

    def _success_popup_message(self, factor, next_channel):
        message = (
            tr('校准成功\n本次校准结果：{value0} Pa/V').format(value0=format_calibration_factor(factor))
        )
        if next_channel is not None:
            index = self.channel_combo_box.findData(next_channel)
            label = self.channel_combo_box.itemText(index)
            message += tr('\n下次校准通道：{value0}').format(value0=label)
        return message

    def init_ui(self):
        """
        Initializes the user interface.

        This method sets up the window title, window properties, and size constraints.
        It also initializes the UI layout and applies custom stylesheets to various widgets.
        """
        self.standard_spl_flag = True
        self.recorded_flag = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.create_input_device_box())
        layout.addWidget(self.create_standard_spl_box())
        layout.addWidget(self.create_recorded_box())
        layout.addWidget(self.create_v2pa_factor_box())

        self.sensitivity_box = QGroupBox(tr("加速度计标称灵敏度"))
        fields = QHBoxLayout(self.sensitivity_box)
        self.sensitivity_edit = QLineEdit()
        self.sensitivity_edit.setPlaceholderText(tr("选填"))
        self.sensitivity_unit = QComboBox()
        self.sensitivity_unit.addItems(["mV/g", "mV/(m/s²)"])
        self.save_sensitivity_btn = QPushButton(tr("保存"))
        self.save_sensitivity_btn.clicked.connect(self.save_vibration_parameters)
        fields.addWidget(self.sensitivity_edit, 1)
        fields.addWidget(self.sensitivity_unit)
        fields.addWidget(self.save_sensitivity_btn)
        layout.addWidget(self.sensitivity_box)
        layout.addStretch()
        self.vibration_readable = False

    def _refresh_vibration_fields(self):
        if not self._display_context_is_current():
            self.sensitivity_edit.clear()
            self.vibration_readable = False
            return
        try:
            if self._ve_input:
                record = self.ve_calibration_store.vibration_sensitivities(self.input_device).get(self.current_channel)
            else:
                settings = load_soundcard_vibration_channels(self.input_device).get(self.current_channel, {})
                record = settings.get("sensitivity")
        except (VEStoreIOError, MicCalibrationIOError, MicCalibrationFormatError, ValueError) as exc:
            self.sensitivity_edit.clear()
            self.sensitivity_edit.setPlaceholderText(tr("读取失败"))
            self.sensitivity_box.setToolTip(str(exc))
            self.vibration_readable = False
            return
        self.sensitivity_edit.setText(str(record["value"]) if record else "")
        self.sensitivity_unit.setCurrentText(record["unit"] if record else "mV/g")
        self.sensitivity_edit.setPlaceholderText(tr("选填"))
        self.sensitivity_box.setToolTip("")
        self.vibration_readable = True

    def save_vibration_parameters(self):
        if not self.vibration_readable:
            return
        if not self._coefficient_available() or not self._display_context_is_current():
            return
        try:
            value = self.sensitivity_edit.text().strip()
            record = None
            if value:
                record = {"source": "nominal", "unit": self.sensitivity_unit.currentText(),
                          "value": float(value)}
            if self._ve_input:
                self.ve_calibration_store.set_vibration_sensitivity(self._current_ve_device(), self.current_channel, record)
            else:
                settings = {"sensitivity": record}
                save_soundcard_vibration_channel(self.input_device, self.current_channel, settings)
        except (ValueError, VEStoreIOError, MicCalibrationFormatError, MicCalibrationIOError) as exc:
            self.calibration_popup(False, f"振动灵敏度保存失败：{exc}")
            return
        self._refresh_vibration_fields()
        self.calibration_state_changed.emit(True)

    def create_input_device_box(self):
        input_device_box = QGroupBox(tr('校准输入'))
        device_name = tr('未选择输入设备')
        if self.input_device is not None:
            getter = getattr(self.input_device, "get", None)
            if callable(getter):
                device_name = (device_display_name(self.input_device) if self._ve_input
                               else str(getter("name") or device_name))

        self.input_device_label = QLabel(device_name)
        self.input_device_label.setTextFormat(Qt.PlainText)
        self.input_device_label.setWordWrap(True)
        self.input_device_label.setToolTip(device_name)
        self.channel_combo_box = QComboBox()
        for channel in self.input_channels:
            self.channel_combo_box.addItem(f"In{channel + 1}", channel)
        self.channel_combo_box.currentIndexChanged.connect(
            self._on_channel_changed
        )
        self.channel_status_label = QLabel(tr("状态: 未校准"))
        self.channel_status_label.setWordWrap(True)

        input_device_layout = QGridLayout()
        input_device_layout.addWidget(self.input_device_label, 0, 0, 1, 2)
        input_device_layout.addWidget(QLabel(tr('输入通道')), 1, 0)
        input_device_layout.addWidget(self.channel_combo_box, 1, 1)
        input_device_layout.addWidget(self.channel_status_label, 2, 0, 1, 2)
        input_device_box.setLayout(input_device_layout)
        return input_device_box

    def _update_full_scale_tooltip(self):
        if not self._ve_input:
            tooltip = tr('按峰值为 1 的正弦波 RMS 换算，不代表设备实际无失真测量上限。')
        elif self.test_full_scale_peak_volts is not None:
            tooltip = (tr('按当前测试量程 ±{value0:g} V 的正弦波 RMS 换算，不代表设备实际无失真测量上限。').format(value0=self.test_full_scale_peak_volts))
        else:
            tooltip = tr("当前测试量程不可用，不影响输入校准。\n请在「产品测试配置 → 通道映射」中检查输入量程。")
        for control in (self.full_scale_spl_label, self.full_scale_spl_lineedit,
                        self.full_scale_spl_unit_label):
            control.setToolTip(tooltip)

    def create_v2pa_factor_box(self):
        """
        Create a QGroupBox to display the sound pressure v2pa_factor.

        This method retains the editable confirmed coefficient and adds a
        read-only theoretical full-scale SPL result on the second row.

        Returns:
            QGroupBox: A QGroupBox containing the sound pressure v2pa_factor label and line edit.
        """
        v2pa_factor_box = QGroupBox(tr('校准结果'))
        v2pa_factor_label = QLabel(tr('校准系数（Pa/V）：'))
        self.v2pa_factor_lineedit = QLineEdit()
        self.v2pa_factor_lineedit.setReadOnly(True)

        self.full_scale_spl_label = QLabel(tr("量程上限"))
        self.full_scale_spl_lineedit = QLineEdit("—")
        self.full_scale_spl_lineedit.setReadOnly(True)
        self.full_scale_spl_unit_label = QLabel("dB SPL")
        self._update_full_scale_tooltip()
        result_layout = QGridLayout()
        result_layout.setColumnStretch(1, 1)
        result_layout.addWidget(v2pa_factor_label, 0, 0)
        result_layout.addWidget(self.v2pa_factor_lineedit, 0, 1)
        result_layout.addWidget(self.full_scale_spl_label, 1, 0)
        result_layout.addWidget(self.full_scale_spl_lineedit, 1, 1)
        result_layout.addWidget(self.full_scale_spl_unit_label, 1, 2)
        v2pa_factor_box.setLayout(result_layout)

        return v2pa_factor_box

    def create_recorded_box(self):
        """
        Create a QGroupBox to display recorded audio information.

        Returns:
            QGroupBox: A QGroupBox containing the recorded time information.
        """
        recorded_box = QGroupBox(tr('录制音频'))
        recorded_label = QLabel(tr('录制时间：'))
        self.recorded_label = QLabel()
        self.recorded_label.setObjectName("calibrationTime")
        self.recorded_time = 10
        self.recorded_label.setText(f"{self.recorded_time} s")
        recorded_layout = QHBoxLayout()
        recorded_layout.addWidget(recorded_label)
        recorded_layout.addWidget(self.recorded_label)
        recorded_layout.addStretch()
        recorded_box.setLayout(recorded_layout)

        return recorded_box

    def create_standard_spl_box(self):
        """
        Create a group box containing standard sound pressure options.

        This method generates a QGroupBox widget that includes two QRadioButton options,
        representing 94 dB and 114 dB standard sound pressure levels. When a different sound
        pressure level is selected, the set_standard_spl method is triggered to handle the logic.

        Returns:
            QGroupBox: Group box containing standard sound pressure options.
        """
        standard_spl_box = QGroupBox(tr('标准声压'))

        self.standard_spl_i = QRadioButton("94  dB")
        self.standard_spl_ii = QRadioButton("114 dB")
        self.standard_spl_i.clicked.connect(self.set_standard_spl)
        self.standard_spl_ii.clicked.connect(self.set_standard_spl)
        self.standard_spl_i.setChecked(True)

        standard_spl_layout = QHBoxLayout()
        standard_spl_layout.addWidget(self.standard_spl_i)
        standard_spl_layout.addSpacing(18)
        standard_spl_layout.addWidget(self.standard_spl_ii)
        standard_spl_layout.addStretch()
        standard_spl_box.setLayout(standard_spl_layout)

        return standard_spl_box

    def set_standard_spl(self):
        """
        Sets the value of standard_spl_flag based on the selected SPL standard.

        If self.standard_spl_i is checked, sets self.standard_spl_flag to True.
        If self.standard_spl_ii is checked, sets self.standard_spl_flag to False.
        """
        if self.standard_spl_i.isChecked():
            self.standard_spl_flag = True
        elif self.standard_spl_ii.isChecked():
            self.standard_spl_flag = False

    def _get_recording_bridge(self):
        if self.recording_bridge is None:
            self.recording_bridge = RecordingServiceBridge(RecordingService(), self)
            self._owns_recording_bridge = True
            # Qt destruction can bypass closeEvent. Capture the owned bridge,
            # never dereference the already-destroyed widget or its controls.
            bridge = self.recording_bridge
            def shutdown_owned_bridge(_=None, bridge=bridge):
                # Invalidate Python delivery before service cleanup can enqueue
                # cancellation/release events against the deleted Qt child.
                bridge._delivery_closed = True
                if not bridge._shutdown_requested:
                    bridge.service.shutdown()
            self.destroyed.connect(shutdown_owned_bridge)
            self.recording_bridge.shutting_down.connect(self.close_recording)
            QApplication.instance().aboutToQuit.connect(self.recording_bridge.shutdown)
        return self.recording_bridge


    def clicked_calibration(self):
        """Start one asynchronous, single-channel ten-second calibration."""
        if not self.coefficient_editor.before_action("calibrate"):
            return False
        if self._recording_closed:
            return False
        if not self.calibration_available or self.current_channel is None:
            self.calibration_popup(success_flag=False,
                message=self.calibration_unavailable_message or tr('请先选择输入设备和有效输入通道。'))
            return False
        bridge = self._get_recording_bridge()
        if (self.streaming_processor is not None
                or not self._can_start_recording_workflow()):
            self.calibration_popup(success_flag=False, message=tr('录音设备忙，请等待当前录音结束后再校准。'))
            return False
        self.stop_timer = False
        self.recorded_time = 10
        self._begin_capture(self.current_channel)
        if not self._ve_input:
            self.v2pa_factor_lineedit.clear()
        self._capture_standard_spl_db = 94.0 if self.standard_spl_flag else 114.0
        is_ve = self._ve_input
        machine_id = self.input_device.get("machine_id") if isinstance(self.input_device, Mapping) else None
        try:
            source_device = self._current_ve_device() if self._ve_input else self.input_device
            if self._ve_input:
                settings = load_ve_calibration_settings()
                device = build_ve_calibration_device(source_device, settings)
            else:
                device = source_device
            sample_rate = device["input_config"]["sample_rate"] if self._ve_input else 44100
            request = RecordingRequest(
                request_id=uuid.uuid4().hex, purpose="calibration", sample_rate=sample_rate,
                target_samples=sample_rate * 10, channels=(self.active_capture_channel,),
                device=device,
                # The service replaces this unused placeholder in its background
                # allocator; the widget neither creates nor removes temp files.
                path=os.path.abspath("calibration-unused.wav"),
                streaming=False, trim_samples=0, monitor={},
                calibration_metadata=None, validation_thresholds={},
            )
            if self._ve_input:
                self._ve_capture_context = _VECalibrationContext(
                    request, self._capture_standard_spl_db, datetime.now(timezone.utc).isoformat(),
                    FrozenConfig.snapshot(calibration_fingerprint(
                        source_device, self.active_capture_channel, source_device["input_config"])))
                self._ve_accepted_audio = None
            session = bridge.start(request, RecordingCallbacks(
                result_ready=self._on_calibration_result_ready,
                accepted=self._on_calibration_accepted,
                failed=self._on_calibration_failed,
                cancelled=self._on_calibration_cancelled,
                released=self._on_calibration_released,
                release_failed=self._on_calibration_release_failed,
            ))
            if self._ve_input:
                config = request.device["input_config"]
                self.default_logger.info(
                    f"VE input calibration started request_id={request.request_id} "
                    f"machine_id={machine_id} channel={request.channels[0]} "
                    f"sample_rate={request.sample_rate} "
                    f"range_min={config['range_min']} range_max={config['range_max']}")
            self.streaming_processor = RecordingProcessorFacade(session)
            self._release_notice_session = session
        except (RuntimeError, ValueError, TypeError, VEStoreIOError) as exc:
            self.streaming_processor = None
            self._clear_active_capture()
            if isinstance(exc, VECalibrationSettingsError):
                message = tr('校准参数读取失败，请检查 {value0}：{value1}').format(value0=VE_CALIBRATION_SETTINGS_RELATIVE_PATH, value1=exc)
                error_detail = message
            else:
                message = (ve_failure_text("calibration_start") if is_ve
                           else tr('输入校准录音启动失败：{value0}').format(value0=str(exc)[:80]))
                error_detail = str(exc)
            self.default_logger.error(
                f"Failed to start input calibration recording machine_id={machine_id}: {error_detail}")
            self.calibration_popup(success_flag=False, message=message)
            return False
        self.update_ui_timer.start()
        return True

    def _is_current_session(self, session):
        return (not self._recording_closed and not self.stop_timer
                and self.streaming_processor is not None
                and self.streaming_processor.session is session)

    def _on_calibration_result_ready(self, session, audio):
        if not self._is_current_session(session):
            session.reject_result("calibration window no longer owns this result")
            return
        if self._ve_input:
            try:
                self._verified_ve_audio(session, audio)
            except ValueError as exc:
                session.reject_result(str(exc))
                return
            session.accept_result()
            return
        request, descriptor = session.request, audio.descriptor
        if (descriptor.request_id != request.request_id
                or descriptor.purpose != "calibration"
                or descriptor.channels != (self.active_capture_channel,)
                or descriptor.sample_rate != request.sample_rate
                or descriptor.raw_frames != request.target_samples
                or descriptor.final_frames != request.target_samples
                or descriptor.path != request.path
                or audio.multi.shape != (request.target_samples, 1)
                or audio.mono.shape != (request.target_samples,)
                or audio.multi.dtype != np.float32 or audio.mono.dtype != np.float32
                or not np.isfinite(audio.multi).all()
                or not np.array_equal(audio.mono, audio.multi[:, 0])):
            session.reject_result(tr('输入校准录音长度或通道数据无效'))
            return
        session.accept_result()

    def _on_calibration_accepted(self, session, audio):
        if not self._is_current_session(session):
            return
        self.streaming_processor.set_recorded_audio(audio)
        if self._ve_input:
            self._ve_accepted_audio = audio
        self._on_streaming_complete()

    def _on_calibration_failed(self, session, failure):
        if self._is_current_session(session):
            device = session.request.device
            self.default_logger.error(
                f"Input calibration recording failed machine_id={device.get('machine_id')}: {failure}")
            self._finish_failed_calibration(
                ve_failure_text("calibration") if device.get("backend") == "vkinging"
                else tr('输入校准录音失败：{value0}').format(value0=failure.message))

    def _on_calibration_cancelled(self, session, _cancelled):
        if self._is_current_session(session):
            self.cancel_calibration()

    def _on_calibration_released(self, session):
        owned = self._release_notice_session is session
        if owned:
            self._release_notice_session = None
        if self._ve_input and self._is_current_session(session):
            self._on_streaming_complete()
        if self._ve_input and owned and not self._recording_closed:
            if self.streaming_processor is None:
                self._clear_active_capture()
            self.calibration_availability_changed.emit()

    def _on_calibration_release_failed(self, session, error):
        current = self._release_notice_session is session
        if current:
            self._release_notice_session = None
        self.default_logger.error(
            f"Input calibration temporary cleanup failed machine_id={session.request.device.get('machine_id')} "
            f"for {session.request.path}: {error}")
        if session.request.device.get("backend") == "vkinging":
            if current and self._is_current_session(session):
                self._finish_failed_calibration(ve_failure_text("calibration_release"))
            if current and not self._recording_closed:
                if self.streaming_processor is None:
                    self._clear_active_capture()
                self.calibration_availability_changed.emit()
            return
        if current and not self._recording_closed and not self.stop_timer:
            QMessageBox.warning(self, tr('录音资源未释放'),
                tr('输入校准临时文件未能清理，文件仍被保留。此问题不会改变本次校准结果。\n请检查路径与访问权限：\n')
                + session.request.path + "\n" + str(error))

    def _on_streaming_complete(self):
        """
        Handle streaming recording completion and calculate calibration result.
        """
        if self._ve_input:
            self._finish_ve_calibration()
            return
        processor = self.streaming_processor
        if (self.stop_timer or self._recording_closed or processor is None
                or processor.session.state != "completed"):
            return
        if not self.calibration_available:
            self._finish_failed_calibration(
                self.calibration_unavailable_message
                or tr('输入校准当前不可用。')
            )
            return
        captured_channel = self.active_capture_channel
        if captured_channel is None:
            self._finish_failed_calibration(tr('输入校准录音通道状态无效'))
            return

        try:
            recorded_data = processor.get_recorded_data()
            if recorded_data.size != processor.target_samples:
                raise ValueError(
                    tr('录音长度不完整：{value0}/{value1}').format(value0=recorded_data.size, value1=processor.target_samples)
                )

        except (RuntimeError, ValueError) as exc:
            self.default_logger.error(
                f"Failed to finish input calibration audio capture: {exc}"
            )
            self._finish_failed_calibration(str(exc))
            return

        try:
            self.average_value = self._calculate_spl_from_data(recorded_data)
            v2pa_factor = self.calculate_v2pa_factor(self.average_value, self._capture_standard_spl_db)
            if (
                not np.isfinite(self.average_value)
                or not np.isfinite(v2pa_factor)
                or v2pa_factor <= 0.0
            ):
                raise ValueError(tr('输入校准计算结果无效'))
            if (
                isinstance(processor.sample_rate, bool)
                or not isinstance(processor.sample_rate, Integral)
                or processor.sample_rate <= 0
            ):
                raise ValueError(tr('输入校准采样率无效'))

            v2pa_factor = normalize_calibration_factor(v2pa_factor)
            standard_spl_db = self._capture_standard_spl_db
            save_mic_channel_calibration(
                v2pa_factor=v2pa_factor,
                input_device=processor.session.request.device.to_dict(),
                input_channel=captured_channel,
                standard_spl_db=standard_spl_db,
                sample_rate_hz=processor.sample_rate,
                duration_seconds=processor.target_samples / processor.sample_rate,
            )
        except (
            ValueError,
            ArithmeticError,
            MicCalibrationFormatError,
            MicCalibrationIOError,
        ) as exc:
            self.default_logger.error(
                f"Failed to calculate or save input calibration: {exc}"
            )
            self._finish_failed_calibration(tr('输入校准保存失败，请重试。'))
            return

        self._stop_calibration_timers()
        self.streaming_processor = None
        self.active_capture_channel = None
        self.saved_v2pa_factors[captured_channel] = float(v2pa_factor)
        self.channel_combo_box.setEnabled(True)
        next_channel = self._next_uncalibrated_channel(captured_channel)
        self._select_channel(next_channel if next_channel is not None else captured_channel)
        self.calibration_state_changed.emit(True)
        if not self.stop_timer:
            self.calibration_popup(
                success_flag=True,
                message=self._success_popup_message(
                    v2pa_factor, next_channel
                ),
            )
            self.default_logger.info("Input calibration succeeded and was saved.")
            self.calibration_finished.emit(True)

    def _verified_ve_audio(self, session, audio):
        context, request = self._ve_capture_context, session.request
        # The service allocates a private path asynchronously AFTER start().
        # Only that path may differ from the frozen admission context.
        if (session.cancel_requested or context is None
                or replace(context.request, path=request.path) != request):
            raise ValueError(tr('输入校准请求已变更'))
        column = verify_ve_calibration_result(request, audio.descriptor, audio.multi)
        if (audio.multi.shape != (request.target_samples, 1)
                or audio.mono.shape != (request.target_samples,) or audio.mono.dtype != np.float32
                or not np.array_equal(audio.mono, column)):
            raise ValueError(tr('输入校准单通道原始电压数据不匹配'))
        return audio.mono

    def _check_ve_current_context(self, request):
        context = self._ve_capture_context
        channel = request.channels[0]
        expected = calibration_fingerprint(request.device, channel, request.device["input_config"])
        if not isinstance(self.input_device, Mapping):
            raise ValueError(tr('输入设备身份已变更'))
        device = self._ve_hardware_device(self.input_device)
        current = calibration_fingerprint(device, channel, device["input_config"])
        if (self.current_channel != channel or self.active_capture_channel != channel
                or channel not in self.input_channels
                or any(current[key] != expected[key] for key in ("backend", "model", "machine_id"))):
            raise ValueError(tr('输入设备身份或校准物理通道已变更'))
        # Observation preserves sticky mode/unit invalidation before rejection.
        device = self._current_ve_device()
        if (not device["available"] or channel not in device["physical_channels"]
                or current != context.hardware_fingerprint.to_dict()):
            raise ValueError(tr('输入校准配置已变更，需重新校准'))

    def _finish_ve_calibration(self):
        processor = self.streaming_processor
        if processor is None or not self._is_current_session(processor.session):
            return
        session = processor.session
        audio, context = self._ve_accepted_audio, self._ve_capture_context
        if (audio is None or context is None or session.state != "completed"
                or session.cancel_requested or not session.released.is_set()
                or session.release_error is not None):
            return
        try:
            request = session.request
            volts = self._verified_ve_audio(session, audio)
            self._check_ve_current_context(request)
            raw_level = self._calculate_spl_from_data(volts)
            factor = self.calculate_v2pa_factor(raw_level, context.standard_spl)
            if not np.isfinite(raw_level) or not np.isfinite(factor) or factor <= 0:
                raise ValueError(tr('输入校准计算结果无效'))
            factor = normalize_calibration_factor(factor)
            channel = request.channels[0]
            record = self.ve_calibration_store.save(
                request.device, channel, v2pa_factor=float(factor),
                standard_spl=context.standard_spl, calibration_sample_rate=request.sample_rate,
                calibration_duration_seconds=10.0, calibrated_at=context.calibrated_at)
        except (ValueError, ArithmeticError, VEStoreIOError) as exc:
            self.default_logger.error(
                f"Failed to calculate or save VE calibration machine_id={session.request.device.get('machine_id')}: {exc}")
            self._finish_failed_calibration(ve_failure_text("calibration"))
            return
        self._stop_calibration_timers()
        self.streaming_processor = None
        self._ve_calibration_records[channel] = record
        self.saved_v2pa_factors[channel] = float(factor)
        self._clear_active_capture(refresh_display=False)
        next_channel = self._next_uncalibrated_channel(channel)
        self._select_channel(next_channel if next_channel is not None else channel)
        self.calibration_state_changed.emit(True)
        self.calibration_popup(
            success_flag=True,
            message=self._success_popup_message(factor, next_channel),
        )
        self.calibration_finished.emit(True)

    def _stop_calibration_timers(self):
        self.update_ui_timer.stop()

    def _finish_failed_calibration(self, message):
        self._stop_calibration_timers()
        processor = self.streaming_processor
        self.streaming_processor = None
        self._clear_active_capture()
        if processor is not None:
            processor.stop_streaming()
        if not self.stop_timer:
            self.calibration_popup(success_flag=False, message=message)
            self.calibration_finished.emit(False)

    def _calculate_spl_from_data(self, recorded_data):
        """
        Calculate average SPL from recorded data (extracted from calculate_average_spl).

        Args:
            recorded_data (np.ndarray): Recorded audio data

        Returns:
            float: Average SPL value
        """
        step = len(recorded_data) // 3
        spl_smooth = spl_calculation(recorded_data, method="rms", window_size=1201)
        spl_smooth_mid = len(spl_smooth) // 2
        spl_smooth_start = spl_smooth_mid - step
        spl_smooth_end = spl_smooth_mid + step
        spl_sample = spl_smooth[spl_smooth_start:spl_smooth_end]
        return np.mean(spl_sample)

    def calibration_popup(self, success_flag=True, message=None):
        """
        Display a calibration result popup.

        Shows different icons and message texts based on whether the calibration was successful.
        If calibration is successful, displays an information icon and success message;
        if calibration fails, displays a critical icon and failure message.

        Parameters:
        - success_flag: Boolean indicating whether the calibration was successful. Default is True.
        """
        cal_msg = QMessageBox(self)
        if success_flag:
            cal_msg.setIcon(QMessageBox.Information)
            cal_msg.setText(message or tr('校准成功'))
            cal_msg.setWindowTitle(tr('校准成功'))
        else:
            cal_msg.setIcon(QMessageBox.Critical)
            cal_msg.setText(message or tr('校准失败，请重试'))
            cal_msg.setWindowTitle(tr('校准失败'))
        cal_msg.setStandardButtons(QMessageBox.Ok)
        cal_msg.exec_()

    def calculate_average_spl(self, recorded_dict):
        """
        Calculate the average sound pressure level (SPL).

        This method records audio data, computes the SPL curve, and then calculates the average value from a selected range.

        Parameters:
        recorded_dict - Dictionary containing information for recording.

        Returns:
        Average SPL value.
        """
        rec_code, recorded_data = SoundcardAudioProcessor().sd_rec(recorded_dict)
        step = len(recorded_data) // 3
        if rec_code == error_code.OK:
            spl_smooth = spl_calculation(
                recorded_data, method="rms", window_size=1201
            )
            spl_smooth_mid = len(spl_smooth) // 2
            spl_smooth_start = spl_smooth_mid - step
            spl_smooth_end = spl_smooth_mid + step
            spl_sample = spl_smooth[spl_smooth_start:spl_smooth_end]
            self.average_value = np.mean(spl_sample)
            return self.average_value

    def update_recorded_time(self):
        """
        Update the recorded time countdown.

        This function decrements the recorded time and updates the time display on the interface.
        The timer will stop automatically when time reaches 0 or stop_timer flag is set.
        """
        if self.recorded_time > 0 and not self.stop_timer:
            self.recorded_time -= 1
            self.recorded_label.setText(f"{self.recorded_time} s")
        else:
            self.update_ui_timer.stop()
            # Reset time for next calibration
            self.recorded_time = 10

    def calculate_v2pa_factor(self, average_value, standard_spl_db=None):
        """
        Calculate the v2pa_factor from the standard sound pressure level.

        This function calculates the v2pa_factor based on whether the standard SPL flag is set to True or False.
        If the flag is True, it uses 94 dB as the standard value; otherwise, it uses 114 dB.

        Args:
            average_value (float): The average sound pressure level value used to calculate the v2pa_factor.

        Returns:
            float: The calculated v2pa_factor value before submission normalization.
        """
        if standard_spl_db is None:
            standard_spl_db = 94.0 if self.standard_spl_flag else 114.0
        deviation_value = round(standard_spl_db - average_value, 3)
        v2pa_factor = 10 ** (deviation_value / 20)
        return v2pa_factor

    def reset_btn_clicked(self):
        """
        This method is triggered when the reset button is clicked.

        It resets the recorded time to 10 seconds and updates the recorded label to display the new time in red.
        Additionally, it clears the v2pa_factor line edit and stops any ongoing streaming recording.
        """
        if not self.coefficient_editor.before_action("reset"):
            return
        if self._ve_input:
            self._reset_ve_calibration()
            return
        if not self.calibration_available:
            return

        self._release_notice_session = None
        self._stop_calibration_timers()
        processor = self.streaming_processor
        self.streaming_processor = None
        if processor is not None:
            processor.stop_streaming()
        self._clear_active_capture(refresh_display=False)
        self.stop_timer = False

        self.recorded_time = 10
        self.recorded_label.setText(f"{self.recorded_time} s")
        try:
            changed = clear_mic_channel_calibrations(
                self.input_device,
                [ch for ch in self.input_channels if ch == self.current_channel or ch not in self.vibration_inputs],
            )
        except (
            ValueError,
            MicCalibrationFormatError,
            MicCalibrationIOError,
        ) as exc:
            self.default_logger.error(f"Failed to reset input calibration: {exc}")
            self.channel_combo_box.setEnabled(True)
            self._refresh_channel_display()
            self.calibration_popup(
                success_flag=False,
                message=tr('输入校准重置失败，请重试。'),
            )
            return

        if changed:
            self.calibration_state_changed.emit(True)
        try:
            self.saved_v2pa_factors = load_mic_channel_v2pa_factors(self.input_device)
        except (MicCalibrationFormatError, MicCalibrationIOError) as exc:
            self.default_logger.error(
                f"Failed to reload input calibration after reset: {exc}"
            )
            self._set_calibration_unavailable(tr('状态: 输入校准文件错误'))
            self.calibration_popup(
                success_flag=False,
                message=tr('输入校准文件错误，无法进行输入校准'),
            )
            return

        self.channel_combo_box.setEnabled(True)
        self._select_channel(self.input_channels[0])

    def _reset_ve_calibration(self):
        if (self._recording_closed or not self.calibration_available or self.current_channel is None
                or self.streaming_processor is not None
                or not self._can_start_recording_workflow()):
            return
        channel = self.current_channel
        try:
            device = self._ve_hardware_device(self.input_device)
            changed = self.ve_calibration_store.reset(device, channel)
        except (ValueError, VEStoreIOError) as exc:
            machine_id = self.input_device.get("machine_id") if isinstance(self.input_device, Mapping) else None
            self.default_logger.error(
                f"Failed to reset VE input calibration machine_id={machine_id}: {exc}")
            self.calibration_popup(success_flag=False, message=ve_failure_text("calibration_reset"))
            return
        self._ve_calibration_records.pop(channel, None)
        self.saved_v2pa_factors.pop(channel, None)
        self._refresh_channel_display()
        if changed:
            self.calibration_state_changed.emit(True)

    def cancel_calibration(self):
        if not self._ve_input or self._recording_closed:
            self._release_notice_session = None
        self.stop_timer = True
        self._stop_calibration_timers()
        processor = self.streaming_processor
        self.streaming_processor = None
        self._clear_active_capture()
        if processor is not None:
            processor.stop_streaming()

    def close_recording(self):
        if self._recording_closed:
            return
        self.coefficient_editor.close()
        self.coefficient_state_timer.stop()
        self._recording_closed = True
        self._refresh_full_scale_spl_display()
        self.cancel_calibration()
        if self._owns_recording_bridge:
            self.recording_bridge.shutdown()

    def closeEvent(self, event):
        self.coefficient_editor.before_action("exit")
        self.close_recording()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = CalibrationWindow()
    window.show()
    window.exec()
