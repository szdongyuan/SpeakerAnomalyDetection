"""Single-axis acceleration RMS analysis for one or more WAV channels."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QGridLayout, QWidget

from base.analysis.wav_input import sample_window
from base.analysis_config_validation import vibration_rms_limits
from base.load_config import LoadUiConfig
from consts.running_consts import DEFAULT_DIR
from ui.custom_ui_widget.widgets import CheckBox, DoubleSpinBox, Label, MessageBox
from ui.i18n import tr
from ui.ui_analysis_config.common_widgets import (
    AnalysisTimeRangeWidget,
    MultiChannelSelectorWidget,
    SemanticAnalysisConfigDialogBase,
)


def validate_vibration_config(config, detail):
    """Check the RMS window again when the recording duration changes."""
    vibration_rms_limits(config)
    if not config.get("analysis_time_range_enabled"):
        return
    rate = detail.get("sample_rate")
    duration = detail.get("total_time")
    if type(rate) is int and rate > 0 and type(duration) in (float, int):
        sample_window(config, int(rate * duration), rate)
    elif config["analysis_end_time_sec"] and config["analysis_start_time_sec"] >= config["analysis_end_time_sec"]:
        raise ValueError("分析时间范围无效")


class VibrationRmsConfigWindow(SemanticAnalysisConfigDialogBase):
    DEFAULT_CONFIG = {
        "analysis_time_range_enabled": False,
        "analysis_start_time_sec": 0.0,
        "analysis_end_time_sec": 0.0,
        "limit_checked": False,
        "lower_limit": None,
        "upper_limit": None,
    }

    def __init__(self, config_manager, name, available_channels, recording_detail):
        super().__init__()
        self.config_manager = config_manager
        self.recording_detail = recording_detail
        self.available_channels = available_channels
        self.setWindowTitle(tr("振动 RMS"))
        self.apply_semantic_dialog_size(width=680, height=630)
        self.section_scroll_area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.set_semantic_button_callbacks(
            default_callback=self._save_defaults,
            restore_callback=self._restore_defaults,
            ok_callback=self.on_click_ok_btn,
        )
        self._build_sections(config_manager.load_config()[name])

    def _build_sections(self, config):
        self.channel_selector = MultiChannelSelectorWidget(config, self.available_channels, self)
        for index, checkbox in self.channel_selector.channel_checkboxes.items():
            checkbox.setText(f"CH{index + 1}")
        self.add_semantic_section(
            "input", widget=self.channel_selector,
            description=tr("各通道分别计算去直流后的加速度有效值（m/s²）。"),
        )
        self.analysis_time_range_widget = AnalysisTimeRangeWidget(config, self, show_checkbox=True)
        self.add_semantic_section(
            "preprocess", widget=self.analysis_time_range_widget,
            description=tr("结束时间填 0 表示分析到录音结束。"),
        )
        judgement = self.add_semantic_section("judgment")
        self.limit_checkbox = CheckBox(tr("启用阈值"))
        judgement.addWidget(self.limit_checkbox)
        bounds = QWidget()
        grid = QGridLayout(bounds)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setColumnStretch(3, 1)
        self.limit_controls = {}
        for row, (key, title) in enumerate((("lower_limit", tr("下限")), ("upper_limit", tr("上限")))):
            enabled = CheckBox(title)
            enabled.setChecked(config.get(key) is not None)
            value = DoubleSpinBox()
            value.setDecimals(6)
            value.setRange(0, 1e9)
            value.setSingleStep(0.1)
            value.setValue(config.get(key) or 0.0)
            value.setEnabled(enabled.isChecked())
            enabled.toggled.connect(value.setEnabled)
            grid.addWidget(enabled, row, 0)
            grid.addWidget(value, row, 1)
            grid.addWidget(Label("m/s²"), row, 2)
            self.limit_controls[key] = enabled, value
        judgement.addWidget(bounds)
        self.limit_checkbox.setChecked(config.get("limit_checked", False))
        bounds.setEnabled(self.limit_checkbox.isChecked())
        self.limit_checkbox.toggled.connect(bounds.setEnabled)

    def get_default_config(self):
        config = self.channel_selector.get_config()
        config.update(self.analysis_time_range_widget.get_config())
        config["limit_checked"] = self.limit_checkbox.isChecked()
        for key, (enabled, value) in self.limit_controls.items():
            config[key] = value.value() if enabled.isChecked() else None
        return config

    def _validated_config(self):
        config = self.get_default_config()
        try:
            validate_vibration_config(config, self.recording_detail)
        except ValueError as exc:
            MessageBox.warning(self, tr("提示"), tr(str(exc)))
            return None
        return config

    def _save_defaults(self):
        config = self._validated_config()
        if config is not None:
            self.show_default_save_popup(self.config_manager.save_default_config("VIBRATION_RMS", config))

    def _restore_defaults(self):
        code, saved = LoadUiConfig.load_data_from_json(DEFAULT_DIR + "ui/ui_config/analysis_default_config.json")
        defaults = saved.get("VIBRATION_RMS", {}) if code == 0 else {}
        config = {**self.DEFAULT_CONFIG, **defaults, **self.channel_selector.get_config()}
        self.clear_semantic_sections()
        self._build_sections(config)

    def on_click_ok_btn(self):
        config = self._validated_config()
        if config is not None:
            self.accept_config(config)
