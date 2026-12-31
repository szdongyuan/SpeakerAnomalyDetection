"""Spectrogram analysis configuration dialog."""

from typing import List, Optional

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QFormLayout, QVBoxLayout

from base.analysis_display_format import VIBRATION_SPEC_COLOR_DEFAULTS, spectrogram_color_limit
from base.load_config import LoadUiConfig
from consts.running_consts import DEFAULT_DIR
from ui.i18n import tr
from ui.custom_ui_widget.popuputils import PopupUtils
from ui.custom_ui_widget.widgets import (
    CheckBox,
    ComboBox,
    GroupBox,
    Label,
    MessageBox,
    SpinBox,
)
from ui.ui_analysis_config.common_widgets import (
    AnalysisChannelSpinBoxWidget,
    ChannelSelectorWidget,
    MultiChannelSelectorWidget,
    SemanticAnalysisConfigDialogBase,
)


class SpecConfigWindow(SemanticAnalysisConfigDialogBase):
    """Spectrogram configuration window using the shared semantic layout."""

    DEFAULT_CONFIG = {
        "analysis_channel": 0,
        "n_fft": 2048,
        "hop_length": 256,
        "window_func": "hann",
        "color_map": "viridis",
        "freq_scale_type": "linear",
        "top_limit": 70,
        "bottom_limit": 50,
        "custom_limit": False,
    }
    VIBRATION_DEFAULT_CONFIG = {
        **DEFAULT_CONFIG,
        **VIBRATION_SPEC_COLOR_DEFAULTS,
        "n_fft": 4096,
        "limit_checked": False,
    }
    FFT_SIZES = tuple(2**power for power in range(7, 14))
    HOP_LENGTHS = tuple(2**power for power in range(4, 13))
    WINDOW_FUNCTIONS = ("hann", "hamming", "blackman")
    COLOR_MAPS = ("viridis", "plasma", "magma", "inferno")
    FREQUENCY_SCALES = ("linear", "log")

    def __init__(
        self,
        config_manager,
        model_type,
        available_channels: Optional[List[int]] = None,
        restrict_analysis_channel: bool = False,
        allow_multiple_channels: bool = False,
        analysis_type: str = "Spec",
    ):
        super().__init__(disable_close_button=True)
        self.config_manager = config_manager
        self.config_key = model_type
        self.analysis_type = analysis_type
        self.vibration = analysis_type == "VIBRATION_SPEC"
        saved_config = self.config_manager.load_config().get(self.config_key, {})
        self._defaults = self.VIBRATION_DEFAULT_CONFIG if self.vibration else self.DEFAULT_CONFIG
        self.load_config = {**self._defaults, **saved_config}
        self.show_channel_selector = available_channels is not None
        self.allow_multiple_channels = allow_multiple_channels
        self.available_channels = available_channels
        self.restrict_analysis_channel = restrict_analysis_channel
        self.init_ui()

    def _set_colour_limit(self, spinbox, key):
        if self.vibration:
            spinbox.setRange(-300, 300)
        raw = self.load_config[key]
        level = spectrogram_color_limit(raw, self._defaults[key])
        fallback = level != raw
        try:
            value = int(level)
        except (TypeError, ValueError, OverflowError):
            value = self._defaults[key]
            fallback = True
        if fallback and self.load_config["custom_limit"]:
            spinbox.setToolTip(f"{tr(' 恢复默认 ').strip()} {value} dB")
        spinbox.setValue(max(spinbox.minimum(), min(spinbox.maximum(), value)))

    def init_ui(self):
        self.setWindowTitle(tr('振动时频图分析配置') if self.vibration else tr('Spec 分析配置'))
        self.apply_semantic_dialog_size()
        self.set_semantic_button_callbacks(
            default_callback=self.on_default_btn_clicked,
            restore_callback=self.on_restore_default_btn_clicked,
            ok_callback=self.on_click_ok_btn,
        )
        self._build_semantic_sections()

    def _build_semantic_sections(self):
        if self.show_channel_selector:
            if self.allow_multiple_channels:
                self.channel_selector = MultiChannelSelectorWidget(
                    self.load_config, self.available_channels, self,
                )
            else:
                self.channel_selector = AnalysisChannelSpinBoxWidget(
                    self.load_config,
                    self.available_channels,
                    self,
                    restrict_to_available_channels=self.restrict_analysis_channel,
                )
            self.add_semantic_section(
                "input",
                widget=self.channel_selector,
            )

        compute_group = GroupBox(tr('频谱计算参数'), self)
        compute_layout = QFormLayout(compute_group)
        compute_layout.setContentsMargins(8, 12, 8, 8)
        compute_layout.setHorizontalSpacing(12)
        compute_layout.setVerticalSpacing(8)
        compute_layout.setLabelAlignment(
            Qt.AlignRight | Qt.AlignVCenter
        )
        compute_layout.setFieldGrowthPolicy(
            QFormLayout.AllNonFixedFieldsGrow
        )

        self.freq_scale_box = ComboBox(self)
        self.freq_scale_box.addItems(("linear",) if self.vibration else self.FREQUENCY_SCALES)
        self.freq_scale_box.setCurrentText(
            str(self.load_config.get("freq_scale_type", "linear"))
        )
        compute_layout.addRow(Label(tr('频率轴类型:')), self.freq_scale_box)

        self.fft_size_box = ComboBox(self)
        self.fft_size_box.addItems(
            [str(value) for value in self.FFT_SIZES]
        )
        self.fft_size_box.setCurrentText(
            str(self.load_config.get("n_fft", 2048))
        )
        compute_layout.addRow(Label(tr('FFT 窗长:')), self.fft_size_box)

        self.hop_length_box = ComboBox(self)
        self.hop_length_box.addItems(
            [str(value) for value in self.HOP_LENGTHS]
        )
        self.hop_length_box.setCurrentText(
            str(self.load_config.get("hop_length", 256))
        )
        compute_layout.addRow(Label(tr('时间步长:')), self.hop_length_box)

        self.window_func_box = ComboBox(self)
        self.window_func_box.addItems(self.WINDOW_FUNCTIONS)
        self.window_func_box.setCurrentText(
            str(self.load_config.get("window_func", "hann"))
        )
        compute_layout.addRow(Label(tr('窗函数:')), self.window_func_box)
        self.add_semantic_section("compute", widget=compute_group)

        display_group = GroupBox(tr('频谱显示参数'), self)
        display_layout = QVBoxLayout(display_group)
        display_layout.setContentsMargins(8, 12, 8, 8)
        display_layout.setSpacing(10)

        color_layout = QFormLayout()
        color_layout.setContentsMargins(0, 0, 0, 0)
        color_layout.setLabelAlignment(
            Qt.AlignRight | Qt.AlignVCenter
        )
        self.colormap_box = ComboBox(self)
        self.colormap_box.addItems(self.COLOR_MAPS)
        self.colormap_box.setCurrentText(
            str(self.load_config.get("color_map", "viridis"))
        )
        color_layout.addRow(Label(tr('配色:')), self.colormap_box)
        display_layout.addLayout(color_layout)

        self.custom_limit_checkbox = CheckBox(tr('自定义色阶范围'), self)
        self.custom_limit_checkbox.setChecked(
            bool(self.load_config.get("custom_limit", False))
        )
        self.custom_limit_checkbox.stateChanged.connect(
            self.on_custom_limit_checkbox_changed
        )
        display_layout.addWidget(self.custom_limit_checkbox)

        self.limit_group_box = GroupBox(
            tr('色阶范围（dB re 1 m/s²，峰值）') if self.vibration else tr('色阶范围'), self
        )
        limit_layout = QFormLayout(self.limit_group_box)
        limit_layout.setContentsMargins(8, 12, 8, 8)
        limit_layout.setLabelAlignment(
            Qt.AlignRight | Qt.AlignVCenter
        )
        self.top_limit_spinbox = SpinBox(self)
        self._set_colour_limit(self.top_limit_spinbox, "top_limit")
        limit_layout.addRow(Label(tr('上限:')), self.top_limit_spinbox)
        self.bottom_limit_spinbox = SpinBox(self)
        self._set_colour_limit(self.bottom_limit_spinbox, "bottom_limit")
        limit_layout.addRow(Label(tr('下限:')), self.bottom_limit_spinbox)
        display_layout.addWidget(self.limit_group_box)
        self.on_custom_limit_checkbox_changed(
            self.custom_limit_checkbox.checkState()
        )
        self.add_semantic_section("display", widget=display_group)

    def on_custom_limit_checkbox_changed(self, state):
        self.limit_group_box.setEnabled(state == Qt.Checked)

    def get_default_config(self):
        config = {
            "n_fft": int(self.fft_size_box.currentText()),
            "hop_length": int(self.hop_length_box.currentText()),
            "window_func": self.window_func_box.currentText(),
            "color_map": self.colormap_box.currentText(),
            "freq_scale_type": self.freq_scale_box.currentText(),
            "top_limit": self.top_limit_spinbox.value(),
            "bottom_limit": self.bottom_limit_spinbox.value(),
            "custom_limit": self.custom_limit_checkbox.isChecked(),
        }
        if self.show_channel_selector:
            config.update(self.channel_selector.get_config())
        else:
            config.update(ChannelSelectorWidget.normalized_config(self.load_config))
        if self.vibration and config["hop_length"] > config["n_fft"]:
            MessageBox.warning(self, tr('设置警告'), tr('时间步长不能大于 FFT 窗长'))
            return None
        if (
            config["custom_limit"]
            and config["top_limit"] <= config["bottom_limit"]
        ):
            MessageBox.warning(
                self,
                tr('设置警告'),
                tr('上下限配置数据错误，请检查配置!'),
            )
            return None
        if self.vibration:
            config["limit_checked"] = False
        return config

    def on_default_btn_clicked(self):
        config_data = self.get_default_config()
        if not config_data:
            return
        save_flag = self.config_manager.save_default_config(
            self.analysis_type,
            config_data,
        )
        PopupUtils().save_popup(self, success_flag=save_flag)

    def on_restore_default_btn_clicked(self):
        channels = (
            self.channel_selector.get_config() if self.show_channel_selector
            else ChannelSelectorWidget.normalized_config(self.load_config)
        )
        code, saved = LoadUiConfig.load_data_from_json(
            DEFAULT_DIR + "ui/ui_config/analysis_default_config.json"
        )
        defaults = saved.get(self.analysis_type) if code == 0 and isinstance(saved, dict) else None
        if not isinstance(defaults, dict):
            defaults = {}
        # Default settings may have been saved for another recording's WAV channels.
        parameters = {k: v for k, v in defaults.items() if k not in ("analysis_channel", "analysis_channels")}
        self.load_config = {**self._defaults, **parameters, **channels}
        self.clear_semantic_sections()
        self._build_semantic_sections()

    def on_click_ok_btn(self):
        config_data = self.get_default_config()
        if not config_data:
            return
        self.accept_config(config_data)
