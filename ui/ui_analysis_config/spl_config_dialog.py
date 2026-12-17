"""SPL (Sound Pressure Level) analysis configuration dialog."""

import re
from typing import List, Optional

from PyQt5.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ui.i18n import tr
from ui.custom_ui_widget.popuputils import PopupUtils
from ui.custom_ui_widget.widgets import (
    CheckBox,
    ComboBox,
    DoubleSpinBox,
    GroupBox,
    Label,
    MessageBox,
    RadioButton,
)
from ui.ui_analysis_config.common_widgets import (
    AnalysisChannelSpinBoxWidget,
    AnalysisTimeRangeWidget,
    ChannelSelectorWidget,
    GoldenSampleWidget,
    MultiChannelSelectorWidget,
    OctaveSmoothingSelectorWidget,
    SemanticAnalysisConfigDialogBase,
    WeightingSelectorWidget,
)
from ui.ui_analysis_config.manual_limit_segments import (
    ManualLimitValidationError,
    validate_constant_limit_config,
)
from ui.ui_analysis_config.threshold_config_widget import ThresholdConfigWidget


class SplConfigWindow(SemanticAnalysisConfigDialogBase):
    """SPL and SPLF analysis configuration window."""

    DEFAULT_CONFIG = {
        "analysis_channel": 0,
        "analysis_time_range_enabled": False,
        "analysis_start_time_sec": 0.0,
        "analysis_end_time_sec": 0.0,
        "weighting": "Z",
        "smooth_checked": False,
        "limit_checked": False,
        "limit_metric": "overall_spl",
        "scalar_upper_enabled": True,
        "scalar_upper_value": 100.0,
        "scalar_lower_enabled": False,
        "scalar_lower_value": 0.0,
        "limit_data": None,
        "limit_mode": "csv",
        "manual_input_mode": "constant",
        "constant_upper_enabled": True,
        "constant_lower_enabled": False,
        "constant_upper_value": 100.0,
        "constant_lower_value": 0.0,
        "manual_upper_enabled": True,
        "manual_lower_enabled": False,
        "manual_upper_segments": [],
        "manual_lower_segments": [],
    }
    _MODERN_THRESHOLD_KEYS = {
        "limit_metric",
        "scalar_upper_enabled",
        "scalar_upper_value",
        "scalar_lower_enabled",
        "scalar_lower_value",
        "limit_data",
        "limit_mode",
        "manual_input_mode",
        "constant_upper_enabled",
        "constant_lower_enabled",
        "constant_upper_value",
        "constant_lower_value",
        "manual_upper_enabled",
        "manual_lower_enabled",
        "manual_upper_segments",
        "manual_lower_segments",
    }
    _LEGACY_THRESHOLD_KEYS = {
        "self_defined",
        "import_config",
        "upper_limit",
        "lower_limit",
        "config_dir",
    }

    @classmethod
    def _merge_config_defaults(cls, raw_config=None):
        raw = dict(raw_config or {})
        config = {**cls.DEFAULT_CONFIG, **raw}
        # Keep active legacy curve limits unchanged when reopening the dialog.
        if raw.get("limit_checked", False) and not raw.get("limit_metric"):
            config["limit_metric"] = "curve_y"
        if (
            "manual_input_mode" not in raw
            and str(raw.get("limit_mode", "csv") or "csv").lower()
            == "manual"
            and (
                raw.get("manual_upper_segments")
                or raw.get("manual_lower_segments")
            )
        ):
            config["manual_input_mode"] = "segments"
        return config

    @classmethod
    def new_item_default_config(cls, raw_config=None):
        """Merge code defaults and discard unsupported legacy-only limits."""
        raw = dict(raw_config or {})
        has_modern_threshold = any(
            key in raw for key in cls._MODERN_THRESHOLD_KEYS
        )
        clean = {
            key: value
            for key, value in raw.items()
            if key not in cls._LEGACY_THRESHOLD_KEYS
        }
        if not has_modern_threshold:
            clean.pop("limit_checked", None)
        return cls._merge_config_defaults(clean)

    def __init__(
        self,
        config_manager,
        model_type,
        available_channels: Optional[List[int]] = None,
        restrict_analysis_channel: bool = False,
        allow_multiple_channels: bool = False,
    ):
        super().__init__(disable_close_button=True)
        self.config_manager = config_manager
        self.config_key = model_type
        self.model_type = "".join(
            re.findall(r"[A-Za-z]", str(model_type))
        ) or "SPL"
        self.show_channel_selector = available_channels is not None
        self.allow_multiple_channels = allow_multiple_channels
        self.available_channels = available_channels
        self.restrict_analysis_channel = restrict_analysis_channel
        saved_config = self.config_manager.load_config().get(
            self.config_key,
            {},
        )
        self.load_config = self._merge_config_defaults(saved_config)
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(tr('{value0} 分析配置').format(value0=self.model_type))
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
            elif self.model_type == "SPL":
                self.channel_selector = AnalysisChannelSpinBoxWidget(
                    self.load_config,
                    self.available_channels,
                    self,
                    restrict_to_available_channels=(
                        self.restrict_analysis_channel
                    ),
                )
            else:
                self.channel_selector = ChannelSelectorWidget(
                    self.load_config,
                    self.available_channels,
                    self,
                )
            self.add_semantic_section(
                "input",
                widget=self.channel_selector,
            )

        self.analysis_time_range_widget = None
        if self.model_type != "SPLF":
            self.analysis_time_range_widget = AnalysisTimeRangeWidget(
                self.load_config,
                self,
                show_checkbox=True,
            )
            self.add_semantic_section(
                "preprocess",
                widget=self.analysis_time_range_widget,
            )

        compute_widget = QWidget(self)
        compute_layout = QVBoxLayout(compute_widget)
        compute_layout.setContentsMargins(0, 0, 0, 0)
        compute_layout.setSpacing(12)

        self.weighting_selector = WeightingSelectorWidget(
            self.load_config,
            parent=self,
        )
        compute_layout.addWidget(self.weighting_selector)

        self.show_overall_spl_box = None
        if self.model_type != "SPLF":
            self.show_overall_spl_box = CheckBox(
                tr('显示总体声压级'),
                self,
            )
            self.show_overall_spl_box.setChecked(
                bool(
                    self.load_config.get(
                        "show_overall_spl",
                        False,
                    )
                )
            )
        self.smooth_checkbox = None
        self.splf_mode_group = None
        self.smoothing_selector = None
        self.golden_sample_widget = None
        if self.model_type == "SPLF":
            self.splf_mode_group = GroupBox(tr('SPLF 计算方式'), self)
            mode_layout = QVBoxLayout(self.splf_mode_group)
            self.radio_fundamental = RadioButton(tr('仅基频'), self)
            self.radio_total = RadioButton(tr('总 SPL'), self)
            if (
                str(
                    self.load_config.get(
                        "splf_calc_mode",
                        "fundamental",
                    )
                    or "fundamental"
                ).lower()
                == "total"
            ):
                self.radio_total.setChecked(True)
            else:
                self.radio_fundamental.setChecked(True)
            mode_layout.addWidget(self.radio_fundamental)
            mode_layout.addWidget(self.radio_total)
            compute_layout.addWidget(self.splf_mode_group)

            self.smoothing_selector = OctaveSmoothingSelectorWidget(
                self.load_config,
                parent=self,
            )
            compute_layout.addWidget(self.smoothing_selector)
            self.golden_sample_widget = GoldenSampleWidget(
                self.load_config,
                self,
            )
        else:
            self.smooth_checkbox = CheckBox(tr('平滑'), self)
            self.smooth_checkbox.setChecked(
                bool(self.load_config.get("smooth_checked", False))
            )
            compute_layout.addWidget(self.smooth_checkbox)
            compute_layout.addWidget(self.show_overall_spl_box)

        self.add_semantic_section("compute", widget=compute_widget)

        if self.golden_sample_widget is not None:
            self.add_semantic_section(
                "reference",
                widget=self.golden_sample_widget,
            )

        self.threshold_widget = ThresholdConfigWidget(
            parent=self,
            load_config=self.load_config,
            model_type=self.model_type,
            allow_manual_limits=True,
            allow_constant_limits=True,
            allow_csv_limit_offsets=True,
            limit_value_semantics_provider=(
                self.golden_sample_widget.limit_value_semantics
                if self.golden_sample_widget is not None
                else None
            ),
        )
        self.limit_metric_widget = None
        self.limit_metric_combo = None
        self.overall_spl_limit_widget = None
        self.scalar_upper_check = None
        self.scalar_upper_spin = None
        self.scalar_lower_check = None
        self.scalar_lower_spin = None
        if self.model_type != "SPLF":
            self._add_spl_limit_metric_controls()

        self.enable_plot_view_config(
            self.load_config,
            "Hz" if self.model_type == "SPLF" else "s",
            "dB",
            True,
            True,
            self.model_type == "SPLF",
        )
        self.add_threshold_curve_sections(
            self.threshold_widget,
            self.load_config,
            per_channel=self.model_type != 'SPLF',
        )

    def get_default_config(self):
        config = {}
        if self.model_type == "SPLF":
            config["splf_calc_mode"] = (
                "total"
                if self.radio_total.isChecked()
                else "fundamental"
            )
            config.update(self.smoothing_selector.get_config())
            config.update(self.golden_sample_widget.get_config())
        else:
            config["smooth_checked"] = self.smooth_checkbox.isChecked()
            config["show_overall_spl"] = (
                self.show_overall_spl_box.isChecked()
            )
            config.update(self.analysis_time_range_widget.get_config())

        config.update(self.weighting_selector.get_config())
        config.update(self.threshold_widget.get_config())
        if self.model_type != "SPLF":
            config["limit_metric"] = str(
                self.limit_metric_combo.currentData() or "overall_spl"
            )
            config.update(self._overall_spl_limit_config())
        if self.show_channel_selector:
            config.update(self.channel_selector.get_config())
        else:
            config.update(ChannelSelectorWidget.normalized_config(self.load_config))
        return self.merge_plot_view_config(config)

    def _validate_config(self):
        if not self.validate_plot_view_config():
            return False
        if (
            self.model_type != "SPLF"
            and self.threshold_widget.limit_checkbox.isChecked()
            and self.limit_metric_combo.currentData() == "overall_spl"
        ):
            try:
                validate_constant_limit_config(
                    self._overall_spl_limit_validation_config()
                )
            except ManualLimitValidationError as exc:
                MessageBox.warning(self, tr('提示'), str(exc))
                return False
            return True
        return self.threshold_widget.validate()

    def _add_spl_limit_metric_controls(self):
        self.limit_metric_widget = QWidget(self.threshold_widget)
        metric_layout = QHBoxLayout(self.limit_metric_widget)
        metric_layout.setContentsMargins(0, 0, 0, 0)
        metric_layout.addWidget(Label(tr('判定依据：'), self.limit_metric_widget))
        self.limit_metric_combo = ComboBox(self.limit_metric_widget)
        self.limit_metric_combo.addItem(tr('总体声压级判定'), "overall_spl")
        self.limit_metric_combo.addItem(tr('声压级曲线逐点判定'), "curve_y")
        metric = str(
            self.load_config.get("limit_metric", "overall_spl")
            or "overall_spl"
        ).lower()
        metric_index = self.limit_metric_combo.findData(metric)
        if metric_index < 0:
            metric_index = self.limit_metric_combo.findData("overall_spl")
        self.limit_metric_combo.setCurrentIndex(metric_index)
        self.limit_metric_combo.setMinimumWidth(220)
        self.limit_metric_combo.setMaximumWidth(320)
        self.limit_metric_combo.setToolTip(
            tr('声压级曲线逐点判定：每个时间点均需满足曲线阈值。\n总体声压级判定：分析时间段内的 RMS 总体声压级需满足固定上下限。')
        )
        metric_layout.addWidget(self.limit_metric_combo)
        metric_layout.addStretch(1)

        self.overall_spl_limit_widget = QWidget(self.threshold_widget)
        scalar_layout = QVBoxLayout(self.overall_spl_limit_widget)
        scalar_layout.setContentsMargins(0, 0, 0, 0)
        scalar_layout.setSpacing(8)

        self.scalar_upper_check = CheckBox(
            tr('上限'),
            self.overall_spl_limit_widget,
        )
        self.scalar_upper_check.setChecked(
            bool(self.load_config.get("scalar_upper_enabled", True))
        )
        self.scalar_upper_spin = self._create_overall_spl_limit_spin(
            self.load_config.get("scalar_upper_value", 100.0)
        )
        upper_layout = QHBoxLayout()
        upper_layout.addWidget(self.scalar_upper_check)
        upper_layout.addWidget(Label(tr('固定值：'), self.overall_spl_limit_widget))
        upper_layout.addWidget(self.scalar_upper_spin)
        upper_layout.addStretch(1)
        scalar_layout.addLayout(upper_layout)

        self.scalar_lower_check = CheckBox(
            tr('下限'),
            self.overall_spl_limit_widget,
        )
        self.scalar_lower_check.setChecked(
            bool(self.load_config.get("scalar_lower_enabled", False))
        )
        self.scalar_lower_spin = self._create_overall_spl_limit_spin(
            self.load_config.get("scalar_lower_value", 0.0)
        )
        lower_layout = QHBoxLayout()
        lower_layout.addWidget(self.scalar_lower_check)
        lower_layout.addWidget(Label(tr('固定值：'), self.overall_spl_limit_widget))
        lower_layout.addWidget(self.scalar_lower_spin)
        lower_layout.addStretch(1)
        scalar_layout.addLayout(lower_layout)

        threshold_layout = self.threshold_widget.layout()
        threshold_layout.insertWidget(1, self.limit_metric_widget)
        threshold_layout.insertWidget(2, self.overall_spl_limit_widget)
        self.threshold_widget.limit_checkbox.stateChanged.connect(
            self._sync_spl_limit_metric_controls
        )
        self.limit_metric_combo.currentIndexChanged.connect(
            self._sync_spl_limit_metric_controls
        )
        self.scalar_upper_check.stateChanged.connect(
            self._sync_overall_spl_limit_inputs
        )
        self.scalar_lower_check.stateChanged.connect(
            self._sync_overall_spl_limit_inputs
        )
        self._sync_overall_spl_limit_inputs()
        self._sync_spl_limit_metric_controls()

    def _create_overall_spl_limit_spin(self, value):
        spin = DoubleSpinBox(self.overall_spl_limit_widget)
        spin.setRange(-10000.0, 10000.0)
        spin.setDecimals(3)
        spin.setSingleStep(0.1)
        spin.setSuffix(" dB")
        spin.setValue(float(value))
        spin.setMinimumWidth(160)
        spin.setMaximumWidth(220)
        return spin

    def _sync_spl_limit_metric_controls(self, *args):
        enabled = self.threshold_widget.limit_checkbox.isChecked()
        use_overall_spl = (
            self.limit_metric_combo.currentData() == "overall_spl"
        )
        self.limit_metric_widget.setVisible(enabled)
        if not use_overall_spl:
            self.threshold_widget._sync_limit_mode_controls()
        self.threshold_widget.limit_group_box.setVisible(
            enabled and not use_overall_spl
        )
        self.overall_spl_limit_widget.setVisible(
            enabled and use_overall_spl
        )
        self.threshold_widget._refresh_parent_scroll_layout()

    def _sync_overall_spl_limit_inputs(self, *args):
        self.scalar_upper_spin.setEnabled(
            self.scalar_upper_check.isChecked()
        )
        self.scalar_lower_spin.setEnabled(
            self.scalar_lower_check.isChecked()
        )

    def _overall_spl_limit_config(self):
        return {
            "scalar_upper_enabled": self.scalar_upper_check.isChecked(),
            "scalar_upper_value": self.scalar_upper_spin.value(),
            "scalar_lower_enabled": self.scalar_lower_check.isChecked(),
            "scalar_lower_value": self.scalar_lower_spin.value(),
        }

    def _overall_spl_limit_validation_config(self):
        config = self._overall_spl_limit_config()
        return {
            "constant_upper_enabled": config["scalar_upper_enabled"],
            "constant_upper_value": config["scalar_upper_value"],
            "constant_lower_enabled": config["scalar_lower_enabled"],
            "constant_lower_value": config["scalar_lower_value"],
        }

    def on_default_btn_clicked(self):
        if not self._validate_config():
            return
        save_flag = self.config_manager.save_default_config(
            self.model_type,
            self.get_default_config(),
        )
        PopupUtils().save_popup(self, success_flag=save_flag)

    def on_restore_default_btn_clicked(self):
        saved_config = self.config_manager.load_config().get(
            self.config_key,
            {},
        )
        self.load_config = self._merge_config_defaults(saved_config)
        self.clear_semantic_sections()
        self._build_semantic_sections()

    def on_click_ok_btn(self):
        if not self._validate_config():
            return
        self.accept_config(self.get_default_config())
