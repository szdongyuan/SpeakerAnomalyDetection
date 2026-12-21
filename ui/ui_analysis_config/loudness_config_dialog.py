import copy
import math
from decimal import Decimal
from typing import List, Optional

from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from ui.i18n import tr
from base.core_algorithm.sound_quality.noise_reduction import (
    DEFAULT_SPECTRAL_SUBTRACTION_ALPHA,
    DEFAULT_SPECTRAL_SUBTRACTION_FLOOR,
    DEFAULT_SPECTRAL_SUBTRACTION_FREQ_SMOOTHING_BINS,
    DEFAULT_SPECTRAL_SUBTRACTION_GAIN_SMOOTHING,
    DEFAULT_SPECTRAL_SUBTRACTION_HOP_SIZE,
    DEFAULT_SPECTRAL_SUBTRACTION_MIN_GAIN_DB,
    DEFAULT_SPECTRAL_SUBTRACTION_N_FFT,
)
from consts.acoustic_analysis.specific_consts.loudness_consts import (
    LOUDNESS_DEFAULT_OUTPUT_TIME_RESOLUTION_MS,
    LOUDNESS_DEFAULT_STATIONARY_FRAME_DURATION_S,
    LOUDNESS_DEFAULT_STATIONARY_HOP_DURATION_S,
    LOUDNESS_DEFAULT_STATIONARY_OVERLAP_PERCENT,
)
from consts.acoustic_analysis.specific_consts.loudness_reference_consts import SSTS_SPECIFIC_LOUDNESS_REF_LINES
from consts.running_consts import DEFAULT_DIR

_DEFAULT_FRAME_S = LOUDNESS_DEFAULT_STATIONARY_FRAME_DURATION_S
_DEFAULT_HOP_S = LOUDNESS_DEFAULT_STATIONARY_HOP_DURATION_S
_DEFAULT_OVERLAP = LOUDNESS_DEFAULT_STATIONARY_OVERLAP_PERCENT
_DEFAULT_OUTPUT_TIME_RESOLUTION_MS = LOUDNESS_DEFAULT_OUTPUT_TIME_RESOLUTION_MS
from ui.custom_ui_widget.popuputils import PopupUtils
from ui.custom_ui_widget.widgets import (
    CheckBox,
    ComboBox,
    DoubleSpinBox,
    GroupBox,
    Label,
    LineEdit,
    MessageBox,
)
from ui.ui_analysis_config.common_widgets import (
    AnalysisTimeRangeWidget,
    ChannelSelectorWidget,
    MultiChannelSelectorWidget,
    SemanticAnalysisConfigDialogBase,
)
from ui.ui_analysis_config.manual_limit_segments import (
    ManualLimitValidationError,
    validate_constant_limit_config,
)
from ui.ui_analysis_config.threshold_config_widget import ThresholdConfigWidget
from base.analysis_curve_style import show_threshold_lines


class LoudnessConfigPanel(QWidget):
    """Reusable editor for the LOUD item config."""

    METHOD_VALUE_TO_LABEL = {
        "time_varying_iso532_1": "时变响度",
        "per_segment": "分段响度",
    }
    METHOD_LABEL_TO_VALUE = {label: value for value, label in METHOD_VALUE_TO_LABEL.items()}
    SPECIFIC_PROFILE_VALUE_TO_LABEL = {
        "steady_average": "稳态平均",
        "max_loudness": "最大响度时刻",
    }
    SPECIFIC_PROFILE_LABEL_TO_VALUE = {
        label: value for value, label in SPECIFIC_PROFILE_VALUE_TO_LABEL.items()
    }
    def __init__(self, load_config=None, title_prefix="", comparison_only=False, parent=None):
        super().__init__(parent)
        self.load_config = load_config or {}
        self.title_prefix = title_prefix
        self.comparison_only = bool(comparison_only)
        self.init_ui()

    def _group_title(self, title):
        return f"{self.title_prefix}{title}" if self.title_prefix else title

    def init_ui(self):
        self.algorithm_group = self._create_algorithm_group()
        self.output_group = self._create_output_group()
        self.limit_group = self._create_limit_group()

        layout = QVBoxLayout()
        layout.setSpacing(12)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.algorithm_group)
        layout.addWidget(self.output_group)
        layout.addWidget(self.limit_group)
        layout.addStretch()
        self.setLayout(layout)

    def _set_visible_and_refresh(self, widget: QWidget, visible: bool) -> None:
        widget.setVisible(bool(visible))
        widget.updateGeometry()
        self._refresh_parent_semantic_layout()

    def _refresh_parent_semantic_layout(self) -> None:
        self.updateGeometry()
        parent = self.parentWidget()
        while parent is not None:
            parent.updateGeometry()
            refresh = getattr(parent, "_refresh_section_container_minimum_height", None)
            if callable(refresh):
                refresh()
                return
            parent = parent.parentWidget()

    def _create_algorithm_group(self):
        group = QWidget()
        layout = QVBoxLayout()
        advanced_cfg = self.load_config.get("advanced", {}) or {}

        method_layout = QHBoxLayout()
        method_layout.addWidget(Label(tr('计算模式:')))
        self.method_combo = ComboBox()
        for value, label in self.METHOD_VALUE_TO_LABEL.items():
            self.method_combo.addItem(tr(label), value)
        method_value = str(self.load_config.get("method", "time_varying_iso532_1") or "time_varying_iso532_1")
        self.method_combo.setCurrentIndex(max(0, self.method_combo.findData(method_value)))
        self.method_combo.setToolTip(
            tr('响度按 ISO 532-1 / Zwicker 方法计算。\n分段响度：适合校准音、稳定噪声、电机稳定运行趋势。\n时变响度：适合 chirp、step、启动/停止、冲击、调制等时间动态分析。')
        )
        self.method_combo.setMinimumWidth(220)
        self.method_combo.setMaximumWidth(300)
        method_layout.addWidget(self.method_combo)
        method_layout.addStretch(1)
        layout.addLayout(method_layout)

        self.stationary_controls_widget = QWidget(self)
        self.stationary_controls_widget.setVisible(False)

        self.analysis_time_range_widget = AnalysisTimeRangeWidget(
            self.load_config.get("advanced", {}), self, show_checkbox=True
        )
        layout.addWidget(self.analysis_time_range_widget)

        noise_layout = QVBoxLayout()
        noise_layout.setSpacing(8)
        self.background_noise_enabled_box = CheckBox(tr('启用背景噪音处理'))
        self.background_noise_enabled_box.setToolTip(
            tr('启用后先用背景噪声音频做保守谱减，再计算响度。')
        )
        self.background_noise_enabled_box.setChecked(
            bool(advanced_cfg.get("background_noise_processing_enabled", False))
        )
        noise_layout.addWidget(self.background_noise_enabled_box)

        self.background_noise_file_widget = QWidget(self)
        file_layout = QHBoxLayout(self.background_noise_file_widget)
        file_layout.setContentsMargins(18, 0, 0, 0)
        file_layout.addWidget(Label(tr('背景音频:')))
        self.background_noise_path_edit = LineEdit()
        self.background_noise_path_edit.setReadOnly(True)
        self.background_noise_path_edit.setText(
            str(advanced_cfg.get("background_noise_file_path", "") or "")
        )
        icon = QIcon(DEFAULT_DIR + "ui/ui_pic/folder/folder-s.png")
        action = self.background_noise_path_edit.addAction(icon, LineEdit.TrailingPosition)
        action.setToolTip(tr('选择背景噪声音频'))
        action.triggered.connect(self._on_background_noise_file_clicked)
        file_layout.addWidget(self.background_noise_path_edit, 1)
        noise_layout.addWidget(self.background_noise_file_widget)
        self.background_noise_enabled_box.toggled.connect(
            lambda checked: self._set_visible_and_refresh(self.background_noise_file_widget, checked)
        )
        self.background_noise_file_widget.setVisible(
            self.background_noise_enabled_box.isChecked()
        )
        layout.addLayout(noise_layout)

        group.setLayout(layout)
        return group

    def _on_background_noise_file_clicked(self):
        from PyQt5.QtWidgets import QFileDialog

        start_dir = DEFAULT_DIR
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr('选择背景噪声音频文件'),
            start_dir,
            "Audio Files (*.wav *.WAV);;All Files (*)",
        )
        if path:
            self.background_noise_path_edit.setText(path)

    def _create_output_group(self):
        group = QWidget()
        group.setMinimumHeight(500)
        layout = QVBoxLayout()
        layout.setSpacing(12)
        layout.setContentsMargins(12, 18, 12, 14)

        display_cfg = self.load_config.get("display", {}) or {}
        advanced_cfg = self.load_config.get("advanced", {}) or {}
        metric_group = GroupBox(tr('指标'))
        metric_group.setMinimumHeight(150)
        metric_layout = QVBoxLayout()
        metric_layout.setSpacing(10)
        metric_layout.setContentsMargins(12, 20, 12, 12)
        if self.comparison_only:
            summary_metrics = display_cfg.get("summary_metrics", []) or []
            self.show_mean_box = CheckBox(tr('平均响度（跟随曲线纵轴单位）'))
            self.show_mean_box.setToolTip(tr('勾选后在图标题显示平均响度；纵轴为 sone 时显示 sone，纵轴为 phon 时显示 phon。'))
            self.show_mean_box.setChecked(
                any(key in summary_metrics for key in ("mean_loudness", "mean_sone", "mean_phon"))
            )
            metric_layout.addWidget(self.show_mean_box)
        else:
            summary_metrics = display_cfg.get("summary_metrics", []) or []
            self.show_steady_avg_box = CheckBox(tr('稳态平均响度'))
            self.show_steady_avg_box.setToolTip(tr('响度曲线的时间平均值，单位跟随纵轴（sone 或 phon）。'))
            self.show_steady_avg_box.setChecked(
                "steady_state_average_sone" in summary_metrics
                or "steady_state_average_phon" in summary_metrics
                or "steady_state_average_loudness" in summary_metrics
                or "mean_loudness" in summary_metrics
                or "mean_sone" in summary_metrics
                or "mean_phon" in summary_metrics
            )
            self.show_max_transient_box = CheckBox(tr('最大瞬态响度'))
            self.show_max_transient_box.setToolTip(tr('响度曲线的最大值，单位跟随纵轴（sone 或 phon）。'))
            self.show_max_transient_box.setChecked(
                "max_transient_sone" in summary_metrics
                or "max_transient_phon" in summary_metrics
                or "max_transient_loudness" in summary_metrics
                or "nmax_sone" in summary_metrics
            )
            metric_layout.addWidget(self.show_steady_avg_box)
            metric_layout.addWidget(self.show_max_transient_box)
            self._add_exceedance_controls(metric_layout, summary_metrics, advanced_cfg)
        metric_group.setLayout(metric_layout)

        graph_group = GroupBox(tr('图形'))
        graph_group.setMinimumHeight(230)
        graph_layout = QVBoxLayout()
        graph_layout.setSpacing(10)
        graph_layout.setContentsMargins(12, 20, 12, 12)
        self.show_curve_box = CheckBox(tr('响度时间曲线（N-t）'))
        self.show_curve_box.setToolTip(tr('N-t：显示响度 N 随时间 t 变化的曲线。'))
        self.show_curve_box.setChecked("loudness_time" in (display_cfg.get("curves", []) or []))
        self.curve_y_unit_widget = QWidget(self)
        curve_y_unit_layout = QHBoxLayout()
        curve_y_unit_layout.setContentsMargins(0, 0, 0, 0)
        curve_y_unit_layout.addWidget(Label(tr('纵轴:')))
        self.curve_y_unit_combo = ComboBox()
        self.curve_y_unit_combo.addItems(["sone", "phon"])
        curve_y_unit = str(advanced_cfg.get("curve_y_unit", "sone") or "sone").lower()
        self.curve_y_unit_combo.setCurrentText("phon" if curve_y_unit == "phon" else "sone")
        self.curve_y_unit_combo.setToolTip(tr('响度时间曲线的纵轴单位。sone 为响度 N，phon 为响度级 LN。'))
        self.show_curve_box.toggled.connect(
            lambda checked: self._set_visible_and_refresh(self.curve_y_unit_widget, checked)
        )
        self.curve_y_unit_combo.setMinimumWidth(120)
        self.curve_y_unit_combo.setMaximumWidth(180)
        curve_y_unit_layout.addWidget(self.curve_y_unit_combo)
        curve_y_unit_layout.addStretch(1)
        self.curve_y_unit_widget.setLayout(curve_y_unit_layout)
        self.curve_y_unit_widget.setVisible(self.show_curve_box.isChecked())
        self.show_specific_box = CheckBox(tr('特征响度分布图'))
        self.show_specific_box.setToolTip(
            tr("特征响度（Specific Loudness, N'）：响度沿 Bark 临界频带的分布，单位 sone/Bark；以热力图形式展示，主要用于研发分析。")
        )
        self.show_specific_box.setChecked(bool(advanced_cfg.get("show_specific_loudness_heatmap", False)))
        self.show_specific_profile_box = CheckBox(tr("特征响度曲线 N'(z)"))
        self.show_specific_profile_box.setToolTip(tr('显示并保存 Bark 轴特征响度曲线，单位 sone/Bark。'))
        self.show_specific_profile_box.setChecked("specific_loudness_profile" in (display_cfg.get("curves", []) or []))
        self.specific_profile_mode_widget = QWidget(self)
        profile_mode_layout = QHBoxLayout()
        profile_mode_layout.setContentsMargins(0, 0, 0, 0)
        profile_mode_layout.addWidget(Label(tr('曲线口径:')))
        self.specific_profile_mode_combo = ComboBox()
        for value, label in self.SPECIFIC_PROFILE_VALUE_TO_LABEL.items():
            self.specific_profile_mode_combo.addItem(tr(label), value)
        profile_mode = str(advanced_cfg.get("specific_loudness_profile_mode", "steady_average") or "steady_average")
        self.specific_profile_mode_combo.setCurrentIndex(
            max(0, self.specific_profile_mode_combo.findData(profile_mode)))
        self.specific_profile_mode_combo.setToolTip(tr("稳态平均：对稳态段 N'(z,t) 求时间平均；最大响度时刻：取总响度最大帧的 N'(z)。"))
        self.specific_profile_mode_combo.setMinimumWidth(145)
        self.specific_profile_mode_combo.setMaximumWidth(180)
        self.specific_profile_mode_combo.setMinimumHeight(30)
        profile_mode_layout.addWidget(self.specific_profile_mode_combo)
        profile_mode_layout.addStretch(1)
        self.specific_profile_mode_widget.setLayout(profile_mode_layout)
        self.show_specific_profile_box.toggled.connect(self._sync_profile_mode_visibility)
        if not self.comparison_only:
            self.show_specific_exceedance_box.toggled.connect(self._sync_profile_mode_visibility)
        self._sync_profile_mode_visibility()
        self.specific_colormap_widget = QWidget(self)
        specific_colormap_layout = QHBoxLayout()
        specific_colormap_layout.setContentsMargins(0, 0, 0, 0)
        specific_colormap_layout.addWidget(Label(tr('色图:')))
        self.specific_colormap_combo = ComboBox()
        self.specific_colormap_combo.addItems(["viridis", "plasma", "magma", "inferno"])
        self.specific_colormap_combo.setCurrentText(advanced_cfg.get("specific_loudness_colormap", "viridis"))
        self.specific_colormap_combo.setToolTip(tr('特征响度分布图使用的颜色映射。'))
        self.show_specific_box.toggled.connect(
            lambda checked: self._set_visible_and_refresh(self.specific_colormap_widget, checked)
        )
        self.specific_colormap_combo.setMinimumWidth(140)
        self.specific_colormap_combo.setMaximumWidth(200)
        specific_colormap_layout.addWidget(self.specific_colormap_combo)
        specific_colormap_layout.addStretch(1)
        self.specific_colormap_widget.setLayout(specific_colormap_layout)
        self.specific_colormap_widget.setVisible(self.show_specific_box.isChecked())
        self.show_threshold_lines_box = CheckBox(tr('显示阈值线'))
        self.show_threshold_lines_box.setChecked(show_threshold_lines(self.load_config))
        self.show_threshold_lines_box.setToolTip(tr('控制各分析图的阈值线显示，不影响判定及超限高亮。'))
        graph_layout.addWidget(self.show_threshold_lines_box)
        graph_layout.addWidget(self.show_curve_box)
        graph_layout.addWidget(self.curve_y_unit_widget)
        graph_layout.addWidget(self.show_specific_profile_box)
        graph_layout.addWidget(self.specific_profile_mode_widget)
        graph_layout.addWidget(self.show_specific_box)
        graph_layout.addWidget(self.specific_colormap_widget)
        graph_group.setLayout(graph_layout)

        layout.addWidget(metric_group)
        layout.addWidget(graph_group)

        group.setLayout(layout)
        return group

    def _sync_profile_mode_visibility(self):
        visible = self.show_specific_profile_box.isChecked() or (
            not self.comparison_only and self.show_specific_exceedance_box.isChecked()
        )
        self._set_visible_and_refresh(self.specific_profile_mode_widget, visible)

    def _add_exceedance_controls(self, layout, metrics, advanced):
        self.show_specific_exceedance_box = CheckBox(tr("特征响度超限总量"))
        self.show_specific_exceedance_box.setToolTip(tr("计算并保存超限总量（cSones），不参与 OK/NG 判定。"))
        self.show_specific_exceedance_box.setChecked(any(key in metrics for key in (
            "specific_loudness_summed_exceedance", "specific_loudness_exceedance")))
        layout.addWidget(self.show_specific_exceedance_box)

        self.specific_exceedance_options = QWidget()
        options = QVBoxLayout(self.specific_exceedance_options)
        options.setContentsMargins(16, 0, 0, 0)
        mode = self.specific_exceedance_mode_combo = ComboBox()
        mode.addItem(tr("参考曲线 (SSTS)"), "ref_line")
        mode.addItem(tr("固定限值 T"), "threshold")
        reference = self.specific_exceedance_ref_combo = ComboBox()
        for key in SSTS_SPECIFIC_LOUDNESS_REF_LINES:
            reference.addItem(f"Ref {key[-1]}", key)
        selected = str(advanced.get("specific_loudness_exceedance_ref_line") or "").lower()
        reference.setCurrentIndex(max(0, reference.findData(selected)))
        mode.setCurrentIndex(0 if selected in SSTS_SPECIFIC_LOUDNESS_REF_LINES else 1)
        threshold = self.specific_exceedance_threshold_spin = DoubleSpinBox()
        self._original_specific_limit = advanced.get("specific_loudness_exceedance_threshold_sone_per_bark", 0.0)
        value = float(self._original_specific_limit or 0)
        if not math.isfinite(value):
            value = self._original_specific_limit = 0.0
        # Expand only as needed to display an existing limit without rounding or clipping it.
        threshold.setDecimals(max(6, -Decimal(str(value)).as_tuple().exponent))
        threshold.setRange(0, max(1000, value))
        threshold.setSingleStep(.01)
        threshold.setValue(value)
        self._initial_specific_limit_value = threshold.value()
        self.reference_label = Label(tr("参考曲线"))
        self.threshold_label = Label(tr("固定限值 (sone/Bark)"))
        for label, editor in ((Label(tr("限值方式")), mode), (self.reference_label, reference),
                              (self.threshold_label, threshold)):
            row = QHBoxLayout()
            row.addWidget(label)
            editor.setMinimumWidth(165)
            row.addWidget(editor)
            row.addStretch()
            options.addLayout(row)
        layout.addWidget(self.specific_exceedance_options)
        self.show_specific_exceedance_box.toggled.connect(self._sync_exceedance_controls)
        mode.currentIndexChanged.connect(self._sync_exceedance_controls)
        self._sync_exceedance_controls()

    def _specific_limit_value(self):
        # Return can emit valueChanged even when the user hasn't edited the number.
        value = self.specific_exceedance_threshold_spin.value()
        return self._original_specific_limit if value == self._initial_specific_limit_value else value

    def _sync_exceedance_controls(self, *_):
        use_reference = self.specific_exceedance_mode_combo.currentData() == "ref_line"
        self.reference_label.setVisible(use_reference)
        self.specific_exceedance_ref_combo.setVisible(use_reference)
        self.threshold_label.setVisible(not use_reference)
        self.specific_exceedance_threshold_spin.setVisible(not use_reference)
        self._set_visible_and_refresh(self.specific_exceedance_options, self.show_specific_exceedance_box.isChecked())

    def _exceedance_config(self, advanced):
        if self.comparison_only:
            return {key: advanced[key] for key in (
                "specific_loudness_exceedance_threshold_sone_per_bark",
                "specific_loudness_exceedance_ref_line") if key in advanced}
        use_reference = self.specific_exceedance_mode_combo.currentData() == "ref_line"
        return {
            "specific_loudness_exceedance_ref_line": (
                self.specific_exceedance_ref_combo.currentData() if use_reference else ""),
            "specific_loudness_exceedance_threshold_sone_per_bark": self._specific_limit_value(),
        }

    def _create_limit_group(self):
        group = QWidget()
        layout = QVBoxLayout()
        layout.setSpacing(12)
        layout.setContentsMargins(12, 24, 12, 14)

        self.limit_checked_box = CheckBox(tr('阈值'))
        self.limit_checked_box.setToolTip(tr('启用后，根据选定的判定指标对响度结果进行 OK/NG 判定。'))
        self.limit_checked_box.setChecked(bool(self.load_config.get("limit_checked", False)))
        layout.addWidget(self.limit_checked_box)

        self.limit_metric_widget = QWidget(group)
        metric_layout = QHBoxLayout(self.limit_metric_widget)
        metric_layout.setContentsMargins(0, 0, 0, 0)
        metric_layout.addWidget(Label(tr('判定指标:')))
        self.limit_metric_combo = ComboBox()
        for value, label in (
            ("curve_y", tr('响度曲线逐点判定')),
            ("steady_state_average", tr('稳态平均响度')),
            ("max_transient", tr('最大瞬态响度')),
        ):
            self.limit_metric_combo.addItem(label, value)
        limit_metric_value = str(self.load_config.get("limit_metric", "curve_y") or "curve_y")
        limit_metric_index = self.limit_metric_combo.findData(limit_metric_value)
        if limit_metric_index < 0:
            limit_metric_index = self.limit_metric_combo.findData("curve_y")
        self.limit_metric_combo.setCurrentIndex(limit_metric_index if limit_metric_index >= 0 else 0)
        self.limit_metric_combo.setToolTip(
            tr('响度曲线逐点判定：响度曲线每个时间点都不能超限。\n稳态平均响度：时间平均响度不能超限。\n最大瞬态响度：响度最大值不能超限。')
        )
        self.limit_metric_combo.setMinimumWidth(220)
        self.limit_metric_combo.setMaximumWidth(320)
        self.limit_metric_combo.setMinimumHeight(30)
        metric_layout.addWidget(self.limit_metric_combo)
        metric_layout.addStretch(1)
        layout.addWidget(self.limit_metric_widget)

        curve_threshold_config = copy.deepcopy(self.load_config)
        if "limit_mode" not in curve_threshold_config:
            curve_threshold_config["limit_mode"] = "manual"
        if "manual_input_mode" not in curve_threshold_config:
            curve_threshold_config["manual_input_mode"] = "constant"
        for target_key, legacy_key, default in (
            ("constant_upper_enabled", "curve_upper_enabled", True),
            ("constant_upper_value", "curve_upper_value", 20.0),
            ("constant_lower_enabled", "curve_lower_enabled", False),
            ("constant_lower_value", "curve_lower_value", 0.0),
        ):
            if target_key not in curve_threshold_config:
                curve_threshold_config[target_key] = curve_threshold_config.get(
                    legacy_key,
                    default,
                )
        curve_threshold_config["limit_checked"] = True
        self.curve_threshold_widget = ThresholdConfigWidget(
            parent=group,
            load_config=curve_threshold_config,
            model_type=f"LOUD_{self._curve_limit_unit().upper()}",
            allow_manual_limits=True,
            allow_constant_limits=True,
            constant_limit_unit=self._curve_limit_unit(),
            allow_csv_limit_offsets=True,
        )
        self.curve_threshold_widget.limit_checkbox.hide()
        self.curve_threshold_widget.limit_checkbox.setChecked(True)
        layout.addWidget(self.curve_threshold_widget)

        self.scalar_limit_widget = QWidget(group)
        scalar_layout = QVBoxLayout(self.scalar_limit_widget)
        scalar_layout.setContentsMargins(0, 0, 0, 0)
        scalar_layout.setSpacing(12)

        upper_layout = QHBoxLayout()
        self.upper_enabled_box = CheckBox(tr('上限'))
        self.upper_enabled_box.setChecked(
            bool(
                self.load_config.get(
                    "scalar_upper_enabled",
                    self.load_config.get("curve_upper_enabled", True),
                )
            )
        )
        self.upper_spin = DoubleSpinBox()
        self.upper_spin.setRange(0.0, 10000.0)
        self.upper_spin.setDecimals(3)
        self.upper_spin.setValue(
            float(
                self.load_config.get(
                    "scalar_upper_value",
                    self.load_config.get("curve_upper_value", 20.0),
                )
            )
        )
        self.upper_spin.setSuffix(f" {self._curve_limit_unit()}")
        self.upper_spin.setMinimumWidth(160)
        self.upper_spin.setMaximumWidth(220)
        upper_layout.addWidget(self.upper_enabled_box)
        upper_layout.addWidget(self.upper_spin)
        upper_layout.addStretch(1)
        scalar_layout.addLayout(upper_layout)

        lower_layout = QHBoxLayout()
        self.lower_enabled_box = CheckBox(tr('下限'))
        self.lower_enabled_box.setChecked(
            bool(
                self.load_config.get(
                    "scalar_lower_enabled",
                    self.load_config.get("curve_lower_enabled", False),
                )
            )
        )
        self.lower_spin = DoubleSpinBox()
        self.lower_spin.setRange(0.0, 10000.0)
        self.lower_spin.setDecimals(3)
        self.lower_spin.setValue(
            float(
                self.load_config.get(
                    "scalar_lower_value",
                    self.load_config.get("curve_lower_value", 0.0),
                )
            )
        )
        self.lower_spin.setSuffix(f" {self._curve_limit_unit()}")
        self.lower_spin.setMinimumWidth(160)
        self.lower_spin.setMaximumWidth(220)
        lower_layout.addWidget(self.lower_enabled_box)
        lower_layout.addWidget(self.lower_spin)
        lower_layout.addStretch(1)
        scalar_layout.addLayout(lower_layout)
        layout.addWidget(self.scalar_limit_widget)

        self.curve_y_unit_combo.currentTextChanged.connect(self._refresh_limit_unit_suffix)
        self.limit_checked_box.stateChanged.connect(self._sync_limit_metric_controls)
        self.limit_metric_combo.currentIndexChanged.connect(self._sync_limit_metric_controls)
        group.setLayout(layout)
        self._sync_limit_metric_controls()
        return group

    def _curve_limit_unit(self):
        return "phon" if self.curve_y_unit_combo.currentText() == "phon" else "sone"

    def _refresh_limit_unit_suffix(self):
        suffix = f" {self._curve_limit_unit()}"
        self.upper_spin.setSuffix(suffix)
        self.lower_spin.setSuffix(suffix)
        self.curve_threshold_widget.set_constant_limit_unit(
            self._curve_limit_unit()
        )

    def _sync_limit_metric_controls(self, _value=None):
        enabled = self.limit_checked_box.isChecked()
        is_curve = str(
            self.limit_metric_combo.currentData() or "curve_y"
        ) == "curve_y"
        self.limit_metric_widget.setVisible(enabled)
        self.curve_threshold_widget.setVisible(enabled and is_curve)
        self.scalar_limit_widget.setVisible(enabled and not is_curve)
        self._refresh_parent_semantic_layout()

    def _scalar_limit_config(self):
        return {
            "constant_upper_enabled": self.upper_enabled_box.isChecked(),
            "constant_upper_value": self.upper_spin.value(),
            "constant_lower_enabled": self.lower_enabled_box.isChecked(),
            "constant_lower_value": self.lower_spin.value(),
        }

    def validate_limits(self):
        if (not self.comparison_only and self.show_specific_exceedance_box.isChecked()
                and self.specific_exceedance_mode_combo.currentData() == "threshold"
                and float(self._specific_limit_value() or 0) <= 0):
            MessageBox.warning(self, tr("提示"), tr("特征响度固定限值必须大于 0。"))
            return False
        if not self.limit_checked_box.isChecked():
            return True
        if str(self.limit_metric_combo.currentData() or "curve_y") == "curve_y":
            return self.curve_threshold_widget.validate()
        try:
            validate_constant_limit_config(self._scalar_limit_config())
        except ManualLimitValidationError as exc:
            MessageBox.warning(self, tr('提示'), str(exc))
            return False
        return True

    @staticmethod
    def _positive_float_or_default(value, default):
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return float(default)
        return numeric if numeric > 0.0 else float(default)

    def _stationary_overlap_percent_from_config(self, advanced_cfg):
        configured_overlap = advanced_cfg.get("stationary_overlap_percent")
        if configured_overlap is not None:
            try:
                return self._clamp_float(float(configured_overlap), 0.0, 90.0)
            except (TypeError, ValueError):
                pass
        if "stationary_frame_duration_s" not in advanced_cfg and "stationary_hop_duration_s" not in advanced_cfg:
            return LOUDNESS_DEFAULT_STATIONARY_OVERLAP_PERCENT

        frame_s = self._positive_float_or_default(
            advanced_cfg.get("stationary_frame_duration_s", _DEFAULT_FRAME_S),
            _DEFAULT_FRAME_S,
        )
        hop_s = self._positive_float_or_default(
            advanced_cfg.get("stationary_hop_duration_s", _DEFAULT_HOP_S),
            _DEFAULT_HOP_S,
        )
        overlap_percent = (1.0 - min(hop_s, frame_s) / frame_s) * 100.0
        return self._clamp_float(overlap_percent, 0.0, 90.0)

    def _stationary_hop_duration_s(self):
        overlap_ratio = _DEFAULT_OVERLAP / 100.0
        return max(_DEFAULT_FRAME_S * (1.0 - overlap_ratio), 0.001)

    @staticmethod
    def _clamp_float(value, lower, upper):
        return max(lower, min(upper, float(value)))

    def get_default_config(self):
        if self.comparison_only:
            summary_metrics = []
            if self.show_mean_box.isChecked():
                summary_metrics.append("mean_loudness")
        else:
            summary_metrics = []
            if self.show_steady_avg_box.isChecked():
                summary_metrics.append("steady_state_average_loudness")
            if self.show_max_transient_box.isChecked():
                summary_metrics.append("max_transient_loudness")
            if self.show_specific_exceedance_box.isChecked():
                summary_metrics.append("specific_loudness_summed_exceedance")

        curves = ["loudness_time"] if self.show_curve_box.isChecked() else []
        if not self.comparison_only and self.show_specific_profile_box.isChecked():
            curves.append("specific_loudness_profile")
        heatmaps = ["specific_loudness"] if self.show_specific_box.isChecked() else []
        advanced_cfg = self.load_config.get("advanced", {}) or {}
        curve_threshold_config = self.curve_threshold_widget.get_config()
        # The panel's current metric/graph choices own the display section.
        curve_threshold_config.pop('display', None)
        scalar_limit_config = self._scalar_limit_config()

        return {
            "enabled": True,
            "field_type": "free",
            "method": self.method_combo.currentData(),
            "display": {
                "show_threshold_lines": self.show_threshold_lines_box.isChecked(),
                "summary_metrics": summary_metrics,
                "curves": curves,
                "heatmaps": heatmaps,
            },
            "save": {
                "summary": False,
                "curve": False,
                "specific_loudness": False,
            },
            "advanced": {
                "show_specific_loudness_heatmap": self.show_specific_box.isChecked(),
                "save_specific_loudness_npz": False,
                "specific_loudness_colormap": self.specific_colormap_combo.currentText(),
                "curve_y_unit": self.curve_y_unit_combo.currentText(),
                "specific_loudness_profile_mode": (
                    self.specific_profile_mode_combo.currentData()
                    if not self.comparison_only
                    else str(advanced_cfg.get("specific_loudness_profile_mode", "steady_average") or "steady_average")
                ),
                **self._exceedance_config(advanced_cfg),
                "output_time_resolution_ms": self._positive_float_or_default(
                    advanced_cfg.get("output_time_resolution_ms", _DEFAULT_OUTPUT_TIME_RESOLUTION_MS),
                    _DEFAULT_OUTPUT_TIME_RESOLUTION_MS,
                ),
                "stationary_frame_duration_s": _DEFAULT_FRAME_S,
                "stationary_overlap_percent": _DEFAULT_OVERLAP,
                "stationary_hop_duration_s": self._stationary_hop_duration_s(),
                "curve_y_axis_zero_based": bool(advanced_cfg.get("curve_y_axis_zero_based", True)),
                **self.analysis_time_range_widget.get_config(),
                "background_noise_processing_enabled": self.background_noise_enabled_box.isChecked(),
                "background_noise_file_path": self.background_noise_path_edit.text().strip(),
                "background_noise_algorithm": "spectral_subtraction_audio",
                "background_noise_n_fft": int(
                    advanced_cfg.get("background_noise_n_fft", DEFAULT_SPECTRAL_SUBTRACTION_N_FFT)
                    or DEFAULT_SPECTRAL_SUBTRACTION_N_FFT
                ),
                "background_noise_hop_size": int(
                    advanced_cfg.get("background_noise_hop_size", DEFAULT_SPECTRAL_SUBTRACTION_HOP_SIZE)
                    or DEFAULT_SPECTRAL_SUBTRACTION_HOP_SIZE
                ),
                "background_noise_oversubtraction_factor": float(
                    advanced_cfg.get(
                        "background_noise_oversubtraction_factor",
                        DEFAULT_SPECTRAL_SUBTRACTION_ALPHA,
                    )
                    or DEFAULT_SPECTRAL_SUBTRACTION_ALPHA
                ),
                "background_noise_spectral_floor": float(
                    advanced_cfg.get("background_noise_spectral_floor", DEFAULT_SPECTRAL_SUBTRACTION_FLOOR)
                    or DEFAULT_SPECTRAL_SUBTRACTION_FLOOR
                ),
                "background_noise_min_gain_db": float(
                    advanced_cfg.get("background_noise_min_gain_db", DEFAULT_SPECTRAL_SUBTRACTION_MIN_GAIN_DB)
                    or DEFAULT_SPECTRAL_SUBTRACTION_MIN_GAIN_DB
                ),
                "background_noise_frequency_smoothing_bins": int(
                    advanced_cfg.get(
                        "background_noise_frequency_smoothing_bins",
                        DEFAULT_SPECTRAL_SUBTRACTION_FREQ_SMOOTHING_BINS,
                    )
                    or DEFAULT_SPECTRAL_SUBTRACTION_FREQ_SMOOTHING_BINS
                ),
                "background_noise_gain_time_smoothing": float(
                    advanced_cfg.get(
                        "background_noise_gain_time_smoothing",
                        DEFAULT_SPECTRAL_SUBTRACTION_GAIN_SMOOTHING,
                    )
                    or DEFAULT_SPECTRAL_SUBTRACTION_GAIN_SMOOTHING
                ),
            },
            **curve_threshold_config,
            "limit_checked": self.limit_checked_box.isChecked(),
            "limit_metric": str(self.limit_metric_combo.currentData() or "curve_y"),
            "curve_limit_unit": self._curve_limit_unit(),
            "scalar_upper_enabled": scalar_limit_config["constant_upper_enabled"],
            "scalar_upper_value": scalar_limit_config["constant_upper_value"],
            "scalar_lower_enabled": scalar_limit_config["constant_lower_enabled"],
            "scalar_lower_value": scalar_limit_config["constant_lower_value"],
            "curve_upper_enabled": curve_threshold_config["constant_upper_enabled"],
            "curve_upper_value": curve_threshold_config["constant_upper_value"],
            "curve_lower_enabled": curve_threshold_config["constant_lower_enabled"],
            "curve_lower_value": curve_threshold_config["constant_lower_value"],
            "nmax_upper_enabled": False,
            "nmax_upper_sone": 0.0,
            "nmax_lower_enabled": False,
            "nmax_lower_sone": 0.0,
            "mean_upper_enabled": False,
            "mean_upper_sone": 0.0,
            "mean_lower_enabled": False,
            "mean_lower_sone": 0.0,
        }


class LoudnessConfigWindow(SemanticAnalysisConfigDialogBase):
    """Configuration dialog for ISO 532-1 Zwicker loudness analysis."""

    DEFAULT_CONFIG = {
        "enabled": True,
        "analysis_channel": 0,
        "field_type": "free",
        "method": "time_varying_iso532_1",
        "display": {
            "summary_metrics": [
                "steady_state_average_loudness",
                "max_transient_loudness",
            ],
            "curves": [
                "loudness_time",
                "specific_loudness_profile",
            ],
            "heatmaps": [],
        },
        "save": {
            "summary": False,
            "curve": False,
            "specific_loudness": False,
        },
        "advanced": {
            "show_specific_loudness_heatmap": False,
            "save_specific_loudness_npz": False,
            "specific_loudness_colormap": "viridis",
            "curve_y_unit": "sone",
            "specific_loudness_profile_mode": "steady_average",
            "specific_loudness_exceedance_threshold_sone_per_bark": 0.0,
            "specific_loudness_exceedance_ref_line": "ref1",
            "output_time_resolution_ms": 2.0,
            "stationary_frame_duration_s": 0.1,
            "stationary_overlap_percent": 50.0,
            "stationary_hop_duration_s": 0.05,
            "curve_y_axis_zero_based": True,
            "analysis_time_range_enabled": False,
            "analysis_start_time_sec": 0.0,
            "analysis_end_time_sec": 0.0,
            "background_noise_processing_enabled": False,
            "background_noise_file_path": "",
            "background_noise_algorithm": "spectral_subtraction_audio",
            "background_noise_n_fft": 4096,
            "background_noise_hop_size": 1024,
            "background_noise_oversubtraction_factor": 1.0,
            "background_noise_spectral_floor": 0.02,
            "background_noise_min_gain_db": -20.0,
            "background_noise_frequency_smoothing_bins": 3,
            "background_noise_gain_time_smoothing": 0.6,
        },
        "limit_checked": False,
        "limit_metric": "curve_y",
        "curve_limit_unit": "sone",
        "limit_data": None,
        "limit_mode": "manual",
        "manual_input_mode": "constant",
        "manual_upper_enabled": True,
        "manual_upper_segments": [],
        "manual_lower_enabled": False,
        "manual_lower_segments": [],
        "constant_upper_enabled": True,
        "constant_upper_value": 20.0,
        "constant_lower_enabled": False,
        "constant_lower_value": 0.0,
        "scalar_upper_enabled": True,
        "scalar_upper_value": 20.0,
        "scalar_lower_enabled": False,
        "scalar_lower_value": 0.0,
        "curve_upper_enabled": True,
        "curve_upper_value": 20.0,
        "curve_lower_enabled": False,
        "curve_lower_value": 0.0,
        "nmax_upper_enabled": False,
        "nmax_upper_sone": 0.0,
        "nmax_lower_enabled": False,
        "nmax_lower_sone": 0.0,
        "mean_upper_enabled": False,
        "mean_upper_sone": 0.0,
        "mean_lower_enabled": False,
        "mean_lower_sone": 0.0,
    }

    @classmethod
    def merge_with_defaults(cls, config):
        source = config if isinstance(config, dict) else {}
        merged = copy.deepcopy(cls.DEFAULT_CONFIG)
        for key, value in source.items():
            if key in {"display", "save", "advanced"} and isinstance(value, dict):
                merged[key].update(value)
            else:
                merged[key] = copy.deepcopy(value)

        # Older fixed-limit configs omitted the reference key. The new-item
        # default Ref 1 would otherwise take precedence over their saved T.
        advanced = source.get("advanced") or {}
        if ("specific_loudness_exceedance_ref_line" not in advanced
                and LoudnessConfigPanel._positive_float_or_default(
                    advanced.get("specific_loudness_exceedance_threshold_sone_per_bark"), 0.0)):
            merged["advanced"]["specific_loudness_exceedance_ref_line"] = ""

        legacy_upper_enabled = source.get(
            "curve_upper_enabled",
            source.get("mean_upper_enabled", source.get("nmax_upper_enabled", True)),
        )
        legacy_upper_value = source.get(
            "curve_upper_value",
            source.get("mean_upper_sone", source.get("nmax_upper_sone", 20.0)),
        )
        legacy_lower_enabled = source.get(
            "curve_lower_enabled",
            source.get("mean_lower_enabled", source.get("nmax_lower_enabled", False)),
        )
        legacy_lower_value = source.get(
            "curve_lower_value",
            source.get("mean_lower_sone", source.get("nmax_lower_sone", 0.0)),
        )
        if "limit_mode" not in source:
            merged["limit_mode"] = "manual"
        if "manual_input_mode" not in source:
            merged["manual_input_mode"] = "constant"
        for target_key, legacy_value in (
            ("constant_upper_enabled", legacy_upper_enabled),
            ("constant_upper_value", legacy_upper_value),
            ("constant_lower_enabled", legacy_lower_enabled),
            ("constant_lower_value", legacy_lower_value),
            ("scalar_upper_enabled", legacy_upper_enabled),
            ("scalar_upper_value", legacy_upper_value),
            ("scalar_lower_enabled", legacy_lower_enabled),
            ("scalar_lower_value", legacy_lower_value),
        ):
            if target_key not in source:
                merged[target_key] = copy.deepcopy(legacy_value)
        if "curve_limit_unit" not in source:
            merged["curve_limit_unit"] = str(
                (merged.get("advanced", {}) or {}).get("curve_y_unit", "sone")
                or "sone"
            )
        return merged

    def __init__(
        self, config_manager, model_type,
        available_channels: Optional[List[int]] = None,
        allow_multiple_channels: bool = False,
    ):
        super().__init__(disable_close_button=True)
        self.config_manager = config_manager
        self.model_type = model_type
        self.load_config = self.merge_with_defaults(
            self.config_manager.load_config().get(model_type, {})
        )
        self.show_channel_selector = available_channels is not None
        self.allow_multiple_channels = allow_multiple_channels
        self.available_channels = available_channels
        self.panel = None
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(tr('响度分析配置'))
        self.apply_semantic_dialog_size()
        self.set_semantic_button_callbacks(
            default_callback=self.on_default_btn_clicked,
            restore_callback=self.on_restore_default_btn_clicked,
            ok_callback=self.on_click_ok_btn,
        )
        self._build_semantic_sections()

    def _build_semantic_sections(self):
        if self.show_channel_selector:
            selector_type = (
                MultiChannelSelectorWidget
                if self.allow_multiple_channels else ChannelSelectorWidget
            )
            self.channel_selector = selector_type(
                self.load_config, self.available_channels, self
            )
            self.add_semantic_section("input", title=tr('输入参数'), widget=self.channel_selector)

        self.panel = LoudnessConfigPanel(self.load_config, comparison_only=False, parent=self)
        self.add_semantic_section("compute", title=tr("算法参数"), nav_title=tr("算法"),
                                  widget=self.panel.algorithm_group)
        self.add_semantic_section("display", title=tr("显示设置"), nav_title=tr("显示参数"),
                                  widget=self.panel.output_group)
        style = self.enable_curve_color_config(self.load_config, per_channel=True)
        self.panel.curve_threshold_widget.bind_curve_color_widget(style)
        self.panel.show_threshold_lines_box.hide()
        self.panel.show_threshold_lines_box.deleteLater()
        self.panel.show_threshold_lines_box = style.show_threshold_lines_box
        self.add_semantic_section("judgment", title=tr("判定阈值"), nav_title=tr("阈值"),
                                  widget=self.panel.limit_group)

    def get_default_config(self):
        config = self.panel.get_default_config()
        config['display'] = {**self.curve_color_widget.get_config()['display'], **config['display']}
        if self.show_channel_selector and hasattr(self, "channel_selector"):
            config.update(self.channel_selector.get_config())
        else:
            config.update(ChannelSelectorWidget.normalized_config(self.load_config))
        return config

    def on_default_btn_clicked(self):
        if not self.panel.validate_limits():
            return
        config_data = self.get_default_config()
        save_flag = self.config_manager.save_default_config(self.model_type, config_data)
        PopupUtils().save_popup(self, success_flag=save_flag)

    def on_restore_default_btn_clicked(self):
        self.load_config = self.merge_with_defaults(
            self.config_manager.load_config().get(self.model_type, {})
        )
        self.clear_semantic_sections()
        self._build_semantic_sections()

    def on_click_ok_btn(self):
        if not self.panel.validate_limits():
            return
        self.accept_config(self.get_default_config())
