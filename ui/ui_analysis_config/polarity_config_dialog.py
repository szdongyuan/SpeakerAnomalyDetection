"""Polarity comparison parameters using the shared analysis dialog layout."""

from PyQt5.QtWidgets import QFormLayout, QWidget

from base.language_manager import translate
from base.core_algorithm.polarity import DEFAULT_POLARITY_CONFIG, validate_config
from base.polarity_messages import reason_text
from ui.custom_ui_widget.widgets import DoubleSpinBox, Label, MessageBox
from ui.ui_analysis_config.common_widgets import SemanticAnalysisConfigDialogBase


class PolarityConfigWindow(SemanticAnalysisConfigDialogBase):
    def __init__(self, config_manager, model_type):
        super().__init__(disable_close_button=True)
        self.config_manager = config_manager
        self.config_key = model_type
        self.load_config = config_manager.load_config().get(model_type, {})
        self.setWindowTitle(translate("极性检测配置"))
        self.apply_semantic_dialog_size(width=820)
        self.semantic_restore_btn.setText(translate(" 恢复默认 "))
        self.set_semantic_button_callbacks(
            default_callback=self.on_default_btn_clicked,
            restore_callback=self.on_restore_default_btn_clicked,
            ok_callback=self.on_click_ok_btn,
        )
        self._build_sections()

    def _build_sections(self):
        help_label = Label(translate("使用已确认正接的黄金样品和相同扫频或步进激励。\n请在测试队列中录制黄金样本；反极性和无法判定均输出 NG。"))
        help_label.setWordWrap(True)
        self.add_semantic_section("reference", widget=help_label)
        panel = QWidget(self)
        form = QFormLayout(panel)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        fields = [
            ("correlation_threshold", "最低相关度", 0.01, 1.0, 3, ""),
            ("max_delay_ms", "残余延迟搜索范围（±）", 0, 100, 2, " ms"),
            ("min_rms_dbfs", "最低有效电平", -120, -1, 1, " dBFS"),
            ("start_time", "分析开始时间", 0, 3600, 3, " s"),
            ("end_time", "分析结束时间（0 表示末尾）", 0, 3600, 3, " s"),
        ]
        self.fields = {}
        for key, label, low, high, decimals, suffix in fields:
            spin = DoubleSpinBox()
            spin.setRange(low, high)
            spin.setDecimals(decimals)
            spin.setSuffix(suffix)
            spin.setValue(float(self.load_config.get(key, DEFAULT_POLARITY_CONFIG[key])))
            self.fields[key] = spin
            form.addRow(Label(translate(label)), spin)
        self.add_semantic_section("compute", widget=panel)
        note = Label(translate("默认参数用于试测，需用实物正反接样本验证。\n同极性：相关系数 ≥ 阈值；反极性：相关系数 ≤ −阈值。"))
        note.setWordWrap(True)
        self.add_semantic_section("judgment", widget=note)

    def get_default_config(self):
        return dict(type="POL", golden_sample_checked=True,
                    **{key: spin.value() for key, spin in self.fields.items()})

    def _validate(self):
        try:
            validate_config(self.get_default_config())
            return True
        except ValueError as error:
            MessageBox.warning(self, translate("极性检测"), translate(reason_text(error)))
            return False

    def on_default_btn_clicked(self):
        if self._validate():
            self.show_default_save_popup(self.config_manager.save_default_config("POL", self.get_default_config()))

    def on_restore_default_btn_clicked(self):
        self.load_config = dict(DEFAULT_POLARITY_CONFIG)
        self.clear_semantic_sections()
        self._build_sections()

    def on_click_ok_btn(self):
        if self._validate():
            self.accept()
            return self.get_default_config()
