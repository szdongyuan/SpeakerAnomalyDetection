"""LYL AI configuration interaction adapted to an injected model catalog."""

from ui.i18n import tr
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QVBoxLayout, QWidget

from base.ai.model_catalog import AiModelCatalog, ModelCatalogError
from base.ai.workbench_binding import resolve_model
from ui.custom_ui_widget.widgets import ComboBox, Label
from ui.ui_analysis_config.common_widgets import (
    ChannelSelectorWidget,
    SemanticAnalysisConfigDialogBase,
)


class AIConfigWindow(SemanticAnalysisConfigDialogBase):
    DEFAULT_CONFIG = {"analyse_model_name": "", "analysis_channel": 0}

    def __init__(self, config_manager, model_type, *, model_catalog, available_channels=None):
        super().__init__(disable_close_button=True)
        self.config_manager = config_manager
        self.config_key = model_type
        self.model_catalog = model_catalog
        self.available_channels = available_channels
        self.load_config = deepcopy(config_manager.config.get(model_type, {}))
        self.setWindowTitle(tr('AI 分析配置'))
        self.apply_semantic_dialog_size()
        self.set_semantic_button_callbacks(
            default_callback=self.on_default_btn_clicked,
            restore_callback=self.on_restore_default_btn_clicked,
            ok_callback=self.on_click_ok_btn,
        )
        self._binding = {}
        self._lookup = None
        self._poll = QTimer(self)
        self._poll.timeout.connect(self._finish_lookup)
        self.finished.connect(self._poll.stop)
        self._build_semantic_sections()

    def _build_semantic_sections(self):
        self.channel_selector = ChannelSelectorWidget(
            self.load_config, self.available_channels, self,
        )
        combo = self.channel_selector.combo_box
        saved_channel = self.load_config.get("analysis_channel")
        if type(saved_channel) is int and saved_channel >= 0 and combo.findData(saved_channel) < 0:
            combo.addItem(tr('In{number}（不可用）').format(number=saved_channel + 1), saved_channel)
            combo.setCurrentIndex(combo.count() - 1)
            combo.model().item(combo.currentIndex()).setEnabled(False)
        combo.currentIndexChanged.connect(self._update_save_buttons)
        self.add_semantic_section("input", widget=self.channel_selector)
        content = QWidget(self)
        layout = QVBoxLayout(content)
        layout.addWidget(Label(tr('分析模型：')))
        self.analyse_model_combo_box = ComboBox(content)
        self.analyse_model_combo_box.addItem(tr('未选择模型'), "")
        layout.addWidget(self.analyse_model_combo_box)
        self.model_status_label = Label(content)
        self.model_status_label.setObjectName("semanticSectionDescription")
        self.model_status_label.setWordWrap(True)
        layout.addWidget(self.model_status_label)
        self.add_semantic_section("compute", widget=content)
        self._load_model_choices()

    def _load_model_choices(self):
        try:
            choices = self.model_catalog.list_models()
        except ModelCatalogError as error:
            choices = ()
            self.model_status_label.setText(str(error))
        else:
            self.model_status_label.clear()
        self.model_status_label.setVisible(bool(self.model_status_label.text()))
        saved = self.load_config.get("analyse_model_name") or ""
        combo = self.analyse_model_combo_box
        for choice in choices:
            title = choice.name if choice.available else f"{choice.name}（{choice.reason}）"
            combo.addItem(title, choice.name)
            combo.model().item(combo.count() - 1).setEnabled(choice.available)
        index = combo.findData(saved)
        if index < 0:
            combo.addItem(tr('{value0}（模型不可用，保留原配置）').format(value0=saved), saved)
            index = combo.count() - 1
            combo.model().item(index).setEnabled(False)
        combo.setCurrentIndex(index)
        combo.currentIndexChanged.connect(self._select_model)
        self._select_model(initial=True)

    def _allow_save(self, enabled):
        self._model_ready = enabled
        self._update_save_buttons()

    def _update_save_buttons(self):
        combo = self.channel_selector.combo_box
        enabled = self._model_ready and combo.currentData() in self.channel_selector.available_channels
        self.semantic_ok_btn.setEnabled(enabled)
        self.semantic_default_btn.setEnabled(enabled)

    def _select_model(self, *_, initial=False):
        self._poll.stop()
        if self._lookup is not None:
            self._lookup.cancel()
        self._binding = {}
        self._allow_save(True)
        name = self.analyse_model_combo_box.currentData()
        if not name or not isinstance(self.model_catalog, AiModelCatalog):
            if not initial:
                self.model_status_label.hide()
            return
        self._allow_save(False)
        self.model_status_label.setText(tr("正在校验模型包…"))
        self.model_status_label.show()
        self._check_saved = initial
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="model-binding")
        self._lookup = executor.submit(resolve_model, self.model_catalog, name)
        executor.shutdown(wait=False)
        self._poll.start(50)

    def _finish_lookup(self):
        if not self._lookup.done():
            return
        self._poll.stop()
        try:
            binding, _ = self._lookup.result()
            if self._check_saved and self.load_config.get("model_id") and any(
                    self.load_config.get(k) != v for k, v in binding.items()):
                raise ValueError(tr("模型包已变化，请先取消选择，再重新选择模型。"))
        except (OSError, ModelCatalogError, ValueError) as error:
            self.model_status_label.setText(str(error))
            return
        self._binding = binding
        self.model_status_label.clear()
        self.model_status_label.hide()
        self._allow_save(True)

    def get_default_config(self):
        return {
            "analyse_model_name": self.analyse_model_combo_box.currentData(),
            "analysis_channel": self.channel_selector.current_channel(),
            **self._binding,
        }

    def on_default_btn_clicked(self):
        self.show_default_save_popup(
            self.config_manager.save_default_config("AI", self.get_default_config())
        )

    def on_restore_default_btn_clicked(self):
        self.load_config = deepcopy(self.config_manager.load_config().get(self.config_key, {}))
        self.clear_semantic_sections()
        self._build_semantic_sections()

    def on_click_ok_btn(self):
        if self.semantic_ok_btn.isEnabled():
            self.accept_config(self.get_default_config())
