import os
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import Qt, QMimeData
from PyQt5.QtWidgets import QApplication, QTreeView, QWidget

from base.load_config import LoadUiConfig
from ui.operation_sequence import AnalysisModelSelect, OptionList, PENDING_ANALYSIS_ITEMS
from ui.ui_analysis_config.common_widgets import ChannelSelectorWidget, MultiChannelSelectorWidget
from ui.ui_analysis_config.fft_config_dialog import FftConfigWindow
from ui.ui_analysis_config.loudness_config_dialog import LoudnessConfigWindow
from ui.ui_analysis_config.spec_config_dialog import SpecConfigWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class _ConfigManager:
    def __init__(self, name, analysis_channel):
        self.config = {name: {"analysis_channel": analysis_channel}}

    def load_config(self):
        return self.config


class _Logger:
    def __init__(self):
        self.warnings = []
        self.errors = []

    def warning(self, message):
        self.warnings.append(message)

    def error(self, message):
        self.errors.append(message)


def _option(mode, channels=(0, 2, 7)):
    return SimpleNamespace(
        mic_channels=list(channels),
        wav_channels=None,
        config=[SimpleNamespace(mode=mode, analysis_channel_basis="hardware")],
        default_logger=_Logger(),
    )


def test_acquisition_catalog_only_offers_recording(qapp):
    container = QWidget()
    host = SimpleNamespace(analysis_list=QTreeView(container))
    container.setLayout(AnalysisModelSelect.create_analysis_list_layout(host))
    try:
        acquisition_group = host.analysis_model.item(0)
        visible_entries = [
            acquisition_group.child(row).text().strip()
            for row in range(acquisition_group.rowCount())
        ]
        assert visible_entries == ["录制音频"]
    finally:
        container.close()


def test_analysis_catalog_shows_available_and_pending_analysis_types(qapp):
    container = QWidget()
    host = SimpleNamespace(analysis_list=QTreeView(container))
    container.setLayout(AnalysisModelSelect.create_analysis_list_layout(host))
    try:
        analysis_group = host.analysis_model.item(1)
        visible_entries = [
            analysis_group.child(row).text().strip()
            for row in range(analysis_group.rowCount())
        ]
        assert visible_entries == [
            "声压级 (SPL)", "频谱分析 (Spec)",
            "频段能量 (FBA)", "快速傅里叶变换 (FFT)", "响度 (LOUD)",
            "AI 分析", "尖锐度 (SHRP)", "粗糙度 (ROUGH)", "波动度 (FLUC)",
        ]
        for row in range(analysis_group.rowCount()):
            item = analysis_group.child(row)
            flags = item.index().flags()
            pending = item.text() in PENDING_ANALYSIS_ITEMS
            assert flags & Qt.ItemIsEnabled
            assert bool(flags & Qt.ItemIsDragEnabled) is not pending
            if pending:
                button_host = SimpleNamespace(analysis_list=Mock(), select_list=Mock())
                button_host.analysis_list.currentIndex.return_value = item.index()
                AnalysisModelSelect.add_analysis_btn_clicked(button_host)
                button_host.select_list.set_new_analysis_config.assert_not_called()
    finally:
        container.close()


@pytest.mark.parametrize("text", PENDING_ANALYSIS_ITEMS)
def test_pending_analysis_items_cannot_be_dragged_into_queue(text):
    mime = QMimeData()
    mime.setText(text)
    event = Mock()
    event.mimeData.return_value = mime
    host = SimpleNamespace(sound_item_type="录制音频")
    OptionList.dragenterevent(host, event)
    assert host.drop_is_accept is False


def test_new_queue_defaults_to_automatic_analysis_enabled(qapp):
    container = QWidget()
    select_list = QWidget(container)
    select_list.config = []
    host = SimpleNamespace(select_list=select_list)
    container.setLayout(AnalysisModelSelect.create_select_list_layout(host))
    try:
        assert host.auto_analysis_box.isChecked()
    finally:
        container.close()


def test_saved_automatic_analysis_choice_remains_respected(qapp):
    container = QWidget()
    select_list = QWidget(container)
    select_list.config = [SimpleNamespace(auto_analysis=False)]
    host = SimpleNamespace(select_list=select_list)
    container.setLayout(AnalysisModelSelect.create_select_list_layout(host))
    try:
        assert not host.auto_analysis_box.isChecked()
    finally:
        container.close()


def test_new_spec_item_uses_code_defaults_when_default_file_is_missing(monkeypatch):
    monkeypatch.setattr(
        LoadUiConfig,
        "load_data_from_json",
        lambda _path: (1, "missing"),
    )
    option = SimpleNamespace(
        config=[SimpleNamespace(analysis_list={})],
        default_logger=_Logger(),
    )

    OptionList.get_item_default_config(
        option,
        "频谱分析 (Spec) ",
        "频谱分析 (Spec) 1",
    )

    config = option.config[0].analysis_list["频谱分析 (Spec) 1"]
    assert config == {**SpecConfigWindow.DEFAULT_CONFIG, "type": "Spec"}


@pytest.mark.parametrize("analysis_type,label", [("SPL", "声压级"), ("LOUD", "响度")])
def test_new_recorded_analysis_item_defaults_to_all_hardware_channels(monkeypatch, analysis_type, label):
    monkeypatch.setattr(
        LoadUiConfig,
        "load_data_from_json",
        lambda _path: (0, {"SPL": {}}),
    )
    option = SimpleNamespace(
        config=[SimpleNamespace(mode="RECORD_ONLY", analysis_list={}, analysis_channel_basis="hardware")],
        wav_channels=None,
        mic_channels=[0, 2, 7],
        default_logger=_Logger(),
    )

    OptionList.get_item_default_config(
        option,
        f"{label} ({analysis_type}) ",
        f"{label} ({analysis_type}) 1",
    )

    config = option.config[0].analysis_list[f"{label} ({analysis_type}) 1"]
    assert config["analysis_channel"] == 0
    assert config["analysis_channels"] == [0, 2, 7]


@pytest.mark.parametrize("analysis_type", ["SPL", "Spec", "FBA", "LP", "FFT", "LOUD"])
def test_record_only_routes_multiple_selected_channels(qapp, monkeypatch, analysis_type):
    option = _option("RECORD_ONLY")
    dialog = OptionList.create_config_dialog(
        option,
        None,
        _ConfigManager(analysis_type, 5),
        analysis_type,
        analysis_type,
        0,
    )

    assert isinstance(dialog.channel_selector, MultiChannelSelectorWidget)
    assert dialog.channel_selector.selected_channels() == [0, 2, 7]
    dialog.channel_selector.set_selected_channels([0, 7])
    saved = dialog.get_default_config()
    assert saved["analysis_channel"] == 0
    assert saved["analysis_channels"] == [0, 7]
    dialog.close()


@pytest.mark.parametrize("analysis_type", ["SPL", "Spec", "FBA"])
def test_reopening_recording_dialog_preserves_selected_channels(qapp, analysis_type):
    option = _option("RECORD_ONLY", channels=(0, 2, 7))
    manager = _ConfigManager(analysis_type, 5)

    record_dialog = OptionList.create_config_dialog(
        option, None, manager, analysis_type, analysis_type, 0
    )
    assert isinstance(record_dialog.channel_selector, MultiChannelSelectorWidget)
    assert record_dialog.channel_selector.selected_channels() == [0, 2, 7]
    record_dialog.channel_selector.set_selected_channels([0, 2])
    manager.config[analysis_type] = record_dialog.get_default_config()
    record_dialog.close()

    second_record_dialog = OptionList.create_config_dialog(
        option, None, manager, analysis_type, analysis_type, 0
    )
    assert isinstance(second_record_dialog.channel_selector, MultiChannelSelectorWidget)
    assert second_record_dialog.channel_selector.selected_channels() == [0, 2]
    second_record_dialog.close()


@pytest.mark.parametrize("analysis_type", ["SPL", "Spec", "FBA"])
@pytest.mark.parametrize("mode", [None, "FUTURE_MODE"])
def test_unknown_mode_rejects_target_dialog_with_warning(
    qapp, analysis_type, mode
):
    option = _option(mode)

    dialog = OptionList.create_config_dialog(
        option,
        None,
        _ConfigManager(analysis_type, 0),
        analysis_type,
        analysis_type,
        0,
    )

    assert dialog is None
    assert len(option.default_logger.warnings) == 1
    assert analysis_type in option.default_logger.warnings[0]
    assert str(mode) in option.default_logger.warnings[0]


@pytest.mark.parametrize("analysis_type", ["SPL", "Spec", "FBA"])
def test_absent_mode_attribute_rejects_target_dialog_with_warning(
    qapp, analysis_type
):
    option = _option("RECORD_ONLY")
    delattr(option.config[0], "mode")

    dialog = OptionList.create_config_dialog(
        option,
        None,
        _ConfigManager(analysis_type, 0),
        analysis_type,
        analysis_type,
        0,
    )

    assert dialog is None
    assert len(option.default_logger.warnings) == 1
    assert analysis_type in option.default_logger.warnings[0]
    assert "None" in option.default_logger.warnings[0]


@pytest.mark.parametrize("analysis_type", ["SPL", "Spec", "FBA"])
def test_empty_acquisition_config_rejects_target_dialog_with_warning(
    qapp, analysis_type
):
    option = _option("RECORD_ONLY")
    option.config = []

    dialog = OptionList.create_config_dialog(
        option,
        None,
        _ConfigManager(analysis_type, 0),
        analysis_type,
        analysis_type,
        0,
    )

    assert dialog is None
    assert len(option.default_logger.warnings) == 1
    assert analysis_type in option.default_logger.warnings[0]
    assert "None" in option.default_logger.warnings[0]


@pytest.mark.parametrize(
    ("analysis_type", "dialog_type"),
    [("FFT", FftConfigWindow), ("LOUD", LoudnessConfigWindow)],
)
def test_non_target_dialogs_are_not_gated_by_acquisition_mode(
    qapp, analysis_type, dialog_type
):
    option = _option("FUTURE_MODE", channels=(0, 2))

    dialog = OptionList.create_config_dialog(
        option,
        None,
        _ConfigManager(analysis_type, 2),
        analysis_type,
        analysis_type,
        0,
    )

    assert isinstance(dialog, dialog_type)
    assert isinstance(dialog.channel_selector, ChannelSelectorWidget)
    assert dialog.channel_selector.current_channel() == 2
    assert option.default_logger.warnings == []
    dialog.close()
