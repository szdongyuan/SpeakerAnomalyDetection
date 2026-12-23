import pytest
from PyQt5.QtWidgets import QLabel, QMainWindow, QMenuBar

from base.application_preferences import ApplicationPreferences, PreferencesError
from ui.i18n import LanguageManager, LanguageMenu, show_startup_warnings, tr
from ui.i18n import widgets as language_widgets


def test_missing_dynamic_workbench_translation_fails_catalog_check(tmp_path, monkeypatch, capsys):
    import sys
    import xml.etree.ElementTree as ET
    from scripts import manage_translations
    from ui.sequence.workbench_status import WorkbenchStatus

    tree = ET.parse(manage_translations.CATALOG)
    context = tree.find("context")
    source = WorkbenchStatus.CAPTURE_FAILED
    context.remove(next(msg for msg in context.findall("message") if msg.findtext("source") == source))
    catalog = tmp_path / "incomplete.ts"
    tree.write(catalog, encoding="utf-8")
    monkeypatch.setattr(manage_translations, "CATALOG", catalog)
    monkeypatch.setattr(sys, "argv", ["manage_translations.py", "--check"])
    assert manage_translations.main() == 1
    assert f"Missing source: {source!r}" in capsys.readouterr().out


@pytest.fixture
def language(qt_app, tmp_path):
    managers = []
    old = getattr(qt_app, "_language_manager", None)
    def create(value="zh_CN", resources=None):
        store = ApplicationPreferences(tmp_path / "preferences.json")
        store.save_language(value)
        manager = LanguageManager(qt_app, store, resources)
        managers.append(manager)
        qt_app._language_manager = manager
        return manager
    yield create
    for manager in reversed(managers):
        for translator in manager.translators:
            qt_app.removeTranslator(translator)
        manager.deleteLater()
    if old is None:
        del qt_app._language_manager
    else:
        qt_app._language_manager = old


def test_preference_does_not_translate_existing_or_new_windows(language):
    manager = language()
    existing = QLabel(tr("硬件"))
    assert manager.save_preference("en_US")
    assert manager.active_language == "zh_CN"
    assert existing.text() == "硬件"
    assert QLabel(tr("硬件")).text() == "硬件"
    assert manager.preferences.load_language() == "en_US"


@pytest.mark.parametrize("restart_now", [False, True])
def test_appearance_menu_saves_before_restart_choice(language, monkeypatch, restart_now):
    manager = language()
    calls = []
    monkeypatch.setattr(language_widgets, "ask_restart", lambda parent: restart_now)
    window = QMainWindow()
    menu = LanguageMenu(QMenuBar(window), window,
                        lambda: calls.append(manager.preferences.load_language()))
    assert menu.appearance_menu.title() == "外观"
    assert menu.menu.menuAction() in menu.appearance_menu.actions()
    menu.actions["en_US"].trigger()
    assert manager.active_language == "zh_CN"
    assert manager.preferences.load_language() == "en_US"
    assert calls == (["en_US"] if restart_now else [])
    # Retry a deferred restart without having to switch to Chinese and back.
    monkeypatch.setattr(language_widgets, "ask_restart", lambda parent: True)
    menu.actions["en_US"].trigger()
    assert calls[-1] == "en_US"


def test_english_typography_is_startup_language_only(language):
    from ui.appearance.typography import font_family, font_pixels, stylesheet
    source = "QLabel {font-family: SimSun; font-size: 20px; min-width: 120px;}"
    manager = language()
    assert stylesheet(source) == source
    manager.save_preference("en_US")
    assert font_family("SimSun") == "SimSun"
    language("en_US")
    assert font_family("SimSun") == "Segoe UI"
    assert font_pixels(20) == 17
    assert font_pixels(13) == 13
    adapted = stylesheet(source)
    assert "Segoe UI" in adapted and "font-size: 17px" in adapted
    assert "min-width: 120px" in adapted
    assert stylesheet(adapted) == adapted


def test_english_signal_choices_keep_config_codes(language):
    from PyQt5.QtWidgets import QComboBox
    from base.product_test.config_model import default_project
    from ui.product_test.station_editor import StationEditor
    language("en_US")
    project = default_project()
    from base.recording_device_state import RecordingDeviceState
    editor = StationEditor(lambda: RecordingDeviceState.from_device(None))
    editor.set_project(project)
    combo = editor.table.cellWidget(0, 2).findChild(QComboBox)
    index = combo.findData("acceleration")
    assert combo.itemText(index) == "Vibration (acceleration)"
    combo.setCurrentIndex(index)
    assert project["stations"][0]["channels"][0]["signal_type"] == "acceleration"
    assert project["stations"][0]["station_name"] == "工位1"


@pytest.mark.parametrize("locale,family,pixels", [("en_US", "Segoe UI", 14), ("zh_CN", "SimSun", 16)])
def test_product_controls_share_localized_font(language, locale, family, pixels):
    from PyQt5.QtWidgets import QComboBox
    from base.product_test.config_model import default_project, execution_settings
    from base.recording_device_state import RecordingDeviceState
    from ui.product_test.condition_editor import StationSelection
    from ui.product_test.execution_settings_dialog import ExecutionSettingsDialog
    from ui.product_test.station_editor import StationEditor

    language(locale)
    project = default_project()
    editor = StationEditor(lambda: RecordingDeviceState.from_device(None))
    editor.set_project(project)
    signal, hardware = [editor.table.cellWidget(0, col).findChild(QComboBox) for col in (2, 3)]
    selection = StationSelection(project["stations"], project["conditions"][0])
    settings = ExecutionSettingsDialog(execution_settings(project))
    for control in (signal, hardware, hardware.view(), selection.select_all, settings.gap):
        control.ensurePolished()
        assert (control.font().family(), control.font().pixelSize()) == (family, pixels)


@pytest.mark.parametrize("locale,caption", [("en_US", "Channels:"), ("zh_CN", "通道:")])
def test_channel_caption_aligns_with_first_row(language, locale, caption):
    from ui.ui_analysis_config.common_widgets import ChannelSelectorWidget, MultiChannelSelectorWidget

    language(locale)
    single = ChannelSelectorWidget({}, [0, 1])
    assert single.findChild(QLabel).text() == ("Channel:" if locale == "en_US" else "通道:")
    widget = MultiChannelSelectorWidget({}, list(range(9)))
    widget.adjustSize()
    widget.layout().activate()
    label = widget.findChild(QLabel)
    first, ninth = (widget.channel_checkboxes[i].geometry() for i in (0, 8))
    assert label.text() == caption
    assert abs(label.geometry().center().y() - first.center().y()) <= 1
    assert first.left() == ninth.left() and first.bottom() < ninth.top()


def test_english_loudness_queue_dialog_translates_only_builtin_names(language, monkeypatch):
    from types import SimpleNamespace
    from ui.operation_sequence import OptionList
    from ui.ui_analysis_config.loudness_config_dialog import LoudnessConfigWindow

    language("en_US")
    queue = OptionList(None, None, mic_channels=[0, 1])
    names = ["响度 (LOUD) 1", "客户响度"]
    queue.config = [SimpleNamespace(
        name="record", mode="RECORD_ONLY", analysis_channel_basis="wav", display_sequence=names,
        analysis_list={name: {"type": "LOUD"} for name in names},
    )]
    queue.wav_channels = [0, 1]
    titles = []

    def inspect(dialog):
        titles.append(dialog.windowTitle())
        assert [label.text() for label in dialog.findChildren(QLabel, "semanticSectionTitle")] == [
            "Input", "Algorithm Parameters", "Display Settings", "Judgment Thresholds",
        ]
        assert [button.text() for button in dialog._semantic_nav_buttons.values()] == [
            "Input", "Algorithm", "Display", "Limits",
        ]
        return dialog.Rejected

    monkeypatch.setattr(LoudnessConfigWindow, "exec_", inspect)
    for name in names:
        queue.show_dialog(name)
    assert titles == ["Loudness (LOUD) 1", "客户响度"]
    assert list(queue.config[0].analysis_list) == names


def test_hardware_selector_localizes_missing_device_and_status(language):
    from PyQt5.QtWidgets import QComboBox
    from base.product_test.config_model import default_project
    from base.recording_device_state import RecordingDeviceState
    from ui.product_test.station_editor import StationEditor

    language("en_US")
    state = RecordingDeviceState("vkinging:unit", "", "ready", (0,))
    editor = StationEditor(lambda: state)
    editor.set_project(default_project())
    hardware = editor.table.cellWidget(0, 3).findChild(QComboBox)
    assert hardware.itemText(1) == "Unnamed device / Input 1"
    assert "device_name" not in hardware.itemData(1)
    state = RecordingDeviceState.from_device({"name": "USB", "hostapi_name": "Test", "available": False})
    editor.refresh_hardware_state()
    assert editor.current_device_label.toolTip() == "Device unavailable. Check the connection."


def test_queue_delegate_translates_without_changing_keys(language):
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QStandardItem, QStandardItemModel
    from PyQt5.QtWidgets import QStyleOptionViewItem
    from ui.i18n.display import AnalysisItemDelegate, analysis_item_name
    language("en_US")
    model = QStandardItemModel()
    original = "声压级 (SPL) 1"
    model.appendRow(QStandardItem(original))
    option = QStyleOptionViewItem()
    AnalysisItemDelegate().initStyleOption(option, model.index(0, 0))
    assert option.text == tr("声压级 (SPL) ") + "1"
    assert model.index(0, 0).data(Qt.EditRole) == original
    assert model.findItems(original)
    assert analysis_item_name("客户声压测试1") == "客户声压测试1"


def test_expanded_color_settings_and_palette_are_english(language):
    import re
    from PyQt5.QtWidgets import QLabel, QPushButton
    from ui.ui_analysis_config.curve_color_config_widget import CurveColorConfigWidget, PresetColorDialog
    language("en_US")
    colors = CurveColorConfigWidget({})
    colors.set_expanded(True)
    palette = PresetColorDialog("#33C44D")
    for label in colors.findChildren(QLabel):
        assert not re.search('[\u4e00-\u9fff]', label.text())
    for button in palette.findChildren(QPushButton) + colors.findChildren(QPushButton):
        assert not re.search('[\u4e00-\u9fff]', button.toolTip() + button.accessibleName())


def test_new_product_names_use_english_but_loaded_names_are_preserved(language, tmp_path):
    from PyQt5.QtCore import QCoreApplication, QEvent

    from base.product_test_project_config import ProductTestProjectConfigManager
    from ui.product_test_project_config_dialog import ProductTestProjectConfigDialog
    language("en_US")
    manager = ProductTestProjectConfigManager(tmp_path / 'products', tmp_path / 'registry.json', tmp_path / 'queues.json')
    dialog = ProductTestProjectConfigDialog(manager)
    try:
        draft = dialog.collect_project()
        assert draft['stations'][0]['station_name'] == 'Station 1'
        assert draft['conditions'][0]['condition_name'] == 'Condition 1'
        draft['stations'][0]['station_name'] = '客户工位'
        dialog._show_project(draft, None)
        dialog.station_editor.count.setValue(2)
        dialog.condition_editor._add()
        draft = dialog.collect_project()
        assert [station['station_name'] for station in draft['stations']] == ['客户工位', 'Station 2']
        assert draft['conditions'][1]['condition_name'] == 'Condition 2'
    finally:
        # Dispose of the edited draft before session cleanup can prompt to discard it.
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(dialog, QEvent.DeferredDelete)


def test_next_start_loads_english_and_placeholders(language):
    manager = language("en_US")
    assert manager.active_language == "en_US"
    assert tr("硬件") == "Hardware"
    assert tr("工位 {value0}").format(value0=3) == "Station 3"


def test_missing_resource_retains_preference_and_warns(language, tmp_path):
    manager = language("en_US", tmp_path / "missing")
    assert manager.active_language == "zh_CN"
    assert manager.preferred_language == "en_US"
    assert manager.startup_warnings
    assert manager.save_preference("zh_CN")


def test_menu_save_repeat_and_cancel_pending(language, monkeypatch):
    manager = language()
    notices = []
    monkeypatch.setattr(language_widgets, "show_language_notice", lambda parent, text, **kwargs: notices.append(text))
    window = QMainWindow()
    bar = QMenuBar(window)
    menu = LanguageMenu(bar, window)
    menu.actions["en_US"].trigger()
    assert manager.preferred_language == "en_US"
    assert menu.pending.isVisible()
    assert "next time" in notices[-1]
    menu.actions["en_US"].trigger()
    assert len(notices) == 1
    menu.actions["zh_CN"].trigger()
    assert not menu.pending.isVisible()
    assert "No restart" in notices[-1]
    assert manager.preferences.load_language() == "zh_CN"


def test_menu_failed_save_restores_checkmark(language, monkeypatch):
    manager = language()
    def fail(language):
        raise PreferencesError("read only")
    notices = []
    monkeypatch.setattr(manager.preferences, "save_language", fail)
    monkeypatch.setattr(language_widgets, "show_language_notice", lambda parent, text, **kwargs: notices.append(kwargs))
    window = QMainWindow()
    menu = LanguageMenu(QMenuBar(window), window)
    menu.actions["en_US"].trigger()
    assert menu.actions["zh_CN"].isChecked()
    assert manager.preferred_language == "zh_CN"
    assert notices == [{"warning": True}]


def test_startup_warning_is_presented_once(language, monkeypatch, tmp_path):
    manager = language("en_US", tmp_path / "missing")
    notices = []
    monkeypatch.setattr(language_widgets, "show_language_notice",
                        lambda parent, text, **kwargs: notices.append((text, kwargs)))
    show_startup_warnings(manager)
    show_startup_warnings(manager)
    assert len(notices) == 1
    assert "English translations could not be loaded" in notices[0][0]
    assert notices[0][1] == {"warning": True}
    assert manager.active_language == "zh_CN"
    assert not manager.startup_warnings


def test_english_fba_keeps_legacy_strategy_values(language):
    from ui.ui_analysis_config.fba_config_dialog import FbaConfigWindow
    language("en_US")
    class Manager:
        def load_config(self):
            return {"FBA": {"band_strategy": "等宽"}}
    dialog = FbaConfigWindow(Manager(), "FBA")
    assert dialog.strategy_combo.currentData() == "等宽"
    assert dialog.get_default_config()["band_strategy"] == "等宽"
    custom = dialog.strategy_combo.findData("自定义")
    dialog.strategy_combo.setCurrentIndex(custom)
    assert dialog.get_default_config()["band_strategy"] == "自定义"
    assert not dialog.custom_widget.isHidden()
    assert dialog.windowTitle() == "FBA Analysis Configuration"
    dialog.deleteLater()


def test_english_role_uses_stable_permission_value(language):
    from ui.login_window import LoginWindow
    language("en_US")
    dialog = LoginWindow()
    assert dialog.access_selection.currentText() == "Administrator"
    assert dialog.access_selection.currentData() == "Admin"
    dialog.access_selection.setCurrentIndex(1)
    assert dialog.access_selection.currentData() == "Engineer"
    assert not dialog.add_account_botton.isEnabled()
    dialog.deleteLater()


def test_english_palette_drag_uses_original_identifier(language, monkeypatch):
    from PyQt5.QtCore import Qt
    from PyQt5.QtGui import QStandardItem
    import ui.operation_sequence as module

    language("en_US")
    model = module.AnalysisModel()
    group = QStandardItem("Group")
    model.appendRow(group)
    item = QStandardItem(tr("录制音频"))
    item.setData("录制音频", Qt.UserRole)
    group.appendRow(item)
    index = item.index()
    assert item.text() != "录制音频"
    assert model.mimeData([index]).text() == "录制音频"
    assert model.flags(index) & Qt.ItemIsDragEnabled
    monkeypatch.setattr(module, "PENDING_ANALYSIS_ITEMS", ["录制音频"])
    assert not model.flags(index) & Qt.ItemIsDragEnabled


def test_english_station_result_preserves_raw_state_and_user_name(language):
    from ui.sequence.station_plot_grid import _ColumnControls

    language("en_US")
    header = _ColumnControls(0, True, None)
    header._station_name = "客户工位 <A>"
    header.set_result("结果不完整")
    assert header.property("stationResult") == "结果不完整"
    assert header._station_name == "客户工位 <A>"
    assert tr("结果不完整") in header.name.toolTip()
    header.deleteLater()


def test_english_loudness_narrow_form_can_scroll_horizontally(language, qt_app, request):
    from pathlib import Path
    from PyQt5.QtGui import QFontDatabase
    from ui.ui_analysis_config.loudness_config_dialog import LoudnessConfigWindow

    # Windows offscreen Qt can start with an empty font database and measure every glyph as a square.
    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    if not QFontDatabase().families() and font_path.is_file():
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        assert font_id >= 0
        request.addfinalizer(lambda: QFontDatabase.removeApplicationFont(font_id))

    class Config:
        def load_config(self):
            return {}
    language("en_US")
    dialog = LoudnessConfigWindow(Config(), "LOUD")
    dialog.resize(630, 700)
    dialog.show()
    qt_app.processEvents()
    scroll = dialog.section_scroll_area
    assert dialog.section_container.width() >= dialog.section_layout.minimumSize().width()
    if dialog.section_container.width() > scroll.viewport().width():
        assert scroll.horizontalScrollBar().maximum() > 0
        scroll.horizontalScrollBar().setValue(scroll.horizontalScrollBar().maximum())
        assert scroll.horizontalScrollBar().value() > 0
    for button in dialog._semantic_nav_buttons.values():
        assert button.fontMetrics().horizontalAdvance(button.text()) <= button.width() - 20
    dialog.close()
    dialog.deleteLater()


def test_english_recording_status_preserves_condition_name(language):
    from types import SimpleNamespace
    from ui.sequence.motor_workbench_controller import MotorWorkbenchController

    language("en_US")
    controller = MotorWorkbenchController.__new__(MotorWorkbenchController)
    controller._recording = SimpleNamespace(is_closing=lambda: False)
    controller._confirming_start_warning = False
    controller._in_flight = SimpleNamespace(archiving=True, condition_name="客户工况")
    assert controller._recording_admission() == (None, "正在将工况「客户工况」的音频入库。")
    snapshot, message = controller._recording_admission(for_display=True)
    assert snapshot is None
    assert message == 'Archiving audio for condition "客户工况".'
    assert controller._in_flight.condition_name == "客户工况"


def test_english_product_headers_fit_after_styles_are_applied(language, qt_app, tmp_path):
    from base.product_test_project_config import ProductTestProjectConfigManager
    from ui.product_test_project_config_dialog import ProductTestProjectConfigDialog
    language("en_US")
    manager = ProductTestProjectConfigManager(
        tmp_path / "products", tmp_path / "products.json", tmp_path / "queues.json")
    dialog = ProductTestProjectConfigDialog(manager)
    dialog.show()
    qt_app.processEvents()
    table = dialog.condition_editor.table
    for column in range(table.columnCount()):
        assert table.columnWidth(column) >= table.horizontalHeader().sectionSizeHint(column)
    assert not (tmp_path / "products.json").exists()
    dialog.deleteLater()


def test_english_daily_filter_retains_chinese_category(language):
    from datetime import date

    from base.motor_daily_wav_records import DailyWavRecordStore
    from ui.sequence.motor_daily_details_dialog import MotorDailyDetailsDialog
    from unit_test.daily_record_cases import make_daily_wav_records

    language("en_US")
    day = date(2026, 12, 17)
    store = DailyWavRecordStore()
    store.replace(make_daily_wav_records(20, day), day)
    dialog = MotorDailyDetailsDialog(store)
    combo = dialog.result_combo
    combo.setCurrentIndex(combo.findData("未标记"))
    assert combo.currentText() == "Unmarked"
    assert combo.currentData() == "未标记"
    assert dialog.table.rowCount() == store.summary.unmarked
    dialog.close()


def test_english_tcp_settings_preserve_server_endpoint(language):
    from ui.sequence.tcp_service_dialog import TcpServiceDialog

    language("en_US")
    dialog = TcpServiceDialog()
    assert dialog.windowTitle() == "TCP server settings"
    assert dialog.start_button.text() == "Start server"
    assert not dialog.server.isListening()
    dialog.host.setText("invalid")
    dialog.start_service()
    assert dialog.status.text() == "Invalid IP address"
    assert not dialog.server.isListening()
    dialog.close()


def test_english_record_view_translates_archive_wait(language):
    from types import SimpleNamespace

    from ui.sequence.record_analysis_dialog import RecordAnalysisDialog
    from ui.sequence.record_analysis_presenter import RecordAnalysisPresenter
    from ui.sequence.workbench_status import WorkbenchStatus

    language("en_US")
    dialog = RecordAnalysisDialog()
    presenter = RecordAnalysisPresenter(dialog)
    presenter.enable_waveform(lambda: None, tuple(SimpleNamespace(signal_type=kind)
                                                   for kind in ('sound_pressure', 'acceleration')))
    assert [dialog.navigation.item(i).text() for i in range(2)] == ['Microphone Waveform', 'Vibration Waveform']
    dialog.navigation.setCurrentRow(0)
    presenter.show_waveform(None, WorkbenchStatus.ARCHIVING)
    assert dialog.status.text() == "Cannot display waveform"
    assert dialog.status_detail.text() == "Archiving recording. Try again later."
    dialog.close()
