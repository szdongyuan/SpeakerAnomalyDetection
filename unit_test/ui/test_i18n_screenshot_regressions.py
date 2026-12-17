"""Regressions from the populated workbench, product and login screenshots."""

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QComboBox, QStyle, QStyleOptionComboBox

from unit_test.ui.test_language_switching import language
from unit_test.ui.test_condition_plot_layout import configuration


def test_station_metric_translation_keeps_original_snapshot(language, qt_app):
    from ui.sequence.motor_station_test_panel import MotorStationTestPanel
    from ui.i18n import tr
    language('en_US')
    panel = MotorStationTestPanel()
    key = '快速傅里叶变换 (FFT) 1'
    panel.show_workbench_stations([('工位1', [key])], condition_names=('正转', '反转'))
    panel.resize(370, 420)
    panel.show()
    panel._stations[0].header.click()
    qt_app.processEvents()
    table = panel._stations[0].table
    assert table.item(0, 0).text() == tr('快速傅里叶变换 (FFT) ') + '1'
    assert panel.get_station_data(1)['rows'][0][0] == key
    assert table.horizontalHeaderItem(1).text() == '正转'
    panel.set_station_cell(1, 0, 0, '客户自定义指标')
    assert table.item(0, 0).text() == '客户自定义指标'
    panel.close()


def test_builtin_plot_title_translates_and_preserves_configuration(language):
    from ui.sequence.station_plot_cell import StationPlotCell
    language('en_US')
    cell = StationPlotCell()
    title = '振动 RMS（模拟数据）'
    cell.configure_plot(kind='curve', title=title)
    assert cell.header.left._full_text == 'Vibration RMS (Simulated Data)'
    assert cell._configuration['title'] == title
    cell.set_plot_header('客户自定义曲线')
    assert cell.header.left._full_text == '客户自定义曲线'
    cell.close()


def test_plot_detail_matches_main_title_without_renaming_conditions(language, configuration, qt_app):
    from dataclasses import replace
    from ui.sequence.condition_plot_cell import ConditionPlotCell
    from ui.sequence.workbench_ui_projection import build_ui_projection
    language('en_US')
    projection = build_ui_projection(configuration.ui, configuration.analysis)
    display = replace(projection.cells[0][0], title='声压级（SPL）')
    cell = ConditionPlotCell(display, station_name='客户工位')
    cell.show()
    cell.open_detail()
    qt_app.processEvents()
    detail = cell._detail_dialog
    assert detail.windowTitle() == '客户工位 · Sound Pressure Level (SPL)'
    assert detail.cell.header.left._full_text == cell.header.left._full_text == 'Sound Pressure Level (SPL)'
    assert detail.cell.display.title == display.title == '声压级（SPL）'
    assert [condition.name for condition in detail.cell.conditions.values()] == [
        condition.name for condition in display.condition_plot.conditions]
    cell.close_detail()
    cell.close()


def test_hardware_channel_label_preserves_system_device_name(language):
    from ui.i18n.display import hardware_channel_label
    language('en_US')
    assert hardware_channel_label('麦克风 (USB) / 物理CH2', 1) == '麦克风 (USB) / Physical CH2'
    assert hardware_channel_label('客户设备通道', 1) == '客户设备通道'


@pytest.mark.parametrize('locale', ['en_US', 'zh_CN'])
def test_station_rename_survives_focus_change_and_save(language, qt_app, tmp_path, locale):
    from PyQt5.QtTest import QTest
    from ui.product_test_project_config_dialog import ProductTestProjectConfigDialog
    from unit_test.product_config_fixtures import make_manager, make_project

    language(locale)
    manager = make_manager(tmp_path)
    project = make_project(tmp_path)
    assert manager.save_project(None, project)[0]
    dialog = ProductTestProjectConfigDialog(manager)
    try:
        dialog.show()
        dialog.activateWindow()
        qt_app.processEvents()
        editor = dialog.station_editor
        tabs = editor.tabs
        QTest.mouseDClick(tabs._buttons[0], Qt.LeftButton)
        QTest.keyClicks(tabs._name_editor, 'Station A')
        QTest.mouseClick(dialog.project_name_input, Qt.LeftButton)
        qt_app.processEvents()
        assert dialog.collect_project()['stations'][0]['station_name'] == 'Station A'
        button = tabs._buttons[0]
        assert button.toolTip() == tabs.tabText(0) == 'Station A'
        assert button.text() == button.fontMetrics().elidedText(
            'Station A', Qt.ElideRight, tabs.BUTTON_WIDTH - tabs.BUTTON_TEXT_MARGIN)
        assert editor.title.text().startswith('Station A')
        QTest.mouseDClick(tabs._buttons[0], Qt.LeftButton)
        assert tabs._name_editor.text() == 'Station A'
        QTest.keyClicks(tabs._name_editor, 'Discard this')
        QTest.keyClick(tabs._name_editor, Qt.Key_Escape)
        assert dialog._save_project()
        reopened = ProductTestProjectConfigDialog(manager)
        try:
            assert reopened.station_editor.tabs.tabText(0) == 'Station A'
            assert reopened.collect_project()['stations'][0]['station_id'] == project['stations'][0]['station_id']
        finally:
            reopened.close()
    finally:
        dialog._dirty = False
        dialog.close()


@pytest.mark.parametrize('width', [1020, 1250])
def test_signal_type_longest_option_fits(language, qt_app, tmp_path, width):
    from base.product_test_project_config import ProductTestProjectConfigManager
    from ui.product_test_project_config_dialog import ProductTestProjectConfigDialog
    language('en_US')
    manager = ProductTestProjectConfigManager(tmp_path/'p', tmp_path/'p.json', tmp_path/'q.json')
    dialog = ProductTestProjectConfigDialog(manager)
    dialog.resize(width, 820)
    dialog.show()
    combo = dialog.station_editor.table.cellWidget(0, 2).findChild(QComboBox)
    combo.blockSignals(True)
    for index in range(combo.count()):
        combo.setCurrentIndex(index)
        qt_app.processEvents()
        option = QStyleOptionComboBox()
        combo.initStyleOption(option)
        text_rect = combo.style().subControlRect(QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, combo)
        assert combo.fontMetrics().horizontalAdvance(combo.currentText()) <= text_rect.width()
    dialog._dirty = False
    dialog.close()


@pytest.mark.parametrize('locale', ['zh_CN', 'en_US'])
def test_login_fields_share_columns(language, qt_app, locale):
    from ui.login_window import LoginWindow
    language(locale)
    dialog = LoginWindow()
    dialog.show()
    qt_app.processEvents()
    editors = [dialog.access_selection, dialog.username_input, dialog.password_input]
    assert len({editor.x() for editor in editors}) == 1
    assert len({editor.width() for editor in editors}) == 1
    assert dialog.add_account_botton.x() == dialog.change_pwd_botton.x()
    dialog.close()
