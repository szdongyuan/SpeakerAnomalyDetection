"""UI acceptance for station mapping and shared condition configuration."""
import copy
import pytest
from PyQt5.QtCore import Qt, QEventLoop, QPoint, QTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QMessageBox, QComboBox, QLineEdit, QToolButton, QPushButton
from ui.product_test_project_config_dialog import ProductTestProjectConfigDialog
from unit_test.product_config_fixtures import make_manager, make_project


@pytest.fixture
def dialog(qt_app, tmp_path):
    manager = make_manager(tmp_path)
    widget = ProductTestProjectConfigDialog(manager=manager)
    widget._show_project(make_project(tmp_path, condition_count=2), None)
    yield widget
    widget._dirty = False
    widget.close()
    widget.deleteLater()
    qt_app.processEvents()


def test_roundtrip_and_removed_controls(dialog):
    project = dialog.collect_project()
    table = dialog.condition_editor.table
    assert table.rowCount() == 2
    assert "分段分析" not in [table.horizontalHeaderItem(i).text() for i in range(table.columnCount())]
    assert all("segmented_analysis" not in c for c in project["conditions"])
    assert dialog.station_editor.table.rowCount() == 2
    assert not hasattr(dialog, "copy_conditions_btn")
    assert not hasattr(dialog, "wav_only_radio")
    assert dialog._save_project(close_dialog=False)
    assert dialog.manager.load_project(dialog.current_file)[1] == project


def test_new_project_explains_incompatible_defaults_without_schema_details(dialog, caplog):
    from pathlib import Path
    from base.load_config import LoadUiConfig

    defaults = dialog.collect_project()
    defaults["conditions"][0]["segmented_analysis"] = {"mode": "none"}
    path = Path(dialog.manager.defaults_path)
    assert LoadUiConfig.save_data_to_json(defaults, str(path))
    before = path.read_bytes()
    dialog.new_project_btn.click()
    assert dialog.status_label.text() == "默认配置与当前版本不兼容，已使用基础配置。请重新配置并点击“设为默认”。"
    assert "segmented_analysis" in caplog.text
    assert dialog.station_editor.count.value() == 1
    assert path.read_bytes() == before


def test_default_button_captures_unsaved_edits_without_switching_product(dialog, monkeypatch, tmp_path, qt_app):
    assert dialog._save_project(close_dialog=False)
    active = dialog.current_file
    original = dialog.collect_project()
    committed = []
    dialog.projects_changed.connect(lambda: committed.append(True))
    dialog.project_data["stations"][0]["station_name"] = "默认工位"
    dialog._set_dirty()
    notices = []
    monkeypatch.setattr(QMessageBox, "information", lambda parent, title, text: notices.append(text))
    previous_status = dialog.status_label.text()
    dialog.set_default_btn.click()
    assert notices == ["已设为默认。"]
    assert dialog.status_label.text() == previous_status
    assert dialog._dirty and dialog.current_file == active
    assert dialog.manager.load_project(active)[1] == original
    assert dialog.manager.load_registry()["active_file"] == active

    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)
    assert dialog.close()
    ok, other = dialog.manager.save_project(None, make_project(tmp_path, project_name="电机B"))
    assert ok and dialog.manager.set_active_product(other)[0]
    reopened = ProductTestProjectConfigDialog(make_manager(tmp_path))
    try:
        reopened.resize(reopened.minimumSize())
        reopened.show()
        qt_app.processEvents()
        assert reopened.current_file == other
        reopened.projects_changed.connect(lambda: committed.append(True))
        reopened.new_project_btn.click()
        qt_app.processEvents()
        assert reopened.current_file is None and reopened.project_name_input.text() == ""
        assert reopened.project_name_input.hasFocus()
        assert reopened.project_data["stations"][0]["station_name"] == "默认工位"
        assert reopened.manager.load_registry()["active_file"] == other and committed == []
        assert reopened.set_default_btn.isVisibleTo(reopened)
        assert reopened.rect().contains(reopened.set_default_btn.geometry())
        assert reopened.set_default_btn.geometry().right() < reopened.cancel_btn.geometry().left()
    finally:
        reopened.close()
        reopened.deleteLater()


@pytest.mark.parametrize("already_saved", [False, True])
def test_set_default_failure_shows_reason_and_preserves_defaults(dialog, monkeypatch, already_saved):
    original_root = dialog.result_root_input.text()
    if already_saved:
        monkeypatch.setattr(QMessageBox, "information", lambda *_: QMessageBox.Ok)
        dialog.set_default_btn.click()

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, reason: warnings.append(reason))
    dialog.result_root_input.clear()
    dialog.set_default_btn.click()
    assert warnings == ["请选择保存目录。"]
    assert dialog.status_label.text() == ""

    dialog.new_project_btn.click()
    assert dialog.result_root_input.text() == (original_root if already_saved else "")


def test_recording_only_queue_is_selectable_and_shows_recording_summary(dialog):
    from base.load_config import LoadUiConfig
    info = dialog.manager.load_queue_catalog()["测试队列A"]
    info["data"][0]["seq1"]["analysis_list"] = {"display_sequence": [], "auto_analysis": True}
    assert LoadUiConfig.save_data_to_json(info["data"], info["path"])
    project = dialog.collect_project()
    project["conditions"][0]["test_queue"] = ""
    dialog._show_project(project, None)
    table = dialog.condition_editor.table
    combo = table.cellWidget(0, 4).findChild(QComboBox)
    index = combo.findData("测试队列A")
    assert index > 0
    combo.setCurrentIndex(index)
    assert "不可用" not in combo.currentText()
    assert table.item(0, 6).text() == "仅录音"
    assert dialog._save_project(close_dialog=False)


def test_legacy_binding_upgrades_only_on_explicit_channel_selection(dialog):
    device = {"name": "USB Mic", "hostapi": 1, "hostapi_name": "WASAPI", "max_input_channels": 8, "explicit_input_selection": True}
    dialog.manager.input_device_provider = lambda: device
    project = dialog.collect_project()
    legacy = "sounddevice:1:USB Mic"
    for station in project["stations"]:
        for channel in station["channels"]:
            channel["hardware_channel"]["device_ref"] = legacy
    dialog._show_project(project, None)
    assert dialog._save_project(close_dialog=False)
    def saved_refs():
        saved = dialog.manager.load_project(dialog.current_file)[1]
        return [c["hardware_channel"]["device_ref"] for s in saved["stations"] for c in s["channels"]]

    assert saved_refs() == [legacy] * 4
    combo = dialog.station_editor.table.cellWidget(0, 3).findChild(QComboBox)
    assert combo.currentText() == "USB Mic / 输入通道 1"
    combo.setCurrentIndex(1)
    combo.activated[int].emit(1)
    assert dialog._save_project(close_dialog=False)
    assert saved_refs() == ["sounddevice-api:WASAPI:USB Mic", legacy, legacy, legacy]

    device["hostapi"] = 2
    dialog.refresh_hardware_state()
    table = dialog.station_editor.table
    assert table.cellWidget(0, 3).findChild(QComboBox).currentText() == "USB Mic / 输入通道 1"
    assert table.cellWidget(1, 3).findChild(QComboBox).currentText() == "USB Mic / 输入通道 2"


def test_eight_old_mappings_open_without_reselection_or_rewrite(dialog, tmp_path):
    project = make_project(tmp_path, station_count=4)
    dialog.manager.input_device_provider = lambda: {
        "name": "USB Mic", "hostapi": 5, "hostapi_name": "MME",
        "explicit_input_selection": True, "max_input_channels": 8,
    }
    for station_index, station in enumerate(project["stations"]):
        for index, channel in enumerate(station["channels"]):
            channel["hardware_channel"] = {"device_ref": "sounddevice:0:USB Mic",
                                           "physical_channel_index": 2 * station_index + index}
    dialog._show_project(project, None)
    editor = dialog.station_editor
    for station_index in range(4):
        editor.tabs.setCurrentIndex(station_index)
        assert not editor.hardware_hint.isVisibleTo(editor)
        for row in range(2):
            combo = editor.table.cellWidget(row, 3).findChild(QComboBox)
            assert combo.currentText() == f"USB Mic / 输入通道 {2 * station_index + row + 1}"
    assert dialog.collect_project() == project and not dialog._dirty
    assert dialog._save_project(close_dialog=False)
    assert dialog.manager.load_project(dialog.current_file)[1] == project


def test_station_switch_does_not_change_shared_conditions(dialog):
    before = copy.deepcopy(dialog.project_data["conditions"])
    dialog.station_editor.tabs.setCurrentIndex(1)
    assert dialog.project_data["conditions"] == before
    hw = dialog.station_editor.table.cellWidget(0, 3).findChild(QComboBox).currentData()
    assert hw["physical_channel_index"] == 4


def test_unavailable_hardware_shows_readable_label_without_changing_binding(dialog):
    project = dialog.collect_project()
    identity = "3084191f3e2608c54efd079cb10b4c0f"
    for channel in project["stations"][0]["channels"]:
        channel["hardware_channel"]["device_ref"] = f"vkinging:{identity}"
    dialog.manager.input_device_provider = lambda: {"name": "电脑麦克风", "hostapi": 0, "hostapi_name": "MME", "max_input_channels": 2}
    dialog._show_project(project, None)
    editor = dialog.station_editor
    combo = editor.table.cellWidget(0, 3).findChild(QComboBox)
    assert combo.currentText() == "设备名称未保存 / 输入通道 1（未选用）"
    assert combo.itemText(1) == "电脑麦克风 / 输入通道 1"
    assert identity not in combo.toolTip()
    assert "未核实" not in combo.currentText()
    assert not editor.hardware_hint.isHidden()
    assert editor.hardware_hint.text() == "CH1、CH2 绑定了其他设备。请在下表的“硬件通道”列重新选择输入。"
    assert combo.toolTip() == combo.currentText()
    assert dialog.collect_project() == project
    assert not dialog._dirty


def test_reselecting_available_channels_clears_hint_and_only_changes_selected_bindings(dialog):
    dialog.manager.input_device_provider = lambda: {"name": "电脑麦克风", "hostapi": 0, "hostapi_name": "MME", "max_input_channels": 2}
    original = dialog.collect_project()
    dialog._show_project(original, None)
    editor = dialog.station_editor
    for row in range(2):
        combo = editor.table.cellWidget(row, 3).findChild(QComboBox)
        combo.setCurrentIndex(row + 1)
        combo.activated[int].emit(combo.currentIndex())
        assert combo.currentData() == {
            "device_ref": "sounddevice-api:MME:电脑麦克风", "physical_channel_index": row, "device_name": "电脑麦克风",
        }
        assert combo.toolTip() == combo.currentText()
        if row == 0:
            assert not editor.hardware_hint.isHidden()
            assert editor.hardware_hint.text().startswith("CH2 绑定了其他设备。")
            assert dialog.collect_project()["stations"][0]["channels"][1] == original["stations"][0]["channels"][1]
    assert editor.hardware_hint.isHidden()
    assert dialog._dirty
    assert dialog.collect_project()["stations"][1] == original["stations"][1]
    editor.tabs.setCurrentIndex(1)
    assert not editor.hardware_hint.isHidden()


def test_matching_device_and_new_unbound_channel_have_no_unavailable_hint(dialog):
    dialog.manager.input_device_provider = lambda: {
        "backend": "vkinging", "machine_id": "TEST", "name": "VK 采集卡", "physical_channels": [0, 1],
    }
    dialog._show_project(dialog.collect_project(), None)
    editor = dialog.station_editor
    combo = editor.table.cellWidget(0, 3).findChild(QComboBox)
    assert combo.currentText() == "VK 采集卡 / 输入通道 1"
    assert editor.hardware_hint.isHidden()
    dialog._show_project(dialog.manager.default_project(), None)
    combo = editor.table.cellWidget(0, 3).findChild(QComboBox)
    assert combo.currentText() == "请选择硬件通道"
    assert editor.hardware_hint.isHidden()


@pytest.mark.parametrize("reference", ["vkinging:original", "sounddevice:0:原来的麦克风", "other:original"])
def test_unavailable_binding_uses_saved_device_name_not_current_device(dialog, reference):
    project = dialog.collect_project()
    channel = project["stations"][0]["channels"][0]
    channel["hardware_channel"] = {"device_ref": reference, "physical_channel_index": 0, "device_name": "原来的设备 A"}
    dialog.manager.input_device_provider = lambda: {"name": "当前设备 B", "hostapi": 0, "hostapi_name": "MME", "max_input_channels": 2}
    dialog._show_project(project, None)
    combo = dialog.station_editor.table.cellWidget(0, 3).findChild(QComboBox)
    assert combo.currentText() == "原来的设备 A / 输入通道 1（未选用）"
    assert combo.itemText(1) == "当前设备 B / 输入通道 1"
    assert combo.currentData() == channel["hardware_channel"]
    assert dialog.collect_project() == project


def test_saved_device_name_does_not_participate_in_matching(dialog):
    project = dialog.collect_project()
    project["stations"][0]["channels"][0]["hardware_channel"]["device_name"] = "原设备名称"
    dialog.manager.input_device_provider = lambda: {
        "backend": "vkinging", "machine_id": "TEST", "name": "现在的设备名称", "physical_channels": [0, 1],
    }
    dialog._show_project(project, None)
    combo = dialog.station_editor.table.cellWidget(0, 3).findChild(QComboBox)
    assert combo.currentText() == "现在的设备名称 / 输入通道 1"
    assert combo.currentIndex() == 1
    assert dialog.collect_project() == project
    assert not dialog._dirty


def test_newly_selected_device_name_survives_save_and_offline_reopen(dialog):
    dialog.manager.input_device_provider = lambda: {"name": "USB 采集设备 A", "hostapi": 0, "hostapi_name": "MME", "max_input_channels": 2}
    dialog._show_project(dialog.collect_project(), None)
    combo = dialog.station_editor.table.cellWidget(0, 3).findChild(QComboBox)
    combo.setCurrentIndex(1)
    combo.activated[int].emit(combo.currentIndex())
    assert dialog._save_project(close_dialog=False)
    code, saved = dialog.manager.load_project(dialog.current_file)
    assert saved["stations"][0]["channels"][0]["hardware_channel"]["device_name"] == "USB 采集设备 A"
    dialog.manager.input_device_provider = None
    dialog._show_project(saved, dialog.current_file)
    combo = dialog.station_editor.table.cellWidget(0, 3).findChild(QComboBox)
    assert combo.currentText() == "USB 采集设备 A / 输入通道 1（未选择输入设备）"


def test_hardware_state_refresh_preserves_unsaved_edits_and_binding(dialog):
    from base.recording_device_state import RecordingDeviceState

    ready = RecordingDeviceState("vkinging:TEST", "生产线设备 A", "ready", (0, 1, 4, 5))
    current = [ready]
    dialog.manager.input_state_provider = lambda: current[0]
    project = dialog.collect_project()
    for station in project["stations"]:
        for channel in station["channels"]:
            channel["hardware_channel"]["device_name"] = "生产线设备 A"
    dialog._show_project(project, None)
    editor = dialog.station_editor
    editor.tabs.setCurrentIndex(1)
    name = editor.table.cellWidget(0, 1).findChild(QLineEdit)
    name.setText("正在编辑的通道")
    name.textEdited.emit(name.text())
    name.setSelection(2, 3)
    dialog.project_name_input.setText("未保存的项目名")
    original = dialog.collect_project()
    combo = editor.table.cellWidget(0, 3).findChild(QComboBox)
    for state, label, count in [
        (RecordingDeviceState("vkinging:TEST", "生产线设备 A", "unavailable"), "设备不可用", 2),
        (RecordingDeviceState("vkinging:TEST", "生产线设备 A", "preparing"), "正在准备", 2),
        (RecordingDeviceState("sounddevice-api:MME:B", "设备 B", "ready", (0, 1)), "未选用", 4),
        (RecordingDeviceState(), "未选择输入设备", 2),
        (RecordingDeviceState("vkinging:TEST", "生产线设备 A", "ready", (0, 1)), "通道未勾选或不可用", 4),
    ]:
        current[0] = state
        dialog.refresh_hardware_state()
        assert f"（{label}）" in combo.currentText()
        if state.status != "ready":
            assert "重新选择输入" not in editor.hardware_hint.text()
        elif label == "通道未勾选或不可用":
            assert "绑定的输入通道当前不可用" in editor.hardware_hint.text()
        assert not combo.model().item(combo.currentIndex()).isEnabled()
        assert combo.count() == count
        assert dialog.collect_project() == original
        assert editor.tabs.currentIndex() == 1
        assert editor.table.cellWidget(0, 1).findChild(QLineEdit) is name
        assert name.selectedText() == "编辑的"
        assert dialog._dirty
    current[0] = ready
    dialog.refresh_hardware_state()
    assert combo.currentText() == "生产线设备 A / 输入通道 5"
    assert editor.hardware_hint.isHidden()
    assert dialog.collect_project() == original


def test_name_edit_keeps_id(dialog):
    channel = dialog.project_data["stations"][0]["channels"][0]
    key = channel["channel_id"]
    edit = dialog.station_editor.table.cellWidget(0, 1).findChild(QLineEdit)
    edit.setText("麦克风")
    edit.textEdited.emit("麦克风")
    assert channel["channel_id"] == key and channel["channel_name"] == "麦克风"


def test_remove_station_cleans_applicability_not_conditions(dialog, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    dialog.station_editor.count.setValue(1)
    assert len(dialog.project_data["stations"]) == 1
    assert len(dialog.project_data["conditions"]) == 2
    assert all(len(c["applicable_station_ids"]) == 1 for c in dialog.project_data["conditions"])


def test_cancel_station_reduction_preserves_draft(dialog, monkeypatch):
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.No)
    before = dialog.collect_project()
    dialog.station_editor.count.setValue(1)
    assert dialog.collect_project() == before


def test_channel_delete_confirms_and_revalidates(dialog, monkeypatch):
    monkeypatch.setattr("ui.product_test.station_editor.ConfirmationMessageBox.exec_", lambda self: QMessageBox.Yes)
    dialog.station_editor.table.cellWidget(0, 5).findChild(QToolButton).click()
    assert dialog.project_data["stations"][0]["channels"][0]["signal_type"] == "acceleration"
    assert not dialog.manager.validate_project(dialog.collect_project())["can_save"]


@pytest.mark.parametrize("count,row", [(3, 2), (3, 0)])
def test_channel_removal_prompt_explains_actual_impact_and_cancel_preserves_data(dialog, monkeypatch, count, row):
    from base.product_test.config_model import new_channel
    station = dialog.project_data["stations"][0]
    station["channels"] = [new_channel(i + 1) for i in range(count)]
    dialog.station_editor._show_station(0)
    before = dialog.collect_project()
    observed = []

    def cancel(prompt):
        observed.append((prompt.text(), prompt.informativeText()))
        assert prompt.button(QMessageBox.Yes).text() == "移除通道"
        assert prompt.button(QMessageBox.No).text() == "取消"
        assert prompt.defaultButton() == prompt.button(QMessageBox.No)
        assert prompt.escapeButton() == prompt.button(QMessageBox.No)
        return QMessageBox.No

    monkeypatch.setattr("ui.product_test.station_editor.ConfirmationMessageBox.exec_", cancel)
    dialog.station_editor._remove(row)
    assert dialog.collect_project() == before
    title, impact = observed[0]
    assert "工位1" in title and f"CH{row + 1}" in title
    assert "请检查测试队列的通道选择" in impact
    if row == count - 1:
        assert "前移" not in impact
    else:
        assert "前移一位" in impact


def test_new_station_has_unassigned_row_and_cannot_remove_last(dialog, monkeypatch):
    dialog._show_project(dialog.manager.default_project(), None)
    editor = dialog.station_editor
    assert editor.table.rowCount() == 1
    first = copy.deepcopy(dialog.project_data["stations"][0]["channels"][0])
    assert first["channel_name"] == "CH1" and first["signal_type"] == ""
    assert first["hardware_channel"]["device_ref"] == ""
    assert editor.table.cellWidget(0, 2).findChild(QComboBox).currentText() == "请选择信号类型"
    assert not editor.table.cellWidget(0, 5).findChild(QToolButton).isEnabled()
    monkeypatch.setattr("ui.product_test.station_editor.ConfirmationMessageBox.exec_",
                        lambda self: pytest.fail("最后一行不应弹出删除确认"))
    editor._remove(0)
    assert dialog.project_data["stations"][0]["channels"] == [first]
    editor.count.setValue(2)
    second = dialog.project_data["stations"][1]["channels"]
    assert len(second) == 1 and second[0]["signal_type"] == ""
    assert second[0]["channel_id"] != first["channel_id"]


def test_mapping_grows_to_four_rows_then_scrolls_and_shrinks(dialog, monkeypatch, qt_app):
    dialog._show_project(dialog.manager.default_project(), None)
    dialog.show()
    editor = dialog.station_editor
    heights = []
    for count in range(1, 6):
        qt_app.processEvents()
        heights.append(editor.table.height())
        if count < 5:
            editor.add_button.click()
    assert heights[0] < heights[1] < heights[2] < heights[3] == heights[4]
    assert editor.table.verticalScrollBar().maximum() > 0
    monkeypatch.setattr("ui.product_test.station_editor.ConfirmationMessageBox.exec_", lambda self: QMessageBox.Yes)
    for _ in range(4):
        editor.table.cellWidget(1, 5).findChild(QToolButton).click()
    assert editor.table.rowCount() == 1 and editor.table.height() == heights[0]
    assert not editor.table.cellWidget(0, 5).findChild(QToolButton).isEnabled()


def test_placeholder_requires_type_and_hardware_before_product_save(dialog, monkeypatch, tmp_path):
    project = dialog.manager.default_project()
    project["project_name"] = "默认通道"
    project["result_root_directory"] = str(tmp_path / "results")
    project["conditions"][0]["test_queue"] = "测试队列A"
    dialog._show_project(project, None)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    assert not dialog._save_project(close_dialog=False)
    assert "请选择信号类型" in warnings[-1] and "请选择硬件通道" in warnings[-1]
    signal = dialog.station_editor.table.cellWidget(0, 2).findChild(QComboBox)
    signal.setCurrentIndex(signal.findData("sound_pressure"))
    assert not dialog._save_project(close_dialog=False)
    assert "请选择硬件通道" in warnings[-1]
    hardware = dialog.station_editor.table.cellWidget(0, 3).findChild(QComboBox)
    hardware.addItem("测试设备 / CH1", {"device_ref": "vkinging:TEST", "physical_channel_index": 0})
    hardware.setCurrentIndex(hardware.count() - 1)
    hardware.activated[int].emit(hardware.currentIndex())
    assert dialog._save_project(close_dialog=False)
    assert dialog.manager.load_project(dialog.current_file)[1] == dialog.collect_project()


def test_station_picker_updates_only_its_condition(dialog):
    picker = dialog.condition_editor.table.cellWidget(0, 2).findChild(QComboBox)
    picker.station_actions[1].setChecked(False)
    assert len(dialog.project_data["conditions"][0]["applicable_station_ids"]) == 1
    assert len(dialog.project_data["conditions"][1]["applicable_station_ids"]) == 2


def test_station_picker_keeps_width_and_full_station_name(dialog):
    name = "总装线 & 返修线联合测试工位（加速度与声压同步采集）"
    project = dialog.collect_project()
    project["stations"][0]["station_name"] = name
    dialog._show_project(project, None)
    picker = dialog.condition_editor.table.cellWidget(0, 2).findChild(QComboBox)
    picker.setFixedWidth(160)
    picker.menu.setAttribute(Qt.WA_DontShowOnScreen)
    picker.showPopup()
    try:
        checkbox = picker.station_actions[0].defaultWidget()
        assert picker.menu.width() == picker.width()
        assert checkbox.text().endswith("…")
        assert checkbox.toolTip() == checkbox.accessibleName() == name
        assert picker.station_actions[0].text() == name
    finally:
        picker.menu.hide()


def test_station_picker_checkbox_click_updates_selection_and_label(dialog):
    picker = dialog.condition_editor.table.cellWidget(0, 2).findChild(QComboBox)
    picker.menu.setAttribute(Qt.WA_DontShowOnScreen)
    picker.showPopup()
    try:
        checkbox = picker.station_actions[1].defaultWidget()
        assert checkbox.isChecked()
        QTest.mouseClick(checkbox, Qt.LeftButton)
        assert not checkbox.isChecked()
        assert picker.currentText() == "工位1"
        assert len(dialog.project_data["conditions"][0]["applicable_station_ids"]) == 1
        QTest.mouseClick(checkbox, Qt.LeftButton)
        assert checkbox.isChecked()
        assert picker.currentText() == "工位1、工位2"
        assert len(dialog.project_data["conditions"][0]["applicable_station_ids"]) == 2
    finally:
        picker.menu.hide()


def test_station_picker_select_all_tracks_partial_selection_and_saves(dialog, tmp_path):
    project = make_project(tmp_path, station_count=4, condition_count=2)
    ids = [station["station_id"] for station in project["stations"]]
    project["conditions"][0]["applicable_station_ids"] = ids[:1]
    dialog._show_project(project, None)
    picker = dialog.condition_editor.table.cellWidget(0, 2).findChild(QComboBox)
    updates = []
    picker.changed.connect(lambda: updates.append(list(picker.condition["applicable_station_ids"])))
    picker.menu.setAttribute(Qt.WA_DontShowOnScreen)
    picker.showPopup()
    try:
        select_all = picker.select_all
        assert select_all.text() == "全选工位"
        assert select_all.checkState() == Qt.PartiallyChecked
        for expected_ids, state in [(ids, Qt.Checked), ([], Qt.Unchecked), (ids, Qt.Checked)]:
            QTest.mouseClick(select_all, Qt.LeftButton, pos=QPoint(12, select_all.height() // 2))
            assert select_all.checkState() == state
            assert picker.menu.isVisible()
            assert [a.data() for a in picker.station_actions if a.defaultWidget().isChecked()] == expected_ids
        assert updates == [ids, [], ids]
        assert picker.currentText() == "已选 4 个工位"
        last = picker.station_actions[-1].defaultWidget()
        QTest.mouseClick(last, Qt.LeftButton, pos=QPoint(12, last.height() // 2))
        assert select_all.checkState() == Qt.PartiallyChecked
    finally:
        picker.menu.hide()
    assert dialog._save_project(close_dialog=False)
    conditions = dialog.manager.load_project(dialog.current_file)[1]["conditions"]
    assert [condition["applicable_station_ids"] for condition in conditions] == [ids[:-1], ids]


def test_invalid_save_keeps_draft(dialog, monkeypatch):
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: None)
    dialog.project_name_input.setText("")
    before = dialog.collect_project()
    assert not dialog._save_project(close_dialog=False)
    assert dialog.collect_project() == before


def test_new_condition_has_stable_identity(dialog):
    dialog.condition_editor._add()
    condition = dialog.project_data["conditions"][-1]
    assert condition["condition_id"]
    assert condition["applicable_station_ids"] == []
    dialog.condition_editor.table.item(2, 0).setCheckState(Qt.Checked)
    dialog.condition_editor._remove()
    assert len(dialog.project_data["conditions"]) == 2


def test_queue_callback_receives_unsaved_project_draft(dialog):
    seen = []
    dialog.contextual_queue_editor_callback = lambda path, provider: seen.extend(provider())
    dialog.project_name_input.setText("草稿")
    dialog._edit_queue("测试队列A")
    assert seen[0].data["project_name"] == "草稿"
    assert not dialog.current_file


def test_many_stations_scroll_without_wrapping(dialog):
    dialog.station_editor.count.setValue(16)
    dialog.resize(1100, 820)
    dialog.show()
    assert dialog.station_editor.tabs.count() == 16
    assert dialog.station_editor.scroll.horizontalScrollBarPolicy() != Qt.ScrollBarAlwaysOff


def test_saved_project_modal_shows_no_retired_station_buttons(qt_app, tmp_path):
    manager = make_manager(tmp_path)
    prepare_project(manager, tmp_path)
    outer_loop = QEventLoop()
    observed = []

    def open_dialog():
        widget = ProductTestProjectConfigDialog(manager)
        widget.setAttribute(Qt.WA_DontShowOnScreen)

        def inspect():
            tabs = widget.station_editor.tabs
            observed.extend(button.text() for button in tabs.findChildren(QPushButton)
                            if button.isVisible())
            widget.reject()

        QTimer.singleShot(0, inspect)
        widget.exec_()
        widget.deleteLater()
        outer_loop.quit()

    QTimer.singleShot(0, open_dialog)
    outer_loop.exec_()
    assert observed == ["工位1", "工位2"]


def prepare_project(manager, tmp_path):
    project = make_project(tmp_path)
    saved, filename = manager.save_project(None, project)
    assert saved, filename
    return project


def project_data(tmp_path):
    return make_project(tmp_path)


def make_queue_config():
    return [{"seq1": {"analysis_channel_basis": "wav", "acq": {"mode": "RECORD_ONLY",
        "detail": {"total_time": 3, "sample_rate": 44100}}, "analysis_list": {
        "display_sequence": ["声压级"], "auto_analysis": True,
        "声压级": {"type": "SPL", "analysis_channel": 0, "analysis_channels": [0]}}}}]


def test_channel_ranges_are_per_mapping_and_hidden_for_soundcard(dialog, qt_app):
    from consts.vkinging_consts import VE_RANGE_LABELS

    dialog.manager.input_device_provider = lambda: {
        "backend": "vkinging", "machine_id": "TEST", "name": "VK", "physical_channels": list(range(8)),
    }
    dialog._show_project(dialog.collect_project(), None)
    editor = dialog.station_editor
    table = editor.table
    assert not table.isColumnHidden(4)
    for row, index in enumerate((2, 4)):
        combo = table.cellWidget(row, 4).findChild(QComboBox)
        assert combo.isEnabled() and combo.currentData() == 0
        assert [combo.itemText(i) for i in range(7)] == list(VE_RANGE_LABELS)
        combo.setCurrentIndex(index)
    assert dialog._save_project(close_dialog=False)
    saved = dialog.manager.load_project(dialog.current_file)[1]
    assert [c["ve_range_index"] for c in saved["stations"][0]["channels"]] == [2, 4]
    dialog._show_project(saved, dialog.current_file)
    assert table.cellWidget(1, 4).findChild(QComboBox).currentData() == 4
    dialog.manager.input_device_provider = lambda: {
        "name": "USB", "hostapi_name": "MME", "max_input_channels": 2,
    }
    editor.refresh_hardware_state()
    assert table.isColumnHidden(4)
    assert dialog.collect_project() == saved
    hardware = table.cellWidget(1, 3).findChild(QComboBox)
    hardware.setCurrentIndex(1)
    hardware.activated[int].emit(1)
    assert "ve_range_index" not in dialog.collect_project()["stations"][0]["channels"][1]


@pytest.mark.parametrize("ref", ["vkinging:TEST", "sounddevice-api:MME:USB"])
def test_hardware_choices_follow_occupancy_across_rows_and_stations(dialog, ref):
    device = {"backend": "vkinging", "machine_id": "TEST", "name": "VK"} if ref.startswith(
        "vkinging:") else {"name": "USB", "hostapi_name": "MME"}
    dialog.manager.input_device_provider = lambda: dict(device, max_input_channels=8)
    project = dialog.collect_project()
    for station in project["stations"]:
        for channel in station["channels"]:
            channel["hardware_channel"]["device_ref"] = ref
    dialog._show_project(project, None)
    editor = dialog.station_editor

    def hardware(row):
        return editor.table.cellWidget(row, 3).findChild(QComboBox)

    first, second = hardware(0), hardware(1)
    assert first.model().item(1).isEnabled()
    assert not second.model().item(1).isEnabled()
    assert not first.model().item(5).isEnabled()
    assert project["stations"][1]["station_name"] in first.itemText(5)
    assert "CH1" in first.itemText(5)
    editor.tabs.tabTextEdited.emit(0, "左侧")
    assert "左侧" in second.itemText(1)
    QTest.keyClick(first, Qt.Key_Down)
    assert first.currentIndex() == 3  # Skip the second microphone's occupied input.
    assert second.model().item(1).isEnabled()
    assert not second.model().item(3).isEnabled()
    first.setCurrentIndex(0)
    first.activated[int].emit(0)
    assert second.model().item(3).isEnabled()
    editor.tabs.setCurrentIndex(1)
    assert hardware(0).model().item(1).isEnabled()
    assert not hardware(0).model().item(2).isEnabled()


@pytest.mark.parametrize("first_ref, second_ref", [
    ("vkinging:TEST", "vkinging:TEST"),
    ("sounddevice-api:MME:USB", "sounddevice-api:MME:USB"),
    ("sounddevice:0:USB", "sounddevice-api:MME:USB"),
    ("sounddevice:0:USB", "sounddevice:2:USB"),
])
def test_cannot_save_two_microphones_on_one_input(dialog, first_ref, second_ref):
    project = dialog.collect_project()
    first, second = project["stations"][0]["channels"]
    first["hardware_channel"]["device_ref"] = first_ref
    second["signal_type"] = first["signal_type"]
    second["hardware_channel"] = {"device_ref": second_ref, "physical_channel_index": 0}
    saved, message = dialog.manager.save_project(None, project)
    assert not saved
    assert "In1" in message and "CH1" in message and "CH2" in message


def test_duplicate_inputs_rejected_regardless_of_range_or_condition(dialog):
    from base.product_test.config_validation import validate_structure

    project = dialog.collect_project()
    one, two = project["stations"]
    first, second = one["channels"][0], two["channels"][0]
    first["ve_range_index"] = 1
    second.update(hardware_channel=first["hardware_channel"].copy(), ve_range_index=3)
    assert any("In1" in message for message in validate_structure(project))
    second["ve_range_index"] = 1
    for condition, station in zip(project["conditions"], project["stations"]):
        condition["applicable_station_ids"] = [station["station_id"]]
    assert any("In1" in message for message in validate_structure(project))
    second["hardware_channel"]["physical_channel_index"] = 4
    assert not validate_structure(project)
    first["ve_range_index"] = True
    assert any("量程无效" in message for message in validate_structure(project))


def test_save_rejects_mixed_signals_on_shared_vk_input(dialog, monkeypatch):
    from pathlib import Path

    from base.load_config import LoadUiConfig

    assert dialog._save_project(close_dialog=False)
    project = dialog.collect_project()
    one, two = project["stations"]
    two["channels"][0]["hardware_channel"] = one["channels"][1]["hardware_channel"].copy()
    project["conditions"][1]["applicable_station_ids"] = [one["station_id"]]
    path = Path(dialog.manager.program_dir) / dialog.current_file
    assert LoadUiConfig.save_data_to_json(project, str(path))
    assert dialog._load_project(dialog.current_file)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, reason: warnings.append(reason))
    assert not dialog._save_project(close_dialog=False)
    message, = warnings
    assert "In2" in message
    assert f"「{one['station_name']}」CH2" in message
    assert f"「{two['station_name']}」CH1" in message

    project["conditions"][0]["applicable_station_ids"] = [two["station_id"]]
    dialog._show_project(project, dialog.current_file)
    assert not dialog._save_project(close_dialog=False)
    two["channels"][0]["hardware_channel"]["physical_channel_index"] = 4
    dialog._show_project(project, dialog.current_file)
    assert dialog._save_project(close_dialog=False)


@pytest.mark.parametrize("first_ref, second_ref", [
    ("vkinging:TEST", "vkinging:OTHER"),
    ("sounddevice-api:MME:USB", "sounddevice-api:MME:Other"),
])
def test_same_input_number_on_distinct_devices_is_allowed(dialog, first_ref, second_ref):
    project = dialog.collect_project()
    one, two = project["stations"]
    one["channels"][1]["hardware_channel"]["device_ref"] = first_ref
    two["channels"][0]["hardware_channel"] = {"device_ref": second_ref, "physical_channel_index": 1}
    assert dialog.manager.validate_project(project)["can_save"]

def _mixed_queue_project(tmp_path):
    from base.load_config import LoadUiConfig

    path = tmp_path / "queues" / "测试队列A.json"
    analyses = {
        "声压级 1": {"type": "SPL", "analysis_channels": [0]},
        "频谱分析 1": {"type": "Spec", "analysis_channels": [0]},
        "频段能量 1": {"type": "FBA", "analysis_channels": [0]},
        "振动 RMS 1": {"type": "VIBRATION_RMS", "analysis_channels": [1]},
    }
    queue = [{"seq1": {
        "acq": {"name": "录制音频", "mode": "RECORD_ONLY", "detail": {"total_time": 3., "sample_rate": 44100}},
        "analysis_list": {"display_sequence": list(analyses), "auto_analysis": True, **analyses},
    }}]
    assert LoadUiConfig.save_data_to_json(queue, str(path))
    project = make_project(tmp_path, condition_count=2)
    for station in project["stations"]:
        station["channels"] = station["channels"][:1]
    project["stations"][1]["channels"][0]["signal_type"] = "acceleration"
    return project


@pytest.mark.parametrize("save_as", [False, True])
def test_channel_issues_are_grouped_without_changing_save_errors(dialog, tmp_path, monkeypatch, qt_app, save_as):
    from PyQt5.QtWidgets import QInputDialog

    project = _mixed_queue_project(tmp_path)
    dialog._show_project(project, None)
    errors = dialog.manager.validate_project(project)["save_errors"]
    assert len(errors) == 16
    assert dialog.manager.save_project(None, project) == (False, "\n".join(errors))
    prompts = []

    def inspect(box):
        prompts.append(box)
        box.setAttribute(Qt.WA_DontShowOnScreen)
        box.show()
        qt_app.processEvents()
        assert box.windowTitle() == "配置检查"
        assert box.text() == "通道映射与测试队列不匹配"
        assert box.informativeText().splitlines() == [
            "工位2：CH1 是振动通道，声学分析需要麦克风通道。",
            "工位1、工位2：缺少振动通道 CH2。",
            "",
            "请检查通道映射或测试队列配置。",
        ]
        assert not box.detailedText()
        assert box.buttons() == [box.button(QMessageBox.Ok)]
        assert box.button(QMessageBox.Ok).text() == "确定"
        QTest.mouseClick(box.button(QMessageBox.Ok), Qt.LeftButton)
        return box.result()

    monkeypatch.setattr(QMessageBox, "exec_", inspect)
    if save_as:
        monkeypatch.setattr(QInputDialog, "getText", lambda *a, **kw: ("新项目", True))
        dialog._save_project_as()
    else:
        assert not dialog._save_project(close_dialog=False)
    assert len(prompts) == 1
    assert not dialog.manager.load_registry()["configs"]
    assert dialog.collect_project() == project


def test_channel_summary_keeps_station_names_and_distinct_actions():
    from ui.product_test_project_config_dialog import _channel_issue_summary

    assert _channel_issue_summary([
        ("needs_vibration", 1, "左/右"),
        ("needs_vibration", 1, "左/右"),
        ("mixed", 1, None),
        ("missing", 2, "工位A"),
        ("mixed", 3, None),
    ]) == ["左/右：CH1 需要配置为振动通道。", "工位A：缺少通道 CH2。", "CH3 在各工位的信号类型不一致。"]


@pytest.mark.parametrize("count, extra", [(6, []), (1, ["另一个保存错误"])])
def test_channel_prompt_limits_summary_and_reports_more_issues(dialog, monkeypatch, count, extra):
    from ui.product_test_project_config_dialog import _show_save_error

    issues = [("missing", n + 1, "工位1") for n in range(count)]
    errors = [f"工位1 WAV第{n + 1}通道不存在" for n in range(count)] + extra
    prompts = []

    def inspect(box):
        prompts.append(box.informativeText())
        assert not box.detailedText()
        assert box.buttons() == [box.button(QMessageBox.Ok)]
        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, "exec_", inspect)
    _show_save_error(dialog, "保存失败", "\n".join(errors), issues)
    summary, = prompts
    assert summary.count("缺少通道") == min(4, count)
    assert "还有其他问题，请先修正以上配置再保存。" in summary
