"""Queue editor integration with station-local WAV channels."""
import copy
import json
from pathlib import Path
import sys

import pytest
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QComboBox, QDialog, QFileDialog, QMessageBox, QPushButton

from base.sequence_queue_references import QueueReferenceDraft, SequenceQueueReferenceScanner
from base.product_test.config_model import new_channel
from base.test_queue_catalog import load_queue_info
from consts.acoustic_analysis.common_consts import (
    SUPPORTED_ANALYSIS_ITEMS, VIBRATION_RMS_ITEM, VIBRATION_SPEC_ITEM,
)
from ui.operation_sequence import AnalysisModelSelect, VibrationRmsConfigWindow
from ui.ui_analysis_config.common_widgets import MultiChannelSelectorWidget
from unit_test.product_config_fixtures import make_manager, make_project


@pytest.fixture
def editor(ui_qapp, tmp_path, monkeypatch):
    manager = make_manager(tmp_path)
    project = make_project(tmp_path)
    draft = QueueReferenceDraft(project)
    path = Path(manager.load_queue_catalog()["测试队列A"]["path"])
    scanner = SequenceQueueReferenceScanner(manager.program_dir, manager.registry_path, manager.queue_registry_path)
    monkeypatch.setattr(QMessageBox, "information", lambda *_: QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_: QMessageBox.Ok)
    widget = AnalysisModelSelect(str(path), mic_channels=[4, 7], reference_scanner=scanner,
                                 parent_draft_provider=lambda: (draft,))
    yield widget, path, project
    widget._allow_close = True
    widget.close()
    widget.deleteLater()
    ui_qapp.processEvents()


def test_editor_roundtrip_keeps_original_format_and_item_channel(editor):
    widget, path, project = editor
    sequence = widget.select_list.config[0]
    assert sequence.analysis_channel_basis is None
    assert widget.select_list.wav_channels == [0, 1]
    original = copy.deepcopy(sequence.analysis_list["声压级"])
    sequence.detail = {**sequence.detail, "total_time": 6.5}
    widget.confirm_shared_save = lambda *_: True
    assert widget._save_queue_once(str(path), explicit=True) == "saved"
    saved = json.loads(path.read_text(encoding="utf-8"))[0]["seq1"]
    assert "analysis_channel_basis" not in saved
    assert saved["analysis_list"]["声压级"] == original
    assert saved["acq"]["detail"]["total_time"] == 6.5


def test_item_dialog_uses_wav_positions_instead_of_physical_input_numbers(editor, monkeypatch):
    widget, _, _ = editor
    monkeypatch.setattr("ui.operation_sequence.SplConfigWindow", lambda *_, **kwargs: kwargs)
    options = widget.select_list.create_config_dialog(None, None, "声压级", "SPL", 3)
    # The second WAV position carries acceleration on both stations.
    assert options["available_channels"] == [0]
    assert options["allow_multiple_channels"] is True


def test_new_queue_uses_original_format_and_station_local_default_channel(editor):
    widget, _, _ = editor
    widget.using_config_path = None
    widget.select_list.clear_option_list()
    widget.select_list.set_sound_item("录制音频")
    widget.select_list.set_new_analysis_config("声压级 (SPL) ")
    sequence = widget.format_config_data(widget.select_list.config)[0]["seq1"]
    assert "analysis_channel_basis" not in sequence
    item_name = sequence["analysis_list"]["display_sequence"][0]
    assert sequence["analysis_list"][item_name]["analysis_channels"] == [0]


def test_unavailable_wav_channel_keeps_all_eight_choices_visible(ui_qapp):
    selector = MultiChannelSelectorWidget(available_channels=range(7))
    selector.show_wav_selection([7])
    grid = selector.channel_grid
    assert grid.rowCount() == 2
    for channel in range(8):
        row, column = divmod(channel, 4)
        assert grid.itemAtPosition(row, column + 1).widget() is selector.channel_checkboxes[channel]
    selector.channel_checkboxes[0].click()
    selector.channel_checkboxes[7].click()
    assert selector.selected_channels() == [0]


@pytest.mark.parametrize("kind, saved, target", [
    ("SPL", [0], 1), ("SPL", [0, 1], 1), ("SPL", [0, 1], 2), ("VIBRATION_RMS", [0], 1),
])
def test_changed_signal_requires_explicit_channel_reselection(editor, monkeypatch, kind, saved, target):
    widget, path, project = editor
    widget.confirm_shared_save = lambda *_: True
    options = widget.select_list
    name = "声压级" if kind == "SPL" else VIBRATION_RMS_ITEM + "1"
    for station in project["stations"]:
        first, second = station["channels"]
        third = new_channel(3)
        third["hardware_channel"] = second["hardware_channel"].copy()
        third["hardware_channel"]["physical_channel_index"] += 1
        third["signal_type"] = "sound_pressure"
        station["channels"].append(third)
        if kind == "SPL":
            second["signal_type"] = "sound_pressure"
        else:
            first["signal_type"] = "acceleration"
    if kind == "VIBRATION_RMS":
        options.config[0].analysis_list["声压级"].update(analysis_channel=2, analysis_channels=[2])
        options.add_queue_item(VIBRATION_RMS_ITEM)
    item = options.config[0].analysis_list[name]
    item.update(analysis_channel=0, analysis_channels=saved, limit_checked=False)
    widget._persist_current_config_silently()
    before = path.read_bytes()
    assert json.loads(before)[0]["seq1"]["analysis_list"][name]["analysis_channels"] == saved
    for station in project["stations"]:
        for channel in station["channels"][:target]:
            channel["signal_type"] = "acceleration" if kind == "SPL" else "sound_pressure"

    def cancel(dialog):
        selector = dialog.channel_selector
        assert selector.selected_channels() == saved
        grid = selector.channel_grid
        assert grid.rowCount() == 1
        # CH3 is a microphone and only appears in the SPL selector.
        expected = [0, 1, 2] if kind == "SPL" else [0, 1]
        assert sorted(selector.channel_checkboxes) == expected
        for channel in expected:
            box = selector.channel_checkboxes[channel]
            assert grid.itemAtPosition(0, channel + 1).widget() is box
            assert box.text() == f"CH{channel + 1}"
            if channel < target:
                assert box.accessibleName() == f"CH{channel + 1}（不可用）"
                assert "不可用" in box.toolTip()
        assert not dialog.semantic_ok_btn.isEnabled()
        assert not dialog.semantic_default_btn.isEnabled()
        dialog.semantic_ok_btn.click()
        dialog.semantic_cancel_btn.click()
        return dialog.result()

    def repair(dialog):
        dialog.semantic_restore_btn.click()
        selector = dialog.channel_selector
        assert selector.selected_channels() == saved
        assert not dialog.semantic_ok_btn.isEnabled()
        if target not in saved:
            selector.channel_checkboxes[target].click()
        for channel in range(target):
            assert not dialog.semantic_ok_btn.isEnabled()
            selector.channel_checkboxes[channel].click()
        assert selector.selected_channels() == [target]
        assert dialog.semantic_ok_btn.isEnabled()
        dialog.semantic_ok_btn.click()
        return dialog.result()

    dialog_type = "SplConfigWindow" if kind == "SPL" else "VibrationRmsConfigWindow"
    monkeypatch.setattr(f"ui.operation_sequence.{dialog_type}.exec_", cancel)
    options.show_dialog(name)
    assert item["analysis_channels"] == saved and path.read_bytes() == before
    monkeypatch.setattr(f"ui.operation_sequence.{dialog_type}.exec_", repair)
    options.show_dialog(name)
    assert item["analysis_channels"] == [target] and item["analysis_channel"] == target
    assert json.loads(path.read_bytes())[0]["seq1"]["analysis_list"][name]["analysis_channels"] == [target]


def test_mixed_queue_shows_all_items_after_add_edit_and_reopen(editor, ui_qapp, monkeypatch):
    widget, path, project = editor
    widget.confirm_shared_save = lambda *_: True
    widget.show()
    ui_qapp.processEvents()
    for station in project["stations"]:
        station["channels"].append(copy.deepcopy(station["channels"][1]))
    group = widget.analysis_model.item(2)
    assert group.text() == "振动分析"
    assert group.child(0).data(Qt.UserRole) == VIBRATION_RMS_ITEM
    widget.analysis_list.setCurrentIndex(group.child(0).index())
    button = next(b for b in widget.findChildren(QPushButton) if b.toolTip() == "添加分析")
    button.click()
    options = widget.select_list
    key = VIBRATION_RMS_ITEM + "1"
    assert options.config[0].display_sequence == ["声压级", key]
    assert options.config[0].analysis_list[key]["analysis_channels"] == [1]
    assert not options.config[0].analysis_list[key]["limit_checked"]
    assert not any(box.findText("全部分析") >= 0 for box in widget.findChildren(QComboBox))
    assert widget.auto_analysis_box.isVisible()
    assert options.model().rowCount() == 3
    assert not any(options.isRowHidden(i) for i in range(3))

    def edit(dialog):
        assert dialog.channel_selector.available_channels == [1, 2]
        assert dialog.channel_selector.channel_checkboxes[1].text() == "CH2"
        dialog.channel_selector.channel_checkboxes[2].click()
        dialog.analysis_time_range_widget.enabled_checkbox.click()
        dialog.analysis_time_range_widget.start_spin.setValue(0.25)
        dialog.limit_checkbox.click()
        upper, value = dialog.limit_controls["upper_limit"]
        upper.click()
        value.setValue(3.25)
        dialog.semantic_ok_btn.click()
        return dialog.result()

    monkeypatch.setattr(VibrationRmsConfigWindow, "exec_", edit)
    options.show_dialog(key)
    stored = json.loads(path.read_text(encoding="utf-8"))
    assert len(stored) == 1 and list(stored[0]) == ["seq1"]
    items = stored[0]["seq1"]["analysis_list"]
    assert items["display_sequence"] == ["声压级", key]
    assert items[key] == dict(
        type="VIBRATION_RMS", analysis_channel=1, analysis_channels=[1, 2],
        limit_checked=True, lower_limit=None, upper_limit=3.25,
        analysis_time_range_enabled=True, analysis_start_time_sec=0.25, analysis_end_time_sec=0.0,
    )
    options.load_model_config(str(path))
    assert options.config[0].analysis_list[key] == items[key]
    assert options.model().rowCount() == 3
    assert not any(options.isRowHidden(i) for i in range(3))
    options.delete_item(options.model().index(1, 0))
    assert load_queue_info(str(path))["can_auto_judge"]
    options.delete_item(options.model().index(1, 0))
    assert load_queue_info(str(path))["analysis_items"] == []
    assert key not in load_queue_info(str(path))["analysis_list"]


def test_optional_vibration_spec_queue_roundtrip(editor, monkeypatch):
    widget, path, project = editor
    widget.confirm_shared_save = lambda *_: True
    for station in project["stations"]:
        station["channels"].append(copy.deepcopy(station["channels"][1]))
    options = widget.select_list
    assert widget.analysis_model.item(2).child(1).data(Qt.UserRole) == VIBRATION_SPEC_ITEM
    options.add_queue_item(VIBRATION_SPEC_ITEM)
    key = VIBRATION_SPEC_ITEM + "1"

    def edit(dialog):
        assert dialog.channel_selector.available_channels == [1, 2]
        dialog.channel_selector.channel_checkboxes[2].click()
        dialog.custom_limit_checkbox.setChecked(True)
        dialog.bottom_limit_spinbox.setValue(-95)
        dialog.semantic_ok_btn.click()
        return dialog.result()

    monkeypatch.setattr("ui.operation_sequence.SpecConfigWindow.exec_", edit)
    options.show_dialog(key)
    options.load_model_config(str(path))
    item = options.config[0].analysis_list[key]
    assert item["type"] == "VIBRATION_SPEC"
    assert item["analysis_channels"] == [1, 2]
    assert item["bottom_limit"] == -95
    assert not item["limit_checked"]
    assert options.config[0].display_sequence == ["声压级", key]


def test_signal_choices_follow_applicable_stations_and_reject_mismatch(editor, monkeypatch):
    widget, _, project = editor
    first = project["stations"][0]
    first["channels"].reverse()
    options = widget.select_list
    messages = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, message: messages.append(message))
    options.add_queue_item(VIBRATION_RMS_ITEM)
    assert "振动通道" in messages[-1]
    options.add_queue_item("声压级 (SPL) ")
    assert "麦克风通道" in messages[-1]
    assert options.config[0].display_sequence == ["声压级"]
    project["conditions"][0]["applicable_station_ids"] = [first["station_id"]]
    options.add_queue_item(VIBRATION_RMS_ITEM)
    options.add_queue_item("声压级 (SPL) ")
    assert options.config[0].analysis_list[VIBRATION_RMS_ITEM + "1"]["analysis_channels"] == [0]
    assert options.config[0].analysis_list["声压级 (SPL) 1"]["analysis_channels"] == [1]


def test_standalone_queue_filters_against_saved_station_positions(ui_qapp, tmp_path, monkeypatch):
    from ui.operation_sequence import SplConfigWindow

    labels = []

    def inspect(dialog):
        labels.append(dialog.channel_selector.channel_checkboxes[0].text())
        return dialog.Rejected

    monkeypatch.setattr(SplConfigWindow, "exec_", inspect)
    manager = make_manager(tmp_path)
    assert manager.save_project(None, make_project(tmp_path))[0]
    scanner = SequenceQueueReferenceScanner(manager.program_dir, manager.registry_path, manager.queue_registry_path)
    path = manager.load_queue_catalog()["测试队列A"]["path"]
    widget = AnalysisModelSelect(path, mic_channels=[4, 7], reference_scanner=scanner)
    try:
        assert widget._channel_choices("sound_pressure") == [0]
        assert widget._channel_choices("acceleration") == [1]
        widget.select_list.show_dialog("声压级")
        assert labels == ["CH1"]
    finally:
        widget._allow_close = True
        widget.close()


def test_new_queue_uses_clicked_condition_when_several_rows_have_no_queue(ui_qapp, tmp_path):
    from base.product_test.queue_context import queue_signal_channels
    from ui.product_test_project_config_dialog import ProductTestProjectConfigDialog

    manager = make_manager(tmp_path)
    project = make_project(tmp_path, condition_count=2)
    project["stations"][1]["channels"].reverse()
    for station, condition in zip(project["stations"], project["conditions"]):
        condition.update(test_queue="", applicable_station_ids=[station["station_id"]])
    observed = []

    def edit(path, provider):
        observed.append(queue_signal_channels(path, None, provider(), "acceleration"))

    parent = ProductTestProjectConfigDialog(manager=manager, contextual_queue_editor_callback=edit)
    try:
        parent._show_project(project, None)
        for row in (1, 0):
            parent.condition_editor.table.cellWidget(row, 4).findChild(QPushButton).click()
        assert observed == [[0], [1]]
        assert [c["test_queue"] for c in parent.collect_project()["conditions"]] == ["", ""]
    finally:
        parent._dirty = False
        parent.close()


def test_rms_dialog_validates_threshold_and_time_range_and_can_cancel(editor, monkeypatch):
    widget, path, _ = editor
    options = widget.select_list
    options.add_queue_item(VIBRATION_RMS_ITEM)
    before = path.read_bytes()
    warnings = []
    monkeypatch.setattr("ui.ui_analysis_config.vibration_rms_config_dialog.MessageBox.warning",
                        lambda _, title, message: warnings.append(message))

    def reject_invalid(dialog):
        dialog.limit_checkbox.click()
        dialog.semantic_ok_btn.click()
        assert "至少" in warnings.pop()
        for key, bound in (("upper_limit", 1), ("lower_limit", 2)):
            toggle, value = dialog.limit_controls[key]
            toggle.click()
            value.setValue(bound)
        dialog.semantic_ok_btn.click()
        assert "下限" in warnings.pop()
        dialog.limit_checkbox.click()
        dialog.analysis_time_range_widget.enabled_checkbox.click()
        dialog.analysis_time_range_widget.start_spin.setValue(3.5)
        dialog.semantic_ok_btn.click()
        assert "时间范围" in warnings.pop()
        dialog.semantic_cancel_btn.click()
        assert dialog.get_accepted_config() is None
        return dialog.result()

    monkeypatch.setattr(VibrationRmsConfigWindow, "exec_", reject_invalid)
    options.show_dialog(VIBRATION_RMS_ITEM + "1")
    assert before == path.read_bytes()


def test_channel_styles_survive_item_confirmation_queue_save_as_and_wav_view(editor, monkeypatch, tmp_path):
    from ui.sequence.record_analysis_renderers import RecordAnalysisRenderer
    from ui.ui_analysis_config.spl_config_dialog import SplConfigWindow
    from unit_test.ui.test_record_analysis_legend import result
    from unit_test.ui.test_spl_spec_config_dialog import _ConfigManager

    widget, path, project = editor
    target = tmp_path / 'stereo.json'
    for station in project['stations']:
        station['channels'][1]['signal_type'] = 'sound_pressure'
    monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *_, **kw: (str(target), ''))

    def edit(dialog):
        dialog.limit_metric_combo.setCurrentIndex(dialog.limit_metric_combo.findData('overall_spl'))
        dialog.scalar_upper_check.setChecked(True)
        dialog.scalar_upper_spin.setValue(70.)
        dialog.channel_selector.set_selected_channels([0, 1])
        style = dialog.curve_color_widget
        style.set_color(2, '#4338CA')
        combo = style._channel_combos[2]
        combo.setCurrentIndex(combo.findData('dotted'))
        dialog.channel_selector.set_selected_channels([0])
        dialog.channel_selector.set_selected_channels([0, 1])
        assert style._channel_combos[2].currentData() == 'dotted'
        dialog.on_click_ok_btn()
        assert dialog.result() == dialog.Accepted
        return dialog.result()

    monkeypatch.setattr(SplConfigWindow, 'exec_', edit)
    widget.select_list.show_dialog('声压级')
    original = json.loads(path.read_text(encoding='utf-8'))[0]['seq1']['analysis_list']['声压级']
    before_copy = path.read_bytes()
    widget.save_btn_clicked()
    saved = json.loads(target.read_text(encoding='utf-8'))[0]['seq1']['analysis_list']['声压级']
    assert saved == original and path.read_bytes() == before_copy
    assert saved['analysis_channels'] == [0, 1]
    assert saved['display']['channel_curve_styles']['2'] == {'color': '#4338CA', 'line_style': 'dotted'}
    reopened = SplConfigWindow(_ConfigManager({'声压级': saved}), '声压级', [0, 1], allow_multiple_channels=True)
    view = RecordAnalysisRenderer().render(result(kind='SPL', roles=('curve',)), saved, channel_index=1)
    try:
        restored = reopened.get_default_config()['display']['channel_curve_styles']
        assert restored['2'] == saved['display']['channel_curve_styles']['2']
        assert reopened.curve_color_widget._channel_combos[2].currentData() == 'dotted'
        curve, = view.curves
        assert curve.opts['pen'].color().name() == '#4338ca'
        assert curve.opts['pen'].style() == Qt.DotLine
        assert view.legends[0].entries[0][1] == curve.opts['pen']
    finally:
        reopened.close()
        view.dispose()
        view.close()


def test_original_save_as_keeps_selected_channel_without_conversion(editor, monkeypatch, tmp_path):
    widget, path, project = editor
    before = path.read_bytes()
    target = tmp_path / "copy.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_, **kw: (str(target), ""))
    for station in project["stations"]:
        station["channels"][1]["signal_type"] = "sound_pressure"
    item = widget.select_list.config[0].analysis_list["声压级"]
    item["analysis_channel"] = 1
    item["analysis_channels"] = [1]
    widget.save_btn_clicked()
    assert path.read_bytes() == before
    saved = json.loads(target.read_text(encoding="utf-8"))[0]["seq1"]
    assert "analysis_channel_basis" not in saved
    assert saved["analysis_list"]["声压级"]["analysis_channels"] == [1]
    assert saved["analysis_list"]["声压级"]["limit_checked"] is True
    assert all("WAV" not in button.text() for button in widget.findChildren(QPushButton))


@pytest.mark.parametrize("channel", [1, 2])
def test_original_queue_rejects_incompatible_or_missing_station_channel(editor, channel, monkeypatch):
    widget, path, _ = editor
    before = path.read_bytes()
    item = widget.select_list.config[0].analysis_list["声压级"]
    item["analysis_channel"] = channel
    item["analysis_channels"] = [channel]
    widget.confirm_shared_save = lambda *_: True
    monkeypatch.setattr(QMessageBox, "exec_", lambda box: QMessageBox.Ok)
    assert widget._save_queue_once(str(path), explicit=True) == "failed"
    assert path.read_bytes() == before


def test_save_as_same_filename_validates_only_products_using_target_file(editor, tmp_path):
    widget, original, project = editor
    copy_path = tmp_path / "copies" / original.name
    copy_path.parent.mkdir()
    original_bytes = original.read_bytes()
    item = widget.select_list.config[0].analysis_list["声压级"]
    item["analysis_channels"] = [1]

    assert widget._save_queue_once(str(original), explicit=True) == "failed"
    assert widget._save_queue_once(str(copy_path), explicit=True) == "saved"
    assert original.read_bytes() == original_bytes
    registry = json.loads(Path(widget.reference_scanner.queue_registry_path).read_text(encoding="utf-8"))
    copy_alias = f"{original.stem} (2)"
    assert Path(registry[original.stem]) == original
    assert Path(registry[copy_alias]) == copy_path

    project["conditions"][0]["test_queue"] = copy_alias
    assert widget._save_queue_once(str(copy_path), explicit=True) == "failed"
    item["analysis_channels"] = [0]
    assert widget._save_queue_once(str(copy_path), explicit=True) == "saved"


@pytest.mark.parametrize(("kind", "name"), [
    ("SPL", "声压级"), ("FFT", "频谱"), ("FBA", "倍频程"), ("Spec", "时频谱"),
    ("LOUD", "响度"), ("SHRP", "尖锐度"), ("ROUGH", "粗糙度"), ("FLUC", "波动度"),
])
def test_queue_save_checks_current_vibration_mapping(editor, monkeypatch, kind, name):
    widget, path, project = editor
    seq = widget.select_list.config[0]
    seq.analysis_list.clear()
    seq.analysis_list[name] = {"type": kind, "analysis_channels": [0, 1]}
    seq.display_sequence = [name]
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, text: warnings.append(text))
    original = path.read_bytes()
    assert widget._save_queue_once(str(path), explicit=True) == "failed"
    assert name in warnings[-1] and "CH2 是振动通道" in warnings[-1]
    assert "麦克风通道" in warnings[-1]
    if kind == "FFT":
        assert "暂不支持振动频谱" in warnings[-1]
    assert path.read_bytes() == original

    for station in project["stations"]:
        station["channels"][1]["signal_type"] = "sound_pressure"
    assert widget._save_queue_once(str(path), explicit=True) == "saved"
    saved = path.read_bytes()
    project["stations"][0]["channels"][1]["signal_type"] = "acceleration"
    assert widget._save_queue_once(str(path), explicit=True) == "failed"
    assert "CH2 是振动通道" in warnings[-1]
    assert path.read_bytes() == saved

    # A standalone queue has no station mapping to check for CH2.
    project["conditions"].clear()
    seq.analysis_list[name]["analysis_channels"] = [1]
    assert widget._save_queue_once(str(path), explicit=True) == "saved"


@pytest.mark.parametrize("mapped", [False, True, "placeholder"])
def test_queue_save_does_not_require_completed_parent_product(editor, mapped):
    widget, path, project = editor
    project["project_name"] = ""
    project["result_root_directory"] = ""
    if not mapped:
        for station in project["stations"]:
            station["channels"] = []
    elif mapped == "placeholder":
        from base.product_test.config_model import new_channel
        for station in project["stations"]:
            station["channels"] = [new_channel(1)]
    widget.select_list.config[0].detail["total_time"] = 4.0
    assert widget._save_queue_once(str(path), explicit=True) == "saved"
    assert json.loads(path.read_text(encoding="utf-8"))[0]["seq1"]["acq"]["detail"]["total_time"] == 4.0


def test_shared_queue_shows_reason_and_next_step_without_details(ui_qapp, tmp_path, monkeypatch):
    if sys.platform == "win32" and ui_qapp.platformName() == "offscreen":
        pytest.skip("Windows QMessageBox needs QT_QPA_PLATFORM=windows for its show event")
    manager = make_manager(tmp_path)
    for name, count in (("test", 1), ("dfsf", 2)):
        project = make_project(tmp_path, project_name=name, condition_count=2, station_count=4)
        for station in project["stations"]:
            station["channels"] = station["channels"][:count]
            for ch in station["channels"]:
                ch["signal_type"] = "sound_pressure"
        assert manager.save_project(None, project)[0]
    path = Path(manager.load_queue_catalog()["测试队列A"]["path"])
    before = path.read_bytes()
    scanner = SequenceQueueReferenceScanner(manager.program_dir, manager.registry_path, manager.queue_registry_path)
    widget = AnalysisModelSelect(str(path), reference_scanner=scanner)
    seen = []

    def inspect(box):
        box.show()
        ui_qapp.processEvents()
        assert box.text() == "共用此队列的产品「test」有 4 个工位缺少 CH2。"
        assert box.informativeText() == "请将队列「另存为」，再到「产品测试配置」中为需要更改的工况选择新队列。"
        assert [button.text() for button in box.buttons()] == ["返回队列"]
        assert not box.detailedText()
        seen.append(True)
        box.accept()
        return QMessageBox.Ok

    monkeypatch.setattr(QMessageBox, "exec_", inspect)
    try:
        widget.show()
        ui_qapp.processEvents()
        seq = widget.select_list.config[0]
        for item, kind in (("声压级", "SPL"), ("快速傅里叶变换", "FFT"), ("响度", "LOUD")):
            seq.analysis_list[item] = {"type": kind, "analysis_channels": [0, 1]}
        seq.display_sequence = list(seq.analysis_list)
        assert widget._save_queue_once(str(path), explicit=False) == "failed" and not seen
        assert widget._save_queue_once(str(path), explicit=True) == "failed" and seen == [True]
        assert path.read_bytes() == before
    finally:
        widget._allow_close = True
        widget.close()
        widget.deleteLater()
        ui_qapp.processEvents()


def test_placeholder_does_not_hide_established_channel_error(editor):
    from base.product_test.config_model import new_channel
    widget, path, project = editor
    project["stations"][0]["channels"][0] = new_channel(1)
    project["stations"][1]["channels"][0]["signal_type"] = "acceleration"
    before = path.read_bytes()
    assert widget._save_queue_once(str(path), explicit=True) == "failed"
    assert path.read_bytes() == before


def test_autosave_failure_is_silent_but_explicit_save_reports_channel_error(editor, monkeypatch):
    widget, path, project = editor
    project["project_name"] = ""
    project["result_root_directory"] = ""
    before = path.read_bytes()
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]) or QMessageBox.Ok)
    item = widget.select_list.config[0].analysis_list["声压级"]
    item["analysis_channels"] = [1]
    item["analysis_channel"] = 1
    widget._persist_current_config_silently()
    assert not warnings
    assert widget.dirty
    assert path.read_bytes() == before
    assert widget._save_queue_once(str(path), explicit=True) == "failed"
    assert len(warnings) == 1 and "需要声学" in warnings[0]
    assert "project_name" not in warnings[0] and "result_root_directory" not in warnings[0]
    assert path.read_bytes() == before


def test_recording_confirm_with_incomplete_parent_saves_without_product_warning(editor, monkeypatch):
    from ui.acquisition_config_window import RecordConfigWindow
    widget, path, project = editor
    project["project_name"] = ""
    project["result_root_directory"] = ""
    for station in project["stations"]:
        station["channels"] = []
    widget.select_list.mic = {"backend": "sounddevice", "name": "Test input"}
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]) or QMessageBox.Ok)
    real_exec = RecordConfigWindow.exec

    def edit_recording(dialog):
        dialog.setAttribute(Qt.WA_DontShowOnScreen)
        dialog.time_input.setValue(4.0)
        QTimer.singleShot(0, dialog.ok_btn.click)
        try:
            return real_exec(dialog)
        finally:
            dialog.close()
            dialog.deleteLater()

    monkeypatch.setattr(RecordConfigWindow, "exec", edit_recording)
    widget.select_list.show_dialog(widget.select_list.config[0].name)
    assert not warnings
    assert not widget.dirty
    assert json.loads(path.read_text(encoding="utf-8"))[0]["seq1"]["acq"]["detail"]["total_time"] == 4.0


@pytest.mark.parametrize("broken", ["invalid_json", "missing", "invalid_conditions", "invalid_condition"])
@pytest.mark.parametrize("source", ["saved", "draft"])
@pytest.mark.parametrize("channel", [0, 1, 5])
def test_unreadable_product_does_not_bypass_other_product_validation(
        ui_qapp, tmp_path, monkeypatch, broken, source, channel):
    manager = make_manager(tmp_path, queue_specs={"测试队列A": {}, "其他队列": {}})
    project = make_project(tmp_path, project_name="A")
    if source == "saved":
        assert manager.save_project(None, project)[0]
    other = make_project(tmp_path, project_name="B")
    other["conditions"][0]["test_queue"] = "其他队列"
    assert manager.save_project(None, other)[0]
    bad_path = Path(manager.program_dir, "B.json")
    if broken == "missing":
        bad_path.unlink()
    elif broken == "invalid_json":
        bad_path.write_text("{", encoding="utf-8")
    else:
        other["conditions"] = None if broken == "invalid_conditions" else [None]
        bad_path.write_text(json.dumps(other), encoding="utf-8")
    bad_before = bad_path.read_bytes() if bad_path.exists() else None
    path = Path(manager.load_queue_catalog()["测试队列A"]["path"])
    before = path.read_bytes()
    scanner = SequenceQueueReferenceScanner(manager.program_dir, manager.registry_path, manager.queue_registry_path)
    drafts = (QueueReferenceDraft(project),) if source == "draft" else ()
    warnings, confirmations = [], []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]) or QMessageBox.Ok)
    monkeypatch.setattr(QMessageBox, "exec_", lambda box: warnings.append(box.text()) or QMessageBox.Ok)
    widget = AnalysisModelSelect(str(path), reference_scanner=scanner,
                                 parent_draft_provider=(lambda: drafts) if drafts else None)
    widget.confirm_shared_save = lambda _, result: confirmations.append(result) or True
    try:
        sequence = widget.select_list.config[0]
        sequence.detail = {**sequence.detail, "total_time": 4.0}
        item = sequence.analysis_list["声压级"]
        item["analysis_channel"] = channel
        item["analysis_channels"] = [channel]
        result = widget._save_queue_once(str(path), explicit=True)
        if channel == 0:
            assert result == "saved"
            assert not warnings
            assert len(confirmations) == 1 and confirmations[0].issues
            assert json.loads(path.read_text(encoding="utf-8"))[0]["seq1"]["acq"]["detail"]["total_time"] == 4.0
        else:
            assert result == "failed"
            assert not confirmations
            assert any(("需要声学" if channel == 1 else "缺少 CH6") in message for message in warnings)
            assert path.read_bytes() == before
        assert (bad_path.read_bytes() if bad_path.exists() else None) == bad_before
    finally:
        widget._allow_close = True
        widget.close()
        widget.deleteLater()
        ui_qapp.processEvents()


def test_shared_queue_uses_intersection_with_saved_products(editor, tmp_path):
    from base.product_test.queue_context import queue_signal_channels
    from base.product_test.config_model import new_channel

    widget, path, draft = editor
    manager = make_manager(tmp_path)
    saved = make_project(tmp_path, project_name="另一产品")
    for project in (draft, saved):
        for station in project["stations"]:
            third = new_channel(3)
            third.update(signal_type="acceleration", hardware_channel=dict(
                device_ref="vkinging:TEST", physical_channel_index=station["channels"][1]["hardware_channel"]["physical_channel_index"] + 1))
            station["channels"].append(third)
    for station in saved["stations"]:
        station["channels"][1]["signal_type"] = "sound_pressure"
    assert manager.save_project(None, saved)[0]
    scanner = SequenceQueueReferenceScanner(manager.program_dir, manager.registry_path, manager.queue_registry_path)
    assert queue_signal_channels(str(path), scanner, (QueueReferenceDraft(draft),), "acceleration") == [2]


def test_shortening_recording_cannot_save_out_of_range_rms(editor):
    widget, path, _ = editor
    before = path.read_bytes()
    seq = widget.select_list.config[0]
    seq.detail["total_time"] = 2
    seq.analysis_list["RMS"] = dict(type="VIBRATION_RMS", analysis_channels=[1],
                                    analysis_time_range_enabled=True,
                                    analysis_start_time_sec=1., analysis_end_time_sec=3.)
    seq.display_sequence.append("RMS")
    assert widget._save_queue_once(str(path), explicit=False) == "failed"
    assert path.read_bytes() == before


@pytest.mark.parametrize("rows, clicked", [(1, 0), (2, 1)])
def test_first_queue_save_selects_registered_name_only_on_clicked_condition(
        ui_qapp, tmp_path, monkeypatch, rows, clicked):
    from types import SimpleNamespace
    import main_window
    from ui.product_test_project_config_dialog import ProductTestProjectConfigDialog

    manager = make_manager(tmp_path)
    project = make_project(tmp_path, condition_count=rows)
    for condition in project["conditions"]:
        condition["test_queue"] = ""
    scanner = SequenceQueueReferenceScanner(manager.program_dir, manager.registry_path, manager.queue_registry_path)
    target = tmp_path / "queues" / "MixQueue.json"
    host = SimpleNamespace(
        mic=None, mic_channels=[4, 7], _configuration_deletion_error="", _closing=False,
        _configuration_editor_open=True, _configuration_deletion_busy=lambda: False,
        _configuration_deletion_failed=pytest.fail, _on_configuration_deleted=lambda _: None,
        on_workbench_configuration_committed=lambda: None,
        workbench_controller=SimpleNamespace(refresh_recording_state=lambda: None),
    )

    def open_editor(path, **kwargs):
        editor = AnalysisModelSelect(path, reference_scanner=scanner, **kwargs)
        editor.select_list.set_sound_item("录制音频")
        editor.select_list.set_new_analysis_config("声压级 (SPL) ")
        editor._explicit_target_path = lambda: str(target)
        editor.exec = editor.ok_btn_clicked
        return editor

    monkeypatch.setattr(main_window, "AnalysisModelSelect", open_editor)
    monkeypatch.setattr(QMessageBox, "warning", lambda _, title, text: pytest.fail(text))
    parent = ProductTestProjectConfigDialog(
        manager=manager,
        contextual_queue_editor_callback=lambda *args: main_window.MainWindow._open_analysis_model_select(host, *args),
    )
    try:
        parent._show_project(project, None)
        parent.condition_editor.table.cellWidget(clicked, 4).findChild(QPushButton).click()
        assert parent.queue_catalog["默认配置"]["path"] == parent.queue_catalog["MixQueue"]["path"]
        assert [c["test_queue"] for c in parent.collect_project()["conditions"]] == [
            "MixQueue" if i == clicked else "" for i in range(rows)]
        assert parent._dirty
    finally:
        parent._dirty = False
        parent.close()


@pytest.mark.parametrize("item", SUPPORTED_ANALYSIS_ITEMS)
def test_restore_defaults_keeps_wav_channel_labels(editor, monkeypatch, item):
    from types import SimpleNamespace

    widget, _, project = editor
    for station in project["stations"]:
        station["channels"].append(copy.deepcopy(station["channels"][0]))
    monkeypatch.setattr("ui.operation_sequence.AiModelCatalog",
                        lambda *_: SimpleNamespace(list_models=lambda: ()))
    options = widget.select_list
    options.add_queue_item(item)
    name = options.config[0].display_sequence[-1]
    expected = {1: "CH2"} if item in {VIBRATION_RMS_ITEM, VIBRATION_SPEC_ITEM} else {0: "CH1", 2: "CH3"}
    selected = max(expected)
    config = options.config[0].analysis_list[name]
    config["analysis_channel"] = selected
    if config["type"] != "AI":
        config["analysis_channels"] = [selected]
    restored = []

    def inspect(dialog):
        for _ in range(2):
            dialog.semantic_restore_btn.click()
            selector = dialog.channel_selector
            if isinstance(selector, MultiChannelSelectorWidget):
                labels = {index: box.text() for index, box in selector.channel_checkboxes.items()}
            else:
                combo = selector.combo_box
                labels = {combo.itemData(i): combo.itemText(i) for i in range(combo.count())}
            restored.append((labels, selector.current_channel()))
        return dialog.Rejected

    monkeypatch.setattr(QDialog, "exec_", inspect)
    options.show_dialog(name)
    assert restored == [(expected, selected)] * 2


@pytest.mark.parametrize("restore", [False, True])
def test_product_acoustic_labels_keep_wav_indices_and_standalone_inputs(editor, monkeypatch, restore):
    from ui.operation_sequence import SplConfigWindow

    widget, _, project = editor
    for station in project["stations"]:
        station["channels"].append(copy.deepcopy(station["channels"][0]))
    labels = []

    def inspect(dialog):
        if restore:
            dialog.semantic_restore_btn.click()
        boxes = dialog.channel_selector.channel_checkboxes
        labels.append({index: box.text() for index, box in boxes.items()})
        return dialog.Rejected

    monkeypatch.setattr(SplConfigWindow, "exec_", inspect)
    widget.select_list.show_dialog("声压级")
    widget.select_list.channel_provider = None
    widget.select_list.wav_channels = None
    widget.select_list.show_dialog("声压级")
    assert labels == [{0: "CH1", 2: "CH3"}, {4: "In5", 7: "In8"}]


@pytest.mark.parametrize("restore", [False, True])
def test_product_ai_channel_preserves_unavailable_selection(editor, monkeypatch, restore):
    from types import SimpleNamespace
    from ui.operation_sequence import AIConfigWindow

    widget, _, _ = editor
    seq = widget.select_list.config[0]
    seq.analysis_list["AI 1"] = {"type": "AI", "analysis_channel": 1}
    seq.display_sequence.append("AI 1")
    monkeypatch.setattr("ui.operation_sequence.AiModelCatalog",
                        lambda *_: SimpleNamespace(list_models=lambda: ()))
    items = []

    def inspect(dialog):
        if restore:
            dialog.semantic_restore_btn.click()
        combo = dialog.channel_selector.combo_box
        for row in range(combo.count()):
            items.append((combo.itemText(row), combo.itemData(row), combo.model().item(row).isEnabled()))
        assert combo.currentData() == 1
        return dialog.Rejected

    monkeypatch.setattr(AIConfigWindow, "exec_", inspect)
    widget.select_list.show_dialog("AI 1")
    assert items == [("CH1", 0, True), ("CH2（不可用）", 1, False)]
