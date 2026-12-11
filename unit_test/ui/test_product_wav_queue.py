"""Queue editor integration with station-local WAV channels."""
import copy
import json
from pathlib import Path
import sys

import pytest
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QFileDialog, QMessageBox, QPushButton

from base.sequence_queue_references import QueueReferenceDraft, SequenceQueueReferenceScanner
from ui.operation_sequence import AnalysisModelSelect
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
    assert options["available_channels"] == [0, 1]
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
