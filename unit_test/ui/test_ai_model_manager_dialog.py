from dataclasses import replace
from unittest.mock import Mock

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QDialog, QLabel, QInputDialog, QMessageBox, QSplitter

from base.ai.model_catalog import AiModelCatalog, ModelCatalogError, ModelRecord
from ui.ai.model_evaluation_dialog import AiModelEvaluationDialog
from ui.ai.model_manager_dialog import AiModelDetailsDialog, AiModelManagerDialog


def model_record(**changes):
    return replace(ModelRecord(
        model_id="a", model_name="测试模型 A", model_path="models/a.keras",
        config_path="models/a.yml", input_dim="132300 x 1", output_dim=1,
        accuracy=None, update_date="2026-01-01", model_description=None,
        model_file_exists=False, config_file_exists=False,
    ), **changes)


def test_empty_registry_has_no_sample_rows_and_no_model_actions(ui_qapp, tmp_path):
    database = tmp_path / "absent.db"
    dialog = AiModelManagerDialog(AiModelCatalog(database, tmp_path))
    try:
        assert dialog.table.rowCount() == 0
        assert dialog.count_label.text() == "0 个模型"
        assert dialog.error_label.isHidden()
        assert dialog.row_actions == []
        assert not dialog.import_button.isEnabled()  # Read-only registry, no write service.
        assert not database.exists()
        dialog.show_details(-1)
        dialog.show_evaluation(-1)
    finally:
        dialog.close()


def test_row_actions_open_their_model_without_requiring_selection(ui_qapp, monkeypatch):
    records = (model_record(), model_record(model_id="b", model_name="测试模型 B"))
    source = Mock(list_records=Mock(return_value=records))
    dialog = AiModelManagerDialog(source)
    details, evaluations = [], []
    monkeypatch.setattr(AiModelDetailsDialog, "exec", lambda self: details.append(self.record))
    monkeypatch.setattr(AiModelEvaluationDialog, "exec", lambda self: evaluations.append(self.record))
    try:
        assert dialog.count_label.text() == "2 个模型"
        assert dialog.table.item(0, 3).text() == "2026-01-01"
        dialog.table.selectRow(0)
        dialog.row_actions[1][1].click()
        assert details == [records[1]]
        assert dialog.selection_label.text() == "已选：测试模型 B"
        dialog.table.selectRow(0)
        dialog.row_actions[1][0].click()
        assert evaluations == [records[1]]
        dialog.table.clearSelection()
        dialog.row_actions[0][0].click()
        assert evaluations == [records[1], records[0]]
        assert not dialog.row_actions[0][2].isEnabled()  # Read-only registry.
        source.list_records.assert_called_once_with()
    finally:
        dialog.close()


def test_manager_typography_and_column_widths_remain_balanced(ui_qapp):
    dialog = AiModelManagerDialog(Mock(list_records=lambda: (model_record(),)))
    try:
        dialog.show()
        ui_qapp.processEvents()
        title = dialog.findChild(QLabel, "aiModelTitle")
        assert title.font().family() == "Microsoft YaHei UI"
        assert dialog.table.rowHeight(0) == 54
        assert not dialog.findChildren(QSplitter)
        assert [dialog.table.horizontalHeaderItem(i).text() for i in range(dialog.table.columnCount())] == [
            "模型名称", "版本", "输入要求", "导入时间", "操作"
        ]
        assert dialog.table.item(0, 2).text() == "未提供"
        dialog.resize(860, 540)
        ui_qapp.processEvents()
        assert dialog.table.columnWidth(0) >= 100
        last_column_right = dialog.table.columnViewportPosition(4) + dialog.table.columnWidth(4)
        assert last_column_right <= dialog.table.viewport().width()
    finally:
        dialog.close()


def test_query_failure_clears_old_records_and_can_be_reloaded(ui_qapp):
    source = Mock()
    source.list_records.side_effect = [
        (model_record(),), ModelCatalogError("模型目录读取失败"), (),
    ]
    dialog = AiModelManagerDialog(source)
    try:
        dialog.load_records()
        assert dialog.records == ()
        assert dialog.table.rowCount() == 0
        assert dialog.count_label.text() == "读取失败"
        assert not dialog.error_label.isHidden()
        assert dialog.row_actions == []
        dialog.load_records()
        assert dialog.error_label.isHidden()
        assert dialog.count_label.text() == "0 个模型"
    finally:
        dialog.close()


def test_search_keeps_selection_on_visible_record(ui_qapp):
    records = (
        model_record(model_id="ready", model_name="Motor ready", version="2", model_file_exists=True, technical_status="已校验"),
        model_record(model_id="missing", model_name="Motor missing"),
    )
    dialog = AiModelManagerDialog(Mock(list_records=lambda: records))
    try:
        dialog.search_edit.setText("missing")
        assert dialog.table.isRowHidden(0)
        assert dialog.selected_record().model_id == "missing"
        assert dialog.selection_label.text() == "已选：Motor missing"
        dialog.search_edit.setText("not found")
        assert dialog.selected_record() is None
        assert all(dialog.table.isRowHidden(row) for row in range(dialog.table.rowCount()))
        assert not dialog.empty_label.isHidden()
        dialog.search_edit.setText("ready")
        dialog.load_records()
        assert dialog.selected_record().model_id == "ready"
        assert dialog.table.isRowHidden(1)
    finally:
        dialog.close()


def test_minimum_manager_keeps_model_actions_visible(ui_qapp):
    from PyQt5.QtCore import QPoint
    dialog = AiModelManagerDialog(Mock(list_records=lambda: (model_record(model_name="Very long model name " * 8),)))
    try:
        dialog.resize(860, 540)
        dialog.show()
        ui_qapp.processEvents()
        assert [button.text() for button in dialog.row_actions[0]] == ['评估', '详情', '删除']
        for button in dialog.row_actions[0]:
            point = button.mapTo(dialog.table.viewport(), QPoint(0, 0))
            assert dialog.table.viewport().rect().contains(point)
            assert dialog.table.viewport().rect().contains(point + QPoint(button.width() - 1, button.height() - 1))
            assert button.width() >= button.sizeHint().width()
        assert dialog.search_edit.parent() is dialog.import_button.parent() is dialog.refresh_button.parent()
        assert dialog.import_button.x() < dialog.search_edit.x() < dialog.refresh_button.x()
        for row in range(dialog.table.rowCount()):
            for column in range(4):
                assert dialog.table.item(row, column).data(Qt.CheckStateRole) is None
    finally:
        dialog.close()


def test_details_show_customer_fields_without_internal_parameters(ui_qapp):
    record = model_record(model_name="<b>原始名称</b>", accuracy=0.0,
                          model_description="多行备注\n第二行", config_file_exists=True, update_date=None)
    dialog = AiModelDetailsDialog(record)
    try:
        assert dialog.field_labels["模型名称"].text() == record.model_name
        assert dialog.field_labels["模型名称"].textFormat() == Qt.PlainText
        assert dialog.field_labels["模型文件"].text() == "缺失"
        assert dialog.field_labels["配套配置"].text() == "存在"
        assert dialog.field_labels["模型状态"].text() == "模型文件缺失"
        assert dialog.field_labels["输入要求"].text() == "未提供音频要求"
        assert dialog.field_labels["导入时间"].text() == "—"
        assert dialog.note_label.text() == "多行备注\n第二行"
        assert not dialog.note_button.isEnabled()
        assert not {"输入维度", "输出维度", "预处理", "输出及判定", "历史评估准确率"} & dialog.field_labels.keys()
    finally:
        dialog.close()


def test_row_actions_keep_correct_targets_after_filter_reload_and_rename(ui_qapp, monkeypatch):
    records = (model_record(), model_record(model_id='b', model_name='模型 B', version='2'))
    source = Mock(list_records=Mock(return_value=records))
    service = Mock()
    dialog = AiModelManagerDialog(source, service=service)
    opened = []
    monkeypatch.setattr(AiModelEvaluationDialog, 'exec', lambda self: opened.append(self.record))
    try:
        dialog.search_edit.setText('模型 B')
        dialog.row_actions[1][0].click()
        assert opened[-1].model_id == 'b'
        source.list_records.return_value = tuple(reversed(records))
        dialog.load_records()
        assert dialog.table.isRowHidden(1)
        dialog.row_actions[0][0].click()
        assert opened[-1].model_id == 'b'
        assert dialog.save_model_name(0, '新的模型名称') == '新的模型名称'
        dialog.row_actions[0][0].click()
        assert opened[-1].model_name == '新的模型名称'
        dialog.row_actions[1][0].click()
        assert opened[-1].model_id == 'a'
    finally:
        dialog.close()


@pytest.mark.parametrize('response', [QMessageBox.Yes, QMessageBox.No])
@pytest.mark.parametrize('name, version, managed, expected_name', [
    ('model1 @ 1.0.0', '1.0.0', True, 'model1 @ 1.0.0'),
    ('已改名', '2', True, '已改名 @ 2'),
    ('旧模型', '', False, '旧模型'),
])
def test_row_delete_confirms_target_and_only_starts_after_acceptance(
        ui_qapp, monkeypatch, response, name, version, managed, expected_name):
    records = (model_record(), model_record(model_id='b', model_name=name, version=version))
    service = Mock(usage=Mock(return_value=[]), is_managed_copy=Mock(return_value=managed))
    dialog = AiModelManagerDialog(Mock(list_records=lambda: records), service=service)
    start = Mock()
    question = Mock(return_value=response)
    monkeypatch.setattr(dialog, '_start', start)
    monkeypatch.setattr(QMessageBox, 'question', question)
    try:
        dialog.table.selectRow(0)
        dialog.row_actions[1][2].click()
        service.usage.assert_called_once_with('b')
        effect = '将同时删除该模型的数据库记录和本地模型文件。' if managed else '仅删除该模型的数据库记录，保留本地模型文件。'
        assert question.call_args.args[2].splitlines() == [f'确定删除「{expected_name}」？', effect]
        assert question.call_args.args[-1] == QMessageBox.No
        if response == QMessageBox.Yes:
            start.assert_called_once_with('delete', {'model_id': 'b'})
        else:
            start.assert_not_called()
    finally:
        dialog.close()


@pytest.mark.parametrize('blocked_by', ['queue', 'recording', 'recording_after_confirmation'])
def test_row_delete_keeps_existing_usage_guards(ui_qapp, monkeypatch, blocked_by):
    service = Mock(usage=Mock(return_value=['测试队列'] if blocked_by == 'queue' else []))
    guard = Mock(side_effect=['', '正在采集'] if blocked_by == 'recording_after_confirmation'
                 else None, return_value='正在采集' if blocked_by == 'recording' else '')
    dialog = AiModelManagerDialog(Mock(list_records=lambda: (model_record(),)),
                                  service=service, deletion_guard=guard)
    start, warning = Mock(), Mock()
    question = Mock(return_value=QMessageBox.Yes)
    monkeypatch.setattr(dialog, '_start', start)
    monkeypatch.setattr(QMessageBox, 'question', question)
    monkeypatch.setattr(QMessageBox, 'warning', warning)
    try:
        dialog.row_actions[0][2].click()
        start.assert_not_called()
        warning.assert_called_once()
        assert question.call_count == (1 if blocked_by == 'recording_after_confirmation' else 0)
    finally:
        dialog.close()


def test_busy_job_disables_all_rows_and_restores_them(ui_qapp, monkeypatch):
    records = (model_record(), model_record(model_id='b'))
    dialog = AiModelManagerDialog(Mock(list_records=lambda: records), service=Mock())
    controller = dialog.job
    busy = Mock(busy=True)
    dialog.job = busy
    details, evaluation, question = Mock(), Mock(), Mock()
    monkeypatch.setattr(AiModelDetailsDialog, 'exec', details)
    monkeypatch.setattr(AiModelEvaluationDialog, 'exec', evaluation)
    monkeypatch.setattr(QMessageBox, 'question', question)
    try:
        dialog._selection_changed()
        assert not any(button.isEnabled() for buttons in dialog.row_actions for button in buttons)
        assert not dialog.import_button.isEnabled()
        assert not dialog.refresh_button.isEnabled()
        assert not dialog.cancel_button.isHidden()
        dialog.show_details(0)
        dialog.show_evaluation(1)
        dialog.delete_model(1)
        details.assert_not_called()
        evaluation.assert_not_called()
        question.assert_not_called()
        busy.busy = False
        dialog.load_records()
        assert all(button.isEnabled() for buttons in dialog.row_actions for button in buttons)
        assert dialog.cancel_button.isHidden()
    finally:
        dialog.job = controller
        dialog.close()


def test_close_during_confirmed_delete_waits_for_completion(ui_qapp):
    dialog = AiModelManagerDialog(Mock(list_records=lambda: (model_record(),)), service=Mock())
    controller = dialog.job
    job = Mock(busy=True)
    dialog.job = job
    try:
        dialog.show()
        dialog._start("delete", {"model_id": "a"})
        assert dialog.cancel_button.isHidden()
        assert dialog.error_label.text() == "正在删除模型…"
        dialog.close()
        job.cancel.assert_not_called()
        assert dialog.isVisible()
        job.busy = False
        dialog._completed("finished", {})
        assert not dialog.isVisible()
    finally:
        dialog.job = controller
        dialog.close()


def test_details_optional_note_save_clear_cancel_and_failure(ui_qapp, monkeypatch):
    service = Mock()
    dialog = AiModelDetailsDialog(model_record(), service=service)
    saved = Mock()
    dialog.note_saved.connect(saved)
    responses = iter([("新备注", True), ("取消内容", False), ("失败内容", True), ("", True)])
    monkeypatch.setattr(QInputDialog, "getMultiLineText", lambda *args: next(responses))
    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    try:
        assert dialog.note_label.isHidden()
        assert dialog.note_button.isEnabled()
        dialog.note_button.click()
        service.update_note.assert_called_once_with("a", "新备注")
        assert not dialog.note_label.isHidden()
        assert dialog.record.model_description == "新备注"
        dialog.note_button.click()
        assert service.update_note.call_count == 1
        service.update_note.side_effect = ModelCatalogError("模型已不存在")
        dialog.note_button.click()
        warning.assert_called_once()
        assert dialog.note_label.text() == "新备注"
        assert saved.call_count == 1
        service.update_note.side_effect = None
        dialog.note_button.click()
        assert dialog.note_label.isHidden()
        assert dialog.record.model_description == ""
        assert saved.call_count == 2
    finally:
        dialog.close()


def test_evaluation_never_uses_historical_accuracy_as_a_current_result(ui_qapp):
    dialog = AiModelEvaluationDialog(model_record(accuracy=0.97))
    try:
        assert dialog.sample_count_label.text() == "已选 0 条音频"
        assert dialog.result_table.rowCount() == 0
        assert {label.text() for label in dialog.metric_labels.values()} == {"—"}
        assert not dialog.select_audio_button.isEnabled()
        assert not dialog.start_button.isEnabled()
        dialog.start_button.click()
        assert dialog.result_table.rowCount() == 0
        dialog.show()
        ui_qapp.processEvents()
        QTest.keyClick(dialog, Qt.Key_Escape)
        assert dialog.result() == QDialog.Rejected
        assert not dialog.isVisible()
    finally:
        dialog.close()
