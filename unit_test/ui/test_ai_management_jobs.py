from time import monotonic

import numpy as np
from PyQt5.QtTest import QTest
import soundfile as sf

from base.ai.model_service import AiModelService
from ui.ai.job_controller import AiJobController
from ui.ai.model_manager_dialog import AiModelManagerDialog
from ui.ai.model_evaluation_dialog import AiModelEvaluationDialog
from unit_test.ai_model_cases import make_package, sample


def test_batch_channel_edit_preserves_manual_labels(ui_qapp, monkeypatch):
    from PyQt5.QtCore import QItemSelectionModel
    from ui.ai.sample_dialog import AiSampleSettings
    from unit_test.ui.test_ai_model_manager_dialog import model_record

    dialog = AiModelEvaluationDialog(model_record())
    dialog.samples = [sample("first.wav", "OK"), sample("second.wav", "NG")]
    dialog._reset_results()
    selection = dialog.result_table.selectionModel()
    for row in (0, 1):
        selection.select(dialog.result_table.model().index(row, 0),
                         QItemSelectionModel.Select | QItemSelectionModel.Rows)

    def change_channel(settings):
        assert settings.label.currentText() == "保留各自标签"
        settings.channel.setValue(2)
        return settings.Accepted

    monkeypatch.setattr(AiSampleSettings, "exec", change_channel)
    try:
        dialog.edit_samples()
        assert [(s["channel"], s["label"]) for s in dialog.samples] == [(1, "OK"), (1, "NG")]
    finally:
        dialog.close()


def wait_finished(app, controller, timeout=30):
    deadline = monotonic() + timeout
    while controller.busy and monotonic() < deadline:
        app.processEvents()
        QTest.qWait(20)
    assert not controller.busy, "Background model job did not stop"


def test_spawned_import_evaluation_and_delete(ui_qapp, tmp_path):
    source = make_package(tmp_path / "source")
    service = AiModelService(tmp_path / "app/db.sqlite", tmp_path / "app")
    manager = AiModelManagerDialog(service.catalog, service=service)
    manager.show()
    assert manager.import_button.isEnabled()
    assert manager.row_actions == []
    try:
        manager._start("import", {"source": str(source)})
        assert not manager.import_button.isEnabled()
        wait_finished(ui_qapp, manager.job)
        assert len(manager.records) == 1, manager.error_label.text()
        record = manager.records[0]
        assert record.technical_status == "已导入，执行前校验"
        assert manager.row_actions[0][2].isEnabled()
        assert not (service.managed_root / record.model_id / "validation.json").exists()
        (service.managed_root / record.model_id / "model.onnx").unlink()
        manager._start("import", {"source": str(source)})
        wait_finished(ui_qapp, manager.job)
        assert len(manager.records) == 1, manager.error_label.text()
        assert manager.records[0].model_id == record.model_id
        assert "删除" in manager.error_label.text()
        assert not (service.managed_root / record.model_id / "model.onnx").exists()
        manager._start("delete", {"model_id": record.model_id})
        wait_finished(ui_qapp, manager.job)
        assert not manager.records
        manager._start("import", {"source": str(source)})
        wait_finished(ui_qapp, manager.job)
        assert len(manager.records) == 1, manager.error_label.text()
        assert manager.records[0].model_id != record.model_id
        record = manager.records[0]
        assert record.technical_status == "已导入，执行前校验"
        wav = tmp_path / "sample.wav"
        sf.write(wav, np.column_stack([np.ones(16), -np.ones(16)]), 8000, subtype="FLOAT")
        evaluation = AiModelEvaluationDialog(record, manager, service=service)
        try:
            evaluation.samples = [sample(wav, "OK", 0), sample(wav, "NG", 1)]
            evaluation._reset_results()
            evaluation.show()
            evaluation.start_evaluation()
            assert not evaluation.select_audio_button.isEnabled()
            wait_finished(ui_qapp, evaluation.job)
            assert evaluation.metric_labels["accuracy"].text() == "100.00%"
            assert evaluation.status_label.text().splitlines()[0] == "评估完成 · 推理成功 2 条"
            assert evaluation.progress_bar.value() == 2
            assert evaluation.result_table.item(1, 2).text() == "NG"
            assert not (service.model_root / "output").exists()
        finally:
            evaluation.close()
            evaluation.job.shutdown()
        reopened = AiModelEvaluationDialog(record, manager, service=service)
        try:
            assert reopened.result_table.rowCount() == 0
            assert reopened.status_label.text() == "尚未开始评估"
            assert all(label.text() == "—" for label in reopened.metric_labels.values())
        finally:
            reopened.close()
            reopened.job.shutdown()
        manager._start("delete", {"model_id": record.model_id})
        wait_finished(ui_qapp, manager.job)
        assert not manager.records, manager.error_label.text()
        assert source.joinpath("model.onnx").exists()
    finally:
        manager.job.shutdown()
        manager.close()


def test_import_cancel_close_releases_process(ui_qapp, tmp_path):
    source = make_package(tmp_path / "source")
    service = AiModelService(tmp_path / "app/db.sqlite", tmp_path / "app")
    manager = AiModelManagerDialog(service.catalog, service=service)
    manager.show()
    try:
        manager._start("import", {"source": str(source)})
        manager.reject()
        wait_finished(ui_qapp, manager.job)
        assert not manager.isVisible()
        assert not service.catalog.list_records()
        assert manager.job.process is None
    finally:
        manager.job.shutdown()
        manager.close()


def test_worker_error_is_visible_and_can_retry(ui_qapp, tmp_path):
    service = AiModelService(tmp_path / "app/db.sqlite", tmp_path / "app")
    controller = AiJobController(service)
    results = []
    controller.completed.connect(lambda kind, value: results.append((kind, value)))
    try:
        controller.start("import", {"source": str(tmp_path / "missing")})
        wait_finished(ui_qapp, controller)
        assert results[-1][0] == "failed"
        source = make_package(tmp_path / "source")
        controller.start("import", {"source": str(source)})
        wait_finished(ui_qapp, controller)
        assert results[-1][0] == "finished", results[-1]
    finally:
        controller.shutdown()


def test_timeout_and_shutdown_reap_worker(ui_qapp, tmp_path):
    source = make_package(tmp_path / "source")
    service = AiModelService(tmp_path / "app/db.sqlite", tmp_path / "app")
    controller = AiJobController(service, timeout=0)
    results = []
    controller.completed.connect(lambda kind, value: results.append((kind, value)))
    try:
        controller.start("import", {"source": str(source)})
        wait_finished(ui_qapp, controller)
        assert results[-1][0] == "failed"
        assert "超时" in results[-1][1]["message"]
        controller.timeout = 120
        controller.start("import", {"source": str(source)})
        controller.shutdown()
        assert not controller.busy
        assert not controller.reader.is_alive()
    finally:
        controller.shutdown()


def test_mixdown_is_visible_and_channel_setting_hidden(ui_qapp, monkeypatch, tmp_path):
    from PyQt5.QtGui import QFontDatabase
    font_id = QFontDatabase.addApplicationFont("C:/Windows/Fonts/msyh.ttc")
    from ui.ai.sample_dialog import AiSampleSettings
    from unit_test.ui.test_ai_model_manager_dialog import model_record
    dialog = AiModelEvaluationDialog(model_record(channel_policy="mixdown"))
    def accept(settings):
        assert settings.channel.isHidden()
        assert "channel" not in settings.values()
        return settings.Accepted
    monkeypatch.setattr(AiSampleSettings, "exec", accept)
    try:
        dialog.add_paths([str(tmp_path / "stereo.wav")], "local_file")
        assert "混合全部通道" in dialog.result_table.item(0, 0).toolTip()
        assert "CH1" not in dialog.result_table.item(0, 0).toolTip()
        dialog.result_table.selectRow(0)
        dialog.edit_samples()
        dialog.resize(1040, 740)
        dialog.show()
        ui_qapp.processEvents()
        assert dialog.grab().save(str(tmp_path / "mixdown-evaluation.png"))
    finally:
        dialog.close()
        if font_id >= 0:
            QFontDatabase.removeApplicationFont(font_id)
