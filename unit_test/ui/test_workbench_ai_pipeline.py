"""End-to-end station analysis with mock capture and real process/ONNX boundaries."""

from dataclasses import replace
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtGui import QColor
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QTableWidget
from PyQt5.QtNetwork import QHostAddress, QTcpSocket
import soundfile as sf

from base.ai import workbench_binding
from base.ai.ai_model_contract import read_json, write_json
from base.ai.model_service import AiModelService
from base.analysis.service import AnalysisService
from base.record_analysis_request import RecordAnalysisItem
from base.saved_analysis_csv_reader import describe_saved_csv, read_saved_csv
from base.wav_calibration_metadata import append_wav_calibration_metadata
from base.workbench_analysis_config import AnalysisTestQueue
from base.workbench_analysis_input import check_planned_analysis_input, make_analysis_recording_context
from base.workbench_recording_request import build_recording_request
from consts.ui_style_const import MOTOR_STATION_STATUS_COLORS
from ui.archive_audio_analysis_dialog import ArchiveAudioAnalysisDialog
from ui.sequence.record_analysis_renderers import RecordAnalysisRenderer
from ui.sequence.record_analysis_results import build_record_analysis_results
from ui.ui_analysis_config.ai_config_dialog import AIConfigWindow
from ui.sequence.tcp_service_dialog import TcpServiceDialog
from unit_test.ai_model_cases import make_package
from unit_test.ui.test_plc_handoff import capture
from unit_test.ui.test_plc_tcp_service import plc_command
from unit_test.ui.test_motor_workbench_controller import (
    config, configuration_with, recording_workbench, workbench,
)


def _import_model(tmp_path, monkeypatch, **audio):
    model = make_package(tmp_path / "test-source")
    meta = read_json(model / "manifest.json")
    meta["audio"].update(sample_rate=48000, channel_policy="mixdown", **audio)
    write_json(model / "manifest.json", meta)
    registry = AiModelService(tmp_path / "registry.db", tmp_path)
    # Production imports ONNX only in a spawned process. Qt loads conflicting native DLLs.
    subprocess.run([
        sys.executable, "-B", "-c",
        "import sys; from base.ai.model_service import AiModelService; "
        "AiModelService(sys.argv[1], sys.argv[2]).import_package(sys.argv[3])",
        str(registry.database_path), str(tmp_path), str(model),
    ], check=True, timeout=60)
    monkeypatch.setattr(workbench_binding, "DATABASE_PATH", registry.database_path)
    monkeypatch.setattr(workbench_binding, "DEFAULT_DIR", tmp_path)
    return registry


@pytest.mark.parametrize("unit,legacy", [("Pa", False), ("Pa", True), ("wav", False)])
def test_calibration_follows_ai_package_and_selected_channel(recording_workbench, tmp_path, monkeypatch, unit, legacy):
    w = recording_workbench
    registry = _import_model(tmp_path, monkeypatch, unit=unit)
    name = registry.catalog.list_records()[0].model_name
    binding = {} if legacy else workbench_binding.resolve_model(registry.catalog, name)[0]
    ai = dict(type="AI", analyse_model_name=name, analysis_channel=1, **binding,
              model_input_unit="wav" if unit == "Pa" else "Pa",
              analysis_time_range_enabled=True, analysis_start_time_sec=0, analysis_end_time_sec=16 / 48000)
    items = {"SPL": dict(type="SPL", analysis_channel=0), "AI": ai}
    source = w.config.analysis.context.stations[0]
    first = source.channels[0]
    second = replace(first, channel_id="second", channel_name="CH2",
                     hardware_channel=replace(first.hardware_channel, physical_channel_index=1))
    station = replace(source, channels=(first, second))
    conditions = tuple(replace(c, applicable_station_ids=(station.station_id,))
                       for c in w.config.analysis.context.conditions)
    queues = {c.test_queue: AnalysisTestQueue("wav", {"display_sequence": list(items), **items})
              for c in conditions}
    saved = configuration_with(w.config, stations=(station,), conditions=conditions, test_queues=queues)
    runtime, _, _ = workbench_binding.check_configuration(saved, registry.catalog, device_rate=48000)
    assert saved.analysis.test_queues[conditions[0].test_queue].analysis_config["AI"] == ai

    def check():
        request = build_recording_request(runtime.recording, conditions[0].condition_id, w.device.snapshot, "take",
                                          recorded_at=datetime(2026, 12, 4), product_model="motor", sample_number="1")
        context = make_analysis_recording_context(runtime.analysis, "v1", request)
        return check_planned_analysis_input(context, request)

    assert not check()
    monkeypatch.setattr("base.recording_calibration_snapshot.load_mic_channel_calibrations",
                        lambda *args: {0: {"v2pa_factor": 1.0, "standard_spl_db": 94.0}})
    issues = check()
    if unit == "Pa":
        assert [issue.error_type for issue in issues] == ["InvalidCalibration"]
        assert "硬件 CH2" in issues[0].message
    else:
        assert not issues


def test_preflight_checks_each_window_and_reports_failure_once(recording_workbench, tmp_path, monkeypatch):
    w = recording_workbench
    registry = _import_model(tmp_path, monkeypatch, length_policy="preprocess")
    name = registry.catalog.list_records()[0].model_name
    notices = []
    monkeypatch.setattr(w.controller, "_show_ai_error", notices.append)
    service = AnalysisService(model_root=tmp_path)
    w.controller.bind_analysis_service(service, lambda event: None)

    def configure(second_frames):
        queues = {}
        for key, frames in (("queue-a", 16), ("queue-b", second_frames)):
            ai = dict(type="AI", analyse_model_name=name, analysis_channel=0,
                      analysis_time_range_enabled=True, analysis_start_time_sec=0,
                      analysis_end_time_sec=frames / 48000)
            queues[key] = AnalysisTestQueue("wav", {"display_sequence": ["AI"], "AI": ai})
        w.repository.result = configuration_with(w.config, test_queues=queues)
        w.controller.refresh_configuration()

    def wait_for(predicate):
        deadline = monotonic() + 60
        while not predicate() and monotonic() < deadline:
            w.controller.poll_analysis_events()
            QTest.qWait(20)
        assert predicate(), w.controller._ai_issue

    try:
        configure(32)
        w.controller.activate_analysis()
        wait_for(lambda: any(notices))
        for _ in range(5):
            w.controller.poll_analysis_events()
        assert [n for n in notices if n] == ["AI 模型预热失败，请检查模型和录音参数。"]
        assert "预处理输出 (32,)" in w.controller._ai_issue
        assert not w.states[-1][0]
        w.controller.start_recording()
        assert not w.requests
        configure(16)
        wait_for(lambda: w.states[-1][0])
        assert notices[-1] == "" and not w.controller._ai_issue
    finally:
        w.controller.begin_analysis_shutdown()
        wait_for(lambda: service.closed)


@pytest.mark.parametrize("wrong_rate,legacy", [(False, False), (True, False), (False, True)])
def test_ai_and_spl_four_station_round(recording_workbench, workbench, tmp_path, monkeypatch, wrong_rate, legacy):
    w = recording_workbench
    registry = _import_model(tmp_path, monkeypatch)
    name = registry.catalog.list_records()[0].model_name
    draft = {"analyse_model_name": name, "analysis_channel": 0}
    binding, _ = workbench_binding.resolve_model(registry.catalog, name)
    if legacy:
        saved = draft
    else:
        dialog = AIConfigWindow(SimpleNamespace(config={"AI 1": draft}), "AI 1",
                                model_catalog=registry.catalog, available_channels=[0, 1])
        try:
            deadline = monotonic() + 10
            while not dialog.semantic_ok_btn.isEnabled() and monotonic() < deadline:
                QTest.qWait(50)
            assert dialog.semantic_ok_btn.isEnabled(), dialog.model_status_label.text()
            assert dialog.model_status_label.isHidden()
            dialog.on_click_ok_btn()
            saved = dialog.get_accepted_config()
            assert saved == {**draft, **binding} and "model_id" not in draft
        finally:
            dialog.deleteLater()
    ai = dict(type="AI", **saved,
              analysis_time_range_enabled=True, analysis_start_time_sec=0, analysis_end_time_sec=16 / 48000)
    items = {"SPL": dict(type="SPL", analysis_channel=0, weighting="Z"), "AI 1": ai}
    source = w.config.analysis.context.stations[0]
    stations = []
    for i in range(4):
        channels = tuple(replace(source.channels[0], channel_id=f"ch-{i}-{j}", channel_name=f"CH{j+1}",
                                 hardware_channel=replace(source.channels[0].hardware_channel,
                                                          physical_channel_index=j))
                         for j in range(2 if i == 0 else 1))
        stations.append(replace(source, station_id=f"s{i}", station_name=f"工位{i+1}", channels=channels))
    ids = tuple(s.station_id for s in stations)
    conditions = tuple(replace(c, applicable_station_ids=ids) for c in w.config.analysis.context.conditions)
    queues = {c.test_queue: AnalysisTestQueue("wav", {"display_sequence": list(items), **items})
              for c in conditions}
    params = {c.test_queue: {"total_time": 1, "sample_rate": 48000} for c in conditions}
    # The second condition inherits the active device rate, as recording does.
    params[conditions[1].test_queue].pop("sample_rate")
    w.repository.result = configuration_with(w.config, stations=tuple(stations), conditions=conditions,
                                             test_queues=queues, parameters=params,
                                             plot_layout=replace(w.config.ui.layout, columns=4,
                                                                 cells=((w.config.ui.layout.cells[0][0],) * 4,)))
    only_ai = {k: AnalysisTestQueue("wav", {"display_sequence": ["AI 1"], "AI 1": ai}) for k in queues}
    with monkeypatch.context() as context:
        no_spl = replace(w.repository.result.analysis, test_queues=only_ai)
        context.setattr(w.controller, "_applied_config", replace(w.repository.result, analysis=no_spl))
        assert "SPL" in w.controller._plc_configuration_error()

    def check_invalid(changes, message):
        invalid = {k: AnalysisTestQueue("wav", {"display_sequence": ["AI 1"],
                                                 "AI 1": {**ai, **changes}}) for k in queues}
        candidate = replace(w.repository.result, analysis=replace(w.repository.result.analysis, test_queues=invalid))
        with pytest.raises(ValueError, match=message):
            workbench_binding.check_configuration(candidate, registry.catalog)

    check_invalid({"analysis_channel": 1}, "工位2.*In2")
    check_invalid({**binding, "model_digest": "0" * 64}, "模型包已变化")
    check_invalid({"model_id": ""}, "确认模型版本")
    if legacy:
        check_invalid({"analyse_model_name": ""}, "尚未选择模型")
        check_invalid({"analyse_model_name": "missing"}, "未找到所选模型")
        records = registry.catalog.list_records()
        with monkeypatch.context() as context:
            context.setattr(registry.catalog, "list_records", lambda: records * 2)
            check_invalid({}, "同名模型")
    check_invalid({"analysis_end_time_sec": 0.5}, "16 个采样点")
    # Recording truncates fractional frames. Rounding 16.8 to 17 would wrongly reject this model.
    full = dict(ai, analysis_time_range_enabled=False)
    full_queues = {k: AnalysisTestQueue("wav", {"display_sequence": ["AI 1"], "AI 1": full})
                   for k in queues}
    candidate = w.repository.result
    fractional = replace(candidate.recording, parameters_by_queue={
        k: {"total_time": 16.8 / 48000, "sample_rate": 48000} for k in queues})
    workbench_binding.check_configuration(replace(
        candidate, recording=fractional, analysis=replace(candidate.analysis, test_queues=full_queues)
    ), registry.catalog)

    w.controller.refresh_configuration()
    service = AnalysisService(model_root=tmp_path)
    events = []
    w.controller.bind_analysis_service(service, events.append)
    tcp, client = TcpServiceDialog(), QTcpSocket()
    assert tcp.server.listen(QHostAddress.LocalHost, 0)
    client.connectToHost(QHostAddress.LocalHost, tcp.server.serverPort())
    tcp.set_plc_controller(w.controller)
    w.controller.bind_recording(replace(
        w.controller._recording, read_station_sn_codes=lambda: tcp.active_station_sn_codes))
    w.controller.tcp_result_callback = tcp.publish_result
    labels = []
    w.controller.bind_audio_label_sync(labels.append)
    w.controller.activate_analysis()

    def wait(predicate, seconds=90):
        deadline = monotonic() + seconds
        while not predicate() and monotonic() < deadline:
            w.controller.poll_analysis_events()
            QTest.qWait(20)
        assert predicate(), (service.station_states, w.states[-1], w.problems)

    try:
        wait(lambda: w.controller._ai_check is None and not w.controller._ai_issue and
             all(s["state"] == "ready" for s in service.station_states.values()))
        wait(lambda: bool(tcp._clients))
        if legacy:
            runtime = w.controller.get_analysis_config()
            for queue_name, queue in runtime.test_queues.items():
                assert queue.analysis_config["AI 1"]["model_digest"] == binding["model_digest"]
                assert "model_id" not in queues[queue_name].analysis_config["AI 1"]
            w.controller.refresh_configuration()
            assert w.controller.get_analysis_config() is runtime
        original_device = w.device.snapshot
        w.device.snapshot = replace(original_device, sample_rate=44100)
        assert not w.controller.plc_initialize()[0]
        wait(lambda: w.controller._ai_check is None and "48000 Hz" in w.controller._ai_issue)
        assert not w.requests
        w.device.snapshot = original_device
        wait(lambda: not w.controller._ai_issue)
        assert not labels and not any(e["event_type"] == "task_result" for e in events)
        assert plc_command(client, wait, 'initialize', 'init')['success']
        for index in range(2):
            if index == 0:
                reply = plc_command(client, wait, 'start_forward', 'r1', sn_codes=list('ABCD'))
            else:
                reply = plc_command(client, wait, 'start_reverse', 'r1')
            assert reply['success'], reply
            assert len(w.requests) == index + 1
            group = w.requests[-1].station_group
            Path(group.final_path).mkdir(parents=True, exist_ok=True)
            for station, plan in enumerate(group.stations):
                wav = Path(group.final_path) / plan.filename
                signal = 0.02 * np.sin(2 * np.pi * 440 * np.arange(48000) / 48000)
                signal[:16] = -0.2 if station == 1 and index == 1 else 0.2
                data = np.column_stack((signal, np.full(48000, -0.9))) if station == 0 else signal
                rate = 44100 if wrong_rate and station == 0 and index == 1 else 48000
                sf.write(wav, data, rate)
                assert append_wav_calibration_metadata(wav, {"recorded_channels": [
                    {"wav_channel_index": j, "physical_input_channel": j, "calibrated": True,
                     "v2pa_factor": 1.0, "standard_spl": 94.0} for j in range(len(plan.channels))]})
            capture(w, index)
            wait(client.canReadLine)
            done = json.loads(bytes(client.readLine()))
            assert done['type'] == ('forward_complete' if index == 0 else 'reverse_complete')
            assert done['request_id'] == 'r1'
            w.complete()
            receipt = [e["payload"] for e in events if e["event_type"] == "submission_result"][-1]
            assert receipt["accepted"], [i["message"] for i in receipt["issues"]]

        wait(client.canReadLine)
        packet = json.loads(bytes(client.readLine()))
        assert packet['type'] == 'plc_results' and packet['request_id'] == 'r1'
        messages = packet['stations']
        assert len(messages) == 4
        terminals = [e["payload"] for e in events if e["event_type"] == "task_result"]
        assert len(terminals) == len(labels) == 8
        assert sum(e["event_type"] == "judgement_ready" for e in events) == 8
        table = workbench.panel.findChild(QTableWidget, "stationTable2")
        assert table.item(1, 0).text() == "AI 1"
        for col, text, verdict in ((1, "54.98%", "OK"), (2, "45.02%", "NG")):
            score = table.item(1, col)
            assert score.text() == text
            assert score.foreground().color() == QColor(MOTOR_STATION_STATUS_COLORS[verdict])
        if wrong_rate:
            failed_cell = workbench.panel.findChild(QTableWidget, "stationTable1").item(1, 2)
            assert failed_cell.text() == "分析失败"
            assert failed_cell.foreground().color() == QColor("#293b4d")
            assert [m["result"] for m in messages] == ["NG", "NG", "OK", "OK"]
            assert messages[0]["forward"] == "OK" and messages[0]["reverse"] == "NG"
            assert sorted(job.label for job in labels) == ["NG"] + ["OK"] * 6 + ["not_labeled"]
            failed, = [t for t in terminals if t["judgement_summary"]["status"] == "结果不完整"]
            spl, missing = failed["instance_results"]
            assert spl["execution_status"] == "分析完成"
            assert messages[0]["reverse_spl"] == spl["metrics"]["overall_spl"]
            assert missing["judgement"] is None and missing["error"]["stage"] == "preprocess"
            return
        assert [m.get("result") for m in messages] == ["OK", "NG", "OK", "OK"], messages
        assert all(m["type"] == "station_result" and np.isfinite(m["forward_spl"])
                   and np.isfinite(m["reverse_spl"]) for m in messages)
        assert messages[1]["forward"] == "OK" and messages[1]["reverse"] == "NG"
        assert sorted(job.label for job in labels) == ["NG"] + ["OK"] * 7
        assert sum(x["judgement_summary"]["status"] == "NG" for x in terminals) == 1
        for terminal in terminals:
            spl, prediction = terminal["instance_results"]
            assert spl["judgement_status"] == "not_enabled"
            assert prediction["judgement_required"]
            assert prediction["artifacts"][0]["status"] == "saved"
            assert prediction["judgement"] == terminal["judgement_summary"]["status"]
        item = RecordAnalysisItem("AI 1", "AI", (0,), ai)
        view = build_record_analysis_results([item], terminals[0])["AI 1"]
        content = RecordAnalysisRenderer().render(view, ai)
        try:
            assert not content.plots and not content.diagnostics
            metrics = terminals[0]["instance_results"][1]["metrics"]
            assert content.summary_labels[0].text().splitlines() == [
                f"分析模型：{name}", "分析通道：In1",
                f"OK 概率：{metrics['score']:.2%}", "通过条件：≥ 50.00%",
            ]
            assert metrics["preprocess_ms"] >= 0 and metrics["inference_ms"] >= 0
        finally:
            content.deleteLater()
        descriptor, _, _ = describe_saved_csv(prediction["artifacts"][0]["path"])
        rows = read_saved_csv(descriptor).metrics
        summary = ArchiveAudioAnalysisDialog._ai_summary_row(rows)
        assert summary[:3] == ("CH1", prediction["judgement"], name)
        assert summary[3] == f"{prediction['metrics']['score']:.2%}"
        assert summary[-1] == "OK 概率 ≥ 50.00%"
    finally:
        client.abort()
        tcp.server.close()
        tcp.close()
        w.controller.begin_analysis_shutdown()
        wait(lambda: service.closed)
