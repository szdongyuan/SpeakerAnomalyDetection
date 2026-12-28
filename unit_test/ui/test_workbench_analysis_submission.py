"""Published WAV handoff, rejection and real resident-worker execution."""

from dataclasses import replace
from datetime import datetime
from pathlib import Path
import sys
from types import SimpleNamespace
from time import monotonic
from unittest.mock import Mock

import pytest
from PyQt5.QtCore import QTimer
from PyQt5.QtTest import QTest

from base.workbench_analysis_config import AnalysisTestQueue
from unit_test.ui.test_motor_workbench_controller import (
    config, workbench, recording_workbench, paired_recording_workbench, configuration_with,
)
from unit_test.ui.test_workbench_recording_startup import AnalysisServiceStub, startup


@pytest.fixture
def submission(recording_workbench):
    w = recording_workbench
    service = AnalysisServiceStub()
    events = []
    w.controller.bind_analysis_service(service, events.append)
    w.controller.activate_analysis()
    return SimpleNamespace(w=w, service=service, events=events)


@pytest.fixture
def paired_submission(paired_recording_workbench):
    """Result lifecycle tests use two conditions sharing one single-channel queue."""
    w = paired_recording_workbench
    service, events = AnalysisServiceStub(), []
    w.controller.bind_analysis_service(service, events.append)
    w.controller.activate_analysis()
    return SimpleNamespace(w=w, service=service, events=events)


def test_round_timestamp_and_identity_follow_first_condition_wav(paired_submission, monkeypatch):
    from ui.sequence import motor_workbench_controller as module

    w, service = paired_submission.w, paired_submission.service
    times = (datetime(2026, 11, 11, 23, 59, 59), datetime(2026, 11, 12, 0, 0, 1),
             datetime(2026, 11, 12, 0, 1, 2))
    clock = SimpleNamespace(now=lambda: times[0])
    monkeypatch.setattr(module, "datetime", clock)
    contexts = []
    for index, stamp in enumerate(times):
        clock.now = lambda: stamp
        w.identity.sample = str(7 + index)
        w.controller.start_recording()
        w.complete()
        task = service.submissions[-1]["tasks"][0]
        contexts.append(w.controller._analysis_tasks[task["task_id"]])
        assert Path(task["wav_path"]).name.startswith(stamp.strftime("%Y-%m-%d_%H-%M-%S"))
        assert w.archive_submissions[-1][2] == stamp.date()
        assert "round_id" not in task and "recorded_at" not in task
    assert contexts[0]["round_id"] == contexts[1]["round_id"]
    assert contexts[2]["round_id"] != contexts[0]["round_id"]
    assert [c["recorded_at"] for c in contexts] == [times[0], times[0], times[2]]
    assert [c["product_code"] for c in contexts] == ["7", "7", "9"]
    assert contexts[0]["source_identity"] == w.repository.source_identity
    assert contexts[0]["condition_ids"] == ("warm", "cold")
    assert contexts[0]["station_ordinal"] == 1
    assert contexts[0]["metric_keys"] == ("SPL",)


@pytest.mark.parametrize("direction", ["warm", "cold"])
@pytest.mark.parametrize("terminal", ["failure", "cancelled"])
def test_round_retry_freezes_successful_first_timestamp(paired_submission, monkeypatch, direction, terminal):
    from ui.sequence import motor_workbench_controller as module

    w, service = paired_submission.w, paired_submission.service
    stamp = datetime(2026, 11, 11, 23, 59, 59)
    retry_stamp = datetime(2026, 11, 12, 0, 0, 3)
    clock = SimpleNamespace(now=lambda: stamp)
    monkeypatch.setattr(module, "datetime", clock)
    if direction == "cold":
        w.controller.start_recording()
        w.complete()
    w.controller.start_recording()
    failed_round = w.controller._current_round_id
    w.complete(outcome=terminal)
    assert not w.controller._result_state.records_for(stamp.date())
    clock.now = lambda: retry_stamp
    w.controller.start_recording()
    w.complete()
    task = service.submissions[-1]["tasks"][0]
    context = w.controller._analysis_tasks[task["task_id"]]
    assert context["recorded_at"] == (retry_stamp if direction == "warm" else stamp)
    assert (context["round_id"] == failed_round) == (direction == "cold")
    assert w.archive_submissions[-1][2] == retry_stamp.date()


@pytest.mark.parametrize("refresh_at", ["inflight", "preparation"])
def test_round_snapshot_survives_inflight_refresh_without_replacing_new_display(
    paired_submission, workbench, monkeypatch, refresh_at,
):
    from ui.sequence import motor_workbench_controller as module

    w, service = paired_submission.w, paired_submission.service
    updated = configuration_with(w.config, project_name="new product")
    if refresh_at == "preparation":
        build = module.build_recording_request

        def build_and_refresh(*args, **kwargs):
            request = build(*args, **kwargs)
            w.repository.result = updated
            w.controller.refresh_configuration()
            return request

        monkeypatch.setattr(module, "build_recording_request", build_and_refresh)
    w.controller.start_recording()
    original_round = w.controller._in_flight.round_context
    if refresh_at == "inflight":
        w.repository.result = updated
        w.controller.refresh_configuration()
    assert w.controller._current_round_id is None
    w.identity.sample = "new sample"
    w.complete()
    task = service.submissions[-1]["tasks"][0]
    context = w.controller._analysis_tasks[task["task_id"]]
    assert context["round_id"] == original_round.round_id
    assert context["product_code"] == "007"
    assert context["analysis_version"] == original_round.analysis_version
    assert task["display_instances"] == []
    assert w.controller._current_round_id is None
    assert original_round.round_id in w.controller._result_state._rounds
    w.controller.start_recording()
    new_round = w.controller._current_round_id
    assert new_round != original_round.round_id
    workbench.panel.show_station_result(1, "OK", "--", "OK", [["SPL", "10", "--"]])
    before = workbench.panel.get_station_data(1)
    w.controller.refresh_configuration()
    assert w.controller._current_round_id == new_round
    assert w.controller._in_flight.round_context.round_id == new_round
    assert workbench.panel.get_station_data(1) == before


def test_dispatch_follows_registration_of_entire_batch(submission, monkeypatch):
    w, service = submission.w, submission.service
    registrations = []

    def observe_dispatch(station_ids):
        registrations.append((tuple(station_ids), set(w.controller._analysis_tasks),
                              dict(w.controller._latest_analysis_tasks)))

    monkeypatch.setattr(service, "dispatch_if_idle", observe_dispatch)
    w.controller.start_recording()
    w.complete()
    tasks = service.submissions[0]["tasks"]
    assert registrations == [(
        tuple(t["station_id"] for t in tasks),
        {t["task_id"] for t in tasks},
        {(t["station_id"], t["condition_id"]): t["task_id"] for t in tasks},
    )]


def test_submit_only_after_success_and_use_published_paths(submission):
    w, service = submission.w, submission.service
    w.controller.start_recording()
    assert not service.submissions
    w.complete(outcome="failure")
    assert not service.submissions
    w.controller.start_recording()
    w.complete()
    payload, = service.submissions
    saved = {s.station_id: s.path for s in w.completions[-1].stations}
    assert {t["station_id"]: t["wav_path"] for t in payload["tasks"]} == saved
    for task in payload["tasks"]:
        wav = Path(task["wav_path"])
        assert wav.parent.name == "not_labeled"
        assert task["analysis_result_directory"] == str(wav.parents[2])
        assert "analysis_config" not in task
    w.complete()  # Duplicate recording completion must not submit again.
    assert len(service.submissions) == 1
    assert submission.events[-1]["payload"]["accepted"]


def test_missing_calibration_is_checked_after_capture_once_per_channel(submission, monkeypatch):
    w = submission.w
    queues = {name: AnalysisTestQueue("wav", {
        "display_sequence": ["SPL", "SHRP", "ROUGH"],
        **{kind: {"type": kind, "analysis_channel": 0} for kind in ("SPL", "SHRP", "ROUGH")},
    }) for name in w.config.analysis.test_queues}
    w.repository.result = configuration_with(w.config, test_queues=queues)
    w.controller.refresh_configuration()
    monkeypatch.setattr("base.recording_calibration_snapshot.load_mic_channel_calibrations", lambda *args: {})
    w.controller.start_recording()
    assert len(w.requests) == 1  # Missing calibration never blocks recording startup.
    assert not submission.events and not submission.service.submissions
    # A later registry change cannot repair calibration of the captured recording.
    monkeypatch.setattr("base.recording_calibration_snapshot.load_mic_channel_calibrations",
                        lambda *args: {0: {"v2pa_factor": 1.0, "standard_spl_db": 94.0}})
    w.complete()
    assert len(w.completions) == len(w.archive_submissions) == 1
    assert not submission.service.submissions and not w.controller._analysis_tasks
    event, = submission.events
    receipt = event["payload"]
    assert receipt["precheck_failed"] and not receipt["accepted"]
    assert len(receipt["issues"]) == len(w.completions[0].stations)
    assert all(issue["error_type"] == "InvalidCalibration" for issue in receipt["issues"])
    assert all("硬件 CH1" in issue["message"] and "缺少声压标定" in issue["message"]
               for issue in receipt["issues"])
    w.complete()
    assert len(submission.events) == 1


def test_valid_snapshot_survives_registry_changes(submission, monkeypatch):
    w = submission.w
    w.controller.start_recording()
    monkeypatch.setattr("base.recording_calibration_snapshot.load_mic_channel_calibrations", lambda *args: {})
    w.complete()
    assert submission.events[-1]["payload"]["accepted"]


@pytest.mark.parametrize("parameters,kind", [
    ({"analysis_time_range_enabled": True, "analysis_start_time_sec": 0,
      "analysis_end_time_sec": 999}, "InvalidAnalysisTimeRange"),
    ({"analysis_channel": 99}, "AnalysisInputError"),
])
def test_invalid_analysis_parameters_reject_before_submission(submission, parameters, kind):
    w = submission.w
    queues = {name: AnalysisTestQueue("wav", {"display_sequence": ["SPL"],
              "SPL": {"type": "SPL", "analysis_channel": 0, **parameters}})
              for name in w.config.analysis.test_queues}
    w.repository.result = configuration_with(w.config, test_queues=queues)
    w.controller.refresh_configuration()
    w.controller.start_recording()
    w.complete()
    assert not submission.service.submissions
    assert submission.events[-1]["payload"]["precheck_failed"]
    assert submission.events[-1]["payload"]["issues"][0]["error_type"] == kind


def test_precheck_popup_is_combined_and_does_not_block_callbacks(startup, monkeypatch, tmp_path):
    import main_window
    from PyQt5.QtWidgets import QMessageBox

    if sys.platform == "win32" and main_window.QApplication.platformName() == "offscreen":
        pytest.skip("Windows Qt offscreen crashes on QMessageBox.show; run with QT_QPA_PLATFORM=windows")
    repository = Mock(source_identity="isolated-product.json")
    repository.load_product_catalog.return_value = ()
    repository.load_active.return_value = None
    monkeypatch.setattr(main_window, "MotorWorkbenchConfigRepository", lambda: repository)
    window = startup.launch(lambda _: (None, None))
    received = []
    window.workbench_analysis_event.connect(received.append)
    event = {"event_type": "submission_result", "request_id": "req-1", "payload": {
        "accepted": False, "precheck_failed": True, "issues": [
            {"error_type": "InvalidCalibration", "message": "工位1：硬件 CH1 缺少声压标定。"},
            {"error_type": "InvalidCalibration", "message": "工位2：硬件 CH2 缺少声压标定。"},
        ]}}
    window._on_analysis_event(event)
    assert received == [event]  # The popup must not enter a nested event loop.
    dialog, = [child for child in window.findChildren(QMessageBox) if child.isVisible()]
    assert dialog.windowTitle() == "分析前检查未通过"
    assert "录音已保存" in dialog.text() and "硬件 CH1" in dialog.text() and "硬件 CH2" in dialog.text()
    assert dialog.text().count("硬件 → 校准") == 1 and "WAV" not in dialog.text()
    dialog.grab().save(str(tmp_path / "precheck_popup.png"))
    dialog.accept()


def test_empty_queue_records_without_submitting(submission):
    w = submission.w
    queues = {name: AnalysisTestQueue("wav", {"display_sequence": []})
              for name in w.config.analysis.test_queues}
    w.repository.result = configuration_with(w.config, test_queues=queues)
    w.controller.refresh_configuration()
    submission.service.station_states = {}
    w.controller.start_recording()
    w.complete()
    assert w.completions
    assert not submission.service.submissions
    assert submission.events[-1]["event_type"] == "analysis_skipped"


def test_not_ready_blocks_recording_and_poll_reenables_it(submission):
    w, service = submission.w, submission.service
    service.station_states["right"]["state"] = "starting"
    w.controller.start_recording()
    assert not w.requests
    assert "尚未就绪" in w.states[-1][1]
    service.station_states["right"]["state"] = "ready"
    service.events.append({"event_type": "station_status", "payload": {"state": "ready"}})
    w.controller.poll_analysis_events()
    assert w.states[-1][0]


@pytest.mark.parametrize("reason", ["QueueFull", "StationNotReady", "ServiceClosing"])
def test_rejection_is_delivered_without_retry_or_losing_recording(submission, reason):
    w, service = submission.w, submission.service
    calls = []

    def reject(payload):
        calls.append(payload)
        return {"accepted": False, "accepted_task_ids": [], "issues": [{
            "task_id": None, "field_path": "$input", "error_type": reason, "message": reason}]}

    service.submit_batch = reject
    w.controller.start_recording()
    w.complete()
    assert len(w.completions) == len(calls) == 1
    event = submission.events[-1]
    assert event["event_type"] == "submission_result"
    assert not event["payload"]["accepted"]
    assert event["request_id"] == w.completions[0].request_id
    assert not w.controller._analysis_tasks
    assert not service.dispatches
    w.controller.poll_analysis_events()
    assert len(calls) == 1


def test_old_results_keep_identity_without_becoming_current(submission):
    w, service = submission.w, submission.service
    w.controller.start_recording()
    w.complete()
    old = service.submissions[0]["tasks"][0]
    request_id = w.completions[0].request_id
    # The recording handoff has ended; the next configuration may now be applied.
    w.repository.result = configuration_with(w.config, project_name="next product")
    w.controller.refresh_configuration()
    service.events.append({"event_type": "task_result", "task_id": old["task_id"],
                           "payload": {"execution_status": "分析完成"}})
    w.controller.poll_analysis_events()
    event = submission.events[-1]
    assert event["request_id"] == request_id
    assert not event["is_current"]
    assert old["task_id"] not in w.controller._analysis_tasks


def test_two_rounds_same_configuration_use_request_identity(submission):
    w, service = submission.w, submission.service
    for _ in range(3):  # warm, cold, warm again
        w.controller.start_recording()
        w.complete()
    first = service.submissions[0]["tasks"][0]
    latest = service.submissions[2]["tasks"][0]
    for task in (first, latest):
        service.events.append({"event_type": "task_result", "task_id": task["task_id"], "payload": {}})
    w.controller.poll_analysis_events()
    first_event, last_event = submission.events[-2:]
    assert not first_event["is_current"]
    assert last_event["is_current"]
    assert first_event["request_id"] != last_event["request_id"]


def test_submission_and_storage_failures_reach_main_window(startup, monkeypatch):
    import main_window

    repository = Mock(source_identity="isolated-product.json")
    repository.load_product_catalog.return_value = ()
    repository.load_active.return_value = None
    monkeypatch.setattr(main_window, "MotorWorkbenchConfigRepository", lambda: repository)
    window = startup.launch(lambda _: (None, None))
    events = []
    window.workbench_analysis_event.connect(events.append)
    window._on_analysis_event({"event_type": "submission_result", "request_id": "req-1", "payload": {
        "accepted": False, "accepted_task_ids": [], "issues": [{"message": "queue full"}]}})
    assert "音频已保存" in window.statusBar().currentMessage()
    assert "queue full" in window.statusBar().currentMessage()
    window._on_analysis_event({"event_type": "task_result", "task_id": "task-1", "payload": {
        "execution_status": "分析完成", "error": None, "instance_results": [{"artifacts": [
            {"status": "failed", "error": {"stage": "saving", "message": "access denied"}}]}]}})
    assert "文件保存错误" in window.statusBar().currentMessage()
    assert len(events) == 2


def test_four_stations_two_conditions_read_saved_wavs(recording_workbench, tmp_path):
    import csv
    import hashlib
    import numpy as np
    import soundfile as sf
    from base.analysis.service import AnalysisService
    from base.wav_calibration_metadata import append_wav_calibration_metadata
    from base.workbench_plot_config import parse_plot_templates
    from unit_test.base.workbench_plot_fixtures import template_layout

    w = recording_workbench
    source = w.config.analysis.context.stations[0]
    stations = []
    for i in range(4):
        channels = tuple(replace(source.channels[0], channel_id=f"ch-{i}-{j}", channel_name=f"CH{j+1}",
                                 signal_type="sound_pressure", hardware_channel=replace(
                                     source.channels[0].hardware_channel, physical_channel_index=(i+j) % 2))
                         for j in range(2))
        stations.append(replace(source, station_id=f"s{i}", station_name=f"工位{i+1}", channels=channels))
    ids = tuple(s.station_id for s in stations)
    conditions = tuple(replace(c, applicable_station_ids=ids)
                       for c in w.config.analysis.context.conditions)
    queues = {}
    for c in conditions:
        items = {f"SPL {i}": {"type": "SPL", "analysis_channels": [i], "weighting": "Z"}
                 for i in (0, 1)}
        items["FFT"] = {"type": "FFT", "analysis_channels": [1], "n_fft": 2048, "weighting": "Z"}
        if c == conditions[-1]:
            items["Spec"] = {"type": "Spec", "analysis_channels": [0], "n_fft": 256, "hop_length": 128}
        queues[c.test_queue] = AnalysisTestQueue("wav", {"display_sequence": list(items), **items})
    layout = template_layout()
    spl = layout["plot_templates"]["spl"]
    spl["analysis_item_name"] = "SPL 0"
    layout["plot_templates"]["spec"] = {
        **spl, "analysis_item_name": "Spec", "analysis_type": "Spec", "chart_type": "heatmap",
        "channel_display": {"show_all_analyzed_channels": False, "display_wav_channels": [1]},
    }
    layout["cells"][0][0] = {"plot_template": "spec"}
    w.config = configuration_with(w.config, stations=tuple(stations), conditions=conditions,
                                  test_queues=queues, plot_layout=parse_plot_templates(layout))
    w.repository.result = w.config
    w.controller.refresh_configuration()
    service = AnalysisService()
    events, originals, expected = [], {}, {}
    w.controller.bind_analysis_service(service, events.append)
    w.controller.activate_analysis()
    timer = QTimer()
    timer.timeout.connect(w.controller.poll_analysis_events)
    timer.start(20)

    def wait(predicate, seconds=30):
        end = monotonic() + seconds
        while not predicate() and monotonic() < end:
            QTest.qWait(10)
        assert predicate(), service.station_states

    try:
        wait(lambda: all(s["state"] == "ready" for s in service.station_states.values()))
        pids = {s: state["pid"] for s, state in service.station_states.items()}
        for round_index in range(2):
            w.controller.start_recording()
            request = w.requests[-1]
            group = request.station_group
            Path(group.final_path).mkdir(parents=True, exist_ok=True)
            for station_index, plan in enumerate(group.stations):
                wav = Path(group.final_path) / plan.filename
                rate = 44100  # Deliberately differs from the fake recording completion's 48000 Hz.
                tone = np.sin(2 * np.pi * 1000 * np.arange(3 * rate) / rate)
                amplitude = 0.01 * (round_index + 1) * (station_index + 1)
                sf.write(wav, np.column_stack((amplitude * tone, amplitude * 2 * tone)), rate, subtype="PCM_24")
                assert append_wav_calibration_metadata(wav, {"recorded_channels": [
                    {"wav_channel_index": j, "physical_input_channel": plan.channels[j].physical_channel_index,
                     "calibrated": True, "v2pa_factor": 2.0, "standard_spl": 94.0} for j in (0, 1)]})
                originals[wav] = hashlib.sha256(wav.read_bytes()).hexdigest()
                expected[plan.station_id, group.condition_id] = 20 * np.log10(amplitude * 2 / np.sqrt(2) / 20e-6)
            # Only completed, closed files are announced; no audio samples cross the controller boundary.
            w.complete()
        wait(lambda: sum(e["event_type"] == "task_result" for e in events) == 8)
        results = [e for e in events if e["event_type"] == "task_result"]
        assert all(e["is_current"] for e in results)
        csv_paths = []
        for event in results:
            result = event["payload"]
            assert result["execution_status"] == "分析完成"
            for item in result["instance_results"]:
                assert item["metrics"]["sample_rate"] == 44100
                assert item["metrics"]["wav_duration_sec"] == 3
                assert item["metrics"]["calibration_source"] == "wav"
                if item["analysis_type"] == "Spec" and result["station_id"] == ids[0]:
                    display = item["display_payload"]
                    assert display["reduction"] == "none"
                    assert np.asarray(display["values_db"]).shape == (
                        len(display["frequency_hz"]), len(display["time_s"]))
                elif item["analysis_type"] == "Spec":
                    assert item["display_payload"] is None
                if item["analysis_type"] == "SPL":
                    value = expected[result["station_id"], result["condition_id"]] + 20 * np.log10(item["channel_index"] + 1)
                    assert item["metrics"]["overall_spl"] == pytest.approx(value, abs=0.001)
                    artifact, curve_artifact = item["artifacts"]
                    assert curve_artifact["kind"] == "curve_csv"
                    assert curve_artifact["status"] == "saved"
                    assert artifact["status"] == "saved"
                    path = Path(artifact["path"])
                    with path.open(encoding="utf-8-sig", newline="") as stream:
                        row, = list(csv.DictReader(stream))
                    assert set(row) == {"通道", "总体声压级dB(Z)", "下限dB(Z)", "上限dB(Z)", "判定结果"}
                    assert row["通道"] == "CH" + str(item["channel_index"] + 1)
                    assert float(row["总体声压级dB(Z)"]) == pytest.approx(value, abs=0.001)
                    csv_paths.append(path)
        assert len(set(csv_paths)) == 16
        expected_directories = {wav.parents[2] / "csv" / "not_labeled" / wav.stem for wav in originals}
        assert {path.parent for path in csv_paths} == expected_directories
        for event in results:
            for item in event["payload"]["instance_results"]:
                for artifact in item["artifacts"]:
                    assert artifact["status"] == "saved"
                    assert Path(artifact["path"]).parent in expected_directories
                    assert Path(artifact["path"]).is_file()
        for audio_directory in {wav.parent for wav in originals}:
            assert not (audio_directory / "analysis").exists()
            assert not (audio_directory / "csv").exists()
        assert {s: state["pid"] for s, state in service.station_states.items()} == pids
        assert all(hashlib.sha256(path.read_bytes()).hexdigest() == value for path, value in originals.items())
        assert not w.controller._analysis_tasks
        # Files may be removed/damaged after publication; never fabricate successful results.
        w.controller.start_recording()
        group = w.requests[-1].station_group
        Path(group.final_path).mkdir(parents=True, exist_ok=True)
        paths = [Path(group.final_path) / plan.filename for plan in group.stations]
        paths[1].write_bytes(b"not a WAV")
        sf.write(paths[2], np.zeros(44100), 44100)  # Wrong number of WAV columns.
        sf.write(paths[3], np.ones((44100, 2)) * 0.01, 44100)  # Missing calibration.
        w.complete()
        wait(lambda: sum(e["event_type"] == "task_result" for e in events) == 12)
        failures = [e["payload"] for e in events if e["event_type"] == "task_result"][-4:]
        assert all(result["execution_status"] == "分析失败" for result in failures)
        assert not paths[0].exists()
        assert paths[1].read_bytes() == b"not a WAV"
        assert not w.controller._analysis_tasks
    finally:
        w.controller.begin_analysis_shutdown()
        wait(lambda: service.closed, seconds=40)
        timer.stop()
