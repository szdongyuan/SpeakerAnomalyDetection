"""PLC direction changes use the workbench capture and archive callbacks."""
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import pytest
from PyQt5.QtNetwork import QHostAddress, QTcpSocket
from PyQt5.QtTest import QTest

from base.recording_process_protocol import RecordingCaptureTiming
from base.workbench_analysis_config import AnalysisTestQueue
from base.workbench_config_values import WorkbenchExecution
from base.workbench_plot_config import parse_plot_templates
from base.workbench_recording_request import WorkbenchRecordingRequestError
from ui.recording_service_bridge import RecordingServiceBridge
from ui.sequence.tcp_service_dialog import TcpServiceDialog
from unit_test.base.workbench_plot_fixtures import template_layout
from unit_test.ui.test_motor_workbench_controller import (
    config, workbench, recording_workbench, paired_recording_workbench, configuration_with,
)
from unit_test.ui.test_plc_tcp_service import Client
from unit_test.ui.test_workbench_full_cycle import Timer
from unit_test.ui.test_workbench_round_counter_integration import rounds
from unit_test.ui.test_workbench_result_state import instance
from unit_test.ui.test_workbench_result_sync import result_event


@pytest.fixture
def plc(rounds):
    w = rounds.w
    # The shared fake emits verdicts without thresholds. PLC initialization
    # also checks the actual configured limit source.
    w.config = configuration_with(w.config, test_queues={"queue-a": spl_queue()})
    w.repository.result = w.config
    w.controller.refresh_configuration()
    w.timer = Timer()
    w.controller.bind_execution_timer(w.timer.schedule, w.timer.cancel, clock=lambda: w.timer.now)
    w.cancelled = []
    w.service.cancel = w.cancelled.append
    w.events = []
    w.controller.tcp_result_callback = w.events.append
    return w


def capture(w, index, release=True):
    request = w.requests[index]
    assert request.report_capture_timing
    timing = RecordingCaptureTiming(request.request_id, 1, 100., 102., request.target_samples)
    session = SimpleNamespace(request=request)
    w.callbacks[index].capture_timing(session, timing)
    if release:
        w.callbacks[index].capture_available(session, timing)


def deliver_results(rounds, batch):
    for task in batch['tasks']:
        item = dict(config_key='SPL', analysis_type='SPL', channel_index=0, execution_status='分析完成',
                    judgement_status='completed', judgement='OK', metrics={'overall_spl': 60.},
                    error=None, artifacts=[])
        rounds.service.events.append(result_event(task, [item]))


def test_manual_round_has_no_plc_messages(plc, rounds):
    for _ in range(2):
        plc.controller.start_recording()
        plc.complete()
        deliver_results(rounds, rounds.service.submissions[-1])
        plc.controller.poll_analysis_events()
    assert not plc.events
    rounds.assert_number(2)


def start(w):
    assert w.controller.plc_initialize()[0]
    assert w.controller.plc_start('forward', 'r1')[0]


@pytest.mark.parametrize('early', [True, False])
@pytest.mark.parametrize('archive_order', [(0, 1), (1, 0)])
def test_change_direction_before_archive(plc, rounds, early, archive_order, caplog):
    caplog.set_level("INFO", logger="core")
    w = plc
    c = w.controller
    w.outcome.on_archive = lambda *_: None
    start(w)
    capture(w, 0, release=not early)
    assert [event['type'] for event in w.events] == ['forward_complete']
    assert not c.plc_start('reverse', 'wrong')[0]
    assert len(w.requests) == 1
    ok, _ = c.plc_start('reverse', 'r1')
    if early:
        assert ok is None and len(w.requests) == 1
        assert c.plc_start('reverse', 'r1')[0] is None
        assert c.plc_start('reverse', 'wrong')[0] is False
        assert len(w.events) == 1
        capture(w, 0)
    else:
        assert ok
    assert len(w.requests) == 2
    assert c.plc_start('reverse', 'r1')[0] is None
    assert c.plc_start('reverse', 'wrong')[0] is False
    capture(w, 0)
    capture(w, 1)
    w.complete(0)
    w.complete(1)
    for i in archive_order:
        result, _, _, callback = w.archive_submissions[i]
        callback(result.request_id, None)
        callback(result.request_id, None)
        deliver_results(rounds, rounds.service.submissions[-1])
        c.poll_analysis_events()
    assert len(rounds.service.submissions) == 2
    assert [e['type'] for e in w.events].count('plc_results') == 1
    marks = [m for m in caplog.messages if m.startswith('QueueTiming ')]
    assert sum('stage=recording_submit ' in m for m in marks) == 2
    assert sum('stage=archive_done ' in m for m in marks) == 2
    assert sum('stage=tcp_ready ' in m for m in marks) == 1
    assert len({m.split()[1] for m in marks}) == 1
    assert len({m.split()[2] for m in marks}) == 2
    assert c.plc_start('reverse', 'r1')[0] is False
    rounds.assert_number(2)
    assert not w.states[-1][0]
    c.start_recording()
    assert len(w.requests) == 2
    assert c.plc_start('forward', 'r2')[0]


def test_new_connection_does_not_cancel_or_wait_for_manual_recording(plc):
    w, c = plc, plc.controller
    c.start_recording()
    dialog, client = TcpServiceDialog(), Client()
    dialog.set_plc_controller(c)
    dialog._clients[client] = bytearray()
    dialog._handle_plc_command(client, dict(type="initialize", request_id="init"))
    reply, = client.output
    assert not reply["success"] and reply["message"] == "测试或收尾尚未完成"
    assert not dialog._plc_timer.isActive() and dialog._plc_owner is None
    assert not w.cancelled and len(w.requests) == 1
    w.complete(0, outcome="cancelled")
    assert w.states[-1][0]


def test_disconnect_clears_pending_reverse(plc):
    w = plc
    start(w)
    capture(w, 0, release=False)
    assert w.controller.plc_start('reverse', 'r1')[0] is None
    w.controller.clear_plc_round()
    assert w.cancelled == [w.requests[0].request_id]
    capture(w, 0)
    w.complete(0, outcome='cancelled')
    assert len(w.requests) == 1
    assert not w.controller.plc_start('forward', 'r2')[0]
    assert w.controller.plc_initialize()[0]
    assert w.controller.plc_start('forward', 'r2')[0]


@pytest.mark.parametrize("outcome", ["success", "cancelled", "failure"])
def test_disconnect_before_queued_start_keeps_plots_stopped(plc, rounds, qt_app, outcome):
    w, c = plc, plc.controller
    layout = template_layout()
    layout["plot_templates"]["spl"]["analysis_item_name"] = "SPL"
    w.repository.result = configuration_with(w.config, plot_layout=parse_plot_templates(layout))
    c.refresh_configuration()
    cell = c._plot_grid._cells[0, 0]

    # Queue the fake service's notifications through the real Qt bridge.
    w.service.start = c._recording.bridge.start
    c._recording = replace(c._recording, bridge=RecordingServiceBridge(w.service))
    start(w)
    session = SimpleNamespace(request=w.requests[0])
    w.callbacks[0].started(session)
    if outcome == "success":
        w.complete(0)  # Already saved at disconnect, still awaiting GUI delivery.
    c.clear_plc_round()
    qt_app.processEvents()
    assert cell.empty_labels["warm"].text() == "本轮已终止"
    if outcome != "success":
        w.complete(0, outcome=outcome)
    w.callbacks[0].released(session)
    qt_app.processEvents()
    assert cell.empty_labels["warm"].text() == cell.empty_labels["cold"].text() == "本轮已终止"
    assert not c.recording_busy and not w.events and not rounds.service.submissions
    assert len(w.archive_submissions) == int(outcome == "success")
    assert c.plc_initialize()[0]
    assert c.plc_start("forward", "r2")[0]
    w.callbacks[1].started(SimpleNamespace(request=w.requests[1]))
    qt_app.processEvents()
    assert cell.empty_labels["warm"].text() == "采集中"


def test_service_capacity_and_explicit_direction(plc):
    w = plc
    w.repository.result = configuration_with(w.config, execution=WorkbenchExecution("full_cycle", .5))
    w.controller.refresh_configuration()
    ok, note = w.controller.plc_initialize()
    assert ok and '逐工况' in note
    assert w.controller.plc_start('forward', 'r1')[0]
    capture(w, 0)
    assert w.timer.callback is None and len(w.requests) == 1
    w.service.can_start_recording = False
    assert w.controller.plc_start('reverse', 'r1')[0] is None
    w.timer.fire(101.5)
    retry_check = w.timer.callback
    assert w.controller.plc_start('reverse', 'r1')[0] is None
    assert w.timer.callback is retry_check
    assert len(w.requests) == 1
    w.service.can_start_recording = True
    w.timer.fire(102.999)
    assert len(w.requests) == 2
    assert w.events[-1] == dict(type='plc_ack', command='start_reverse', request_id='r1',
                                success=True, message='')
    assert w.repository.result.recording.context.execution.mode == "full_cycle"


@pytest.mark.parametrize("release_after", [3.0, 120.0])
def test_reverse_wait_warns_without_expiring(plc, caplog, release_after):
    w, c = plc, plc.controller
    configure_stations(w, 1)
    start(w)
    capture(w, 0, release=False)
    completed, = w.events
    w.timer.now = 115.0  # Motor direction change time is outside the reverse wait.
    assert c.plc_start("reverse", "r1")[0] is None
    w.timer.fire(115.999)
    assert not any("PLC reverse" in m for m in caplog.messages)
    w.timer.fire(116.0)
    assert c.plc_start("reverse", "r1")[0] is None
    w.timer.fire(117.999)
    assert sum("PLC reverse" in m for m in caplog.messages) == 1
    w.timer.fire(118.0)
    w.timer.fire(115.0 + release_after)
    warnings = [r for r in caplog.records if "PLC reverse" in r.message]
    assert [r.levelname for r in warnings] == ["WARNING", "WARNING"]
    assert all("r1" in r.message and completed["round_id"] in r.message for r in warnings)
    assert "wait_s=1.000" in warnings[0].message and "wait_s=3.000" in warnings[1].message
    assert c._plc_phase == "reverse_pending" and w.events == [completed]
    assert not c.plc_requires_initialization() and not w.cancelled
    assert not c.plc_start("forward", "r2")[0]
    stale_check = w.timer.callback
    capture(w, 0)
    stale_check()
    assert len(w.requests) == 2
    assert w.events == [completed, dict(type="plc_ack", command="start_reverse", request_id="r1",
                                      success=True, message="")]


@pytest.mark.parametrize("wait", [2.999, 3.0, 120.0])
def test_reinitialize_cancels_pending_reverse_at_any_time(plc, wait):
    w, c = plc, plc.controller
    configure_stations(w, 1)
    dialog, owner = TcpServiceDialog(), Client()
    dialog.set_plc_controller(c)
    dialog._clients[owner] = bytearray()
    c.tcp_result_callback = dialog.publish_result
    c._recording = replace(c._recording, read_station_sn_codes=lambda: dialog.active_station_sn_codes)

    def send(kind, rid, **fields):
        dialog._handle_plc_command(owner, dict(type=kind, request_id=rid, **fields))

    send("initialize", "init")
    send("start_forward", "r1", sn_codes=["A", "", "", ""])
    capture(w, 0, release=False)
    send("start_reverse", "r1")
    assert c._plc_phase == "reverse_pending"
    before = len(owner.output)
    w.timer.now += wait
    send("initialize", "reset")
    w.complete(0, outcome="cancelled")
    dialog._resume_plc_command()
    replies = owner.output[before:]
    assert replies[-1] == dict(type="plc_ack", command="initialize", request_id="reset",
                               success=True, message="", station_count=1)
    assert len(replies) == 2 and replies[0]["command"] == "start_reverse"
    assert not replies[0]["success"] and replies[0]["request_id"] == "r1"
    assert len(w.requests) == 1 and w.timer.callback is None


def test_reset_during_reverse_wait_with_stale_device_snapshot(plc, caplog):
    w, c = plc, plc.controller
    start(w)
    capture(w, 0)
    w.complete()
    w.service.can_start_recording = False
    assert c.plc_start("reverse", "r1")[0] is None
    # Worker ready, but the matching device snapshot has not reached the GUI yet.
    w.service.can_start_recording = True
    w.device.snapshot = None
    c._recording = replace(c._recording, hardware_available=lambda snapshot: snapshot.ve_signature is None)
    w.timer.now += 3.2
    c.clear_plc_round()
    assert "reason=hardware_unavailable" in caplog.text
    assert w.timer.callback is None and c.plc_requires_initialization()
    assert [e["type"] for e in w.events] == ["forward_complete", "plc_ack"]
    assert not w.events[-1]["success"]


def test_delayed_reverse_preserves_forward_analysis_and_completes_round(plc, rounds, caplog):
    w, c = plc, plc.controller
    configure_stations(w, 1)
    jobs = []
    c.bind_audio_label_sync(jobs.append)
    start(w)
    capture(w, 0)
    w.complete()
    deliver_results(rounds, rounds.service.submissions[0])
    c.poll_analysis_events()
    w.service.can_start_recording = False
    assert c.plc_start("reverse", "r1")[0] is None
    w.service.can_start_recording = True
    w.timer.fire(220.0)  # Resources recovered before the next timer tick.
    warnings = [m for m in caplog.messages if "PLC reverse start delayed" in m]
    assert len(warnings) == 2
    assert "threshold_s=1.0" in warnings[0] and "threshold_s=3.0" in warnings[1]
    assert all("wait_s=120.000" in m for m in warnings)
    assert len(w.requests) == 2 and w.events[-1]["success"]
    assert not jobs
    capture(w, 1)
    w.complete()
    deliver_results(rounds, rounds.service.submissions[-1])
    c.poll_analysis_events()
    assert [e["type"] for e in w.events] == ["forward_complete", "plc_ack", "reverse_complete", "plc_results"]
    assert [job.label for job in jobs] == ["OK", "OK"]
    rounds.assert_number(2)


@pytest.mark.parametrize('direction', ['forward', 'reverse', 'pending'])
def test_submission_refusal_returns_only_one_failure_ack(plc, direction):
    w, c = plc, plc.controller
    assert c.plc_initialize()[0]
    if direction != 'forward':
        assert c.plc_start('forward', 'r1')[0]
        capture(w, 0, release=direction != 'pending')
        if direction == 'reverse':
            w.complete(0)
        assert w.events.pop()['type'] == 'forward_complete'
    w.outcome.error = RuntimeError('录制服务忙')
    if direction == 'pending':
        assert c.plc_start('reverse', 'r1')[0] is None
        assert c.plc_start('reverse', 'r1')[0] is None
        capture(w, 0)
        w.complete(0)
        reply, = w.events
        assert reply['type'] == 'plc_ack' and reply['command'] == 'start_reverse'
        assert reply['request_id'] == 'r1' and reply['success'] is False
        assert '录制服务忙' in reply['message']
    else:
        ok, reason = c.plc_start(direction, 'r1')
        assert ok is False and '录制服务忙' in reason
        assert not w.events
    w.outcome.error = None
    assert c.plc_start('forward', 'r2')[0]


def test_no_handoff_after_missing_timing(plc):
    start(plc)
    plc.complete()
    assert [e['type'] for e in plc.events] == ['plc_error']
    assert not plc.controller.plc_start('reverse', 'r1')[0]


def test_late_forward_failure_stops_reverse(plc):
    start(plc)
    capture(plc, 0)
    assert plc.controller.plc_start('reverse', 'r1')[0]
    plc.complete(0, outcome='failure')
    assert plc.cancelled == [plc.requests[1].request_id]
    plc.complete(1, outcome='cancelled')
    assert [m['type'] for m in plc.events] == ['forward_complete', 'plc_error']
    start(plc)


def test_reverse_failure_and_late_forward_result_do_not_affect_retry(plc, rounds):
    start(plc)
    capture(plc, 0)
    plc.complete(0)
    old_batch = rounds.service.submissions[0]
    assert plc.controller.plc_start('reverse', 'r1')[0]
    plc.complete(1, outcome='failure')
    assert [m['type'] for m in plc.events] == ['forward_complete', 'plc_error']
    assert plc.controller.plc_start('forward', 'r2')[0]
    assert plc.requests[2].station_group.condition_id == plc.requests[0].station_group.condition_id
    deliver_results(rounds, old_batch)
    plc.controller.poll_analysis_events()
    capture(plc, 2)
    assert [(m['type'], m['request_id']) for m in plc.events] == [
        ('forward_complete', 'r1'), ('plc_error', 'r1'), ('forward_complete', 'r2')]
    assert plc.controller.plc_start('reverse', 'r2')[0]


def test_manual_partial_round_blocks_initialization(plc):
    plc.controller.start_recording()
    plc.complete()
    assert not plc.controller.plc_initialize()[0]
    plc.controller.start_recording()
    assert plc.requests[-1].station_group.condition_id == 'cold'


def spl_queue(**settings):
    item = {"type": "SPL", "analysis_channels": [0], "limit_checked": True,
            "limit_metric": "overall_spl", **settings}
    return AnalysisTestQueue("wav", {"display_sequence": ["SPL"], "SPL": item})


def set_reverse_queue(w, *, duration=2, **settings):
    first, second = w.config.recording.context.conditions
    queue = spl_queue(**settings)
    w.repository.result = configuration_with(
        w.config, conditions=(first, replace(second, test_queue="reverse")),
        test_queues={**w.config.analysis.test_queues, "reverse": queue},
        parameters={**w.config.recording.parameters_by_queue, "reverse": {"total_time": duration}},
    )
    w.controller.refresh_configuration()
    return second.condition_name


@pytest.mark.parametrize("selection", [None, 0, [], [1], [0, 0]])
def test_invalid_reverse_channels_rejected_at_initialization(plc, selection):
    name = set_reverse_queue(plc, analysis_channels=selection)
    ok, reason = plc.controller.plc_initialize()
    assert not ok and name in reason
    assert not plc.requests and plc.states[-1][0]


@pytest.mark.parametrize("settings", [
    {"limit_metric": "curve_y", "limit_mode": "csv"},
    {"scalar_upper_value": 50, "scalar_lower_enabled": True, "scalar_lower_value": 60},
    {"limit_metric": "curve_y", "limit_mode": "manual", "manual_input_mode": "segments"},
])
def test_bad_reverse_limits_prevent_initialization(plc, settings):
    name = set_reverse_queue(plc, **settings)
    ok, reason = plc.controller.plc_initialize()
    assert not ok and name in reason and "阈值" in reason
    assert not plc.requests


def test_one_sided_csv_limits_are_valid(plc):
    set_reverse_queue(plc, limit_metric="curve_y", limit_mode="csv",
                      limit_data=[[0, 2], [75, 80], [None, None]])
    start(plc)
    assert len(plc.requests) == 1


@pytest.mark.parametrize("duration,end", [(0, 0), (1, 1.01)])
def test_reverse_problem_rejected_during_initialization(plc, rounds, duration, end):
    name = set_reverse_queue(plc, duration=duration, analysis_time_range_enabled=True,
                             analysis_start_time_sec=0, analysis_end_time_sec=end)
    c = plc.controller
    ok, reason = c.plc_initialize()
    assert not ok and name in reason
    assert not plc.requests and not plc.events and not c.recording_busy
    assert not rounds.service.submissions
    rounds.assert_number(1)
    set_reverse_queue(plc, duration=1, analysis_time_range_enabled=True,
                      analysis_start_time_sec=0, analysis_end_time_sec=1)
    start(plc)
    assert len(plc.requests) == 1


def test_initialize_checks_calibration_and_wav_space_without_recording(plc, rounds, monkeypatch):
    c = plc.controller
    with monkeypatch.context() as patch:
        patch.setattr("base.recording_calibration_snapshot.load_mic_channel_calibrations", lambda *args: {})
        ok, reason = c.plc_initialize()
        assert not ok and "标定" in reason
    with monkeypatch.context() as patch:
        patch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=0))
        ok, reason = c.plc_initialize()
        assert not ok and "空间" in reason
    assert c.plc_initialize()[0]
    assert not plc.requests and not plc.events and not rounds.service.submissions
    rounds.assert_number(1)


def test_plc_space_check_reserves_calibration_beyond_pcm_data(plc, monkeypatch):
    c = plc.controller
    start(plc)
    capture(plc, 0)
    assert c.plc_start("reverse", "r1")[0]
    pcm_only = sum(
        44 + (req.target_samples - req.trim_samples) * 3 * len(station.channels)
        for req in plc.requests for station in req.station_group.stations
    )
    monkeypatch.setattr("shutil.disk_usage", lambda path: SimpleNamespace(free=pcm_only))
    with pytest.raises(WorkbenchRecordingRequestError, match="空间"):
        c._check_plc_wav_space(*plc.requests)


def test_missing_calibration_can_retry_without_recording(plc, rounds, monkeypatch):
    c = plc.controller
    assert c.plc_initialize()[0]
    with monkeypatch.context() as patch:
        patch.setattr("base.recording_calibration_snapshot.load_mic_channel_calibrations", lambda *args: {})
        ok, reason = c.plc_start("forward", "r1")
        assert not ok and "标定" in reason
        assert not plc.requests and not plc.events and not c.recording_busy
        rounds.assert_number(1)
    assert c.plc_start("forward", "r2")[0]


def test_mixed_ve_channels_keep_per_input_ranges_in_both_directions(plc, tmp_path):
    from base.recording_process_protocol import FrozenConfig
    from base.vkinging_input import channel_voltage_limits
    from base.vkinging_stores import VECalibrationStore
    from unit_test.base.vkinging_fakes import device_info

    w, c = plc, plc.controller
    dev = device_info()
    store = VECalibrationStore(tmp_path / "reg.json")
    store.save_factor(dev, 7, v2pa_factor=17.0, calibrated_at="2026-12-08T00:00:00Z")
    store.set_vibration_sensitivity(dev, 1, dict(value=100.0, unit="mV/g", source="nominal"))
    w.device.snapshot = replace(w.device.snapshot, device=FrozenConfig.snapshot(dev),
                                channels=(7, 1), sample_rate=51200)
    c._recording = replace(c._recording, ve_calibration_store=store)
    set_reverse_queue(w)
    config = w.repository.result
    station = config.recording.context.stations[0]
    mic, = station.channels
    ref = replace(mic.hardware_channel, device_ref="vkinging:test-machine-1", physical_channel_index=7)
    mic = replace(mic, hardware_channel=ref, ve_range_index=1)
    vib = replace(mic, channel_id="vib", signal_type="acceleration", ve_range_index=4,
                  hardware_channel=replace(ref, physical_channel_index=1))
    station = replace(station, channels=(mic, vib))
    conditions = tuple(replace(cond, applicable_station_ids=(station.station_id,))
                       for cond in config.recording.context.conditions)
    w.repository.result = configuration_with(config, stations=(station,), conditions=conditions)
    c.refresh_configuration()
    start(w)
    capture(w, 0)
    assert c.plc_start("reverse", "r1")[0]
    assert len(w.requests) == 2
    for request in w.requests:
        assert request.channels == (7, 1)
        assert channel_voltage_limits(request.device, request.channels) == (5.0, 0.5)


def test_change_between_directions_requires_new_init(plc, monkeypatch):
    start(plc)
    capture(plc, 0)
    plc.complete()
    monkeypatch.setattr("base.recording_calibration_snapshot.load_mic_channel_calibrations",
                        lambda *args: {i: {"v2pa_factor": 2.0, "standard_spl_db": 94.0} for i in range(8)})
    ok, reason = plc.controller.plc_start('reverse', 'r1')
    assert ok is False and '重新初始化' in reason
    assert len(plc.requests) == 1
    assert [e['type'] for e in plc.events] == ['forward_complete']
    assert not plc.controller.plc_start('forward', 'r2')[0]
    start(plc)


def test_configuration_change_invalidates_init(plc):
    c = plc.controller
    assert c.plc_initialize()[0]
    plc.repository.result = configuration_with(plc.config, conditions=plc.config.recording.context.conditions[:1])
    c.refresh_configuration()
    assert not c.plc_start('forward', 'r1')[0]
    assert not c.plc_initialize()[0]
    assert not plc.requests


def test_missing_station_rejected_before_capture(plc):
    conditions = tuple(replace(x, applicable_station_ids=x.applicable_station_ids[:-1])
                       for x in plc.config.analysis.context.conditions)
    plc.repository.result = configuration_with(plc.config, conditions=conditions)
    plc.controller.refresh_configuration()
    assert not plc.controller.plc_initialize()[0]


def test_analysis_failure_before_reverse_still_allows_reverse(plc, rounds):
    configure_stations(plc, 1)
    start(plc)
    capture(plc, 0)
    plc.complete()
    task = rounds.service.submissions[0]['tasks'][0]
    rounds.service.events.append(result_event(task, failed=True))
    plc.controller.poll_analysis_events()
    assert [item['type'] for item in plc.events] == ['forward_complete']
    assert plc.controller.plc_start('reverse', 'r1')[0]
    capture(plc, 1)
    plc.complete()
    deliver_results(rounds, rounds.service.submissions[-1])
    plc.controller.poll_analysis_events()
    station, = plc.events[-1]['stations']
    assert station['forward'] == station['result'] == 'NG' and station['forward_spl'] is None
    assert station['reverse'] == 'OK' and station['reverse_spl'] == 60.
    assert plc.controller.plc_start('forward', 'r2')[0]


@pytest.mark.parametrize("partial", [True, False])
def test_tcp_listening_clears_manual_display_before_plc_connects(plc, rounds, qt_app, monkeypatch, partial):
    w, c = plc, plc.controller
    layout = template_layout()
    spl = layout["plot_templates"]["spl"]
    spl["analysis_item_name"] = "SPL"
    layout["plot_templates"]["vibration"] = dict(
        spl, title="振动时域波形", analysis_type="VIBRATION_WAVEFORM", data_source="recording_waveform",
    )
    layout["rows"] = 2
    layout["cells"].append([{"plot_template": "vibration"} for _ in range(layout["columns"])])
    stations = w.config.recording.context.stations
    mic = stations[0].channels[0]
    sensor = replace(mic, channel_id="vibration", channel_name="CH2", signal_type="acceleration",
                     hardware_channel=replace(mic.hardware_channel, physical_channel_index=1))
    w.repository.result = configuration_with(
        w.config, stations=tuple(replace(s, channels=(mic, sensor)) for s in stations),
        plot_layout=parse_plot_templates(layout),
    )
    c.refresh_configuration()
    day = rounds.clock.value.date()
    c.bind_summary_counts(lambda _: None, None, day)
    # This capture fixture has no files. Supply the displayed samples directly.
    monkeypatch.setattr(c._plot_presenter.waveforms, "submit", lambda *_: None)
    for _ in range(3 if partial else 2):
        c.start_recording()
        w.complete()
        deliver_results(rounds, rounds.service.submissions[-1])
        c.poll_analysis_events()
    assert c.has_unfinished_round == partial
    records = c._result_state.records_for(day)
    wavs = c._wav_state.records_for(day)
    total = c.refresh_summary_counts(day, force=True)
    assert records and wavs and total.ok == len(records)
    sound, vibration = c._plot_grid._cells[0, 0], c._plot_grid._cells[1, 0]
    sound.set_condition_curve_data("warm", [dict(x=[0, 1], y=[50, 60], wav_channel=1)])
    vibration.set_vibration_data("warm", [(dict(x=[0, 1], y=[0, 1], name="CH2", wav_channel=2), "m/s²", None)])
    vibration.set_vibration_rms("warm", {2: ("RMS", "0.5 m/s²")})
    tcp = TcpServiceDialog()
    tcp.set_plc_controller(c)
    tcp.port.setMinimum(0)
    tcp.port.setValue(0)
    monkeypatch.setattr(tcp, "_confirm_end_round", lambda: True)
    try:
        for cell in (sound, vibration):
            cell.open_detail()
            assert cell._detail_dialog.cell._condition_series
        assert vibration.overall_labels["warm"].text()
        tcp.start_button.click()
        qt_app.processEvents()
        assert tcp.server.isListening() and not tcp.has_connected_client
        for cell in (sound, vibration):
            for view in (cell, cell._detail_dialog.cell):
                assert not view._condition_series and not view._condition_summaries
                assert not view._condition_states
                assert not view.overall_labels["warm"].text()
                assert "本轮已终止" not in view.condition_labels["warm"].text()
                assert not view.empty_labels["cold"].text()
        for ordinal in range(1, len(stations) + 1):
            station = c._station_panel.get_station_data(ordinal)
            assert station["forward"] == station["reverse"] == station["result"] == "--"
            assert station["rows"] == [["SPL", "--", "--"]]
        assert not c._plot_presenter._request_ids
        assert c.refresh_summary_counts(day, force=True) == total
        assert c._result_state.records_for(day) == records
        assert c._wav_state.records_for(day) == wavs
        rounds.assert_number(2)
    finally:
        tcp.stop_service()
        sound.close_detail()
        vibration.close_detail()


def test_initialize_clears_display_but_preserves_daily_results_and_wavs(plc, rounds, qt_app):
    w, c = plc, plc.controller
    layout = template_layout()
    layout["plot_templates"]["spl"]["analysis_item_name"] = "SPL"
    w.repository.result = configuration_with(w.config, plot_layout=parse_plot_templates(layout))
    c.refresh_configuration()
    day = rounds.clock.value.date()
    counts = []
    c.bind_summary_counts(counts.append, None, day)
    assert c.plc_initialize()[0]
    finish_recordings(w, rounds, "r1")
    c.poll_analysis_events()
    records = c._result_state.records_for(day)
    wavs = c._wav_state.records_for(day)
    total = counts[-1]
    assert records and wavs and total.ok == len(records)
    assert all(wav["result"] == "OK" for wav in wavs)
    assert c._station_panel.get_station_data(1)["result"] == "OK"
    cell = c._plot_grid._cells[0, 0]
    channel = cell.conditions["warm"].channels[0][0]
    cell.set_condition_curve_data("warm", [dict(x=[0, 1], y=[50, 60], wav_channel=channel)])
    cell.open_detail()
    try:
        assert cell._detail_dialog.cell._condition_series
        w.outcome.hardware_available = False
        assert not c.plc_initialize()[0]
        assert c._station_panel.get_station_data(1)["result"] == "OK"
        assert cell._detail_dialog.cell._condition_series
        w.outcome.hardware_available = True
        assert c.plc_initialize()[0]
        qt_app.processEvents()
        station = c._station_panel.get_station_data(1)
        assert station["forward"] == station["reverse"] == station["result"] == "--"
        assert station["rows"] == [["SPL", "--", "--"]]
        assert c._plot_grid._headers[0].property("stationResult") == "--"
        for view in (cell, cell._detail_dialog.cell):
            assert not view._condition_series and not view._condition_summaries
            assert not view.overall_labels["warm"].text()
        assert c._recording_round is None and c._current_round_id is None
        assert not c._tcp_spl_values and not c._plot_presenter._request_ids
        assert c.refresh_summary_counts(day, force=True) == total
        assert c._result_state.records_for(day) == records
        assert c._wav_state.records_for(day) == wavs
        rounds.assert_number(2)
    finally:
        cell.close_detail()


def test_reinitialize_keeps_saved_forward_and_discards_cancelled_reverse(plc, rounds):
    w, c = plc, plc.controller
    day = rounds.clock.value.date()
    dialog, owner = TcpServiceDialog(), Client()
    dialog.set_plc_controller(c)
    dialog._clients[owner] = bytearray()
    c.tcp_result_callback = dialog.publish_result
    c._recording = replace(c._recording, read_station_sn_codes=lambda: dialog.active_station_sn_codes)
    configure_stations(w, 1)

    def send(kind, rid, **fields):
        dialog._handle_plc_command(owner, dict(type=kind, request_id=rid, **fields))

    send("initialize", "init")
    send("start_forward", "r1", sn_codes=["A", "", "", ""])
    capture(w, 0)
    w.complete(0)
    deliver_results(rounds, rounds.service.submissions[0])
    send("start_reverse", "r1")
    send("initialize", "reset")
    assert w.cancelled == [w.requests[1].request_id]
    assert owner.output[-1]["command"] == "start_reverse"
    w.complete(1, outcome="cancelled")
    dialog._resume_plc_command()
    assert owner.output[-1] == dict(type="plc_ack", command="initialize", request_id="reset",
                                    success=True, message="", station_count=1)
    before = list(owner.output)
    c.poll_analysis_events()
    assert owner.output == before
    assert c._station_panel.get_station_data(1)["result"] == "--"
    assert not c._result_state.records_for(day)
    wav, = c._wav_state.records_for(day)
    assert wav["result"] == "未标记"
    assert wav["analysis_reference"].request_id == w.requests[0].request_id
    assert len(w.archive_submissions) == 1
    assert w.archive_submissions[0][0].station_barcodes == (("1", "A"),)
    rounds.assert_number(1)
    send("start_forward", "r2", sn_codes=["B", "", "", ""])
    assert owner.output[-1]["success"]
    assert w.requests[-1].station_group.condition_id == w.requests[0].station_group.condition_id
    assert w.requests[-1].station_group.stations[0].wav_name.serial_number == "SN-B"


def test_reinitialize_during_archive_keeps_wav_and_does_not_resume_analysis(plc, rounds):
    w, c = plc, plc.controller
    w.outcome.on_archive = lambda *_: None
    start(w)
    capture(w, 0)
    w.complete(0)
    c.clear_plc_round()
    assert c.plc_finishing
    saved, _, _, finish = w.archive_submissions[0]
    finish(saved.request_id, None)
    assert c.plc_initialize()[0]
    assert not rounds.service.submissions
    assert not c._result_state.records_for(rounds.clock.value.date())
    assert len(c._wav_state.records_for(rounds.clock.value.date())) == len(saved.stations)
    assert [event["type"] for event in w.events] == ["forward_complete"]
    rounds.assert_number(1)


def test_disconnect_during_archive_never_restarts_analysis(plc, rounds):
    plc.outcome.on_archive = lambda *_: None
    start(plc)
    capture(plc, 0)
    plc.complete()
    plc.controller.clear_plc_round()
    result, _, _, callback = plc.archive_submissions[0]
    callback(result.request_id, None)
    assert not rounds.service.submissions
    assert not plc.controller.plc_start('forward', 'r2')[0]
    assert plc.controller.plc_initialize()[0]
    assert plc.controller.plc_start('forward', 'r2')[0]


def finish_recordings(w, rounds, rid):
    assert w.controller.plc_start('forward', rid)[0]
    capture(w, -1)
    w.complete()
    assert w.controller.plc_start('reverse', rid)[0]
    capture(w, -1)
    w.complete()
    for batch in rounds.service.submissions[-2:]:
        deliver_results(rounds, batch)


def test_four_station_rounds_keep_hidden_wavs_and_plc_results_across_midnight(plc, rounds):
    from datetime import timedelta

    from ui.sequence.motor_information_summary_panel import MotorInformationSummaryPanel

    w, controller = plc, plc.controller
    configure_stations(w, 4)
    controller._recording = replace(controller._recording, read_station_sn_codes=lambda: ('A1', 'B2', 'C3', 'D4'))
    panel = MotorInformationSummaryPanel()
    panel.bind_wav_details_refresh(lambda: controller.refresh_wav_details_for_display(rounds.clock.value.date()))
    controller.bind_wav_details(panel.set_daily_wav_records, is_visible=panel.wav_details_visible)
    assert controller.plc_initialize()[0]
    for index in range(6):
        if index == 3:
            rounds.clock.value += timedelta(days=1)
            controller.refresh_wav_details(rounds.clock.value.date())
        request = f"r{index}"
        finish_recordings(w, rounds, request)
        rounds.service.events[-1]["payload"]["instance_results"][0]["judgement"] = "NG"
        controller.poll_analysis_events()
        assert [event["type"] for event in w.events[-3:]] == ["forward_complete", "reverse_complete", "plc_results"]
        assert w.events[-1]["request_id"] == request
        assert [station["result"] for station in w.events[-1]["stations"]] == ["OK", "OK", "OK", "NG"]
        assert not panel._daily_wav_records.records
        assert len(controller._wav_state.records_for(rounds.clock.value.date())) == (index % 3 + 1) * 8
    assert len(w.events) == 18
    panel._open_details()
    dialog = panel._details_dialog
    assert (dialog.total_label.text(), dialog.ok_label.text(), dialog.ng_label.text()) == ("24", "21", "3")
    assert dialog.table.rowCount() == 20
    dialog.next_button.click()
    assert dialog.table.rowCount() == 4
    dialog.close()
    panel.deleteLater()


def test_reinitialize_discards_pending_plc_labels_for_reused_request_id(plc, rounds):
    w, c = plc, plc.controller
    configure_stations(w, 1)
    jobs = []
    c.bind_audio_label_sync(jobs.append)
    assert c.plc_initialize()[0]
    finish_recordings(w, rounds, "same")
    late = rounds.service.events.pop()
    rounds.service.events[0]["payload"]["instance_results"][0]["judgement"] = "NG"
    c.poll_analysis_events()
    forward = Path(rounds.service.submissions[0]["tasks"][0]["wav_path"])
    assert c.is_saving_recording(forward)
    c.clear_plc_round()
    assert not c.is_saving_recording(forward)

    assert c.plc_initialize()[0]
    finish_recordings(w, rounds, "same")
    rounds.service.events.insert(1, late)
    c.poll_analysis_events()
    current = [batch["tasks"][0]["task_id"] for batch in rounds.service.submissions[-2:]]
    assert [job.task_id for job in jobs] == current
    day = rounds.clock.value.date()
    assert [r["result"] for r in c._wav_state.records_for(day)] == ["未标记", "未标记", "OK", "OK"]
    assert len(c._result_state.records_for(day)) == 1
    rounds.assert_number(2)


@pytest.mark.parametrize('failure_first', [True, False])
def test_unjudged_station_keeps_internal_label_and_does_not_cancel_round(plc, rounds, failure_first):
    w, c = plc, plc.controller
    configure_stations(w, 2)
    c._recording = replace(c._recording, read_station_sn_codes=lambda: ('A1', 'A2', '', ''))
    assert c.plc_initialize()[0]
    day = rounds.clock.value.date()
    daily = []
    jobs = []
    c.bind_audio_label_sync(jobs.append)
    c.bind_result_summary(lambda records, date: daily.append(records))
    finish_recordings(w, rounds, 'r1')
    events = rounds.service.events
    events[-1] = result_event(rounds.service.submissions[-1]['tasks'][1], failed=True)
    if failure_first:
        events[-1], events[-2] = events[-2], events[-1]
    last = events.pop()
    c.poll_analysis_events()
    assert not c._result_state.records_for(day)
    rounds.assert_number(1)
    assert [e['type'] for e in w.events] == ['forward_complete', 'reverse_complete']
    assert not any(daily)
    assert not jobs
    rounds.service.events.append(last)
    c.poll_analysis_events()
    assert [e['type'] for e in w.events] == ['forward_complete', 'reverse_complete', 'plc_error']
    results = w.events[-1]
    assert results['request_id'] == 'r1'
    assert [s['result'] for s in results['stations']] == ['OK', 'NG']
    assert results['stations'][1]['reverse_spl'] is None
    assert sorted(job.label for job in jobs) == ['OK'] * 3 + ['not_labeled']
    assert {r['station_id']: r['result'] for r in daily[-1]} == {1: 'OK', 2: '结果不完整'}
    assert c._station_panel.get_station_data(2)['reverse'] == '结果不完整'
    rounds.assert_number(2)
    assert not w.states[-1][0]
    assert not c.plc_start('reverse', 'r1')[0]
    finish_recordings(w, rounds, 'r2')
    assert w.requests[-1].station_group.stations[0].filename.endswith('_M-02_2_SN-A1.wav')
    rounds.service.events.insert(0, last)
    rounds.service.events[-1]['payload']['instance_results'][0]['judgement'] = 'NG'
    c.poll_analysis_events()
    assert len(daily[-1]) == 4
    assert [record['result'] for record in daily[-1][-2:]] == ['OK', 'NG']
    assert [e['type'] for e in w.events] == [
        'forward_complete', 'reverse_complete', 'plc_error', 'forward_complete', 'reverse_complete', 'plc_results']
    rounds.assert_number(3)


@pytest.mark.parametrize('failure', ['conflict', 'missing_spl', 'reinitialize', 'disconnect'])
def test_early_ok_waits_for_terminal_judgement_or_cancellation(plc, rounds, failure):
    w, c = plc, plc.controller
    configure_stations(w, 1)
    jobs = []
    c.bind_audio_label_sync(jobs.append)
    assert c.plc_initialize()[0]
    finish_recordings(w, rounds, 'r1')
    last = rounds.service.events.pop()
    rounds.service.events.append({**deepcopy(last), 'event_type': 'judgement_ready'})
    c.poll_analysis_events()
    assert c._station_panel.get_station_data(1)['result'] == 'OK'
    if failure in ('reinitialize', 'disconnect'):
        c.clear_plc_round()
        if failure == 'reinitialize':
            assert c.plc_initialize()[0]
    elif failure == 'conflict':
        last['payload']['instance_results'][0]['judgement'] = 'NG'
    else:
        last['payload']['instance_results'][0]['metrics'] = {}
    rounds.service.events.append(last)
    c.poll_analysis_events()
    records = c._result_state.records_for(rounds.clock.value.date())
    if failure in ('reinitialize', 'disconnect'):
        assert c._station_panel.get_station_data(1)['result'] != 'OK'
        assert not jobs
        assert [r["result"] for r in c._wav_state.records_for(rounds.clock.value.date())] == ["未标记"] * 2
        assert not records
        assert [e['type'] for e in w.events] == ['forward_complete', 'reverse_complete']
        rounds.assert_number(1)
    else:
        assert w.events[-1]['type'] == ('plc_error' if failure == 'missing_spl' else 'plc_results')
        station, = w.events[-1]['stations']
        assert station['result'] == station['reverse'] == ('NG' if failure == 'conflict' else 'OK')
        assert station['reverse_spl'] == (60. if failure == 'conflict' else None)
        assert len(records) == 1
        rounds.assert_number(2)
    if failure == 'disconnect':
        assert not c.plc_start('forward', 'r2')[0]
        assert c.plc_initialize()[0]
    assert c.plc_start('forward', 'r2')[0]


def test_optional_spl_failure_preserves_other_required_judgement(plc, rounds):
    queue = AnalysisTestQueue('wav', {
        'display_sequence': ['SPL', 'SHRP'],
        'SPL': {'type': 'SPL', 'analysis_channels': [0]},
        'SHRP': {'type': 'SHRP', 'analysis_channels': [0], 'limit_checked': True,
                 'limit_metric': 's_max_acum', 'scalar_upper_enabled': True, 'scalar_upper_value': 3.0},
    })
    plc.config = configuration_with(plc.config, test_queues={'queue-a': queue})
    configure_stations(plc, 1)
    assert plc.controller.plc_initialize()[0]
    finish_recordings(plc, rounds, 'r1')
    for event in rounds.service.events:
        event['payload']['instance_results'] = [
            instance(judgement=None, execution_status='分析失败'),
            instance('SHRP', 'SHRP', 'OK', metrics={'s_max_acum': 1.0}),
        ]
    plc.controller.poll_analysis_events()
    station, = plc.events[-1]['stations']
    assert station['forward'] == station['reverse'] == station['result'] == 'OK'
    assert station['forward_spl'] is None and station['reverse_spl'] is None


def wait_until(predicate):
    deadline = monotonic() + 3
    while not predicate() and monotonic() < deadline:
        QTest.qWait(5)
    assert predicate()


def configure_stations(w, count):
    original = w.config.recording.context
    stations = tuple(replace(original.stations[0], station_id=str(i), station_name=f'工位{i}')
                     for i in range(1, count + 1))
    ids = tuple(station.station_id for station in stations)
    conditions = tuple(replace(c, applicable_station_ids=ids) for c in original.conditions)
    layout = replace(w.config.ui.layout, column_source='product_stations')
    w.repository.result = configuration_with(w.config, stations=stations, conditions=conditions, plot_layout=layout)
    w.controller.refresh_configuration()


def test_station_count_change_requires_init_before_sn_validation(plc):
    configure_stations(plc, 1)
    dialog = TcpServiceDialog()
    dialog.set_plc_controller(plc.controller)
    client = Client()
    dialog._clients[client] = bytearray()

    def send(command, **params):
        client.input = (json.dumps(dict(type=command, request_id='r1', **params)) + '\n').encode()
        dialog._read(client)
        return client.output[-1]

    assert send('initialize')['station_count'] == 1
    configure_stations(plc, 2)
    codes = ['SN1', '', '', '']
    rejected = send('start_forward', sn_codes=codes)
    assert not rejected['success'] and '初始化' in rejected['message']
    assert send('initialize')['station_count'] == 2
    rejected = send('start_forward', sn_codes=codes)
    assert not rejected['success'] and 'SN' in rejected['message']
    assert not plc.requests


@pytest.mark.parametrize('count', [1, 2, 3, 4])
@pytest.mark.parametrize('failed_forward', [False, True])
def test_live_tcp_handoff_and_disconnect(plc, rounds, count, failed_forward):
    w = plc
    c = w.controller
    configure_stations(w, count)
    codes = [f'SN{i}' for i in range(1, count + 1)] + [''] * (4 - count)
    dialog = TcpServiceDialog()
    dialog.set_plc_controller(c)
    c.tcp_result_callback = dialog.publish_result
    c._recording = replace(c._recording, read_station_sn_codes=lambda: dialog.active_station_sn_codes)
    dialog.port.setMinimum(0)
    dialog.port.setValue(0)
    dialog.start_service()
    assert dialog.server.isListening()
    owner, observer = QTcpSocket(), QTcpSocket()

    def send(peer, command, rid='r1', **params):
        data = json.dumps(dict(type=command, request_id=rid, **params)) + '\n'
        peer.write(data.encode())
        peer.flush()

    def receive(peer):
        wait_until(peer.canReadLine)
        return json.loads(bytes(peer.readLine()))

    try:
        for peer in (owner, observer):
            peer.connectToHost(QHostAddress.LocalHost, dialog.server.serverPort())
        wait_until(lambda: len(dialog._clients) == 2)
        assert not w.states[-1][0]
        owner.write(b'true\n')
        owner.flush()
        assert receive(owner)['success'] is False
        assert not w.requests
        send(owner, 'initialize', 'init')
        assert receive(owner)['station_count'] == count
        c.refresh_recording_state()
        assert not w.states[-1][0]
        c.start_recording()
        assert not w.requests
        send(owner, 'start_forward', sn_codes=['SN1'])
        assert not receive(owner)['success']
        w.identity.serial = '...'  # Invalid manual SN must not affect either PLC direction.
        send(owner, 'start_forward', sn_codes=codes)
        assert receive(owner)['success']
        capture(w, 0, release=False)
        assert receive(owner)['type'] == 'forward_complete'
        send(observer, 'initialize', 'takeover')
        assert not receive(observer)['success']
        send(owner, 'start_reverse')
        wait_until(lambda: c._plc_phase == 'reverse_pending')
        # A different request is rejected; repeated copies of r1 share the original reply.
        send(owner, 'start_reverse')
        send(owner, 'start_reverse', 'wrong')
        rejected = receive(owner)
        assert rejected['request_id'] == 'wrong' and rejected['success'] is False
        assert not owner.canReadLine()
        send(owner, 'start_reverse')  # Processed after the device becomes available.
        capture(w, 0)
        ack = receive(owner)
        assert ack['command'] == 'start_reverse' and ack['success']
        capture(w, 1)
        done = receive(owner)
        assert done['type'] == 'reverse_complete' and done['request_id'] == 'r1'
        w.complete(1)
        w.complete(0)
        send(owner, 'start_reverse')
        send(owner, 'start_reverse', 'other')
        rejected = receive(owner)
        assert rejected['request_id'] == 'other' and rejected['success'] is False
        assert len(w.requests) == 2
        for request in w.requests:
            assert [s.wav_name.serial_number for s in request.station_group.stations] == [
                f'SN-{code}' for code in codes[:count]]
        w.identity.serial = ''
        for completion, *_ in w.archive_submissions:
            assert [value for _, value in completion.station_barcodes] == codes[:count]
        for batch in rounds.service.submissions:
            assert len(batch['tasks']) == count
            deliver_results(rounds, batch)
        if failed_forward:
            # Reverse was archived first. The last batch belongs to forward.
            task = rounds.service.submissions[-1]['tasks'][-1]
            rounds.service.events[-1] = result_event(task, failed=True)
        c.poll_analysis_events()
        results = receive(owner)
        assert results['type'] == ('plc_error' if failed_forward else 'plc_results')
        assert results['round_id'] == done['round_id'] and len(results['stations']) == count
        assert results['stations'][-1]['result'] == ('NG' if failed_forward else 'OK')
        assert results['stations'][-1]['forward_spl'] == (None if failed_forward else 60.)
        assert results['stations'][-1]['reverse_spl'] == 60.
        assert all(station['result'] == 'OK' for station in results['stations'][:-1])
        assert not w.states[-1][0]
        send(owner, 'start_forward', 'r2', sn_codes=codes)
        assert receive(owner)['success']
        capture(w, 2, release=False)
        assert receive(owner)['type'] == 'forward_complete'
        send(owner, 'start_reverse', 'r2')
        wait_until(lambda: c._plc_phase == 'reverse_pending')
        w.complete(2, outcome='failure')
        ack = receive(owner)
        assert ack['command'] == 'start_reverse' and not ack['success']
        error = receive(owner)
        assert error['type'] == 'plc_error' and error['request_id'] == 'r2'
        assert not w.states[-1][0]
        rounds.assert_number(2)
        assert len(c._result_state.records_for(rounds.clock.value.date())) == count
        send(owner, 'start_forward', 'r3', sn_codes=codes)
        assert receive(owner)['success']
        capture(w, 3, release=False)
        assert receive(owner)['type'] == 'forward_complete'
        send(owner, 'start_reverse', 'r3')
        wait_until(lambda: c._plc_phase == 'reverse_pending')
        owner.abort()
        wait_until(lambda: dialog._plc_owner is None)
        assert not w.states[-1][0]
        capture(w, 3)
        w.complete(3, outcome='cancelled')
        assert len(w.requests) == 4 and not w.states[-1][0]
        assert not observer.canReadLine()
        dialog.stop_service()
        assert w.states[-1][0]
        c.start_recording()
        assert len(w.requests) == 5
    finally:
        owner.abort()
        observer.abort()
        dialog.stop_service()
