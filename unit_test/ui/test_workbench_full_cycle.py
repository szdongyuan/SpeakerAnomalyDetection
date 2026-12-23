"""Full-cycle sequencing uses capture time, independently of archive completion."""
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from base.recording_process_protocol import FrozenConfig, RecordingCaptureTiming
from base.workbench_config_values import WorkbenchExecution
from unit_test.ui.test_motor_workbench_controller import (
    config, workbench, recording_workbench, paired_recording_workbench, configuration_with,
)
from unit_test.ui.test_workbench_round_counter_integration import rounds


class Timer:
    def __init__(self):
        self.now = 100.0
        self.callback = None
        self.due = None

    def schedule(self, seconds, callback):
        self.due = self.now + seconds
        self.callback = callback

    def cancel(self):
        self.callback = None

    def fire(self, now):
        self.now = now
        callback, self.callback = self.callback, None
        assert callback is not None
        callback()


@pytest.fixture
def cycle(recording_workbench):
    return enable_cycle(recording_workbench)


def enable_cycle(w):
    w.config = configuration_with(w.config, execution=WorkbenchExecution("full_cycle", .5))
    w.repository.result = w.config
    w.controller.refresh_configuration()
    w.timer = Timer()
    w.controller.bind_execution_timer(w.timer.schedule, w.timer.cancel, clock=lambda: w.timer.now)
    w.cancellations = []
    w.service.cancel = w.cancellations.append

    def captured(index=0, start=100.0, end=102.0, *, release=True):
        request = w.requests[index]
        timing = RecordingCaptureTiming(request.request_id, 1, start, end, request.target_samples)
        session = SimpleNamespace(request=request)
        w.callbacks[index].capture_timing(session, timing)
        if release:
            w.callbacks[index].capture_available(session, timing)
        return timing

    w.captured = captured
    return w


def _vibration_workbench(w, tmp_path, confirm, *, full_cycle=False):
    from base.vkinging_stores import VECalibrationStore
    from base.workbench_analysis_config import AnalysisTestQueue
    from unit_test.base.vkinging_fakes import device_info

    dev = device_info()
    store = VECalibrationStore(tmp_path / "sensitivity.json")
    w.device.snapshot = replace(w.device.snapshot, device=FrozenConfig.snapshot(dev),
                                channels=(7, 1), sample_rate=51200)
    stations = []
    for station, index in zip(w.config.recording.context.stations, (7, 1, 1)):
        channel, = station.channels
        hardware = replace(channel.hardware_channel, device_ref="vkinging:test-machine-1",
                           physical_channel_index=index)
        stations.append(replace(station, channels=(replace(
            channel, hardware_channel=hardware, signal_type="acceleration", ve_range_index=0),)))
    first, second = w.config.recording.context.conditions
    queues = {
        first.test_queue: AnalysisTestQueue("wav", {"display_sequence": ["RMS"], "RMS": {
            "type": "VIBRATION_RMS", "analysis_channels": [0], "limit_checked": True, "upper_limit": 3,
        }}),
        second.test_queue: AnalysisTestQueue("wav", {"display_sequence": []}),
    }
    w.config = configuration_with(w.config, stations=tuple(stations), test_queues=queues,
                                  conditions=(replace(first, applicable_station_ids=("left",)), second))
    w.repository.result = w.config
    w.controller.bind_recording(replace(w.controller._recording, ve_calibration_store=store,
                                        confirm_vibration_warning=confirm))
    w.controller.refresh_configuration()
    if full_cycle:
        enable_cycle(w)
    return dev, store


def test_vibration_warning_cancel_then_calibrate(recording_workbench, tmp_path):
    w = recording_workbench
    prompts = []
    dev, store = _vibration_workbench(w, tmp_path, prompts.append)
    w.controller.start_recording()
    assert not w.requests and not w.problems and not w.controller.recording_busy
    assert len(prompts) == 1 and "左工位" in prompts[0] and "AIN2" in prompts[0]
    assert "AIN8" not in prompts[0] and "备用工位" not in prompts[0]
    store.set_vibration_sensitivity(dev, 1, dict(value=103, unit="mV/g", source="nominal"))
    w.controller.start_recording()
    assert len(prompts) == len(w.requests) == 1, w.problems
    assert w.requests[0].station_group.stations[0].calibration_metadata.to_dict()[
        "recorded_channels"][0]["sensitivity"]["value"] == 103


def test_vibration_warning_once_before_full_cycle(recording_workbench, tmp_path):
    w = recording_workbench
    prompts = []

    def confirm(message):
        prompts.append(message)
        w.controller.start_recording()
        return True

    _vibration_workbench(w, tmp_path, confirm, full_cycle=True)
    w.controller.start_recording()
    assert len(prompts) == len(w.requests) == 1, w.problems
    assert "AIN2" in prompts[0] and "AIN8" in prompts[0] and "备用工位" not in prompts[0]
    assert w.requests[0].station_group.stations[0].calibration_metadata.to_dict()[
        "recorded_channels"][0]["sensitivity"] is None
    w.captured()
    w.timer.fire(103.0)
    assert len(w.requests) == 2 and len(prompts) == 1


def test_missing_sensitivity_without_rms_still_warns(recording_workbench, tmp_path):
    w = recording_workbench
    prompts = []
    _vibration_workbench(w, tmp_path, prompts.append)
    w.controller._condition_index = 1
    w.controller.start_recording()
    assert prompts == ["右工位   AIN8"] and not w.requests


@pytest.mark.parametrize("overflow", [False, True])
def test_unreadable_vibration_settings_do_not_offer_continue(recording_workbench, tmp_path, overflow):
    w = recording_workbench
    prompts = []
    dev, store = _vibration_workbench(w, tmp_path, prompts.append)
    path = tmp_path / "sensitivity.json"
    if overflow:
        store.set_vibration_sensitivity(dev, 1, dict(value=103, unit="mV/g", source="nominal"))
        registry = json.loads(path.read_text(encoding="utf-8"))
        registry["devices"][dev["machine_id"]]["vibration_sensitivity"]["1"]["value"] = 10 ** 400
        path.write_text(json.dumps(registry), encoding="utf-8")
    else:
        path.write_text("{", encoding="utf-8")
    w.controller.start_recording()
    assert not prompts and not w.requests
    assert len(w.problems) == 1 and "校准" in w.problems[0]


def test_soundcard_start_skips_vibration_warning(recording_workbench):
    w = recording_workbench
    prompts = []
    w.controller.bind_recording(replace(w.controller._recording, confirm_vibration_warning=prompts.append))
    w.controller.start_recording()
    assert not prompts and len(w.requests) == 1


def test_vibration_warning_device_change_does_not_start(recording_workbench, tmp_path):
    w = recording_workbench
    prompts = []

    def confirm(message):
        prompts.append(message)
        w.device.snapshot = replace(w.device.snapshot, generation=2)
        return True

    _vibration_workbench(w, tmp_path, confirm)
    w.controller.start_recording()
    assert prompts and not w.requests and not w.controller.recording_busy


def _set_loudness_units(w, units):
    from base.workbench_analysis_config import AnalysisTestQueue
    from base.workbench_plot_config import parse_plot_templates
    from unit_test.base.workbench_plot_fixtures import template_layout

    layout = template_layout()
    layout['plot_templates']['spl'].update(analysis_type='LOUD', analysis_item_name='响度')
    queues = {name: AnalysisTestQueue('wav', {
        'display_sequence': ['响度'],
        '响度': {'type': 'LOUD', 'analysis_channels': [0], 'advanced': {'curve_y_unit': unit}},
    }) for name, unit in zip(('queue-a', 'queue-b'), units)}
    conditions = tuple(replace(c, applicable_station_ids=('left', 'right'))
                       for c in w.config.analysis.context.conditions)
    w.repository.result = configuration_with(w.config, conditions=conditions, test_queues=queues,
                                             plot_layout=parse_plot_templates(layout))
    w.controller.refresh_configuration()


def test_plot_prompt_cancel_retry_once_and_reset_on_change(recording_workbench):
    w = recording_workbench
    prompts = []
    answers = iter([False, True, False])

    def confirm(message):
        prompts.append(message)
        assert not w.states[-1][0]
        return next(answers)

    w.controller.bind_recording(replace(w.controller._recording, confirm_plot_warning=confirm))
    _set_loudness_units(w, ('sone', 'phon'))
    assert not prompts
    w.controller.start_recording()
    assert not w.requests and w.states[-1][0]
    assert prompts[0].count('请统一响度显示单位') == 1
    assert '热机 sone' in prompts[0] and '冷机 phon' in prompts[0]
    for _ in range(3):
        w.controller.start_recording()
        w.complete()
    assert len(prompts) == 2
    _set_loudness_units(w, ('phon', 'sone'))
    w.controller.start_recording()
    assert len(prompts) == 3 and len(w.requests) == 3


def test_full_cycle_plot_prompt_rechecks_configuration_before_start(cycle):
    w = cycle
    prompts = []

    def confirm(message):
        prompts.append(message)
        _set_loudness_units(w, ('sone', 'sone'))
        return True

    w.controller.bind_recording(replace(w.controller._recording, confirm_plot_warning=confirm))
    _set_loudness_units(w, ('sone', 'phon'))
    w.controller.start_recording()
    assert not w.requests and not w.controller.automatic_execution_busy
    w.controller.start_recording()
    assert len(prompts) == len(w.requests) == 1


@pytest.mark.parametrize("mode", ["per_condition", "full_cycle"])
def test_device_mismatch_shows_one_start_error(recording_workbench, mode):
    w = enable_cycle(recording_workbench) if mode == "full_cycle" else recording_workbench
    original = w.device.snapshot
    w.device.snapshot = replace(original, device=FrozenConfig.snapshot({**original.device, "name": "Other"}))
    w.controller.start_recording()
    assert not w.requests and not w.cleanup_problems
    assert len(w.problems) == 1
    assert w.problems[0].user_message == (
        "产品测试配置中的通道映射与当前硬件选择不匹配。\n请重新选择通道并保存。"
    )
    assert not w.controller.automatic_execution_busy
    if mode == "full_cycle":
        assert w.timer.callback is None


def test_capture_end_drives_next_condition_before_save_and_archive(cycle):
    w = cycle
    w.controller.start_recording()
    w.captured()
    assert w.timer.due == 102.5
    w.timer.fire(102.49)
    assert len(w.requests) == 1
    w.timer.fire(102.5)
    assert [r.station_group.condition_id for r in w.requests] == ["warm", "cold"]
    assert not w.archive_submissions
    w.captured(1, 102.6, 104.6)
    w.complete(1)
    assert w.controller.automatic_execution_busy
    w.complete(0)
    assert not w.controller.recording_busy
    assert w.timer.callback is None
    assert w.controller._condition_index == 0


def test_duplicate_start_timing_and_release_do_not_skip_conditions(cycle):
    w = cycle
    w.controller.start_recording()
    for _ in range(3):
        w.captured()
        w.controller.start_recording()
    w.timer.fire(102.5)
    assert len(w.requests) == 2
    w.captured(0)
    assert w.controller._condition_index == 1
    assert w.timer.callback is None


def test_waits_for_capture_release_and_service_capacity(cycle):
    w = cycle
    w.controller.start_recording()
    w.captured(release=False)
    w.timer.fire(102.5)
    assert len(w.requests) == 1
    w.service.can_start_recording = False
    w.captured()
    w.timer.fire(102.6)
    assert len(w.requests) == 1
    w.service.can_start_recording = True
    w.timer.fire(102.7)
    assert len(w.requests) == 2


def test_missing_capture_completion_event_stops_auto_but_preserves_saved_wav(cycle):
    w = cycle
    w.controller.start_recording()
    w.complete()
    assert not w.controller.automatic_execution_busy
    assert len(w.archive_submissions) == len(w.completions) == 1
    assert len(w.cleanup_problems) == 1
    assert w.timer.callback is None
    assert w.controller._condition_index == 0


@pytest.mark.parametrize("reason", ["stop", "config", "logout", "device"])
def test_invalidated_wait_cannot_restart_from_old_callback(cycle, reason):
    w = cycle
    w.controller.start_recording()
    w.captured()
    stale = w.timer.callback
    if reason == "stop":
        w.controller.stop_automatic_execution()
    elif reason == "config":
        w.repository.result = configuration_with(w.config, project_name="new")
        w.controller.refresh_configuration()
    elif reason == "logout":
        w.device.login_ready = False
        w.timer.fire(102.5)
    else:
        w.device.snapshot = replace(w.device.snapshot, generation=2)
        w.timer.fire(102.5)
    w.timer.now = 200
    stale()
    assert len(w.requests) == 1
    assert not w.controller.automatic_execution_busy
    w.complete()
    assert not w.controller.recording_busy


@pytest.mark.parametrize("outcome", ["failure", "cancelled"])
def test_failure_of_prior_finalizer_cancels_new_capture(cycle, outcome):
    w = cycle
    w.controller.start_recording()
    w.captured()
    w.timer.fire(102.5)
    w.complete(0, outcome=outcome)
    assert not w.controller.automatic_execution_busy
    assert w.cancellations == [w.requests[1].request_id]
    w.complete(1, outcome="cancelled")
    assert not w.controller.recording_busy


def test_second_admission_failure_resets_round(cycle):
    w = cycle
    w.controller.start_recording()
    w.captured()
    w.outcome.error = RuntimeError("device busy")
    w.timer.fire(102.5)
    assert not w.controller.automatic_execution_busy
    assert w.controller._condition_index == 0
    assert w.cleanup_problems


def test_identity_is_frozen_for_entire_cycle(cycle):
    w = cycle
    w.identity.serial = "008"
    w.controller.start_recording()
    w.identity.model = "changed"
    w.identity.serial = "changed"
    w.captured()
    w.timer.fire(102.5)
    first, second = w.requests
    assert all(r.station_group.stations[0].filename.endswith("_M-02_007_SN-008.wav")
               for r in (first, second))


@pytest.mark.parametrize("count,gap", [(1, .5), (2, 0), (3, .5)])
def test_configured_condition_count_and_zero_gap(cycle, count, gap):
    w = cycle
    conditions = w.config.recording.context.conditions[:count]
    if count == 3:
        conditions += (replace(conditions[0], condition_id="third", condition_name="third"),)
    w.config = configuration_with(w.config, conditions=conditions,
                                  execution=WorkbenchExecution("full_cycle", gap))
    w.repository.result = w.config
    w.controller.refresh_configuration()
    w.controller.start_recording()
    for index in range(count):
        end = 102.0 + index * (2 + gap)
        w.captured(index, end - 2, end)
        w.complete(index)
        if index < count - 1:
            assert len(w.requests) == index + 1  # Even zero gap uses the event loop.
            w.timer.fire(end + gap)
    assert len(w.requests) == count
    assert not w.controller.recording_busy


def test_manual_mode_does_not_advance_on_capture_event(recording_workbench):
    w = recording_workbench
    w.controller.start_recording()
    request = w.requests[0]
    timing = RecordingCaptureTiming(request.request_id, 1, 100, 102, request.target_samples)
    w.callbacks[0].capture_timing(SimpleNamespace(request=request), timing)
    w.callbacks[0].capture_available(SimpleNamespace(request=request), timing)
    assert w.controller._condition_index == 0
    assert w.controller.recording_busy
    w.complete()
    assert w.controller._condition_index == 1
    assert len(w.requests) == 1


def test_late_save_does_not_reset_newer_condition_display(cycle, monkeypatch):
    w = cycle
    starts = []
    monkeypatch.setattr(w.controller._plot_presenter, "recording_started",
                        lambda context, **kwargs: starts.append(context.request_id))
    w.controller.start_recording()
    w.callbacks[0].started(SimpleNamespace(request=w.requests[0]))
    w.captured()
    w.timer.fire(102.5)
    w.callbacks[1].started(SimpleNamespace(request=w.requests[1]))
    w.captured(1, 102.5, 104.5)
    w.complete(1)
    w.complete(0)
    assert starts == [r.request_id for r in w.requests]
    assert not w.controller._recording_started_ids


def test_counter_waits_for_both_archives_and_analysis_results(rounds):
    r = rounds
    w = enable_cycle(r.w)
    archives = []
    w.outcome.on_archive = lambda result, done: archives.append((result, done))
    w.controller.start_recording()
    w.captured()
    w.timer.fire(102.5)
    w.captured(1, 102.5, 104.5)
    w.complete(1)
    w.complete(0)
    r.assert_number(1)
    result, done = archives[0]
    done(result.request_id, None)
    r.deliver(*r.service.submissions[0]["tasks"])
    assert w.controller.automatic_execution_busy
    r.assert_number(1)
    result, done = archives[1]
    done(result.request_id, None)
    assert not w.controller.automatic_execution_busy
    r.assert_number(1)
    r.deliver(*r.service.submissions[1]["tasks"])
    r.assert_number(2)
    done(result.request_id, None)
    r.assert_number(2)


def test_late_analysis_rejection_stops_following_capture(rounds):
    r = rounds
    w = enable_cycle(r.w)
    w.controller.start_recording()
    w.captured()
    w.timer.fire(102.5)
    r.service.submit_batch = lambda payload: {
        "accepted": False, "accepted_task_ids": [], "issues": []}
    w.complete(0)
    assert not w.controller.automatic_execution_busy
    assert w.cancellations == [w.requests[1].request_id]
    w.complete(1, outcome="cancelled")
    r.assert_number(1)
    assert w.controller._recording_round is None


def test_device_change_stops_active_capture_without_waiting_for_completion(cycle):
    w = cycle
    w.controller.start_recording()
    w.device.snapshot = None
    w.controller.refresh_recording_state()
    assert not w.controller.automatic_execution_busy
    assert w.cancellations == [w.requests[0].request_id]
    w.complete(outcome="cancelled")
    assert not w.controller.recording_busy
