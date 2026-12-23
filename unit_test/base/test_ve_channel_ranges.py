"""Per-input VE range routing, immutable requests and recorded voltage provenance."""

from dataclasses import replace
import pickle
import threading

import numpy as np
import pytest
import soundfile as sf

from base.recording_process_protocol import (
    FrozenConfig, RecordingFailure, RecordingResult, VePrewarmRequest, VeReleaseOutcome,
)
from base.vibration_recording import read_waveforms
from base.vkinging_capture import VkingingInputStream
from base.vkinging_input import channel_voltage_limits, iepe_channel_groups, ve_acquisition_signature
from base.vkinging_resource import VeResourceConfigurationError
from base.vkinging_stores import VECalibrationStore
from base.vkinging_wav_metadata import validate_ve_wav_metadata
from base.wav_calibration_metadata import read_wav_calibration_metadata, resolve_wav_channel_v2pa_factor
from base.wav_pcm24 import quantize_pcm24
from base.workbench_recording_request import WorkbenchRecordingRequestError
from consts.wav_format_consts import PCM24_SCALE
from unit_test.base.test_motor_workbench_config import config_files, repository
from unit_test.base.test_station_wav_capture import running_capture
from unit_test.base.test_vkinging_resource import controller_for
from unit_test.base.test_workbench_recording_request import (
    ChangingCalibrationStore, recording_config, recording_with, request_for, with_detail,
)
from unit_test.base.vkinging_fakes import CaptureSDK, device_info


@pytest.fixture
def mixed_request(recording_config, tmp_path):
    recording, (one, two), device = recording_config
    vibration = replace(one.channels[0], signal_type="acceleration", ve_range_index=4)
    mic = replace(one.channels[1], signal_type="sound_pressure", ve_range_index=1)
    stations = (replace(one, channels=(vibration, mic)), replace(two, channels=(mic,)))
    store = VECalibrationStore(tmp_path / "registry.json")
    store.save_factor(device.device, 7, v2pa_factor=17.0, calibrated_at="2026-12-08T00:00:00Z")
    store.set_vibration_sensitivity(device.device, 1, dict(value=100.0, unit="mV/g", source="nominal"))
    request = request_for(recording, stations, device, "mixed", ve_calibration_store=store)
    stage = tmp_path / "stage"
    stage.mkdir()
    return replace(request, station_group=replace(request.station_group, final_path=str(tmp_path)),
                   path=str(stage), target_samples=4, trim_samples=0, validation_thresholds={"enabled": False})


def test_range_conflict_precedes_calibration(recording_config):
    recording, (one, two), device = recording_config
    store = ChangingCalibrationStore()
    two = replace(two, channels=(replace(two.channels[0], ve_range_index=3),))
    with pytest.raises(WorkbenchRecordingRequestError, match="AIN8.*不一致"):
        request_for(recording, (one, two), device, "conflict", ve_calibration_store=store)
    assert store.reads == 0


@pytest.mark.parametrize("mic_type", ["sound_pressure", "audio"])
def test_signal_conflict_precedes_calibration(recording_config, tmp_path, monkeypatch, mic_type):
    recording, (one, two), device = recording_config
    one = replace(one, channels=(replace(one.channels[1], signal_type=mic_type),))
    two = replace(two, channels=(replace(two.channels[0], signal_type="acceleration"),))
    store = VECalibrationStore(tmp_path / "registry.json")
    monkeypatch.setattr(store, "observe", lambda _: pytest.fail("conflict must precede calibration"))
    with pytest.raises(WorkbenchRecordingRequestError) as caught:
        request_for(recording, (one, two), device, "conflict", ve_calibration_store=store)
    message = caught.value.user_message
    assert recording.context.conditions[0].condition_name in message and "AIN8" in message
    assert f"「{one.station_name}」设为麦克风" in message
    assert f"「{two.station_name}」设为振动" in message


def test_inactive_station_cannot_conflict_with_recording(recording_config):
    recording, (one, two), device = recording_config
    recording = recording_with(recording, applicable_station_ids=(one.station_id,))
    two = replace(two, channels=(replace(two.channels[0], signal_type="acceleration"),))
    request = request_for(recording, (one, two), device, "single", ve_calibration_store=ChangingCalibrationStore())
    assert [s.station_id for s in request.station_group.stations] == [one.station_id]


def test_unmapped_channels_use_device_default_and_ignore_legacy_queue_range(recording_config):
    recording, (one, two), device = recording_config
    recording = with_detail(recording, total_time=1, ve_range_index=2)
    device = replace(device, channels=(7, 1, 4),
                     device=FrozenConfig.snapshot(device_info(physical_channels=[7, 1, 4])))
    one = replace(one, channels=(replace(one.channels[0], signal_type="sound_pressure", ve_range_index=6),
                                 replace(one.channels[1], signal_type="sound_pressure")))
    request = request_for(recording, (one, two), device, "range", ve_calibration_store=ChangingCalibrationStore())
    assert channel_voltage_limits(request.device, request.channels) == (10., .02, 10.)
    assert tuple(iepe_channel_groups(request, "Dev")) == (
        ("Dev/AIN8", 10.), ("Dev/AIN2", .02), ("Dev/AIN5", 10.))
    assert request.station_group.stations[1].calibration_metadata["schema_version"] == 4


def test_frozen_ranges_match_routing_and_wire_signature(mixed_request):
    request = mixed_request
    warm = VePrewarmRequest.create("warm", request.device, request.channels, request.sample_rate, attempt=1)
    signature = warm.signature
    assert signature[-2:] == ((-5., -.5), (5., .5))
    assert pickle.loads(pickle.dumps(VeReleaseOutcome(1, signature))).released_signature == signature
    swapped = {**request.device, "channel_range_indices": ((7, 4), (1, 1))}
    assert signature != ve_acquisition_signature(swapped, request.channels, request.sample_rate)
    with pytest.raises(ValueError, match="metadata acquisition"):
        replace(request, device=swapped)
    with pytest.raises(ValueError, match="ranges"):
        VeReleaseOutcome(1, (*signature[:-1], (.5,)))
    with pytest.raises(ValueError, match="unique"):
        replace(request, device={**request.device, "channel_range_indices": ((1, 2), (1, 3))})


@pytest.mark.parametrize("overrange", [None, 1, 7])
def test_pcm24_round_trip_and_quality(mixed_request, overrange):
    request = mixed_request
    data = np.zeros((4, 8), np.float32)
    data[:, 1] = [-.25, .125, .25, -.125]
    data[:, 7] = [-2.5, 1.25, 2.5, -1.25]
    if overrange is not None:
        data[1, overrange] = .6 if overrange == 1 else 5.1
    with running_capture(request) as (capture, _):
        assert capture.started.wait(3), capture.outcome
        capture._native_stream.feed(data)
        result = capture.wait(5)
    if overrange is not None:
        assert isinstance(result, RecordingFailure)
        assert f"AIN{overrange + 1}" in result.message and "超过录制量程" in result.message
        return
    assert isinstance(result, RecordingResult), result
    mixed, mic = result.station_files
    expected = quantize_pcm24(data[:, 7] / 5)
    for index, wav in enumerate((mixed, mic)):
        samples, _ = sf.read(wav.path, dtype="float32", always_2d=True)
        np.testing.assert_array_equal(samples[:, -1], expected)
        metadata = read_wav_calibration_metadata(wav.path)
        assert metadata["schema_version"] == 4 and "range_max" not in metadata["acquisition"]
        column = metadata["recorded_channels"][-1]
        assert column["volts_per_count"] == 5 / PCM24_SCALE
        assert resolve_wav_channel_v2pa_factor(metadata, samples.shape[1] - 1).factor == 17
        assert capture._station_output.files[index].quality.finish({"enabled": False}).peak == .5
        column["volts_per_count"] *= 2
        with pytest.raises(ValueError, match="volts_per_count"):
            validate_ve_wav_metadata(metadata)
    curve, unit, _ = read_waveforms(mixed.path, mixed.channels, {1: True})[1]
    assert unit == "m/s²"
    np.testing.assert_allclose(curve["y"], data[:, 1] * 98.0665, rtol=1e-6)


class AppendChannelsSDK(CaptureSDK):
    def create_task(self, task):
        super().create_task(task)
        self._selected_physical_channels = ()

    def create_iepe_voltage_channel(self, task, channels, **kwargs):
        previous = self._selected_physical_channels
        super().create_iepe_voltage_channel(task, channels, **kwargs)
        self._selected_physical_channels = previous + self._selected_physical_channels


@pytest.mark.parametrize("persistent", [False, True])
def test_one_sdk_task_with_separate_ranges_and_order(mixed_request, persistent):
    sdk = AppendChannelsSDK()
    blocks, failures = [], []
    options = dict(request=mixed_request, callback=lambda block, *_: blocks.append(block.copy()),
                   fail=lambda *args: failures.append(args), stop_event=threading.Event())
    if persistent:
        controller, _ = controller_for(lambda: sdk)
        stream = controller.stream(**options)
    else:
        stream = VkingingInputStream(**options, sdk_factory=lambda: sdk)
    try:
        assert stream.start()
        assert (stream.completed if persistent else stream.done).wait(2)
        if persistent:
            warm = VePrewarmRequest.create("warm", device_info(), mixed_request.channels, 51200, attempt=1)
            with pytest.raises(VeResourceConfigurationError, match="incompatible"):
                controller.prewarm(request=warm, fail=lambda *_: None)
    finally:
        stream.close()
        if persistent:
            controller.release(1)
    assert not failures
    assert sdk.calls("create_task") == sdk.calls("start_task") == sdk.calls("clear_task") == 1
    calls = [e for e in sdk.trace if e["operation"] == "create_iepe_voltage_channel"]
    assert [(e["args"][1], e["kwargs"]["range_max"]) for e in calls] == [
        ("FreshDev/AIN8", 5.), ("FreshDev/AIN2", .5)]
    np.testing.assert_array_equal(blocks[0][0, [7, 1]], [8.25, 2.5])
