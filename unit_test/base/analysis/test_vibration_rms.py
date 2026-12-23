"""One recording, two signal types, independent input ranges and judgements."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from base.analysis.executor import execute_task
from base.analysis.input_adapter import build_analysis_batch
from base.analysis.wav_input import acoustic_volts, load_task_wav
from base.analysis_config_validation import vibration_rms_limits
from base.recording_process_protocol import RecordingResult
from base.vkinging_stores import VECalibrationStore
from base.vibration_recording import read_waveforms
from ui.sequence.workbench_result_state import _instance_cell
from unit_test.base.test_station_wav_capture import running_capture
from unit_test.base.test_workbench_recording_request import (
    config_files, recording_config, repository, request_for,
)


def _capture(recording_config, tmp_path, *, calibrated=True):
    recording, (one, two), device = recording_config
    dev = device.device.to_dict()
    store = VECalibrationStore(tmp_path / "registry.json")
    store.save_factor(dev, 7, v2pa_factor=2.0, calibrated_at="2026-12-08T00:00:00Z")
    vibration, microphone = one.channels
    vibration = replace(vibration, signal_type="acceleration", ve_range_index=4)
    microphone = replace(microphone, signal_type="sound_pressure", ve_range_index=2)
    stations = (replace(one, channels=(vibration, microphone)), replace(two, channels=(microphone,)))
    if calibrated:
        store.set_vibration_sensitivity(dev, 1, dict(value=100, unit="mV/(m/s²)", source="nominal"))
    request = request_for(recording, stations, device, "mixed-rms", ve_calibration_store=store)
    stage = tmp_path / "audio" / "not_labeled"
    stage.mkdir(parents=True)
    count = request.sample_rate // 5
    request = replace(request, station_group=replace(request.station_group, final_path=str(stage.parent)),
                      path=str(stage), target_samples=count, trim_samples=0, validation_thresholds={"enabled": False})
    data = np.zeros((count, 8), np.float32)
    data[:, 1] = .125
    data[count // 2::2, 1] += .25
    data[count // 2 + 1::2, 1] -= .25
    data[:, 7] = 1.5 * np.sin(2 * np.pi * 1000 * np.arange(count) / request.sample_rate)
    with running_capture(request) as (capture, _):
        assert capture.started.wait(3), capture.outcome
        for start in range(0, count, 1024):
            capture._native_stream.feed(data[start:start + 1024])
        result = capture.wait(5)
    assert isinstance(result, RecordingResult), result
    return result.station_files[0], data


def _batch(wav, directory, **limits):
    config = {
        "display_sequence": ["SPL", "RMS"],
        "SPL": dict(type="SPL", weighting="Z", analysis_channels=[1], limit_checked=True,
                    limit_metric="overall_spl", scalar_upper_value=150),
        "RMS": dict(type="VIBRATION_RMS", analysis_channels=[0], analysis_time_range_enabled=True,
                    analysis_start_time_sec=.1, analysis_end_time_sec=0, **limits),
    }
    return build_analysis_batch({
        "stations": [dict(station_id="s", channels=[
            dict(channel_name="振动", signal_type="acceleration", physical_channel_index=1),
            dict(channel_name="声学", signal_type="sound_pressure", physical_channel_index=7, v2pa_factor=2),
        ])],
        "conditions": [dict(condition_id="c", test_queue="mix")],
        "test_queues": {"mix": dict(analysis_channel_basis="wav", analysis_config=config)},
        "tasks": [dict(task_id="t", station_id="s", condition_id="c", wav_path=wav.path,
                       analysis_result_directory=str(directory))],
    })


@pytest.mark.parametrize("limits, expected", [
    ({"limit_checked": False}, None),
    ({"limit_checked": True, "upper_limit": 2.5, "lower_limit": 2.5}, "OK"),
    ({"limit_checked": True, "upper_limit": 2}, "NG"),
    ({"limit_checked": True, "lower_limit": 3}, "NG"),
])
def test_mixed_measurement(recording_config, tmp_path, limits, expected):
    wav, raw = _capture(recording_config, tmp_path)
    batch = _batch(wav, tmp_path, **limits)
    assert not batch.preparation_issues
    task, = batch.tasks
    samples, _, metadata = load_task_wav(task)
    np.testing.assert_allclose(samples[:, 1], raw[:, 7] / 2.5, atol=2e-7)
    np.testing.assert_allclose(acoustic_volts(samples[:, 1], 1, metadata), raw[:, 7], atol=4e-7)
    _, _, whole = read_waveforms(wav.path, wav.channels, {1: True})[1]
    assert whole == pytest.approx(2.5 / np.sqrt(2))
    early = []
    result = execute_task(task, on_judgement_ready=early.append)
    spl, rms = result["instance_results"]
    assert spl["judgement"] == "OK", spl.get("error")
    assert rms["metrics"]["rms"] == pytest.approx(2.5)
    assert rms["metrics"]["unit"] == "m/s²"
    assert rms["judgement"] == expected, rms["error"]
    assert _instance_cell(rms, None)[0] == "2.5 m/s²"
    assert result["judgement_summary"]["status"] == (expected or "OK")
    assert len(early[0]["instance_results"]) == (2 if expected else 1)
    artifact, = rms["artifacts"]
    assert artifact["status"] == "saved"
    assert "2.5" in Path(artifact["path"]).read_text(encoding="utf-8-sig")


@pytest.mark.parametrize("checked, status", [(True, "结果不完整"), (False, "OK")])
def test_missing_sensitivity_never_claims_an_acceleration(recording_config, tmp_path, checked, status):
    wav, _ = _capture(recording_config, tmp_path, calibrated=False)
    batch = _batch(wav, tmp_path, limit_checked=checked, upper_limit=3)
    result = execute_task(batch.tasks[0])
    spl, rms = result["instance_results"]
    assert spl["judgement"] == "OK"
    assert rms["error"]["stage"] == "calibration" and "灵敏度" in rms["error"]["message"]
    assert result["judgement_summary"]["status"] == status


@pytest.mark.parametrize("parameters", [
    {}, {"upper_limit": True}, {"lower_limit": -1}, {"lower_limit": 3, "upper_limit": 1},
    {"upper_limit": float("nan")}, {"lower_limit": float("inf")},
])
def test_bad_rms_limits(parameters):
    with pytest.raises(ValueError):
        vibration_rms_limits(dict(limit_checked=True, **parameters))


def test_preflight_requires_scale_only_for_judged_rms(recording_config, tmp_path):
    from types import SimpleNamespace
    from base.workbench_analysis_input import _check_analysis_input
    from base.wav_calibration_metadata import read_wav_calibration_metadata
    from base.recording_process_protocol import FrozenConfig
    from base.ai.evaluation import read_sample

    wav, raw = _capture(recording_config, tmp_path, calibrated=False)
    sample = {"path": wav.path, "channel": 1, "start": 0., "end": 0.}
    for unit, scale in (("wav", .4), ("Pa", 2.)):
        values, _ = read_sample(sample, {"unit": unit})
        np.testing.assert_allclose(values, raw[:, 7] * scale, atol=1e-6)
    plan = SimpleNamespace(station_id="s", calibration_metadata=FrozenConfig.snapshot(
        read_wav_calibration_metadata(wav.path)))
    context = SimpleNamespace(station_plans=[plan])
    for enabled in (True, False):
        batch = _batch(wav, tmp_path, limit_checked=enabled, upper_limit=3)
        problems = _check_analysis_input(context, batch, len(raw), 44100, planned=True)
        assert bool(problems) == enabled
        if enabled:
            assert "灵敏度" in problems[0].message
