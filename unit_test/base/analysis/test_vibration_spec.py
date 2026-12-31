"""Calibration, units and output isolation for the optional vibration spectrogram."""

from dataclasses import replace
import json

import numpy as np
import pytest

from base.analysis.contracts import AnalysisInstance
from base.analysis.executor import _worker_result_data, execute_task
from base.analysis.process_manager import AnalysisProcessManager
from base.analysis_config_validation import validate_vibration_spec
from base.core_algorithm.vibration.spectrogram import acceleration_spectrogram
from unit_test.base.analysis.test_process_manager import wait_ready, wait_result
from unit_test.base.analysis.test_vibration_rms import _batch, _capture
from unit_test.base.test_workbench_recording_request import config_files, recording_config, repository


@pytest.mark.parametrize("window", ["hann", "hamming", "blackman"])
@pytest.mark.parametrize("size", [2048, 4096, 8192])
def test_bin_centred_peak_amplitude_is_independent_of_window_and_size(window, size):
    time = np.arange(24000) / 48000
    signal = np.where(time < .25, .1 * np.sin(2 * np.pi * 375 * time),
                      2 * np.sin(2 * np.pi * 750 * time))
    f, t, db = acceleration_spectrogram(signal, 48000, dict(n_fft=size, window_func=window))
    assert db.shape == (size // 2 + 1, len(t))
    np.testing.assert_allclose(np.diff(t), 256 / 48000)
    for when, hz, peak in ((.125, 375, .1), (.375, 750, 2)):
        frame = db[:, np.argmin(abs(t - when))]
        assert f[np.argmax(frame)] == hz
        assert frame.max() == pytest.approx(20 * np.log10(peak), abs=2e-5)


def test_dc_and_nyquist_not_doubled_and_silence_is_finite():
    for signal, index in ((np.ones(8192), 0), ((-1.) ** np.arange(8192), -1)):
        _, _, db = acceleration_spectrogram(signal, 48000, {})
        assert db[index, 12] == pytest.approx(0, abs=1e-5)
    _, _, silent = acceleration_spectrogram(np.zeros(128), 44100, {})
    np.testing.assert_allclose(silent, -240, atol=5e-5)


@pytest.mark.parametrize("bad", [dict(limit_checked=True), dict(freq_scale_type="log"),
                                  dict(n_fft=0), dict(n_fft=128, hop_length=256), dict(window_func="bad")])
def test_reject_invalid_parameters(bad):
    with pytest.raises(ValueError):
        validate_vibration_spec(bad)


@pytest.mark.parametrize("calibrated", [True, False])
def test_added_display_item_keeps_existing_verdict_results_and_csv(recording_config, tmp_path, calibrated):
    wav, _ = _capture(recording_config, tmp_path, calibrated=calibrated)
    task, = _batch(wav, tmp_path, limit_checked=False).tasks
    baseline = execute_task(task)
    files = {p: p.read_bytes() for p in tmp_path.rglob("*.csv")}
    assert files
    item = AnalysisInstance("Vib", "VIBRATION_SPEC", 0, dict(
        analysis_time_range_enabled=True, analysis_start_time_sec=.1, analysis_end_time_sec=0,
    ))
    task = replace(task, instances=(item, *task.instances), execution_order="judgement_first")
    early = []
    actual = execute_task(task, on_judgement_ready=early.append)
    json.dumps(actual, allow_nan=False)
    assert actual["judgement_summary"] == baseline["judgement_summary"]
    assert actual["instance_results"][1:] == baseline["instance_results"]
    assert files == {p: p.read_bytes() for p in tmp_path.rglob("*.csv")}
    assert [i["analysis_type"] for i in early[0]["instance_results"]] == ["SPL"]
    spec = actual["instance_results"][0]
    assert not spec["judgement_required"] and not spec["artifacts"]
    if not calibrated:
        assert spec["error"]["stage"] == "calibration"
        assert spec["display_payload"] is None
        return
    assert spec["error"] is None and spec["judgement_status"] == "not_enabled"
    assert "reference_pa" not in spec["metrics"]
    assert spec["metrics"]["unit"] == "dB re 1 m/s² (peak)"
    matrix = spec["display_payload"]
    assert matrix["time_s"][0] == pytest.approx(.1)
    assert matrix["values_db"][-1][8] == pytest.approx(20 * np.log10(2.5), abs=.001)
    hidden = execute_task(replace(task, display_instances=frozenset()))
    assert hidden["instance_results"][0]["display_payload"] is None
    assert hidden["instance_results"][0]["metrics"] == spec["metrics"]


def test_worker_only_preserves_requested_vibration_matrices(recording_config, tmp_path):
    wav, _ = _capture(recording_config, tmp_path)
    task, = _batch(wav, tmp_path, limit_checked=False).tasks
    vibration = AnalysisInstance("Vib", "VIBRATION_SPEC", 0, {})
    acoustic = AnalysisInstance("Sound", "Spec", 1, dict(n_fft=1024, hop_length=256))
    items = (vibration, acoustic, *task.instances)
    requested = frozenset((i.config_key, i.analysis_type, i.channel_index) for i in items)
    task = replace(task, instances=items, display_instances=requested, execution_order="judgement_first")
    expected = execute_task(task)
    json.dumps(expected, allow_nan=False)
    assert all(item["error"] is None for item in expected["instance_results"])

    manager = AnalysisProcessManager(task.station_id)
    try:
        pid = manager.start()
        wait_ready(manager)
        manager.submit(task)
        actual, _ = wait_result(manager, task.task_id)
        history = replace(task, task_id="history", display_instances=None,
                          stream_item_results=True, persist_artifacts=False)
        manager.submit(history)
        replay, events = wait_result(manager, history.task_id)
        streamed = [event["payload"] for event in events if event["event_type"] == "item_result"]
        assert [event["config_key"] for event in streamed] == ["Vib", "Sound", "SPL"]
        reference = expected["instance_results"][0]["display_payload"]
        for message in (streamed[0], replay):
            payload = message["instance_results"][0]["display_payload"]
            values = payload["values_db"]
            assert isinstance(values, np.ndarray) and values.dtype == np.float32
            assert dict(payload, values_db=values.tolist()) == reference
        for message in (streamed[1], replay):
            sound = next(i for i in message["instance_results"] if i["config_key"] == "Sound")
            assert isinstance(sound["display_payload"]["values_db"], list)
        assert replay["judgement_summary"] == expected["judgement_summary"]
        assert all(not item["artifacts"] for item in replay["instance_results"])
        assert manager.pid == pid
    finally:
        manager.close(timeout=5, terminate_timeout=2)

    payload = actual["instance_results"][0]["display_payload"]
    values = payload["values_db"]
    assert isinstance(values, np.ndarray) and values.dtype == np.float32
    assert isinstance(actual["instance_results"][1]["display_payload"]["values_db"], list)
    payload["values_db"] = values.tolist()
    assert actual == expected

    direct_items = []
    direct = execute_task(history, on_item_result=direct_items.append)
    json.dumps([direct, direct_items], allow_nan=False)
    assert direct_items[0]["instance_results"][0]["display_payload"] == reference

    hidden = execute_task(replace(task, display_instances=frozenset()), worker_transport=True)
    assert all(item["display_payload"] is None for item in hidden["instance_results"])


def test_worker_keeps_only_finite_matrices_without_changing_source():
    good = np.array([[0.0, -70.0]], dtype=np.float32)
    bad = np.array([[np.nan, np.inf]], dtype=np.float32)
    items = [
        dict(analysis_type="VIBRATION_SPEC", display_payload=dict(values_db=matrix))
        for matrix in (good, bad)
    ]
    items.append(dict(analysis_type="VIBRATION_SPEC", display_payload=None))
    data = _worker_result_data(dict(instance_results=items))["instance_results"]
    assert data[0]["display_payload"]["values_db"] is good
    assert data[1]["display_payload"]["values_db"] == [[None, None]]
    assert data[2]["display_payload"] is None
    assert items[0]["display_payload"]["values_db"] is good
    assert items[1]["display_payload"]["values_db"] is bad
