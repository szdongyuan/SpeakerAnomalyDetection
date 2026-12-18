"""WAV-to-result acceptance of the develop loudness algorithm integration."""

import csv
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import time
import weakref

import numpy as np
import pytest
import soundfile as sf

from base.analysis import build_analysis_batch
from base.analysis.contracts import AnalysisChannel, AnalysisInstance, AnalysisTask
from base.analysis.executor import execute_task
from base.analysis.service import AnalysisService
from base.core_algorithm.sound_quality.service import run_sound_quality
from base.core_algorithm.sound_quality.loudness import LoudnessAnalyzer


@pytest.fixture
def loud_task(tmp_path):
    rate = 44100
    t = np.arange(int(0.7 * rate)) / rate
    tone = 0.02 * np.sin(2 * np.pi * 1000 * t)
    wav = tmp_path / "station.wav"
    sf.write(wav, np.column_stack((tone, 2 * tone)), rate, subtype="FLOAT")
    parameters = {
        "method": "per_segment", "analysis_channels": [0, 1],
        "advanced": {"curve_y_unit": "sone"},
        "display": {"curves": ["loudness_time", "specific_loudness_profile"]},
    }
    return AnalysisTask(
        "loud-task", "station-1", "工位1", "condition-1", "工况1",
        str(wav), str(tmp_path / "results"),
        (AnalysisChannel(0, "CH1", "sound_pressure", v2pa_factor=2.0),
         AnalysisChannel(1, "CH2", "sound_pressure", v2pa_factor=3.0)),
        tuple(AnalysisInstance("响度", "LOUD", ch, deepcopy(parameters)) for ch in (0, 1)),
    )


def test_compute_only_loudness_preserves_failed_judgement_and_other_channel(loud_task):
    config = deepcopy(loud_task.instances[0].parameters)
    config.update(limit_checked=True, limit_metric="max_transient", scalar_upper_enabled=True,
                  scalar_upper_value=1, scalar_lower_enabled=True, scalar_lower_value=100)
    current = replace(loud_task, persist_artifacts=False, analysis_result_directory=None,
                      instances=(replace(loud_task.instances[0], parameters=config), loud_task.instances[1]))
    result = execute_task(current)
    failed, good = result["instance_results"]
    assert result["execution_status"] == "结果不完整"
    assert failed["judgement_status"] == "failed" and failed["error"]["stage"] == "judgement"
    assert failed["metrics"] and failed["display_payload"]["loudness_display"]
    assert good["execution_status"] == "分析完成" and good["error"] is None
    assert all(item["artifacts"] == [] for item in result["instance_results"])
    assert not Path(loud_task.analysis_result_directory).exists()


def test_task_reuses_loudness_but_keeps_outputs_limits_and_tasks_separate(loud_task, monkeypatch):
    original = LoudnessAnalyzer.compute
    calls = []

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LoudnessAnalyzer, "compute", counted)
    first = loud_task.instances[0]
    config = deepcopy(first.parameters)
    config.update(limit_checked=True, limit_metric="max_transient",
                  scalar_upper_enabled=True, scalar_upper_value=0.001)
    config["advanced"]["curve_y_unit"] = "phon"
    second = replace(first, config_key="second", parameters=config)
    task = replace(loud_task, instances=(first, second))
    result = execute_task(task)
    assert len(calls) == 1
    a, b = result["instance_results"]
    assert a["judgement_status"] == "not_enabled"
    assert b["judgement"] == "NG"
    assert a["display_payload"]["y_unit"] == "sone"
    assert b["display_payload"]["y_unit"] == "phon"
    reverse = execute_task(replace(task, instances=(second, first)))
    assert reverse["instance_results"] == [b, a]
    assert len(calls) == 2  # A new task execution cannot inherit cached data.
    direct = execute_task(task, reuse_computations=False)
    assert direct == result
    assert len(calls) == 4


def test_shared_context_is_cleared_after_success_and_unexpected_exit(loud_task, monkeypatch):
    from base.analysis import executor
    from base.analysis_compute_context import TaskComputeContext

    contexts, arrays = [], []
    original = LoudnessAnalyzer.compute

    def context_factory():
        context = TaskComputeContext()
        contexts.append(context)
        return context

    def compute(self, *args, **kwargs):
        raw = original(self, *args, **kwargs)
        arrays.append(weakref.ref(raw.specific_loudness))
        return raw

    monkeypatch.setattr(executor, "TaskComputeContext", context_factory)
    monkeypatch.setattr(LoudnessAnalyzer, "compute", compute)
    result = execute_task(loud_task)
    assert result["execution_status"] == "分析完成"
    assert len(contexts[0]) == 0
    assert all(reference() is None for reference in arrays)

    def fail_serialization(*args):
        raise RuntimeError("serialization failed")

    monkeypatch.setattr(executor, "plain_data", fail_serialization)
    with pytest.raises(RuntimeError, match="serialization failed"):
        execute_task(loud_task)
    assert len(contexts[1]) == 0
    assert all(reference() is None for reference in arrays)
    result = execute_task(replace(loud_task, wav_path=loud_task.wav_path + ".missing"))
    assert result["execution_status"] != "分析完成"
    assert len(contexts) == 2  # WAV read failure never creates a context.


def test_equal_length_windows_on_same_channel_are_distinct(loud_task, monkeypatch):
    original = LoudnessAnalyzer.compute
    calls = []

    def counted(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LoudnessAnalyzer, "compute", counted)
    instances = []
    for start in (0.1, 0.2):
        first = loud_task.instances[0]
        parameters = deepcopy(first.parameters)
        parameters["advanced"].update(analysis_time_range_enabled=True,
                                      analysis_start_time_sec=start,
                                      analysis_end_time_sec=start + 0.3)
        instances.append(replace(first, config_key=str(start), parameters=parameters))
    result = execute_task(replace(loud_task, instances=tuple(instances)))
    assert result["execution_status"] == "分析完成"
    assert len(calls) == 2
    assert result["instance_results"][0]["display_payload"]["x"] != result["instance_results"][1]["display_payload"]["x"]


def test_shared_frontend_failure_does_not_stop_other_channel(loud_task, monkeypatch):
    original = LoudnessAnalyzer.compute
    calls = []

    def compute(self, *args, **kwargs):
        calls.append(kwargs["v2pa_factor"])
        if kwargs["v2pa_factor"] == 2.0:
            raise ValueError("bad frontend")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(LoudnessAnalyzer, "compute", compute)
    a, b = loud_task.instances
    result = execute_task(replace(loud_task, instances=(a, replace(a, config_key="duplicate"), b)))
    first, second, good = result["instance_results"]
    assert first["error"] == second["error"]
    assert good["execution_status"] == "分析完成"
    assert calls == [2.0, 3.0]
    assert result["execution_status"] == "结果不完整"


@pytest.mark.parametrize("method", ["per_segment", "time_varying_iso532_1"])
@pytest.mark.parametrize("unit", ["sone", "phon"])
def test_result_matches_source_service_on_each_calibrated_wav_column(loud_task, method, unit):
    config = deepcopy(loud_task.instances[0].parameters)
    config.update(method=method)
    config["advanced"].update(
        curve_y_unit=unit, analysis_time_range_enabled=True,
        analysis_start_time_sec=0.1, analysis_end_time_sec=0.6,
    )
    task = replace(loud_task, instances=tuple(replace(i, parameters=deepcopy(config)) for i in loud_task.instances))
    before = deepcopy(config)
    result = execute_task(task)
    assert result["execution_status"] == "分析完成", result
    signal, rate = sf.read(task.wav_path, dtype="float32", always_2d=True)
    for item in result["instance_results"]:
        ch = item["channel_index"]
        reference_config = deepcopy(config)
        reference_config["enabled"] = True
        reference_config["required_summary_metrics"] = [
            "steady_state_average_sone", "steady_state_average_phon",
            "max_transient_sone", "max_transient_phon",
        ]
        reference = run_sound_quality(signal[:, ch], rate, task.channels[ch].v2pa_factor,
            {"enabled": True, "items": {"LOUD": reference_config}}).loudness
        values = (reference.raw_result.loudness_sone if unit == "sone"
                  else reference.raw_result.loudness_level_phon)
        curve = item["display_payload"]
        np.testing.assert_allclose(curve["y"], values, rtol=1e-10)
        np.testing.assert_allclose(curve["x"], reference.raw_result.time_s + 0.1)
        presentation = curve['plot_curve']
        if method == 'per_segment':
            np.testing.assert_allclose(presentation['x'], np.r_[0.1, np.asarray(curve['x']), 0.6])
            np.testing.assert_allclose(presentation['y'], np.r_[values[0], values, values[-1]])
        else:
            np.testing.assert_allclose(presentation['x'], curve['x'])
            np.testing.assert_allclose(presentation['y'], values)
        for key in reference_config["required_summary_metrics"]:
            assert item["metrics"][key] == pytest.approx(reference.summary[key], rel=1e-10)
        assert curve["y_unit"] == unit and curve["x_unit"] == "s"
        assert item["metrics"]["analysis_start_time_sec"] == pytest.approx(0.1)
        assert item["judgement_status"] == "not_enabled"
        assert all(a["status"] == "saved" for a in item["artifacts"])
        curve_file = next(a["path"] for a in item["artifacts"] if a["kind"] == "curve_csv")
        with open(curve_file, encoding="utf-8-sig", newline="") as stream:
            header, *rows = csv.reader(stream)
        assert header == ["时间(s)", f"响度{unit}", f"下限{unit}", f"上限{unit}"]
        np.testing.assert_allclose([float(row[1]) for row in rows], values, rtol=1e-9)
        assert len(rows) == len(curve["x"])
    assert config == before
    assert result["instance_results"][1]["metrics"]["steady_state_average_sone"] > result["instance_results"][0]["metrics"]["steady_state_average_sone"]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("metric", ["curve_y", "steady_state_average", "max_transient"])
@pytest.mark.parametrize("limit_unit,upper,expected", [("sone", 0.001, "NG"), ("phon", 200.0, "OK")])
def test_thresholds_use_their_own_unit_and_hidden_summary_metrics(loud_task, metric, limit_unit, upper, expected):
    config = {
        "method": "per_segment", "display": {"curves": [], "summary_metrics": []},
        "advanced": {"curve_y_unit": "sone"}, "curve_limit_unit": limit_unit,
        "limit_checked": True, "limit_metric": metric,
        "limit_mode": "manual", "manual_input_mode": "constant",
        "constant_upper_enabled": True, "constant_upper_value": upper,
        "constant_lower_enabled": False,
        "scalar_upper_enabled": True, "scalar_upper_value": upper,
        "scalar_lower_enabled": False,
    }
    task = replace(loud_task, instances=(replace(loud_task.instances[0], parameters=config),))
    item, = execute_task(task)["instance_results"]
    assert item["execution_status"] == "分析完成", item
    assert item["judgement_status"] == "completed" and item["judgement"] == expected
    assert item["metrics"]["limit_unit"] == limit_unit
    if expected == "NG":
        assert item["violations"][0]["deviation_unit"] == limit_unit
    if metric == "curve_y" and limit_unit == "phon":
        assert item["display_payload"]["upper"] == []  # Never draw phon bounds on sone.
    with open(item["artifacts"][0]["path"], encoding="utf-8-sig", newline="") as stream:
        row, = csv.DictReader(stream)
    assert row["判定结果"] == expected


@pytest.mark.parametrize("problem,stage", [
    ("calibration", "calibration"), ("signal_type", "validation"),
    ("range", "validation"), ("method", "calculation"), ("limits", "judgement"),
])
def test_failure_preserves_other_channel_result(loud_task, problem, stage):
    task = loud_task
    config = deepcopy(task.instances[0].parameters)
    if problem == "calibration":
        task = replace(task, channels=(replace(task.channels[0], v2pa_factor=None), task.channels[1]))
    elif problem == "signal_type":
        task = replace(task, channels=(replace(task.channels[0], signal_type="acceleration"), task.channels[1]))
    elif problem == "range":
        config["advanced"].update(analysis_time_range_enabled=True, analysis_start_time_sec=0, analysis_end_time_sec=1.0)
    elif problem == "method":
        config["method"] = "unknown"
    else:
        config.update(limit_checked=True, limit_metric="max_transient", scalar_upper_enabled=True,
                      scalar_upper_value=1, scalar_lower_enabled=True, scalar_lower_value=100)
    task = replace(task, instances=(replace(task.instances[0], parameters=config), task.instances[1]))
    result = execute_task(task)
    failed, good = result["instance_results"]
    assert result["execution_status"] == "结果不完整"
    assert failed["error"]["stage"] == stage
    assert good["execution_status"] == "分析完成" and good["error"] is None


def test_silence_is_valid_zero_loudness_and_nonfinite_samples_fail(loud_task):
    samples, rate = sf.read(loud_task.wav_path, dtype="float32", always_2d=True)
    samples[:, 0] = 0
    samples[10, 1] = np.nan
    sf.write(loud_task.wav_path, samples, rate, subtype="FLOAT")
    silence, invalid = execute_task(loud_task)["instance_results"]
    assert silence["execution_status"] == "分析完成"
    assert silence["metrics"]["steady_state_average_sone"] == 0
    assert silence["metrics"]["max_transient_sone"] == 0
    assert invalid["execution_status"] == "分析失败"
    assert invalid["error"]["stage"] == "validation"


def test_shared_summary_retains_measured_channel_when_other_judgement_fails(loud_task, monkeypatch):
    from base.analysis import executor

    config = {**loud_task.instances[0].parameters, "limit_checked": True,
              "limit_metric": "max_transient", "curve_limit_unit": "phon",
              "scalar_upper_enabled": True, "scalar_upper_value": 200}
    evaluate = executor.evaluate_instance

    def evaluate_channel(instance, calculation):
        if instance.channel_index == 0:
            raise ValueError("no valid judgement")
        return evaluate(instance, calculation)

    monkeypatch.setattr(executor, "evaluate_instance", evaluate_channel)
    items = tuple(replace(i, parameters=config) for i in loud_task.instances)
    first, second = execute_task(replace(loud_task, instances=items))["instance_results"]
    summary = second["artifacts"][0]
    assert first["artifacts"][0] == summary and summary["status"] == "saved"
    with open(summary["path"], encoding="utf-8-sig", newline="") as stream:
        failed, passed = csv.DictReader(stream)
    assert (failed["通道"], failed["判定结果"], failed["上限phon"]) == ("CH1", "判定失败", "")
    assert (passed["通道"], passed["判定结果"], float(passed["上限phon"])) == ("CH2", "OK", 200)


def _payload(task):
    return {
        "stations": [{"station_id": task.station_id, "channels": [
            {"channel_name": c.channel_name, "signal_type": c.signal_type, "v2pa_factor": c.v2pa_factor}
            for c in task.channels]}],
        "conditions": [{"condition_id": task.condition_id}],
        "tasks": [{"task_id": task.task_id, "station_id": task.station_id, "condition_id": task.condition_id,
                   "wav_path": task.wav_path, "analysis_result_directory": task.analysis_result_directory,
                   "analysis_config": {"display_sequence": ["响度"], "响度": {
                       **task.instances[0].parameters, "type": "LOUD"}}}],
    }


def test_batch_admits_loudness_and_resident_worker_returns_real_results(loud_task):
    payload = _payload(loud_task)
    batch = build_analysis_batch(payload)
    assert not batch.preparation_issues
    assert [i.channel_index for i in batch.tasks[0].instances] == [0, 1]
    service = AnalysisService()

    def pump(predicate):
        deadline = time.monotonic() + 40
        events = []
        while time.monotonic() < deadline:
            events.extend(service.poll_events())
            if predicate(events):
                return events
            time.sleep(0.01)
        pytest.fail(f"Worker timed out: {service.station_states}")

    try:
        assert service.sync_stations([loud_task.station_id])["accepted"]
        pump(lambda _: service.station_states[loud_task.station_id]["state"] == "ready")
        assert service.submit_batch(payload)["accepted"]
        events = pump(lambda events: any(e["event_type"] == "task_result" for e in events))
        result, = [e["payload"] for e in events if e["event_type"] == "task_result"]
        assert result["execution_status"] == "分析完成", result
        assert len(result["instance_results"]) == 2
    finally:
        service.shutdown()
        pump(lambda events: any(e["event_type"] == "service_closed" for e in events))


@pytest.mark.parametrize("reference", ["ref1", "ref2", "ref3", "ref4", ""])
@pytest.mark.parametrize("mode", ["steady_average", "max_loudness"])
def test_profile_csv_contributions_and_saved_view(loud_task, reference, mode):
    from base.audio_analysis_result_source import discover_recording_results, read_saved_selection
    from base.core_algorithm.sound_quality.service import interpolate_ref_line
    from consts.acoustic_analysis.specific_consts.loudness_reference_consts import SSTS_SPECIFIC_LOUDNESS_REF_LINES

    key = "specific_loudness_summed_exceedance"
    config = {"display": {"curves": ["specific_loudness_profile"], "summary_metrics": [key]},
              "advanced": {"specific_loudness_profile_mode": mode, "curve_y_unit": "phon",
                           "specific_loudness_exceedance_ref_line": reference,
                           "specific_loudness_exceedance_threshold_sone_per_bark": .01}}
    wav = Path(loud_task.wav_path).parent / "audio" / "OK" / "test.wav"
    wav.parent.mkdir(parents=True)
    Path(loud_task.wav_path).rename(wav)
    task = replace(loud_task, wav_path=str(wav), analysis_result_directory=str(wav.parents[2]),
                   instances=tuple(replace(i, parameters=config) for i in loud_task.instances))
    results = execute_task(task)["instance_results"]
    view, = discover_recording_results(wav).items
    for item in results:
        assert not item["judgement_required"] and item["judgement"] is None
        files = {a["kind"]: Path(a["path"]) for a in item["artifacts"]}
        display = item["display_payload"]["loudness_display"]
        profile, = display["curves"]
        card, = display["summary_cards"]
        assert card["unit"] == "cSones"
        with files["specific_loudness_csv"].open(encoding="utf-8-sig", newline="") as stream:
            header, *rows = csv.reader(stream)
        assert header[-1] == "超限贡献量(cSones)"
        x, y, limits, contributions = np.asarray(rows, dtype=float).T
        np.testing.assert_allclose(x, profile["x"])
        np.testing.assert_allclose(y, profile["y"])
        expected = interpolate_ref_line(x, SSTS_SPECIFIC_LOUDNESS_REF_LINES[reference]) if reference else .01
        np.testing.assert_allclose(limits, expected)
        np.testing.assert_allclose(contributions, np.maximum(y - expected, 0) * np.median(np.diff(x)) * 100)
        assert sum(contributions) == pytest.approx(item["metrics"][key] * 100)
        assert card["value"] == pytest.approx(sum(contributions))
        saved = read_saved_selection(view, f"CH{item['channel_index'] + 1}")
        assert not saved.issues
        assert {c.x_unit for c in saved.curves} == {"s", "Bark"}
        metric, = [m for m in saved.metrics if m.unit == "cSones"]
        assert float(metric.value) == pytest.approx(sum(contributions))
        profile_info = metric.loudness_profile
        assert profile_info.mode == ("最大响度时刻" if mode == "max_loudness" else "稳态平均")
        assert profile_info.reference_curve == reference.capitalize()
        assert profile_info.fixed_limit == ("" if reference else "0.01")


def test_profile_csv_opt_in_independent_of_exceedance(loud_task):
    for show_profile, show_excess in [(True, False), (False, True), (False, False)]:
        key = "specific_loudness_summed_exceedance"
        config = {"display": {"curves": ["specific_loudness_profile"] if show_profile else [],
                              "summary_metrics": [key] if show_excess else []},
                  "advanced": {"specific_loudness_exceedance_ref_line": "ref1"}}
        instance = replace(loud_task.instances[0], parameters=config, config_key=f"L{show_profile}{show_excess}")
        item, = execute_task(replace(loud_task, instances=(instance,)))["instance_results"]
        files = {a["kind"]: Path(a["path"]) for a in item["artifacts"]}
        assert "curve_csv" in files and ("specific_loudness_csv" in files) == show_profile
        with files["loudness_summary_csv"].open(encoding="utf-8-sig", newline="") as stream:
            summary = next(csv.DictReader(stream))
        assert ("特征响度超限总量(cSones)" in summary) == show_excess
        assert ("参考限值类型" in summary) == show_excess
        assert ("特征响度曲线口径" in summary) == (show_profile or show_excess)
        if show_profile or show_excess:
            assert summary["特征响度曲线口径"] == "稳态平均"
        if show_profile:
            with files["specific_loudness_csv"].open(encoding="utf-8-sig", newline="") as stream:
                header, *rows = csv.reader(stream)
            assert rows and all(row[2:] == ["", ""] for row in rows)


@pytest.mark.parametrize("upper,verdict", [(0.001, "NG"), (1000, "OK")])
def test_exceedance_calculation_never_changes_time_judgement(loud_task, upper, verdict):
    instance = loud_task.instances[0]
    config = dict(instance.parameters, limit_checked=True, limit_metric="curve_y", limit_mode="manual",
                  manual_input_mode="constant", constant_upper_enabled=True, constant_upper_value=upper,
                  advanced={"specific_loudness_exceedance_ref_line": "ref1"})
    display = dict(config["display"], summary_metrics=["specific_loudness_summed_exceedance"])
    instances = (replace(instance, parameters=config),
                 replace(instance, config_key="with-reference", parameters=dict(config, display=display)))
    before, after = execute_task(replace(loud_task, instances=instances))["instance_results"]
    assert before["judgement"] == after["judgement"] == verdict
    assert before["violations"] == after["violations"]
    assert before["judgement_basis"] == after["judgement_basis"]
    assert after["metrics"]["specific_loudness_summed_exceedance"] > 0
