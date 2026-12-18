"""Migration identity and real FLUC input/calibration/result contracts."""

import csv
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from threadpoolctl import threadpool_limits

from base.audio_analysis_result_source import discover_recording_results, read_saved_selection
from base.analysis import build_analysis_batch
from base.analysis.contracts import AnalysisChannel, AnalysisInstance, AnalysisTask
from base.analysis.executor import execute_task
from base.analysis.evaluation import evaluate_instance
from base.analysis_algorithm_adapters import calculate_analysis_instance
from base.analysis_artifact_names import parse_csv_artifact
from base.core_algorithm.sound_quality import fluctuation as core
from base.core_algorithm.sound_quality import sottek_hearing_model as hearing_model
from base.core_algorithm.sound_quality.loudness import LoudnessAnalyzer
from consts.acoustic_analysis.specific_consts import sottek_hearing_consts, fluctuation_consts


@pytest.fixture(autouse=True)
def single_blas_thread():
    with threadpool_limits(limits=1):
        yield


def am_sound(rate, seconds):
    time = np.arange(round(rate * seconds)) / rate
    return .02 / np.sqrt(.75) * (1 + np.cos(2 * np.pi * 4 * time)) * np.sin(2 * np.pi * 1000 * time)


@pytest.mark.parametrize("module,sha", [
    (core, "b7aa006fcc3bd9067fd03788171dd6838d11554fec4f992f281031052efa5259"),
    (hearing_model, "652f662871d537290bbcf61dee0467150526cf3f9b51f471f92031ed8fb2a118"),
    (sottek_hearing_consts, "b906a6550b7bc53e9cf5df29bc3ecd48314a4284253c6a8b8cb91e53739133c2"),
    (fluctuation_consts, "eb595abe562af2a56086d705111e5ef08995927804059697422edc8ed08f064a"),
])
def test_locked_core_is_unchanged(module, sha):
    source = Path(module.__file__).read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(source).hexdigest() == sha


@pytest.mark.parametrize("field,baseline", [("free", .9957942716875695), ("diffuse", .9992274608386128)])
def test_migration_matches_audited_calibration_baseline(field, baseline):
    result = core.compute_fluctuation_strength(am_sound(48000, 16), 48000, field_type=field)
    assert result.fluctuation_strength_vacil == pytest.approx(baseline, abs=1e-9)


@pytest.mark.parametrize("shape", [(48000, 2), (2, 48000)])
def test_core_rejects_multichannel_input(shape):
    with pytest.raises(ValueError, match="mono"):
        core.compute_fluctuation_strength(np.zeros(shape), 48000)


@pytest.mark.parametrize("shape", [(48000, 1), (1, 48000)])
def test_mono_row_and_column_preserve_samples(shape):
    signal = am_sound(48000, 1)
    np.testing.assert_array_equal(
        hearing_model.prepare_input_signal(signal.reshape(shape), 48000),
        hearing_model.prepare_input_signal(signal, 48000),
    )


def test_fluctuation_adapters_reject_stereo_before_cropping():
    from base.sound_quality_analysis_adapter import calculate_fluctuation

    stereo = np.zeros((48000, 2))
    with pytest.raises(ValueError, match="mono"):
        calculate_analysis_instance("FLUC", stereo, 48000, {}, 1., source="test",
                                    sequence_snapshot={"segment_window_samples": (0, 48000)})
    with pytest.raises(ValueError, match="mono"):
        calculate_fluctuation(stereo, 48000, {}, 1.)


@pytest.mark.parametrize("silent", [False, True])
def test_stationary_controls(silent):
    time = np.arange(48000 * 3) / 48000
    samples = np.zeros_like(time) if silent else np.sqrt(2) * .02 * np.sin(2 * np.pi * 1000 * time)
    result = core.compute_fluctuation_strength(samples, 48000)
    assert np.max(np.abs(result.fluctuation_strength_vs_time[result.time_s >= 2])) < 1e-6


@pytest.fixture
def fluctuation_task(tmp_path):
    rate = 48000
    sound = am_sound(rate, 4)
    path = tmp_path / "fluctuation.wav"
    # Both channels represent the same pressure with different raw calibration.
    sf.write(path, np.column_stack((sound / 2, sound / 4)), rate, subtype="FLOAT")
    return AnalysisTask(
        "fluctuation", "station", "工位1", "condition", "工况1", str(path), str(tmp_path / "out"),
        (AnalysisChannel(0, "CH1", "sound_pressure", v2pa_factor=2.),
         AnalysisChannel(1, "CH2", "sound_pressure", v2pa_factor=4.)),
        (),
    )


@pytest.mark.parametrize("field,channel,rate", [("free", 0, 48000), ("diffuse", 1, 44100)])
def test_executor_crop_calibration_statistics_and_csv(fluctuation_task, monkeypatch, field, channel, rate):
    def forbidden(*args, **kwargs):
        pytest.fail("FLUC must not use the Zwicker loudness frontend")

    monkeypatch.setattr(LoudnessAnalyzer, "compute", forbidden)
    sound = am_sound(rate, 4)
    sf.write(fluctuation_task.wav_path, np.column_stack((sound / 2, sound / 4)), rate, subtype="FLOAT")
    config = {"method": "ecma418_2_2025", "field_type": field,
              "display_metrics": [],
              "advanced": {"analysis_time_range_enabled": True,
                           "analysis_start_time_sec": .25, "analysis_end_time_sec": 3.75},
              "limit_checked": True, "limit_metric": "f90_vacil_hms",
              "scalar_upper_enabled": True, "scalar_upper_value": .01}
    instance = AnalysisInstance("波动度 (FLUC) 1", "FLUC", channel, config)
    result = execute_task(replace(fluctuation_task, instances=(instance,)))
    item, = result["instance_results"]
    assert item["execution_status"] == "分析完成", item
    assert item["judgement"] == "NG" and item["judgement_status"] == "completed"
    samples, _ = sf.read(fluctuation_task.wav_path, dtype="float32", always_2d=True)
    first, stop = int(np.floor(.25 * rate)), int(np.ceil(3.75 * rate))
    expected = core.compute_fluctuation_strength(
        samples[first:stop, channel].astype(float) * fluctuation_task.channels[channel].v2pa_factor,
        rate, field_type=field,
    )
    payload = item["display_payload"]
    np.testing.assert_allclose(payload["y"], expected.fluctuation_strength_vs_time[36:], rtol=1e-12)
    np.testing.assert_allclose(payload["x"], expected.time_s[36:] + first / rate, atol=1e-12)
    assert item["metrics"]["f90_vacil_hms"] == pytest.approx(np.percentile(payload["y"], 90), abs=1e-12)
    assert item["metrics"]["f_mean_vacil_hms"] == pytest.approx(np.mean(payload["y"]), abs=1e-12)
    assert item["metrics"]["f_max_vacil_hms"] == pytest.approx(np.max(payload["y"]), abs=1e-12)
    assert payload["y_unit"] == "vacil" and payload["x_unit"] == "s"
    assert item["metrics"]["field_type"] == field
    assert item["metrics"]["display_metrics"] == []  # Hidden statistics still compute and judge.
    assert all(a["status"] == "saved" for a in item["artifacts"])
    summary, curve = [Path(a["path"]) for a in item["artifacts"]]
    assert parse_csv_artifact(summary)[1:] == ("FLUC", "波动度汇总")
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        saved, = list(csv.DictReader(stream))
    assert list(saved) == ["通道", "判定指标", "下限vacil", "上限vacil", "判定结果"]
    assert saved["判定结果"] == "NG" and saved["判定指标"] == "f90_vacil_hms"
    for key, label in (("f_mean_vacil_hms", "平均波动度"), ("f_max_vacil_hms", "最大波动度")):
        assert label + "vacil" not in saved
        for threshold, verdict in ((2., "OK"), (.01, "NG")):
            scalar_config = {**config, "limit_metric": key, "scalar_upper_value": threshold}
            judged = evaluate_instance(replace(instance, parameters=scalar_config), {
                "analysis_type": "FLUC", "curve": payload, "metrics": item["metrics"],
            })
            assert judged["judgement"] == verdict
    with curve.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    assert len(rows) == len(payload["x"]) + 1
    assert float(rows[1][0]) == pytest.approx(payload["x"][0])
    assert float(rows[-1][1]) == pytest.approx(payload["y"][-1], rel=1e-9)
    json.dumps(result, allow_nan=False)

    curve_config = {"limit_checked": True, "limit_metric": "curve_y", "limit_mode": "manual",
                    "manual_input_mode": "constant", "constant_upper_enabled": True,
                    "constant_upper_value": .01}
    judged = evaluate_instance(replace(instance, parameters=curve_config), {
        "analysis_type": "FLUC", "curve": payload, "metrics": item["metrics"],
    })
    assert judged["judgement"] == "NG"
    assert all(v["x_unit"] == "s" and v["deviation_unit"] == "vacil" for v in judged["violations"])


def test_auxiliary_statistics_exclude_transient_and_drive_scalar_judgement(monkeypatch):
    from types import SimpleNamespace
    from base import sound_quality_analysis_adapter as adapter

    values = np.r_[np.full(36, 1000.), [1., 2., 4., 8.]]
    monkeypatch.setattr(adapter, "compute_fluctuation_strength", lambda *a, **k: SimpleNamespace(
        time_s=np.arange(40) / 50, fluctuation_strength_vs_time=values,
        fluctuation_strength_vacil=6.8, metadata={"standard": "ECMA-418-2:2025 Clause 9"},
    ))
    config = {"limit_checked": True, "limit_metric": "f_mean_vacil_hms",
              "scalar_upper_enabled": True, "scalar_upper_value": 4.}
    average = adapter.calculate_fluctuation(np.zeros(48000), 48000, config, 1.)
    maximum = adapter.calculate_fluctuation(np.zeros(48000), 48000,
                                           {**config, "limit_metric": "f_max_vacil_hms"}, 1.)
    assert average["metrics"]["f_mean_vacil_hms"] == 3.75
    assert average["metrics"]["f_max_vacil_hms"] == 8.
    assert average["metrics"]["f90_vacil_hms"] == 6.8
    assert average["judgement"] == "OK" and maximum["judgement"] == "NG"


@pytest.mark.parametrize("config,factor,length,match", [
    ({"field_type": "unknown"}, 1., 48000, "声场"),
    ({"method": "zwicker"}, 1., 48000, "仅支持"),
    ({"display_metrics": ["unknown"]}, 1., 48000, "显示指标"),
    ({"display_metrics": "f90_vacil_hms"}, 1., 48000, "显示指标"),
    ({"advanced": {"background_noise_processing_enabled": True}}, 1., 48000, "降噪"),
    ({}, 0., 48000, "标定"), ({}, 1., 34000, "0.72"),
])
def test_invalid_settings_fail_before_computation(config, factor, length, match):
    with pytest.raises(ValueError, match=match):
        calculate_analysis_instance("FLUC", np.zeros(length), 48000, config, factor,
                                    source="test", sequence_snapshot={})


def test_failed_fluctuation_does_not_discard_other_analysis(fluctuation_task):
    instances = (AnalysisInstance("bad", "FLUC", 0, {"field_type": "invalid"}),
                 AnalysisInstance("roughness", "ROUGH", 1, {}))
    bad, good = execute_task(replace(fluctuation_task, instances=instances, persist_artifacts=False))["instance_results"]
    assert bad["execution_status"] == "分析失败"
    assert good["execution_status"] == "分析完成"


def test_wrong_channel_and_missing_calibration_fail(fluctuation_task):
    channels = (replace(fluctuation_task.channels[0], signal_type="acceleration"),
                replace(fluctuation_task.channels[1], v2pa_factor=None))
    instances = tuple(AnalysisInstance(str(ch), "FLUC", ch, {}) for ch in (0, 1))
    first, second = execute_task(replace(fluctuation_task, channels=channels, instances=instances))["instance_results"]
    assert first["error"]["type"] == "UnsupportedSignalType"
    assert second["error"]["stage"] == "calibration"


def test_batch_accepts_fluc_and_rejects_invalid_time_range(fluctuation_task):
    from base.analysis.contracts import AnalysisInputError

    config = {"display_sequence": ["fluc"], "fluc": {"type": "FLUC", "analysis_channels": [0, 1]}}
    payload = {
        "stations": [{"station_id": "station", "channels": [
            {"channel_name": "CH1", "signal_type": "sound_pressure", "v2pa_factor": 2},
            {"channel_name": "CH2", "signal_type": "sound_pressure", "v2pa_factor": 4}]}],
        "conditions": [{"condition_id": "condition"}],
        "tasks": [{"task_id": "test", "station_id": "station", "condition_id": "condition",
                   "wav_path": fluctuation_task.wav_path, "persist_artifacts": False, "analysis_config": config}],
    }
    batch = build_analysis_batch(payload)
    assert not batch.preparation_issues and len(batch.tasks[0].instances) == 2
    config["fluc"]["advanced"] = {"analysis_time_range_enabled": True,
                                   "analysis_start_time_sec": 2, "analysis_end_time_sec": 1}
    with pytest.raises(AnalysisInputError):
        build_analysis_batch(payload)


def test_resident_worker_calculates_both_calibrated_channels(fluctuation_task):
    from base.analysis.service import AnalysisService
    from unit_test.base.analysis.test_service import finish, pump, ready, results
    from ui.sequence.workbench_result_state import _instance_cell

    config = {"display_sequence": ["fluc"], "fluc": {
        "type": "FLUC", "analysis_channels": [0, 1], "field_type": "free",
        "limit_checked": True, "limit_metric": "f90_vacil_hms",
        "scalar_upper_enabled": True, "scalar_upper_value": 2.0,
    }}
    payload = {
        "stations": [{"station_id": "station", "channels": [
            {"channel_name": "CH1", "signal_type": "sound_pressure", "v2pa_factor": 2},
            {"channel_name": "CH2", "signal_type": "sound_pressure", "v2pa_factor": 4}]}],
        "conditions": [{"condition_id": "condition"}],
        "tasks": [{"task_id": "fluc-worker", "station_id": "station", "condition_id": "condition",
                   "wav_path": fluctuation_task.wav_path, "persist_artifacts": False,
                   "analysis_config": config}],
    }
    service = AnalysisService()
    try:
        ready(service, ["station"])
        assert service.submit_batch(payload)["accepted"]
        events = pump(service, lambda events: bool(results(events)), timeout=60)
        result, = results(events)
        assert result["execution_status"] == "分析完成", result
        first, second = result["instance_results"]
        assert first["judgement"] == second["judgement"] == "OK"
        np.testing.assert_equal(first["display_payload"]["y"], second["display_payload"]["y"])
        assert _instance_cell(first, None)[0] == f'{first["metrics"]["f90_vacil_hms"]:.4f} vacil'
        json.dumps(result, allow_nan=False)
    finally:
        finish(service)


def test_stereo_fluctuation_csv_round_trip(tmp_path, fluctuation_task):
    wav = tmp_path / "audio" / "OK" / "stereo.wav"
    wav.parent.mkdir(parents=True)
    signal = am_sound(48000, 3)
    sf.write(wav, np.column_stack((np.zeros_like(signal), signal / 4)), 48000, subtype="FLOAT")
    config = {"limit_checked": True, "limit_metric": "f90_vacil_hms",
              "scalar_upper_enabled": True, "scalar_upper_value": .1}
    instances = tuple(AnalysisInstance("波动度", "FLUC", ch, config) for ch in (0, 1))
    task = replace(fluctuation_task, wav_path=str(wav), analysis_result_directory=str(tmp_path),
                   instances=instances)
    first, second = execute_task(task)["instance_results"]
    assert (first["judgement"], second["judgement"]) == ("OK", "NG")
    paths = {Path(a["path"]) for result in (first, second) for a in result["artifacts"]}
    assert len(paths) == 3
    summary, = [path for path in paths if "汇总" in path.name]
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        assert [row["通道"] for row in csv.DictReader(stream)] == ["CH1", "CH2"]
    discovery = discover_recording_results(wav)
    assert not discovery.issues
    item, = discovery.items
    for channel, result in (("CH1", first), ("CH2", second)):
        saved = read_saved_selection(item, channel)
        assert not saved.issues
        curve, = saved.curves
        assert curve.channel_id == channel and curve.y_unit == "vacil"
        np.testing.assert_allclose(curve.y, result["display_payload"]["y"], rtol=1e-9)
        assert len(saved.metrics) == 1  # Old configs without a selection use the display default.
        f90, = [m for m in saved.metrics if m.metric == "波动度90百分位值"]
        assert f90.channel_id == channel and f90.upper == .1 and f90.judgement == result["judgement"]
        assert float(f90.value) == pytest.approx(result["metrics"]["f90_vacil_hms"])


def test_all_fluctuation_selections_roundtrip(fluctuation_task):
    from base.saved_analysis_csv_reader import describe_saved_csv, read_saved_csv
    from consts.acoustic_analysis.common_consts import SOUND_QUALITY_ANALYSES

    fields = SOUND_QUALITY_ANALYSES["FLUC"]["metrics"]
    instances = []
    for mask in range(8):
        selected = [key for index, (key, _) in enumerate(fields) if mask & (1 << index)]
        instances.append(AnalysisInstance(f"F{mask}", "FLUC", 0, {"display_metrics": selected}))
    result = execute_task(replace(fluctuation_task, instances=tuple(instances)))
    for instance, item in zip(instances, result["instance_results"], strict=True):
        files = {a["kind"]: Path(a["path"]) for a in item["artifacts"]}
        assert "curve_csv" in files
        selected = instance.parameters["display_metrics"]
        if not selected:
            assert set(files) == {"curve_csv"}
            continue
        summary = files["sound_quality_summary_csv"]
        expected = [label for key, label in fields if key in selected]
        with summary.open(encoding="utf-8-sig", newline="") as stream:
            assert next(csv.reader(stream)) == ["通道", *(name + "vacil" for name in expected)]
        saved = read_saved_csv(describe_saved_csv(summary)[0])
        assert not saved.issues and [m.metric for m in saved.metrics] == expected
