"""Real CPU ONNX execution with isolated model packages, WAVs and result roots."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from base.ai.ai_model_contract import read_json, write_json
from base.ai.model_service import AiModelService
from base.ai.workbench_binding import resolve_model
from base.ai.workbench_inference import StationModels
from base.analysis.contracts import AnalysisInputError
from base.analysis.executor import execute_task
from base.analysis.input_adapter import build_analysis_batch
from base.audio_label_policy import audio_label_for_results
from base.saved_analysis_csv_reader import describe_saved_csv, read_saved_csv
from unit_test.ai_model_cases import make_package


@pytest.fixture
def ai_task(batch_payload, tmp_path, request):
    directory = make_package(tmp_path / "source")
    manifest = read_json(directory / "manifest.json")
    manifest["audio"].update(channel_policy="mixdown", unit=getattr(request, "param", "wav"))
    write_json(directory / "manifest.json", manifest)
    service = AiModelService(tmp_path / "models.db", tmp_path)
    model_id = service.import_package(directory)["model_id"]
    name = service.get_record(model_id).model_name
    binding, _ = resolve_model(service.catalog, name)
    ai = dict(type="AI", analysis_channel=0, analyse_model_name=name, **binding)
    raw = batch_payload["tasks"][0]
    batch_payload["tasks"] = [raw]
    batch_payload["stations"][0]["channels"][1]["signal_type"] = "sound_pressure"
    raw["analysis_config"] = {"display_sequence": ["AI 1", "AI 2"], "AI 1": ai,
                              "AI 2": dict(ai, analysis_channel=1)}
    raw["analysis_result_directory"] = str(tmp_path)
    batch = build_analysis_batch(batch_payload)
    assert not batch.preparation_issues
    return replace(batch.tasks[0], model_root=str(tmp_path))


def write_signal(task, second=-0.75):
    data = np.zeros((16, 4), dtype="float32")
    data[:, 0], data[:, 1] = 0.25, second
    sf.write(task.wav_path, data, 8000, subtype="FLOAT")


def test_selected_channels_isolated_and_traced(ai_task):
    early = []
    scores = []
    for other in (-0.25, -0.95, 0, 0.95):
        write_signal(ai_task, other)
        result = execute_task(ai_task, on_judgement_ready=early.append)
        first, second = result["instance_results"]
        assert first["judgement"] == "OK"
        assert second["judgement"] == ("NG" if other < 0 else "OK")
        assert result["judgement_summary"]["status"] == second["judgement"]
        scores.append(first["metrics"]["score"])
        assert scores[-1] == pytest.approx(1 / (1 + np.exp(-0.25)))
        assert len(early[-1]["instance_results"]) == 2
        assert all("metrics" not in x for x in early[-1]["instance_results"])
    assert len(set(scores)) == 1 and len(early) == 4
    artifact, = second["artifacts"]
    assert artifact["status"] == "saved"
    descriptor, channels, errors = describe_saved_csv(artifact["path"])
    assert not errors and channels == (("CH2", ""),)
    saved = read_saved_csv(descriptor)
    assert saved.read_ok and all(metric.judgement == "OK" for metric in saved.metrics)
    with Path(artifact["path"]).open(encoding="utf-8-sig", newline="") as stream:
        header, row = csv.reader(stream)
    assert header == ["通道", "判定结果", "模型名称", "分数", "通过条件"]
    assert row[:3] == ["CH2", "OK", second["metrics"]["model_name"]]
    assert float(row[3]) == second["metrics"]["score"]
    assert row[4] == "OK 概率 ≥ 0.5"
    assert [m.metric for m in saved.metrics] == header[2:]
    original = Path(artifact["path"]).read_bytes()
    write_signal(ai_task, -0.5)
    review = execute_task(replace(ai_task, persist_artifacts=False, analysis_result_directory=None))
    assert review["instance_results"][1]["judgement"] == "NG"
    assert not any(item["artifacts"] for item in review["instance_results"])
    assert Path(artifact["path"]).read_bytes() == original
    Path(artifact["path"]).write_bytes(original.replace(b"CH2", b"CH0"))
    assert not read_saved_csv(descriptor).read_ok


def test_changed_package_cannot_reuse_session(ai_task):
    write_signal(ai_task)
    models = StationModels()
    try:
        assert execute_task(ai_task, ai_models=models)["execution_status"] == "分析完成"
        item = ai_task.instances[0]
        model = Path(ai_task.model_root) / "models" / "onnx" / item.parameters["model_id"] / "model.onnx"
        model.write_bytes(b"invalid")
        result = execute_task(ai_task, ai_models=models)
        assert result["judgement_summary"]["status"] == "结果不完整"
        assert all(x["judgement"] is None for x in result["instance_results"])
    finally:
        models.close()


@pytest.mark.parametrize("other,expected,label", [
    (0.25, "结果不完整", "not_labeled"), (-0.5, "NG（结果不完整）", "NG")])
def test_ai_failure_preserves_sibling_and_blocks_ok(ai_task, other, expected, label):
    write_signal(ai_task, other)
    first, second = ai_task.instances
    invalid = replace(first, parameters=dict(first.parameters, model_digest="0" * 64))
    result = execute_task(replace(ai_task, instances=(invalid, second)))
    failed, valid = result["instance_results"]
    assert failed["error"] and failed["judgement"] is None
    assert valid["execution_status"] == "分析完成"
    assert result["judgement_summary"]["status"] == expected
    assert audio_label_for_results(result) == label
    descriptor, _, _ = describe_saved_csv(failed["artifacts"][0]["path"])
    assert any(m.metric == "错误原因" for m in read_saved_csv(descriptor).metrics)


@pytest.mark.parametrize("upper,other,expected,ai_first", [
    (150, -0.5, "NG", True), (30, 0.25, "NG", False), (150, 0, "OK", True),
    (150, np.nan, "结果不完整", False), (30, np.nan, "NG（结果不完整）", True),
])
def test_combined_ai_and_limit_verdict(ai_task, upper, other, expected, ai_first):
    first, second = ai_task.instances
    spl = replace(first, analysis_type="SPL", config_key="SPL", parameters=dict(
        type="SPL", analysis_channel=0, weighting="Z", limit_checked=True, limit_metric="overall_spl",
        scalar_upper_enabled=True, scalar_upper_value=upper, scalar_lower_enabled=False))
    ai = replace(second, parameters=dict(second.parameters, analysis_time_range_enabled=True,
                                        analysis_start_time_sec=0, analysis_end_time_sec=16 / 8000))
    signal = np.zeros((8000, 4), dtype="float32")
    signal[:, 0] = 0.2 * np.sin(2 * np.pi * 440 * np.arange(8000) / 8000)
    signal[:, 1] = other
    sf.write(ai_task.wav_path, signal, 8000, subtype="FLOAT")
    channels = (replace(ai_task.channels[0], v2pa_factor=1.0), *ai_task.channels[1:])
    task = replace(ai_task, channels=channels, instances=(ai, spl) if ai_first else (spl, ai))
    early = []
    result = execute_task(task, on_judgement_ready=early.append)
    assert len(early) == 1 and len(early[0]["instance_results"]) == 2
    assert result["judgement_summary"]["required_count"] == 2
    assert result["judgement_summary"]["status"] == expected
    assert [i["judgement"] for i in early[0]["instance_results"]] == [
        i["judgement"] for i in result["instance_results"]]


@pytest.mark.parametrize("ai_task", ["Pa"], indirect=True)
def test_pa_uses_only_selected_calibration(ai_task):
    write_signal(ai_task)
    channels = (replace(ai_task.channels[0], v2pa_factor=2.0),
                replace(ai_task.channels[1], v2pa_factor=None), *ai_task.channels[2:])
    result = execute_task(replace(ai_task, channels=channels))
    valid, missing = result["instance_results"]
    assert valid["metrics"]["score"] == pytest.approx(1 / (1 + np.exp(-0.5)))
    assert valid["metrics"]["calibration_source"] == "task"
    assert missing["error"]["stage"] == "calibration"
    assert result["judgement_summary"]["status"] == "结果不完整"


def test_conflicting_legacy_selection_rejected(ai_task, batch_payload):
    batch_payload["tasks"][0]["analysis_config"]["AI 1"]["analysis_channels"] = [0, 1]
    with pytest.raises(AnalysisInputError, match="一个通道"):
        build_analysis_batch(batch_payload)
