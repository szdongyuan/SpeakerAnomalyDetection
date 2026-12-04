"""Product integration: real algorithms, stored artifacts, reports and required verdicts."""
import csv
from dataclasses import replace
from pathlib import Path
from threading import Event

import numpy as np
import pytest

from base.analysis.contracts import AnalysisInstance
from base.analysis.executor import execute_task
from base.analysis.runtime_protocol import failed_task
from base.analysis_report import _prepare_record
from base.analysis_report_source import AnalysisItemIdentity, ReportCandidate, _discover_analysis_items
from base.audio_label_policy import aggregate_judgements, audio_label_for_results, judgement_summary
from base.audio_label_sync import AudioLabelJob, AudioLabelSyncService
from consts.acoustic_analysis.common_consts import SOUND_QUALITY_ANALYSES
from unit_test.base.analysis.test_executor import task
from unit_test.base.analysis.test_sound_quality_backend import quality_task


def item(key, verdict="OK", **changes):
    return {"config_key": key, "analysis_type": "SHRP", "channel_index": 0,
            "judgement_required": True, "judgement_status": "completed", "judgement": verdict,
            "execution_status": "分析完成", **changes}


@pytest.mark.parametrize("mode,expected", [
    ("success", "OK"), ("missing", "结果不完整"), ("calculation", "结果不完整"),
    ("judgement", "结果不完整"), ("duplicate", "结果不完整"),
    ("ng_missing", "NG（结果不完整）"), ("optional_failed", "OK"),
    ("wrong_channel", "结果不完整"),
])
def test_required_completeness(mode, expected):
    items = [item("a"), item("b")]
    required = [dict(config_key=i["config_key"], analysis_type="SHRP", channel_index=0) for i in items]
    if mode in {"missing", "ng_missing"}:
        items.pop()
    if mode == "ng_missing":
        items[0]["judgement"] = "NG"
    if mode == "calculation":
        items[1].update(execution_status="分析失败", judgement_status="not_executed", judgement=None)
    if mode == "judgement":
        items[1].update(judgement_status="failed", judgement=None)
    if mode == "duplicate":
        items.append(items[1].copy())
    if mode == "wrong_channel":
        items[1]["channel_index"] = 1
    if mode == "optional_failed":
        required.pop()
        items[1].update(execution_status="分析失败", judgement=None, judgement_required=False)
    summary = judgement_summary(items, required)
    assert summary["status"] == expected
    task = {"instance_results": items, "judgement_summary": summary}
    assert audio_label_for_results(task) == ("NG" if expected.startswith("NG") else "OK" if expected == "OK" else "not_labeled")
    assert aggregate_judgements(["OK", expected]) == expected


def test_no_required_items_does_not_invent_ok():
    assert judgement_summary([item("a")], [])["status"] == "--"


@pytest.mark.parametrize("field", ["execution_status", "judgement_status"])
def test_frozen_required_item_needs_explicit_success_status(field):
    result = item("a")
    result.pop(field)
    assert judgement_summary([result], [item("a")])["status"] == "结果不完整"


def test_stereo_spl_summary_roundtrips_through_viewer_and_report(task, tmp_path):
    from base.audio_analysis_result_source import discover_recording_results, read_saved_selection

    wav = tmp_path / "audio" / "NG" / "test.wav"
    wav.parent.mkdir(parents=True)
    Path(task.wav_path).rename(wav)
    config = {"weighting": "Z", "limit_checked": True, "limit_metric": "overall_spl",
              "scalar_upper_enabled": True, "scalar_upper_value": 80,
              "scalar_lower_enabled": True, "scalar_lower_value": 50}
    instances = tuple(AnalysisInstance("测试SPL", "SPL", index, config) for index in (1, 0))
    result = execute_task(replace(task, wav_path=str(wav), analysis_result_directory=str(tmp_path),
                                  instances=instances))
    folder = tmp_path / "csv" / "NG" / wav.stem
    assert len(list(folder.glob("*.csv"))) == 3
    view_item, = discover_recording_results(wav).items
    report_item, = _discover_analysis_items(folder, tmp_path / "images")
    candidate = ReportCandidate(str(wav), "project", "model", "sample", analysis_items=(report_item,))
    report = _prepare_record(candidate, report_item.identity, "values_only")
    assert not report.issues
    for item in result["instance_results"]:
        channel = f"CH{item['channel_index'] + 1}"
        selection = read_saved_selection(view_item, channel)
        assert not selection.issues and len(selection.curves) == 1
        metric, = selection.metrics
        assert metric.channel_id == selection.curves[0].channel_id == channel
        assert metric.unit == metric.limit_unit == "dB(Z)"
        assert float(metric.value) == pytest.approx(item["metrics"]["overall_spl"])
        cell = report.scalar_map()[channel]
        assert metric.judgement == cell.judgement == ("OK" if channel == "CH1" else "NG")
        assert (float(cell.lower_limit), float(cell.upper_limit)) == (metric.lower, metric.upper) == (50, 80)


@pytest.mark.parametrize("kind", ["SHRP", "ROUGH"])
def test_quality_csv_report_and_full_curve(quality_task, kind, monkeypatch):
    spec = SOUND_QUALITY_ANALYSES[kind]
    config = {"limit_checked": True, "limit_metric": spec["default_metric"],
              "scalar_upper_enabled": True, "scalar_upper_value": 99.0}
    task = replace(quality_task, instances=tuple(AnalysisInstance("测量项目", kind, ch, config) for ch in [0, 1]))
    result = execute_task(task)
    assert result["judgement_summary"]["status"] == "OK"
    directory = Path(task.analysis_result_directory) / "csv" / Path(task.wav_path).stem
    discovered = _discover_analysis_items(directory, directory / "absent-images")
    assert len(discovered) == 1 and discovered[0].identity == AnalysisItemIdentity("测量项目", kind)
    assert discovered[0].has_scalar_values and discovered[0].has_charts
    candidate = ReportCandidate(task.wav_path, "project", "model", "sample", analysis_items=discovered)
    prepared = _prepare_record(candidate, discovered[0].identity, "values_and_charts")
    assert not prepared.issues and not prepared.chart_issues
    assert prepared.unit == spec["unit"]
    assert len(prepared.charts) == 2 and set(prepared.scalar_map()) == {"CH1", "CH2"}
    for instance in result["instance_results"]:
        saved = {a["kind"]: a["path"] for a in instance["artifacts"] if a["status"] == "saved"}
        with open(saved["sound_quality_summary_csv"], encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
            assert [r["通道"] for r in rows] == ["CH1", "CH2"]
            row = rows[instance["channel_index"]]
        if kind == "SHRP":
            assert "有效帧数" not in row and "总帧数" not in row
            for key, label in spec["metrics"]:
                assert float(row[label + spec["unit"]]) == pytest.approx(instance["metrics"][key])
        assert row["判定结果"] == "OK"
        assert row["判定指标"] == spec["default_metric"]
        curve_file = saved["curve_csv"]
        with open(curve_file, encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.reader(stream))
        assert spec["unit"] in rows[0][1]
        assert len(rows) == len(instance["display_payload"]["x"]) + 1
        np.testing.assert_allclose([float(r[1]) if r[1] else np.nan for r in rows[1:]],
                                   np.asarray(instance["display_payload"]["y"], dtype=float), rtol=1e-9, equal_nan=True)
    # Both saves may fail, while computation and a valid verdict remain usable.
    from base.analysis import storage
    monkeypatch.setattr(storage, "_write_summary", lambda *a: (_ for _ in ()).throw(OSError("denied")))
    failed_save = execute_task(task)
    assert failed_save["judgement_summary"]["status"] == "OK"
    assert all(i["artifacts"][0]["status"] == "failed" and i["artifacts"][1]["status"] == "saved"
               for i in failed_save["instance_results"])


def test_silent_sharpness_keeps_missing_values_and_failed_judgement(quality_task):
    import soundfile as sf
    sf.write(quality_task.wav_path, np.zeros((48000, 2)), 48000, subtype="FLOAT")
    task = replace(quality_task, instances=(AnalysisInstance("SHRP", "SHRP", 0, {
        "limit_checked": True, "limit_metric": "s_mean_acum", "scalar_upper_enabled": True,
        "scalar_upper_value": 99.0}),))
    result = execute_task(task)
    assert result["judgement_summary"]["status"] == "结果不完整"
    record = result["instance_results"][0]
    assert record["metrics"]["s_mean_acum"] is None
    with open(record["artifacts"][0]["path"], encoding="utf-8-sig", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["平均尖锐度acum"] == "" and row["判定结果"] == "判定失败"
    directory = Path(record["artifacts"][0]["path"]).parent
    discovered = _discover_analysis_items(directory, directory / "absent-images")
    candidate = ReportCandidate(task.wav_path, "project", "model", "sample", analysis_items=discovered)
    prepared = _prepare_record(candidate, discovered[0].identity, "values_only")
    assert prepared.scalar_map()["CH1"].value == "—"
    assert "CH1 测量值缺失" in prepared.issues


@pytest.mark.parametrize("verdict,complete,label", [
    ("OK", True, "OK"), ("NG", True, "NG"),
    ("OK", False, "not_labeled"), ("NG", False, "NG"),
])
def test_label_worker_commits_without_writing_judgement_csv(tmp_path, verdict, complete, label):
    root = tmp_path / "project"
    wav = root / "audio" / "not_labeled" / "audio.wav"
    wav.parent.mkdir(parents=True)
    wav.touch()
    summary = judgement_summary([item("a", verdict)], [item("a")] if complete else [item("a"), item("b")])
    calls, finished = [], Event()
    class Repository:
        def update(self, path, label):
            calls.append((path, label))
            return "updated"
    service = AudioLabelSyncService(Repository(), lambda *args: finished.set())
    try:
        service.submit(AudioLabelJob("task", str(wav), audio_label_for_results({"judgement_summary": summary}),
                                     str(root), summary))
        assert finished.wait(5)
    finally:
        service.begin_shutdown()
        service._thread.join(5)
    assert not list(root.rglob("analysis_judgement.csv"))
    assert calls == [(str(wav), label)]


def test_process_failure_uses_frozen_requirements(quality_task):
    task = replace(quality_task, instances=(AnalysisInstance("SHRP", "SHRP", 0, {"limit_checked": True}),))
    result = failed_task(task, {"type": "WorkerExit", "message": "exited"})
    assert result["judgement_summary"]["status"] == "结果不完整"
    assert result["judgement_summary"]["required_count"] == 1
    assert audio_label_for_results(result) == "not_labeled"


def test_quality_artifact_names_do_not_strip_user_channel_suffix():
    from base.analysis_artifact_names import parse_csv_artifact
    assert parse_csv_artifact(Path("custom_CH1_尖锐度汇总.csv")) == ("custom_CH1", "SHRP", "尖锐度汇总")
    assert parse_csv_artifact(Path("custom_CH1_尖锐度汇总_CH2.csv")) == ("custom_CH1", "SHRP", "尖锐度汇总")


def test_daily_incomplete_results_use_three_categories_and_preserve_pass_rate():
    from datetime import datetime
    from base.motor_daily_wav_records import DailyWavRecordStore
    now = datetime(2026, 11, 17, 10)
    store = DailyWavRecordStore()
    store.replace([dict(completed_at=now, station_id=1, file_name=f"{i}.wav", condition="正转", result=status)
                   for i, status in enumerate(["OK", "NG", "结果不完整", "NG（结果不完整）", "未标记"])], now.date())
    assert (store.summary.total, store.summary.ok, store.summary.ng,
            store.summary.unmarked, store.summary.pass_rate) == (5, 1, 2, 2, "20.0%")


def test_report_counts_and_status_preserve_incomplete_ng():
    from datetime import datetime
    from base.analysis_report import _build_summary_html
    candidates = [ReportCandidate("x.wav", "project", "model", "sample", label="OK", judgement_status=status)
                  for status in ["OK", "结果不完整", "NG（结果不完整）"]]
    html = _build_summary_html(candidates, [], "values_only", datetime(2026, 11, 17), 2)
    assert "OK 1" in html and "NG 1" in html and "结果不完整 2" in html
    assert candidates[1].result_text == "结果不完整" and candidates[2].data_status == "结果不完整"
