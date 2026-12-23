"""Single-channel display results and recording-day paired terminal records."""

from datetime import date, datetime
from itertools import product

import pytest

from base.ai.result_summary import score_text
from base.analysis.contracts import AnalysisInstance
from base.analysis.results import calculation_payload
from base.motor_daily_records import DailyRecordStore
from ui.sequence.workbench_result_state import WorkbenchResultState, selected_station_scalars
from ui.sequence.workbench_ui_projection import _plot_unit


def instance(key="SPL", kind="SPL", judgement="OK", *, metrics=None,
             execution_status="分析完成", metric=None):
    item = {
        "config_key": key, "analysis_type": kind, "channel_index": 0,
        "execution_status": execution_status, "judgement_status": "completed" if str(judgement).strip().upper() in {"OK", "NG"} else "not_enabled",
        "judgement": judgement, "metrics": {} if metrics is None else metrics,
        "display_payload": None, "violations": None, "artifacts": [], "error": None,
    }
    if item["judgement_status"] == "completed":
        metrics = item["metrics"]
        metric = metric or metrics.get("limit_metric", "overall_spl" if kind == "SPL" else "curve_y")
        item["judgement_basis"] = {"metric": metric, "measured": metrics.get(metric), "bounds": {}}
    return item


def payload(condition="forward", items=(), station="station-a", *, failed=False):
    return {
        "task_id": f"task-{station}-{condition}", "station_id": station,
        "condition_id": condition,
        "execution_status": "分析失败" if failed else "分析完成",
        "instance_results": list(items),
        "error": {"stage": "wav_read", "type": "OSError", "message": "missing"}
        if failed else None,
    }


@pytest.mark.parametrize("selected", [
    ["f_mean_vacil_hms"], ["f90_vacil_hms", "f_max_vacil_hms"], [],
])
def test_fluc_display_selection_does_not_change_judgement(selected):
    state = WorkbenchResultState()
    open_round(state, stations=(("station-a", 1, ("FLUC",)),))
    item = instance("FLUC", "FLUC", "NG", metrics={
        "display_metrics": selected, "limit_metric": "f_max_vacil_hms", "unit": "vacil",
        "f90_vacil_hms": .96, "f_mean_vacil_hms": .85, "f_max_vacil_hms": .97,
    })
    result = state.receive("round-1", "station-a", "forward", payload(items=[item]))
    assert result.rows == [["FLUC", "0.9700 vacil", "--"]]
    assert result.forward == "NG"


def open_round(state, round_id="round-1", *, recorded_at=None, stations=None,
               product_code="007", source_identity="product.json"):
    state.open_round(
        round_id, analysis_version="v1", source_identity=source_identity,
        recorded_at=recorded_at or datetime(2026, 11, 11, 23, 59, 59),
        condition_ids=("forward", "reverse"),
        stations=stations if stations is not None else (("station-a", 1, ("SPL", "FFT")),),
        product_code=product_code,
    )


@pytest.mark.parametrize("values,expected", [
    ([], "--"), ([None, 0, False, {}, [], "", "unknown", "--"], "--"),
    ([" ok ", None], "OK"), (["\tng\n", "OK"], "NG"),
] + [(list(values), "NG" if "NG" in values else "OK" if "OK" in values else "--")
     for values in product(("OK", "NG", "--"), repeat=3)])
def test_direction_status_aggregates_all_returned_judgements(values, expected):
    state = WorkbenchResultState()
    open_round(state)
    items = [instance(f"key-{i}", judgement=value) for i, value in enumerate(values)]
    result = state.receive("round-1", "station-a", "forward", payload(items=items))
    assert (result.forward, result.reverse, result.result) == (expected, "--", "--")
    assert result.complete is False


@pytest.mark.parametrize("kind", ["SPL", "FBA", "FFT", "Spec", "LOUD", "SHRP", "ROUGH", "FLUC"])
def test_unjudged_success_displays_only_completion(kind):
    state = WorkbenchResultState()
    open_round(state)
    item = instance(kind=kind, judgement=None, metrics={"overall_spl": 68, "overall_weighted_db": 70,
                                                         "s_mean_acum": 1.0, "r_mean_asper": 0.2})
    result = state.receive("round-1", "station-a", "forward", payload(items=[item]))
    assert result.rows[0][1] == "分析完成"
    assert not result.ng_ranges and not result.ok_ranges
    assert result.forward == "--"


@pytest.mark.parametrize("kind", ["SPL", "FBA", "FFT", "LOUD", "SHRP", "ROUGH", "FLUC"])
def test_curve_and_band_verdicts_preserve_independent_channels(kind):
    state = WorkbenchResultState()
    open_round(state)
    items = [dict(instance(kind=kind, judgement=verdict, metric="curve_y",
                           metrics={"overall_weighted_db": 20, "overall_spl": 42}), channel_index=idx)
             for idx, verdict in enumerate(("OK", "NG"))]
    result = state.receive("round-1", "station-a", "forward", payload(items=items))
    cell = result.rows[0][1]
    assert cell == "CH1: 合格\nCH2: 超限"
    assert [cell[a:b] for a, b in result.ok_ranges[0, 1]] == ["合格"]
    assert [cell[a:b] for a, b in result.ng_ranges[0, 1]] == ["超限"]


@pytest.mark.parametrize("score,expected", [
    (0.6999999284744263, "<70.00%"),
    (0.699999988079071, "70.00%"),
    (0.7000000476837158, ">70.00%"),
])
def test_ai_score_distinguishes_adjacent_float32_values_at_threshold(score, expected):
    assert score_text(dict(score_kind="probability", score=score, threshold=0.7)) == expected


@pytest.mark.parametrize("spl_verdict", ["OK", "NG"])
def test_ai_scores_keep_threshold_precision_and_backend_colors(spl_verdict):
    state = WorkbenchResultState()
    open_round(state, stations=(("station-a", 1, ("检测", "SPL")),))
    for direction, score, verdict in (("forward", .500001, "OK"), ("reverse", .499999, "NG")):
        ai = instance("检测", "AI", verdict, metrics=dict(
            score=score, score_kind="probability", threshold=.5, comparison="ge",
            model_name="测试模型", model_version="1", inference_ms=2, preprocess_ms=1,
        ))
        spl = instance(judgement=spl_verdict, metrics={"overall_spl": 54, "unit": "dB(A)"})
        result = state.receive("round-1", "station-a", direction, payload(direction, [ai, spl]))
    assert result.rows[0] == ["检测", ">50.00%", "<50.00%"]
    assert result.ok_ranges[0, 1] == ((0, 7),)
    assert (0, 2) not in result.ok_ranges
    assert (0, 1) not in result.ng_ranges and result.ng_ranges[0, 2] == ((0, 7),)
    assert (result.forward, result.reverse, result.result) == (spl_verdict, "NG", "NG")
    for column, verdict, score in ((1, "OK", ">50.00%"), (2, "NG", "<50.00%")):
        assert result.tooltips[0, column].splitlines() == [
            f"判定结果：{verdict}", "分析模型：测试模型 @ 1", "分析通道：In1",
            f"OK 概率：{score}", "通过条件：≥ 50.00%",
        ]


def test_mixed_scalar_channels_mark_only_the_failed_reading():
    state = WorkbenchResultState()
    open_round(state)
    items = [dict(instance(judgement=verdict, metrics={"overall_spl": value, "unit": "dB(A)"}),
                  channel_index=index) for index, (verdict, value) in enumerate([("OK", 54), ("NG", 62)])]
    result = state.receive("round-1", "station-a", "forward", payload(items=items))
    cell = result.rows[0][1]
    assert cell == "CH1: 54.00 dB(A)\nCH2: 62.00 dB(A)"
    assert [cell[a:b] for a, b in result.ok_ranges[0, 1]] == ["54.00 dB(A)"]
    assert [cell[start:end] for start, end in result.ng_ranges[0, 1]] == ["62.00 dB(A)"]


def test_unjudged_channels_share_completion_only_when_all_have_finished():
    state = WorkbenchResultState()
    open_round(state)
    items = [dict(instance(judgement=None), channel_index=i) for i in range(2)]
    configured = [("SPL", "SPL", i) for i in range(2)]
    result = state.receive("round-1", "station-a", "forward", payload(items=items),
                           configured_instances=configured)
    assert result.rows[0][1] == "分析完成"
    assert result.tooltips[0, 1] == "CH1: 分析完成\nCH2: 分析完成"
    result = state.receive("round-1", "station-a", "reverse", payload(condition="reverse", items=items[:1]),
                           configured_instances=configured)
    assert result.rows[0][2] == "CH1: 分析完成\nCH2: 缺少结果"


def test_configured_order_missing_channel_and_conflict_stay_local():
    state = WorkbenchResultState()
    open_round(state)
    configured = [("SPL", "SPL", idx) for idx in (2, 0, 1)]
    good = instance(metrics={"overall_spl": 54, "unit": "dB(A)"})
    bad = dict(instance(judgement="NG", metrics={"overall_spl": 62, "unit": "dB(A)"}), channel_index=2)
    result = state.receive("round-1", "station-a", "forward", payload(items=[good, bad]),
                           configured_instances=configured, early_evidence=[good, dict(bad, judgement="OK")])
    cell = result.rows[0][1]
    assert cell == "CH3: 62.00 dB(A)（判定冲突）\nCH1: 54.00 dB(A)\nCH2: 缺少结果"
    assert [cell[start:end] for start, end in result.ng_ranges[0, 1]] == ["62.00 dB(A)"]
    assert result.tooltips[0, 1] == "CH3: 提前判定：OK，最终判定：NG"


@pytest.mark.parametrize("kind,metric,unit", [
    ("SPL", "overall_spl", "dB(A)"), ("LOUD", "max_transient", "phon"),
    ("SHRP", "s_mean_acum", "acum"), ("ROUGH", "r_max_asper", "asper"),
    ("FLUC", "f90_vacil_hms", "vacil"),
])
def test_scalar_verdict_colors_are_independent_of_rounded_values(kind, metric, unit):
    state = WorkbenchResultState()
    open_round(state, stations=(("station-a", 1, ("item",)),))
    for direction, verdict, value in (("forward", "OK", 1.0), ("reverse", "NG", 1.000001)):
        item = instance("item", kind, verdict, metric=metric, metrics={metric: value, "unit": unit})
        result = state.receive("round-1", "station-a", direction, payload(direction, [item]))
    _, first, second = result.rows[0]
    assert first == second and first.endswith(unit)
    assert result.ok_ranges == {(0, 1): ((0, len(first)),)}
    assert result.ng_ranges == {(0, 2): ((0, len(second)),)}


def test_scalar_uses_actual_measurement_and_judgement_unit():
    state = WorkbenchResultState()
    open_round(state)
    item = instance(kind="LOUD", metrics={"unit": "sone", "max_transient_sone": 3, "limit_unit": "phon"})
    item["judgement_basis"] = {"metric": "max_transient", "measured": 55.8, "bounds": {}}
    result = state.receive("round-1", "station-a", "forward", payload(items=[item]))
    assert result.rows[0][1] == "55.80 phon"


@pytest.mark.parametrize("weighting,expected_unit", [
    ("A", "dB(A)"), ("b", "dB(B)"), ("C", "dB(C)"), ("D", "dB(D)"),
    ("Z", "dB(Z)"), (None, "dB(Z)"), ("None", "dB(Z)"), ("Z（None）", "dB(Z)"),
])
@pytest.mark.parametrize("old_unit", ["dBA", "dB"])
def test_actual_weighting_overrides_legacy_unit_and_matches_plot(weighting, expected_unit, old_unit):
    state = WorkbenchResultState()
    open_round(state)
    item = instance(metrics={"overall_spl": 63.13, "weighting": weighting, "unit": old_unit})
    result = state.receive("round-1", "station-a", "forward", payload(items=[item]))
    assert result.rows[0][1] == f"63.13 {expected_unit}"
    assert expected_unit == _plot_unit({"weighting": weighting})


@pytest.mark.parametrize("kind,key,weighting", [
    ("SPL", "overall_spl", "Z"), ("SPL", "overall_spl", "B"),
    ("FBA", "overall_weighted_db", "Z"), ("FBA", "overall_weighted_db", "D"),
])
def test_real_calculation_payload_displays_actual_weighting(kind, key, weighting):
    analysis_instance = AnalysisInstance("SPL", kind, 0, {"weighting": weighting})
    calculation = {"metrics": {key: 63.13}, "curve": {"x": [0], "y": [63.13]},
                   "plot": {"labels": ["1000"]}}
    metrics, display_payload = calculation_payload(analysis_instance, calculation, 0)
    item = instance(kind=kind, metrics=metrics)
    item["display_payload"] = display_payload
    state = WorkbenchResultState()
    open_round(state)
    result = state.receive("round-1", "station-a", "forward", payload(items=[item]))
    expected = f"63.13 {_plot_unit(analysis_instance.parameters)}" if kind == "SPL" else "合格"
    assert result.rows[0][1] == expected


def test_values_and_judgements_survive_other_instance_and_task_failures():
    state = WorkbenchResultState()
    open_round(state)
    items = [instance(metrics={"overall_spl": 50}, judgement="NG"),
             instance("FFT", "FFT", None, execution_status="分析失败")]
    result = state.receive("round-1", "station-a", "forward", payload(items=items, failed=True))
    assert result.forward == "NG"
    assert result.rows == [["SPL", "50.00", "--"], ["FFT", "分析失败", "--"]]


@pytest.mark.parametrize("stage,text", [("validation", "检查未通过"), ("calculation", "计算失败")])
def test_instance_failure_uses_the_returned_stage(stage, text):
    state = WorkbenchResultState()
    open_round(state)
    failed = dict(instance(execution_status="分析失败"), error={"stage": stage, "message": "实例错误"})
    result = state.receive("round-1", "station-a", "forward", payload(items=[failed]))
    assert result.rows[0][1] == text
    assert result.tooltips == {(0, 1): "实例错误"}
    cancelled = state.cancel_round("round-1")["station-a"]
    assert cancelled.rows[0][1] == "--" and not cancelled.tooltips


@pytest.mark.parametrize("kind,metric,metrics,expected", [
    ("SHRP", "curve_y", {"s_mean_acum": 1.03}, "判定失败"),
    ("FLUC", "f90_vacil_hms", {"f90_vacil_hms": .0106, "unit": "vacil"}, "0.0106 vacil（判定失败）"),
    ("SHRP", "s_max_acum", {"s_mean_acum": 1.03}, "判定失败"),
    ("ROUGH", "r_max_asper", {"r_max_asper": 0.25, "unit": "asper"}, "0.25 asper（判定失败）"),
    ("SPL", "overall_spl", {"overall_spl": 60, "weighting": "A"}, "60.00 dB(A)（判定失败）"),
    ("LOUD", "max_transient", {"max_transient_phon": 70, "unit": "sone"}, "70.00 phon（判定失败）"),
])
def test_failed_judgement_uses_only_the_selected_scalar(kind, metric, metrics, expected):
    state = WorkbenchResultState()
    open_round(state, stations=[("station-a", 1, ("item",))])
    selected = selected_station_scalars([AnalysisInstance("item", kind, 0, {
        "limit_checked": True, "limit_metric": metric, "curve_limit_unit": "phon",
    })])
    failed = dict(instance("item", kind, judgement=None, metrics=metrics),
                  judgement_status="failed", error={"stage": "judgement", "message": "无有效阈值"})
    result = state.receive("round-1", "station-a", "forward", payload(items=[failed]), selected_scalars=selected)
    assert result.rows == [["item", expected, "--"]]
    assert result.tooltips == {(0, 1): "无有效阈值"}
    assert not result.ng_ranges and not result.ok_ranges


def test_rms_plot_uses_the_first_valid_station_value_for_each_condition_and_channel():
    state = WorkbenchResultState()
    open_round(state, stations=[("station-a", 1, ("窗口", "全段"))])
    first = dict(instance("窗口", "VIBRATION_RMS", "NG", metric="rms",
                          metrics={"rms": .0525912, "unit": "m/s²"}), channel_index=1)
    second = instance("窗口", "VIBRATION_RMS", judgement=None, metrics={"rms": 0., "unit": "m/s²"})
    entire = dict(instance("全段", "VIBRATION_RMS", judgement=None,
                           metrics={"rms": 6.934, "unit": "m/s²"}), channel_index=1)
    left = state.receive("round-1", "station-a", "forward", payload(items=[entire, first, second]))
    assert left.rows[0][1] == "CH2: 0.05259 m/s²\nCH1: 0 m/s²"
    assert left.vibration_rms["forward"] == {2: ("窗口", "0.05259 m/s²"), 1: ("窗口", "0 m/s²")}
    reverse = state.receive("round-1", "station-a", "reverse",
                            payload("reverse", [first, first, dict(second, execution_status="分析失败"), entire,
                                                instance("全段", "VIBRATION_RMS", metrics={"rms": float("nan")})]))
    assert reverse.vibration_rms["forward"] == left.vibration_rms["forward"]
    assert reverse.vibration_rms["reverse"] == {2: ("全段", "6.934 m/s²")}


def test_config_keys_keep_same_type_items_separate_in_frozen_order():
    state = WorkbenchResultState()
    keys = ["SPL-A", "SPL-B", "FFT"]
    open_round(state, stations=[["station-a", 1, keys]])
    keys[:] = ["changed"]
    items = [instance("SPL-B", metrics={"overall_spl": 20}),
             instance("SPL-A", metrics={"overall_spl": 10})]
    result = state.receive("round-1", "station-a", "reverse", payload("reverse", items))
    assert result.rows == [["SPL-A", "--", "10.00"], ["SPL-B", "--", "20.00"],
                           ["FFT", "--", "--"]]


@pytest.mark.parametrize("forward,reverse", product(("OK", "NG", "--"), repeat=2))
@pytest.mark.parametrize("reverse_first", [False, True])
def test_pair_counts_only_after_both_terminals_with_recording_timestamp(
        forward, reverse, reverse_first):
    state = WorkbenchResultState()
    recorded_at = datetime(2026, 11, 11, 23, 59, 59)
    open_round(state, recorded_at=recorded_at)
    directions = [("forward", forward), ("reverse", reverse)]
    if reverse_first:
        directions.reverse()
    first_direction, first_status = directions[0]
    first = state.receive("round-1", "station-a", first_direction,
                          payload(first_direction, [instance(judgement=first_status)]))
    assert first.complete is False
    assert first.result == "--"
    assert getattr(first, first_direction) == first_status
    assert state.records_for(recorded_at.date()) == []
    last_direction, last_status = directions[1]
    last = state.receive("round-1", "station-a", last_direction,
                         payload(last_direction, [instance(judgement=last_status)]))
    assert last.complete is True
    with pytest.raises(AttributeError):
        last.complete = False
    expected = "NG" if "NG" in (forward, reverse) else "OK" if "OK" in (forward, reverse) else "--"
    assert (last.forward, last.reverse, last.result) == (forward, reverse, expected)
    assert state.records_for(recorded_at.date()) == [{
        "completed_at": recorded_at, "station_id": 1, "product_code": "007",
        "forward": forward, "reverse": reverse,
        "result": "未标记" if expected == "--" else expected,
    }]
    assert state.records_for(date(2026, 11, 12)) == []


def test_failed_terminal_still_completes_pair_and_duplicate_never_overwrites():
    state = WorkbenchResultState()
    open_round(state)
    first = state.receive("round-1", "station-a", "forward", payload(failed=True))
    assert first.complete is False
    assert state.receive("round-1", "station-a", "forward", payload(items=[instance()])) is None
    assert state.records_for(date(2026, 11, 11)) == []
    last = state.receive("round-1", "station-a", "reverse", payload("reverse", failed=True))
    assert last.complete is True
    assert last.forward == last.reverse == last.result == "--"
    assert state.receive("round-1", "station-a", "reverse", payload("reverse", [instance()])) is None
    assert len(state.records_for(date(2026, 11, 11))) == 1
    assert state.records_for(date(2026, 11, 11))[0]["result"] == "未标记"


def test_stations_rounds_and_recording_days_complete_independently():
    state = WorkbenchResultState()
    stations = (("station-a", 2, ("SPL",)), ("station-b", 4, ()))
    open_round(state, stations=stations)
    state.receive("round-1", "station-a", "forward", payload(items=[instance()]))
    open_round(state, "round-2", stations=stations, recorded_at=datetime(2026, 11, 12),
               product_code="new", source_identity="new.json")
    current = state.receive("round-2", "station-a", "forward", payload(items=[instance()]))
    assert current.reverse == "--" and current.rows == [["SPL", "无有效数值", "--"]]
    old = state.receive("round-1", "station-a", "reverse", payload("reverse", [instance(judgement="NG")]))
    assert old.result == "NG"
    for direction in ("reverse", "forward"):
        empty = state.receive("round-1", "station-b", direction, payload(direction, station="station-b"))
        assert empty.rows == []
    assert [record["station_id"] for record in state.records_for(date(2026, 11, 11))] == [2, 4]
    assert state.records_for(date(2026, 11, 12)) == []
    current = state.receive("round-2", "station-a", "reverse", payload("reverse", [instance()]))
    assert current.result == "OK"
    assert state.records_for(date(2026, 11, 12))[0]["product_code"] == "new"


def test_reopening_round_and_mutating_snapshots_cannot_reset_or_change_state():
    state = WorkbenchResultState()
    open_round(state)
    original = payload(items=[instance(metrics={"overall_spl": 12})])
    first = state.receive("round-1", "station-a", "forward", original)
    first.rows[0][1] = "caller mutation"
    first.rows.clear()
    original["instance_results"][0]["metrics"]["overall_spl"] = 999
    open_round(state, recorded_at=datetime(2026, 11, 12), product_code="changed")
    last = state.receive("round-1", "station-a", "reverse", payload("reverse"))
    assert last.forward == "OK" and last.rows[0] == ["SPL", "12.00", "--"]
    records = state.records_for(date(2026, 11, 11))
    records[0]["product_code"] = "changed"
    records.append({})
    assert state.records_for(date(2026, 11, 11))[0]["product_code"] == "007"
    assert len(state.records_for(date(2026, 11, 11))) == 1
    assert WorkbenchResultState().records_for(date(2026, 11, 11)) == []


@pytest.mark.parametrize("round_id,station,condition,changed_field,changed_value,diagnostic", [
    ("unknown-round", "station-a", "forward", None, None, "unknown-round"),
    ("round-1", "unknown-station", "forward", None, None, "unknown-station"),
    ("round-1", "station-a", "unknown-condition", None, None, "unknown-condition"),
    ("round-1", "station-a", "forward", "station_id", "wrong-station", "wrong-station"),
    ("round-1", "station-a", "forward", "condition_id", "wrong-condition", "wrong-condition"),
])
def test_invalid_identity_reports_context_without_consuming_terminal(
        round_id, station, condition, changed_field, changed_value, diagnostic):
    state = WorkbenchResultState()
    open_round(state)
    incoming = payload()
    if changed_field:
        incoming[changed_field] = changed_value
    with pytest.raises(ValueError, match=diagnostic) as error:
        state.receive(round_id, station, condition, incoming)
    assert "round" in str(error.value)
    if changed_field:
        assert incoming["task_id"] in str(error.value)
    assert state.records_for(date(2026, 11, 11)) == []
    assert state.receive("round-1", "station-a", "forward", payload()) is not None


def test_daily_record_store_accepts_completed_day_snapshot_and_counts_categories():
    state = WorkbenchResultState()
    for round_id, status in (("round-ok", "OK"), ("round-ng", "NG"), ("round-unmarked", "--")):
        open_round(state, round_id)
        for direction in ("forward", "reverse"):
            state.receive(round_id, "station-a", direction, payload(direction, [instance(judgement=status)]))
    store = DailyRecordStore()
    day = date(2026, 11, 11)
    store.replace(state.records_for(day), day)
    assert (store.summary.total, store.summary.ok, store.summary.ng,
            store.summary.unmarked, store.summary.pass_rate) == (3, 1, 1, 1, "33.3%")
    next_day = date(2026, 11, 12)
    store.replace(state.records_for(next_day), next_day)
    assert (store.summary.total, store.summary.pass_rate) == (0, "--")
