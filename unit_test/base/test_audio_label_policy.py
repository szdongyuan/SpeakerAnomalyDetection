"""Shared backend judgement aggregation and audio storage labels."""

import pytest

from base.audio_label_policy import aggregate_judgements, audio_label_for_results, reconcile_terminal_judgement


@pytest.mark.parametrize("early_verdict,final_verdict,expected", [
    ("OK", " ok ", "OK"),
    (None, "OK", "结果不完整"),
    ("NG", "OK", "NG（结果不完整）"),
])
def test_terminal_reconciliation_never_converts_conflicting_evidence_to_ok(
        early_verdict, final_verdict, expected):
    identity = {"config_key": "SPL", "analysis_type": "SPL", "channel_index": 0}
    early = {**identity, "execution_status": "分析完成", "judgement_status": "completed",
             "judgement": early_verdict}
    final = {**early, "judgement": final_verdict}
    summary, conflict = reconcile_terminal_judgement(
        {"instance_results": [final]}, [identity], [early],
    )
    assert summary["status"] == expected
    assert conflict == (expected != "OK")


@pytest.mark.parametrize("terminal_verdicts", [("NG",), (), ("OK", "OK")],
                         ids=["changed", "missing", "duplicate"])
def test_reconciliation_locates_the_affected_item_and_channel(terminal_verdicts):
    spl = dict(config_key="spl", analysis_type="SPL", channel_index=0)
    sharp1 = dict(config_key="sharp", analysis_type="SHRP", channel_index=0)
    sharp2 = dict(sharp1, channel_index=1)
    rough = dict(config_key="rough", analysis_type="ROUGH", channel_index=0)
    expected = [spl, sharp1, sharp2, rough]
    early = [dict(item, execution_status="分析完成", judgement_status="completed", judgement="OK")
             for item in expected]
    early[3].update(judgement_status="failed", judgement=None)
    final = [early[3], early[1], early[0], *(dict(early[2], judgement=v) for v in terminal_verdicts)]

    summary, conflict = reconcile_terminal_judgement({"instance_results": final}, expected, early)

    assert conflict
    assert summary["failed_required"] == ([sharp2, rough] if terminal_verdicts else [rough])
    assert summary["missing_required"] == ([] if terminal_verdicts else [sharp2])
    assert summary["status"] == ("NG（结果不完整）" if "NG" in terminal_verdicts else "结果不完整")


@pytest.mark.parametrize("values,expected", [
    ([], "--"),
    (["OK", "OK"], "OK"),
    (["OK", "NG", None], "NG"),
    ([None, "OK"], "OK"),
    ([None, "--", "failed"], "--"),
    ([None, 0, False, {}, [], "", "unknown"], "--"),
    ([" ok ", "\tOK\n"], "OK"),
    (["\tng\n", "ok"], "NG"),
    ([" ", "\t", "--"], "--"),
])
def test_aggregate_judgements_uses_ng_then_any_ok(values, expected):
    assert aggregate_judgements(iter(values)) == expected


@pytest.mark.parametrize("items,expected", [
    ([], "not_labeled"),
    ([{"judgement": "OK"}, {"judgement": "OK"}], "OK"),
    ([{"judgement": "OK"}, {"judgement": "NG"}], "NG"),
    ([{"judgement": "OK"}, {"judgement": None, "execution_status": "分析失败"}], "OK"),
    ([{"judgement": None, "execution_status": "分析失败"}], "not_labeled"),
    ([{}, {"judgement": "unknown"}], "not_labeled"),
    ([{"judgement": " ok ", "judgement_status": "unavailable",
       "execution_status": "分析失败", "error": {"stage": "csv_save"}}], "not_labeled"),
    ([{"judgement": " nG\n"}, {"judgement": "ok"}], "NG"),
])
def test_audio_labels_use_only_judgements_and_map_unknown_at_storage_boundary(items, expected):
    assert audio_label_for_results(iter(items)) == expected
