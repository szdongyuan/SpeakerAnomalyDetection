"""Exercise paired result consumption through recording, submission and polling."""

from datetime import date, datetime
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from PyQt5.QtWidgets import QLabel, QPushButton, QTableWidget

from base.audio_label_sync import AudioLabelJob
from base.workbench_analysis_config import AnalysisTestQueue
from base.workbench_summary_store import WorkbenchSummarySnapshot, WorkbenchSummaryStore
from ui.sequence.motor_information_summary_panel import MotorInformationSummaryPanel
from unit_test.ui.test_motor_workbench_controller import (
    config, workbench, recording_workbench, paired_recording_workbench, configuration_with,
)
from unit_test.ui.test_workbench_recording_startup import AnalysisServiceStub
from unit_test.ui.test_workbench_result_state import instance


def result_event(task, instances=(), *, failed=False):
    return {
        "event_type": "task_result", "task_id": task["task_id"],
        "station_id": task["station_id"],
        "payload": {
            "task_id": task["task_id"], "station_id": task["station_id"],
            "condition_id": task["condition_id"],
            "execution_status": "分析失败" if failed else "分析完成",
            "instance_results": list(instances),
            "error": {"stage": "wav_read", "message": "missing WAV"} if failed else None,
        },
    }


@pytest.fixture
def sync(paired_recording_workbench, workbench, monkeypatch):
    from ui.sequence import motor_workbench_controller as module

    w = paired_recording_workbench
    clock = SimpleNamespace(now=lambda: datetime(2026, 11, 11, 12))
    monkeypatch.setattr(module, "datetime", clock)
    service, events = AnalysisServiceStub(), []
    w.controller.bind_analysis_service(service, events.append)
    w.controller.activate_analysis()
    summary = MotorInformationSummaryPanel()
    published = []

    def publish(records, day):
        published.append((records, day))
        summary.set_daily_records(records, day)

    w.controller.bind_result_summary(publish)

    def record():
        w.controller.start_recording()
        w.complete()
        return {task["station_id"]: task for task in service.submissions[-1]["tasks"]}

    def deliver(*incoming):
        service.events.extend(incoming)
        w.controller.poll_analysis_events()

    yield SimpleNamespace(w=w, panel=workbench.panel, grid=workbench.grid, summary=summary, service=service,
                          events=events, record=record, deliver=deliver, clock=clock,
                          published=published)
    summary.close()
    summary.deleteLater()


def labels(summary):
    return tuple(getattr(summary, name + "_label").text()
                 for name in ("total", "ok", "ng", "unmarked", "rate"))


def test_channel_errors_stay_in_their_station_item_and_condition_until_next_round(sync):
    w = sync.w
    stations = []
    for station in w.config.recording.context.stations:
        ch1, = station.channels
        ch2 = replace(ch1, channel_id="second", channel_name="CH2",
                      hardware_channel=replace(ch1.hardware_channel, physical_channel_index=1))
        stations.append(replace(station, channels=(ch1, ch2)))
    queue = AnalysisTestQueue("wav", {
        "display_sequence": ["SPL", "尖锐度"],
        "SPL": {"type": "SPL", "analysis_channels": [0]},
        "尖锐度": {"type": "SHRP", "analysis_channels": [0, 1], "limit_checked": True,
                 "limit_metric": "s_max_acum", "scalar_upper_enabled": True, "scalar_upper_value": 3.0},
    })
    w.repository.result = configuration_with(w.config, stations=tuple(stations), test_queues={"queue-a": queue})
    w.controller.refresh_configuration()
    first, second = sync.record(), sync.record()
    table = sync.panel.findChild(QTableWidget, "stationTable1")
    other_station = sync.panel.findChild(QTableWidget, "stationTable2")
    sync.panel.findChild(QPushButton, "stationHeader1").click()
    assert not table.isHidden()

    sharp = instance("尖锐度", "SHRP", None, metrics={"s_mean_acum": 1.03, "s_max_acum": 1.04, "unit": "acum"})
    sharp.update(judgement_status="failed", error={"stage": "judgement", "message": "无有效阈值"})
    failed_channel = dict(sharp, channel_index=1, execution_status="分析失败", judgement_status="not_executed",
                          metrics={}, error={"stage": "calibration", "message": "缺少标定系数"})
    sync.deliver(result_event(first["right"], [instance(metrics={"overall_spl": 65}), sharp, failed_channel]))
    assert table.item(1, 1).text() == "CH1: 1.04 acum（判定失败）\nCH2: 标定失败"
    tip = "CH1: 无有效阈值\nCH2: 缺少标定系数"
    assert table.item(1, 1).toolTip() == tip
    assert table.item(0, 1).text() == "65.00" and not table.item(0, 1).toolTip()
    assert table.item(1, 2).text() == "--" and not table.item(1, 2).toolTip()
    assert other_station.item(1, 1).text() == "--" and not other_station.item(1, 1).toolTip()
    success = dict(sharp, judgement_status="completed", judgement="OK", error=None,
                   metrics={**sharp["metrics"], "limit_metric": "s_max_acum"})
    sync.deliver(result_event(second["right"], [success, failed_channel]))
    assert table.item(1, 1).toolTip() == tip
    assert table.item(1, 2).text() == "CH1: 1.04 acum\nCH2: 标定失败"
    assert table.item(1, 2).toolTip() == "CH2: 缺少标定系数"

    sync.deliver(result_event(first["left"], [failed_channel]))
    assert other_station.item(1, 1).text() == "CH1: 缺少结果\nCH2: 标定失败"

    sync.record()
    assert table.item(1, 1).text() == "--" and not table.item(1, 1).toolTip()
    assert table.item(1, 2).text() == "--" and not table.item(1, 2).toolTip()
    sync.deliver(result_event(first["right"], [sharp, failed_channel]))
    assert table.item(1, 1).text() == "--" and not table.item(1, 1).toolTip()


@pytest.mark.parametrize("display", [None, {"show_rms": False}, {"show_rms": True}])
def test_rms_table_updates_immediately_but_plots_wait_for_all_station_terminals(sync, monkeypatch, display):
    w = sync.w
    stations = tuple(replace(station, channels=(replace(station.channels[0], signal_type="acceleration"),))
                     for station in w.config.recording.context.stations)
    item = {"type": "VIBRATION_RMS", "analysis_channels": [0], "limit_checked": False}
    if display is not None:
        item["display"] = display
    queue = AnalysisTestQueue("wav", {"display_sequence": ["RMS"], "RMS": item})
    w.repository.result = configuration_with(w.config, stations=stations, test_queues={"queue-a": queue})
    w.controller.refresh_configuration()
    plotted = []
    monkeypatch.setattr(w.controller._plot_presenter.waveforms, "show_rms",
                        lambda event, values: plotted.append((event["station_id"], values)))
    tasks = sync.record()
    rms = instance("RMS", "VIBRATION_RMS", None, metrics={"rms": .0525912, "unit": "m/s²"})
    sync.deliver(result_event(tasks["right"], [rms]))
    table = sync.panel.findChild(QTableWidget, "stationTable1")
    assert table.item(0, 1).text() == "0.05259 m/s²"
    assert not plotted and "vibration_rms" not in sync.events[-1]
    sync.deliver(result_event(tasks["left"], failed=True))
    assert not plotted
    remaining, = tasks.keys() - {"left", "right"}
    other = dict(rms, metrics={"rms": 0.05066, "unit": "m/s²"})
    sync.deliver(result_event(tasks[remaining], [other]))
    assert dict(plotted) == {"right": {1: ("RMS", table.item(0, 1).text())},
                             remaining: {1: ("RMS", "0.05066 m/s²")}}


def test_first_valid_rms_on_channel_wins_regardless_of_legacy_display_flags(sync, monkeypatch):
    w = sync.w
    stations = tuple(replace(station, channels=(replace(station.channels[0], signal_type="acceleration"),))
                     for station in w.config.recording.context.stations)
    item = {"type": "VIBRATION_RMS", "analysis_channels": [0], "limit_checked": False}
    queue = AnalysisTestQueue("wav", {
        "display_sequence": ["first", "second"],
        "first": dict(item, display={"show_rms": False}),
        "second": dict(item, display={"show_rms": True}),
    })
    w.repository.result = configuration_with(w.config, stations=stations, test_queues={"queue-a": queue})
    w.controller.refresh_configuration()
    plotted = []
    monkeypatch.setattr(w.controller._plot_presenter.waveforms, "show_rms",
                        lambda event, values: plotted.append(values))
    tasks = sync.record()
    for task in tasks.values():
        sync.deliver(result_event(task, [
            instance(key, "VIBRATION_RMS", None, metrics={"rms": value, "unit": "m/s²"})
            for key, value in (("first", 1.), ("second", 2.))
        ]))
    table = sync.panel.findChild(QTableWidget, "stationTable1")
    assert [table.item(i, 1).text() for i in range(2)] == ["1 m/s²", "2 m/s²"]
    assert plotted == [{1: ("first", "1 m/s²")}] * len(tasks)


def early_event(task, judgement="OK"):
    event = result_event(task, [instance(judgement=judgement)])
    event["event_type"] = "judgement_ready"
    return event


@pytest.mark.parametrize("early,final", [("NG", "OK"), ("OK", "NG")])
def test_conflicting_station_reading_shows_both_verdicts(sync, early, final):
    task = sync.record()["right"]
    sync.deliver(early_event(task, early))
    reading = instance(judgement=final, metrics={"overall_spl": 55, "unit": "dB(A)"})
    sync.deliver(result_event(task, [reading]))
    cell = sync.panel.findChild(QTableWidget, "stationTable1").item(0, 1)
    assert cell.text() == "55.00 dB(A)（判定冲突）"
    assert cell.toolTip() == f"提前判定：{early}，最终判定：{final}"
    assert sync.panel.get_station_data(1)["forward"] == "NG（结果不完整）"


def test_early_pair_updates_verdict_without_counting_or_labeling(sync):
    jobs = []
    sync.w.controller.bind_audio_label_sync(jobs.append)
    first, second = sync.record(), sync.record()
    for task in (first["right"], second["right"]):
        sync.deliver(early_event(task))
    assert sync.panel.get_station_data(1)["result"] == "OK"
    assert labels(sync.summary) == ("0", "0", "0", "0", "--")
    assert jobs == []
    assert first["right"]["task_id"] in sync.w.controller._analysis_tasks
    sync.deliver(early_event(second["right"]))
    sync.deliver(result_event(first["right"], [instance()]),
                 result_event(second["right"], [instance()]))
    assert labels(sync.summary) == ("1", "1", "0", "0", "100.0%")
    assert len(jobs) == 2
    sync.deliver(result_event(second["right"], [instance()]), early_event(second["right"]))
    assert len(jobs) == 2 and labels(sync.summary)[0] == "1"


@pytest.mark.parametrize("invalid", [None, [], [None]])
def test_malformed_early_evidence_does_not_prevent_real_terminal(sync, invalid):
    first, second = sync.record(), sync.record()
    event = early_event(first["right"])
    event["payload"]["instance_results"] = invalid
    sync.deliver(event)
    assert sync.panel.get_station_data(1)["forward"] == "--"
    sync.deliver(result_event(first["right"], [instance()]),
                 result_event(second["right"], [instance()]))
    assert labels(sync.summary) == ("1", "1", "0", "0", "100.0%")


def test_old_early_result_cannot_overwrite_current_round(sync):
    first, second = sync.record(), sync.record()
    sync.record()
    sync.deliver(early_event(first["right"]), early_event(second["right"]))
    assert sync.panel.get_station_data(1)["result"] == "--"
    sync.deliver(result_event(first["right"], [instance()]),
                 result_event(second["right"], [instance()]))
    assert labels(sync.summary)[1] == "1"
    assert sync.panel.get_station_data(1)["result"] == "--"


def test_early_verdict_can_be_painted_before_terminal(sync, qt_app, tmp_path, main_ui_font):
    first, second = sync.record(), sync.record()
    sync.panel.show()
    sync.deliver(early_event(first["right"]), early_event(second["right"]))
    qt_app.processEvents()
    label = sync.panel.findChild(QLabel, "stationResult1")
    assert label.text() == "OK" and label.isVisible()
    assert sync.panel.grab().save(str(tmp_path / "early_verdict.png"))
    assert labels(sync.summary)[0] == "0"


@pytest.mark.parametrize("terminal_kind,expected", [("runtime_failure", "OK"), ("conflict", "NG（结果不完整）")])
def test_early_evidence_is_reconciled_before_all_consumers(sync, terminal_kind, expected, caplog):
    jobs = []
    sync.w.controller.bind_audio_label_sync(jobs.append)
    first, second = sync.record(), sync.record()
    sync.deliver(early_event(first["right"]), early_event(second["right"]))
    sync.deliver(result_event(first["right"], [instance()]))
    terminal = (result_event(second["right"], failed=True) if terminal_kind == "runtime_failure"
                else result_event(second["right"], [instance(judgement="NG")]))
    sync.deliver(terminal)
    assert sync.panel.get_station_data(1)["result"] == expected
    assert jobs[-1].judgement_summary["status"] == expected
    assert labels(sync.summary)[0] == "1"
    assert jobs[-1].label == ("OK" if expected == "OK" else "NG")
    if terminal_kind == "conflict":
        assert "early=" in caplog.text and "terminal=" in caplog.text
        assert "'judgement': 'NG'" in caplog.text
        assert "display_payload" not in caplog.text


def station_title(sync, column=0):
    return sync.grid._headers[column].name.toolTip()


@pytest.mark.parametrize("forward,reverse,result,counts,rate", [
    ("OK", "NG", "NG", (2, 2, 1), "40.0%"),
    ("OK", "--", "结果不完整", (2, 1, 2), "40.0%"),
    ("NG", "--", "NG（结果不完整）", (2, 2, 1), "40.0%"),
    ("--", "--", "结果不完整", (2, 1, 2), "40.0%"),
])
def test_count_snapshot_adds_completed_pairs_to_same_day_baseline(
        sync, summary_count_panel, monkeypatch, forward, reverse, result, counts, rate):
    controller = sync.w.controller
    day = sync.clock.now().date()
    baseline = WorkbenchSummarySnapshot(day, 2, 1, 1)
    rendered = []

    def render(snapshot):
        rendered.append(snapshot)
        summary_count_panel.set_summary_counts(snapshot)

    controller.bind_summary_counts(render, baseline, day)
    assert rendered == [baseline]
    assert summary_count_panel.date_label.text() == day.isoformat()
    assert labels(summary_count_panel) == ("4", "2", "1", "1", "50.0%")
    assert sync.published == []

    first, second = sync.record(), sync.record()
    first_terminal = result_event(first["right"], [instance(judgement=forward)])
    second_terminal = result_event(second["right"], [instance(judgement=reverse)])
    sync.deliver(first_terminal, first_terminal)
    assert rendered == [baseline]
    sync.deliver(second_terminal, first_terminal, second_terminal)
    expected = WorkbenchSummarySnapshot(day, *counts)
    assert rendered == [baseline, expected]
    assert labels(summary_count_panel) == ("5", *map(str, counts), rate)
    records, row_day = sync.published[0]
    assert len(sync.published) == len(records) == 1
    assert row_day == day and records[0]["result"] == result
    assert records[0]["completed_at"] == sync.clock.now()

    def unexpected_scan(_day):
        pytest.fail("Same-day refresh rescanned the result rows")

    with monkeypatch.context() as scoped:
        scoped.setattr(controller._result_state, "records_for", unexpected_scan)
        assert controller.refresh_summary_counts(day) is None
    assert len(rendered) == 2
    assert controller.refresh_summary_counts(day, force=True) is rendered[-1]
    assert rendered[-1] == expected and len(rendered) == 3
    assert baseline == WorkbenchSummarySnapshot(day, 2, 1, 1)


@pytest.fixture
def summary_count_panel(qt_app):
    panel = MotorInformationSummaryPanel()
    yield panel
    panel.close()
    panel.deleteLater()


@pytest.mark.parametrize("judgement,status,counts", [
    ("OK", "结果不完整", (2, 1, 2)),
    ("NG", "NG（结果不完整）", (2, 2, 1)),
])
def test_incomplete_round_counts_survive_same_day_restart(sync, tmp_path, judgement, status, counts):
    controller = sync.w.controller
    day = sync.clock.now().date()
    rendered = []
    controller.bind_summary_counts(rendered.append, WorkbenchSummarySnapshot(day, 2, 1, 1), day)
    first, second = sync.record(), sync.record()
    sync.deliver(result_event(first["right"], [instance(judgement=judgement)]))
    failure = result_event(second["right"], failed=True)
    sync.deliver(failure, failure)
    assert sync.panel.get_station_data(1)["result"] == status
    expected = WorkbenchSummarySnapshot(day, *counts)
    assert rendered[-1] == expected
    assert expected.summary.total == 5

    store = WorkbenchSummaryStore(tmp_path / "summary.json")
    store.save(rendered[-1])
    from ui.sequence.workbench_result_state import WorkbenchResultState
    controller._result_state = WorkbenchResultState()
    controller.bind_summary_counts(rendered.append, store.load(), day)
    assert rendered[-1] == expected


def test_count_snapshot_refreshes_at_midnight_and_keeps_old_pair_on_recording_day(sync):
    controller = sync.w.controller
    old_day, new_day = date(2026, 11, 11), date(2026, 11, 12)
    baseline = WorkbenchSummarySnapshot(old_day, 2, 1, 1)
    rendered = []
    controller.bind_summary_counts(rendered.append, baseline, old_day)
    sync.clock.now = lambda: datetime(2026, 11, 11, 23, 59, 59)
    first = sync.record()["right"]
    sync.deliver(result_event(first, [instance()]))

    sync.clock.now = lambda: datetime(2026, 11, 12, 0, 0, 3)
    empty_today = WorkbenchSummarySnapshot(new_day, 0, 0, 0)
    assert controller.refresh_summary_counts(new_day) == empty_today
    assert rendered == [baseline, empty_today]
    second = sync.record()["right"]
    sync.deliver(result_event(second, [instance()]))
    assert rendered == [baseline, empty_today, empty_today]
    assert sync.published == [([], new_day)]
    assert controller.refresh_summary_counts(old_day, force=True) == WorkbenchSummarySnapshot(old_day, 3, 1, 1)


@pytest.mark.parametrize("reverse_first", [False, True])
@pytest.mark.parametrize("forward,reverse,final_result,expected", [
    ("OK", "NG", "NG", ("1", "0", "1", "0", "0.0%")),
    ("OK", "--", "结果不完整", ("1", "0", "0", "1", "0.0%")),
    ("NG", "--", "NG（结果不完整）", ("1", "0", "1", "0", "0.0%")),
    ("--", "--", "结果不完整", ("1", "0", "0", "1", "0.0%")),
])
def test_station_updates_immediately_final_result_and_summary_wait_for_both(
        sync, reverse_first, forward, reverse, final_result, expected):
    first, second = sync.record(), sync.record()
    default_title = station_title(sync)
    first_status = lambda value: "结果不完整" if value == "--" else value
    forward_cell = {"OK": "0.00 dB(A)", "NG": "0.00 dB(A)", "--": "分析完成"}[forward]
    reverse_cell = {"OK": "64.12", "NG": "64.12", "--": "分析完成"}[reverse]
    events = [result_event(first["right"], [instance(judgement=forward, metrics={"overall_spl": 0, "unit": "dB(A)"})]),
              result_event(second["right"], [instance(judgement=reverse, metrics={"overall_spl": 64.125})])]
    if reverse_first:
        events.reverse()
    sync.deliver(events[0])
    assert labels(sync.summary) == ("0", "0", "0", "0", "--")
    assert sync.published == []
    right = sync.panel.get_station_data(1)
    assert right["reverse" if reverse_first else "forward"] == first_status(reverse if reverse_first else forward)
    assert right["rows"][0][2 if reverse_first else 1] == (reverse_cell if reverse_first else forward_cell)
    direction_label = "stationReverse1" if reverse_first else "stationForward1"
    direction = sync.panel.findChild(QLabel, direction_label)
    status = first_status(reverse if reverse_first else forward)
    assert direction.text() == ("" if status == "结果不完整" else status)
    assert direction.toolTip() == status
    table = sync.panel.findChild(QTableWidget, "stationTable1")
    assert table.item(0, 2 if reverse_first else 1).text() == (reverse_cell if reverse_first else forward_cell)
    assert right["result"] == "--"
    assert station_title(sync) == default_title
    assert sync.panel.findChild(QLabel, "stationResult1").text() == "--"
    sync.deliver(events[1])
    assert labels(sync.summary) == expected
    assert len(sync.published) == 1
    assert sync.panel.get_station_data(1)["rows"] == [["SPL", forward_cell, reverse_cell]]
    assert sync.panel.get_station_data(1)["result"] == final_result
    assert station_title(sync) == default_title + (f' · {final_result}' if final_result != '--' else '')
    result_label = sync.panel.findChild(QLabel, "stationResult1")
    assert result_label.toolTip() == final_result
    assert result_label.text() == {"结果不完整": "", "NG（结果不完整）": "NG"}.get(final_result, final_result)
    visible_title = sync.grid._headers[0].name.text()
    if "结果不完整" in final_result:
        assert final_result in visible_title
    assert all("结果不完整" not in sync.panel.findChild(QLabel, name).text()
               for name in ("stationForward1", "stationReverse1", "stationResult1"))
    assert sync.panel.get_station_data(2)["forward"] == "--"
    sync.deliver(*events, result_event({**first["right"], "task_id": "unknown"}))
    assert labels(sync.summary) == expected and len(sync.published) == 1


def test_multiple_stations_and_rounds_accumulate_without_waiting_for_other_stations(sync):
    first, second = sync.record(), sync.record()
    default_titles = [station_title(sync, column) for column in range(2)]
    sync.deliver(result_event(second["left"], [instance(judgement="NG")]),
                 result_event(first["right"], [instance()]))
    assert labels(sync.summary)[0] == "0"
    sync.deliver(result_event(first["left"], [instance()]))
    assert labels(sync.summary) == ("1", "0", "1", "0", "0.0%")
    assert station_title(sync, 0) == default_titles[0]
    assert station_title(sync, 1) == default_titles[1] + ' · NG'
    left_before = sync.panel.get_station_data(2)
    sync.deliver(result_event(second["right"], [instance()]))
    assert sync.panel.get_station_data(2) == left_before
    assert labels(sync.summary) == ("2", "1", "1", "0", "50.0%")
    assert station_title(sync, 0) == default_titles[0] + ' · OK'
    assert station_title(sync, 1) == default_titles[1] + ' · NG'
    newer_first, newer_second = sync.record(), sync.record()
    assert [station_title(sync, column) for column in range(2)] == default_titles
    sync.deliver(result_event(newer_first["right"], failed=True),
                 result_event(newer_second["right"], failed=True))
    assert labels(sync.summary) == ("3", "1", "1", "1", "33.3%")
    assert sync.panel.get_station_data(1)["rows"] == [["SPL", "--", "--"]]
    assert station_title(sync, 0) == default_titles[0] + " · 结果不完整"
    assert sync.summary.unmarked_label.text() == "1"


def test_old_reverse_latest_task_cannot_overwrite_new_round_but_completes_history(sync):
    first, second = sync.record(), sync.record()
    sync.deliver(result_event(first["right"], [instance(metrics={"overall_spl": 10})]))
    newer_first = sync.record()
    default_title = station_title(sync)
    sync.deliver(result_event(newer_first["right"], [instance(metrics={"overall_spl": 30})]))
    before = sync.panel.get_station_data(1)
    sync.deliver(result_event(second["right"], [instance(judgement="NG", metrics={"overall_spl": 20})]))
    assert sync.events[-1]["is_current"] is False
    assert sync.panel.get_station_data(1) == before
    assert station_title(sync) == default_title
    assert before["rows"] == [["SPL", "30.00", "--"]]
    assert labels(sync.summary) == ("1", "0", "1", "0", "0.0%")
    newer_second = sync.record()
    sync.deliver(result_event(newer_second["right"], [instance()]))
    assert labels(sync.summary) == ("2", "1", "1", "0", "50.0%")
    assert station_title(sync) == default_title + ' · OK'


@pytest.mark.parametrize("location,field", [
    ("event", "station_id"), ("event", "condition_id"),
    ("payload", "station_id"), ("payload", "condition_id"), ("payload", "task_id"),
])
def test_mismatched_identity_is_diagnosed_before_context_merge(sync, caplog, location, field):
    jobs = []
    sync.w.controller.bind_audio_label_sync(jobs.append)
    first, second = sync.record(), sync.record()
    incoming = result_event(first["right"], [instance()])
    (incoming if location == "event" else incoming["payload"])[field] = "wrong-identity"
    before = sync.panel.get_station_data(1)
    default_title = station_title(sync)
    sync.deliver(incoming)
    assert sync.panel.get_station_data(1) == before
    assert labels(sync.summary)[0] == "0"
    assert first["right"]["task_id"] in caplog.text
    assert field in caplog.text and "wrong-identity" in caplog.text
    assert "right" in caplog.text and "warm" in caplog.text
    assert jobs == []
    assert sync.events[-1]["payload"] is incoming["payload"]
    sync.deliver(result_event(second["right"], [instance()]))
    assert labels(sync.summary)[0] == "0"
    assert station_title(sync) == default_title


def test_minimal_legacy_event_forwards_with_diagnostic_without_receiving_terminal(sync, caplog):
    first, second = sync.record(), sync.record()
    sync.deliver({"event_type": "task_result", "task_id": first["right"]["task_id"], "payload": {}})
    assert sync.events[-1]["is_current"] is True
    assert "station_id" in caplog.text and first["right"]["task_id"] in caplog.text
    sync.deliver(result_event(second["right"], [instance()]))
    assert labels(sync.summary)[0] == "0"


@pytest.mark.parametrize("change", ["configuration", "source", "same snapshot"])
def test_refresh_keeps_history_and_current_display_obeys_configuration_identity(sync, change):
    from ui.sequence.motor_workbench_controller import WorkbenchProductSelectionPorts

    w = sync.w
    w.controller.bind_product_selection(WorkbenchProductSelectionPorts(
        product_manager=None, show_catalog=lambda *_: None, set_enabled=lambda *_: None,
        is_busy=lambda: False, is_closing=lambda: False, notify_error=lambda *_: None))
    first, second = sync.record(), sync.record()
    sync.deliver(result_event(first["right"], [instance(metrics={"overall_spl": 10})]))
    if change == "configuration":
        w.repository.result = configuration_with(w.config, project_name="changed")
    elif change == "source":
        w.repository.source_identity = "another.json"
    w.identity.sample = "new identity"
    w.controller.refresh_configuration()
    before = sync.panel.get_station_data(1)
    default_title = station_title(sync)
    sync.deliver(result_event(second["right"], [instance(judgement="NG")]))
    if change == "same snapshot":
        assert sync.events[-1]["is_current"] is True
        assert sync.panel.get_station_data(1)["result"] == "NG"
        assert station_title(sync) == default_title + ' · NG'
    else:
        assert sync.events[-1]["is_current"] is False
        assert sync.panel.get_station_data(1) == before
        assert station_title(sync) == default_title
    assert labels(sync.summary)[0] == "1"
    assert sync.published[-1][0][0]["product_code"] == "007"


def test_cross_midnight_records_use_first_wav_date_and_publish_current_local_day(sync):
    sync.clock.now = lambda: datetime(2026, 11, 11, 23, 59, 59)
    first = sync.record()
    sync.clock.now = lambda: datetime(2026, 11, 12, 0, 0, 3)
    second = sync.record()
    assert Path(first["right"]["wav_path"]).name.startswith("2026-11-11_23-59-59")
    assert Path(second["right"]["wav_path"]).name.startswith("2026-11-12_00-00-03")
    assert [entry[2].isoformat() for entry in sync.w.archive_submissions] == ["2026-11-11", "2026-11-12"]
    sync.deliver(result_event(second["right"], [instance()]))
    assert not sync.published
    sync.deliver(result_event(first["right"], [instance()]))
    records = sync.w.controller._result_state.records_for(datetime(2026, 11, 11).date())
    assert len(records) == 1 and records[0]["completed_at"] == datetime(2026, 11, 11, 23, 59, 59)
    assert sync.w.controller._result_state.records_for(datetime(2026, 11, 12).date()) == []
    assert sync.summary.date_label.text() == "2026-11-12"
    assert labels(sync.summary) == ("0", "0", "0", "0", "--")


def test_failed_first_recording_retry_uses_retry_wav_timestamp(sync):
    sync.clock.now = lambda: datetime(2026, 11, 11, 23, 59, 59)
    sync.w.controller.start_recording()
    sync.w.complete(outcome="failure")
    sync.clock.now = lambda: datetime(2026, 11, 12, 0, 0, 3)
    first, second = sync.record(), sync.record()
    sync.deliver(result_event(second["right"], [instance()]), result_event(first["right"], [instance()]))
    assert labels(sync.summary)[0] == "1"
    record = sync.published[-1][0][0]
    assert record["completed_at"] == datetime(2026, 11, 12, 0, 0, 3)
    assert Path(first["right"]["wav_path"]).name.startswith("2026-11-12_00-00-03")


def test_export_failure_preserves_completed_values_and_outward_error(sync):
    first, second = sync.record(), sync.record()
    item = instance(metrics={"overall_spl": 42})
    item["artifacts"] = [{"status": "failed", "error": {"stage": "saving", "message": "access denied"}}]
    incoming = result_event(first["right"], [item])
    sync.deliver(incoming, result_event(second["right"], [instance()]))
    assert sync.panel.get_station_data(1)["rows"] == [["SPL", "42.00", "无有效数值"]]
    assert sync.events[-2]["payload"] is incoming["payload"]
    assert labels(sync.summary) == ("1", "1", "0", "0", "100.0%")


def test_optional_summary_port_and_unexpected_consumer_errors(sync, monkeypatch):
    sync.w.controller.bind_result_summary(None)
    first, second = sync.record(), sync.record()
    sync.deliver(result_event(first["right"], [instance()]), result_event(second["right"], [instance()]))
    assert len(sync.w.controller._result_state.records_for(sync.clock.now().date())) == 1
    newer = sync.record()
    jobs = []
    sync.w.controller.bind_audio_label_sync(jobs.append)

    def fail_render(*_):
        raise RuntimeError("unexpected rendering error")

    monkeypatch.setattr(sync.panel, "show_condition_result", fail_render)
    with pytest.raises(RuntimeError, match="unexpected rendering error"):
        sync.deliver(result_event(newer["right"], [instance()]))
    assert jobs == [AudioLabelJob(newer["right"]["task_id"], newer["right"]["wav_path"], "OK", jobs[-1].result_directory, jobs[-1].judgement_summary, (sync.w.requests[-1].request_id, "right"))]
    # The first receive accepted this terminal even though rendering then failed.
    sync.deliver(result_event(newer["right"], [instance()]))
    assert len(jobs) == 1


@pytest.mark.parametrize("items,failed,label", [
    ([instance(judgement="OK"), instance("FFT", "FFT", "NG")], False, "OK"),
    ([instance(), instance("FFT", "FFT", None, execution_status="分析失败")], False, "OK"),
    ([instance(judgement="unknown")], False, "not_labeled"),
    ([], True, "not_labeled"),
    ([instance(judgement=None, execution_status="分析失败")], True, "not_labeled"),
    ([{**instance(), "artifacts": [{"status": "failed", "error": {
        "stage": "saving", "message": "access denied"}}]}], False, "OK"),
])
def test_one_direction_queues_its_own_wav_without_waiting(sync, items, failed, label):
    jobs = []
    sync.w.controller.bind_audio_label_sync(jobs.append)
    task = sync.record()["right"]
    incoming = result_event(task, items, failed=failed)
    sync.deliver(incoming)
    assert jobs == [AudioLabelJob(task["task_id"], task["wav_path"], label, jobs[-1].result_directory, jobs[-1].judgement_summary, (sync.w.requests[-1].request_id, "right"))]
    assert labels(sync.summary)[0] == "0"
    assert sync.events[-1]["payload"] is incoming["payload"]
    sync.deliver(incoming, result_event({**task, "task_id": "unknown"}, items))
    assert len(jobs) == 1


@pytest.mark.parametrize("payload", [None, [], {}, {"condition_id": "warm"}])
def test_invalid_result_has_no_label_job(sync, payload):
    jobs = []
    sync.w.controller.bind_audio_label_sync(jobs.append)
    task = sync.record()["right"]
    sync.deliver({**result_event(task), "payload": payload})
    assert jobs == []


@pytest.mark.parametrize("change", ["round", "configuration", "source"])
def test_late_result_uses_frozen_wav_after_current_identity_changes(sync, change):
    from ui.sequence.motor_workbench_controller import WorkbenchProductSelectionPorts

    w = sync.w
    w.controller.bind_product_selection(WorkbenchProductSelectionPorts(
        product_manager=None, show_catalog=lambda *_: None, set_enabled=lambda *_: None,
        is_busy=lambda: False, is_closing=lambda: False, notify_error=lambda *_: None))
    jobs = []
    w.controller.bind_audio_label_sync(jobs.append)
    first, second = sync.record(), sync.record()
    old_task = second["right"]
    old_path = old_task["wav_path"]
    # The backend's mutable submission data must not own the controller's path.
    old_task["wav_path"] = "changed-by-backend.wav"
    if change == "configuration":
        w.repository.result = configuration_with(w.config, project_name="new product")
    elif change == "source":
        w.repository.source_identity = "another.json"
    w.identity.sample = "new sample"
    w.controller.refresh_configuration()
    new_task = sync.record()["right"]
    assert new_task["wav_path"] != old_path
    sync.deliver(result_event(new_task, [instance()]))
    before = sync.panel.get_station_data(1)
    sync.deliver(result_event(old_task, [instance(judgement="NG")]))
    assert sync.events[-1]["is_current"] is False
    assert sync.panel.get_station_data(1) == before
    assert jobs == [AudioLabelJob(new_task["task_id"], new_task["wav_path"], "OK", jobs[0].result_directory, jobs[0].judgement_summary, (sync.w.requests[-1].request_id, "right")),
                    AudioLabelJob(old_task["task_id"], old_path, "NG", jobs[-1].result_directory, jobs[-1].judgement_summary, (sync.w.requests[-2].request_id, "right"))]


def test_shutdown_still_queues_accepted_analysis_terminal(sync):
    jobs = []
    sync.w.controller.bind_audio_label_sync(jobs.append)
    task = sync.record()["right"]
    sync.w.controller.begin_analysis_shutdown()
    sync.deliver(result_event(task, [instance()]))
    assert jobs == [AudioLabelJob(task["task_id"], task["wav_path"], "OK", jobs[-1].result_directory, jobs[-1].judgement_summary, (sync.w.requests[-1].request_id, "right"))]


@pytest.mark.parametrize("outcome", ["rejected", "skipped"])
def test_rejected_or_skipped_analysis_has_no_label_job(sync, outcome):
    jobs = []
    sync.w.controller.bind_audio_label_sync(jobs.append)
    if outcome == "rejected":
        def reject(payload):
            sync.service.submissions.append(payload)
            return {"accepted": False, "accepted_task_ids": [], "issues": []}
        sync.service.submit_batch = reject
    else:
        queues = {name: AnalysisTestQueue("wav", {"display_sequence": []})
                  for name in sync.w.config.analysis.test_queues}
        sync.w.repository.result = configuration_with(sync.w.config, test_queues=queues)
        sync.w.controller.refresh_configuration()
    sync.w.controller.start_recording()
    sync.w.complete()
    assert not sync.w.controller._analysis_tasks
    if sync.service.submissions:
        sync.deliver(*(result_event(task, [instance()])
                       for task in sync.service.submissions[-1]["tasks"]))
    assert jobs == []


def test_optional_label_sink_can_be_unbound(sync):
    jobs = []
    sync.w.controller.bind_audio_label_sync(jobs.append)
    sync.w.controller.bind_audio_label_sync(None)
    task = sync.record()["right"]
    sync.deliver(result_event(task, [instance()]))
    assert sync.panel.get_station_data(1)["forward"] == "OK"
    assert jobs == []




@pytest.mark.parametrize('rejection', ['admission', 'build', 'bridge'])
def test_final_title_survives_rejected_start_and_resets_on_admitted_round(sync, rejection):
    first, second = sync.record(), sync.record()
    default_title = station_title(sync)
    sync.deliver(result_event(first['right'], [instance()]),
                 result_event(second['right'], [instance(judgement='NG')]))
    sync.w.controller.refresh_configuration()
    assert station_title(sync) == default_title + ' · NG'
    if rejection == 'admission':
        sync.w.outcome.hardware_available = False
    elif rejection == 'build':
        sync.w.identity.sample = ''
    else:
        sync.w.outcome.error = RuntimeError('busy')
    sync.w.controller.start_recording()
    assert station_title(sync) == default_title + ' · NG'
    assert sync.grid._headers[0].property('stationResult') == 'NG'

    sync.w.outcome.hardware_available = True
    sync.w.identity.sample = '007'
    sync.w.outcome.error = None
    sync.w.controller.start_recording()
    assert station_title(sync) == default_title
    assert sync.grid._headers[0].property('stationResult') == '--'


def test_final_title_resets_when_configuration_changes(sync):
    first, second = sync.record(), sync.record()
    default_title = station_title(sync)
    sync.deliver(result_event(first['right'], [instance()]),
                 result_event(second['right'], [instance()]))
    assert station_title(sync) == default_title + ' · OK'
    sync.w.repository.result = configuration_with(sync.w.config, project_name='新产品')
    sync.w.controller.refresh_configuration()
    assert station_title(sync) == default_title
    assert sync.grid._headers[0].property('stationResult') == '--'


def test_final_result_without_plot_layout_still_updates_station_panel(sync):
    sync.w.repository.result = replace(sync.w.config, ui=replace(sync.w.config.ui, layout=None))
    sync.w.controller.refresh_configuration()
    assert not sync.grid._headers
    first, second = sync.record(), sync.record()
    sync.deliver(result_event(first['right'], [instance()]),
                 result_event(second['right'], [instance(judgement='NG')]))
    assert sync.panel.get_station_data(1)['result'] == 'NG'
