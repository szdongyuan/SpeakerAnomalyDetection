"""CSV save warnings must survive status updates without taking input focus."""

from datetime import datetime
from unittest.mock import Mock

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QLineEdit, QMainWindow

from main_window import MainWindow


@pytest.fixture
def window(ui_qapp):
    view = MainWindow.__new__(MainWindow)
    QMainWindow.__init__(view)
    view.user_name = "Test"
    view.access_lvl = "Engineer"
    view.mic = None
    view.default_logger = Mock()
    view.show_statusbar_layout()
    view.resize(900, 140)
    view.setCentralWidget(QLineEdit())
    view.show()
    view.activateWindow()
    view.centralWidget().setFocus()
    ui_qapp.processEvents()
    yield view
    view.hide()
    view.deleteLater()


def result(reason=None, *, station=2, condition="Forward"):
    artifact = {"kind": "curve_csv", "status": "saved", "error": None}
    if reason:
        artifact.update(status="failed", error={"message": reason})
    return {
        "event_type": "task_result", "task_id": "test", "is_current": True,
        "station_ordinal": station, "condition_name": condition,
        "recorded_at": datetime(2026, 1, 2, 10, 32, 16),
        "payload": {"execution_status": "分析完成", "instance_results": [
            {"config_key": "SPL", "analysis_type": "SPL", "artifacts": [artifact]},
        ]},
    }


def test_warning_survives_success_and_clears_without_stealing_focus(window, ui_qapp):
    warning = window.csv_save_warning
    assert not warning.isVisible()
    window._on_analysis_event(result())
    assert not warning.isVisible()
    window._on_analysis_event(result("disk full"))
    assert "CSV" in window.statusBar().currentMessage()
    assert "分析未全部完成" not in window.statusBar().currentMessage()
    window._on_analysis_event(result(station=3))
    window.statusBar().showMessage("Ready")
    ui_qapp.processEvents()
    assert warning.isVisible()
    assert all(text in warning.toolTip() for text in ("10:32:16", "2", "Forward", "SPL", "disk full"))
    assert window.centralWidget().hasFocus()
    QTest.mouseClick(warning, Qt.LeftButton)
    assert not warning.isVisible()
    assert window.centralWidget().hasFocus()
    window._on_analysis_event(result("access denied", station=4, condition="Reverse"))
    assert warning.isVisible()
    assert "Reverse" in warning.toolTip() and "disk full" not in warning.toolTip()
    assert warning.focusPolicy() == Qt.NoFocus
    QTest.keyClicks(window.centralWidget(), "SN1001")
    assert window.centralWidget().text() == "SN1001"


def test_late_failure_and_task_error_are_both_reported(window):
    event = result("no space", condition="<b>Reverse</b>")
    event["is_current"] = False
    event["payload"]["error"] = {"message": "judgement conflict"}
    window._on_analysis_event(event)
    assert "judgement conflict" in window.statusBar().currentMessage()
    assert "no space" in str(window.default_logger.warning.call_args_list)
    assert window.csv_save_warning.isVisible()
    tip = window.csv_save_warning.toolTip()
    assert "no space" in tip and "&lt;b&gt;Reverse" in tip


def test_no_warning_for_analysis_error_or_during_shutdown(window):
    event = result()
    event["payload"]["execution_status"] = "分析失败"
    window._on_analysis_event(event)
    assert not window.csv_save_warning.isVisible()
    window._closing = True
    window._on_analysis_event(result("disk full"))
    assert not window.csv_save_warning.isVisible()
    assert "disk full" in str(window.default_logger.warning.call_args)


def test_success_has_no_log_and_each_failed_task_has_one_warning(window):
    window._on_analysis_event(result())
    window.default_logger.warning.assert_not_called()
    for station in range(1, 5):
        event = result("disk full", station=station)
        event["task_id"] = f"task-{station}"
        window._on_analysis_event(event)
    calls = window.default_logger.warning.call_args_list
    assert len(calls) == 4
    for station, call in enumerate(calls, 1):
        fmt, *args = call.args
        message = fmt % tuple(args)
        assert f"task-{station}" in message and f"station={station}" in message
        assert "Forward" in message and "files=1" in message


def test_failed_files_group_shared_summaries_but_count_channel_files(window):
    from copy import deepcopy

    event = result()
    items = event["payload"]["instance_results"] = []
    for channel in (0, 2):
        for key, kinds in (("SPL", ["overall_spl_csv", "curve_csv"]), ("AI", ["ai_summary_csv"])):
            items.append({
                "config_key": key, "channel_index": channel,
                "artifacts": [
                    {"kind": kind, "status": "failed", "error": {"type": "OSError", "message": "disk full"}}
                    for kind in kinds
                ],
            })
    items[0]["artifacts"].append({"kind": "ignored", "status": "saved", "error": None})
    original = deepcopy(event)
    window._on_analysis_event(event)
    assert event == original
    window.default_logger.warning.assert_called_once()
    fmt, *args = window.default_logger.warning.call_args.args
    message = fmt % tuple(args)
    assert "files=5" in message and message.count("disk full") == 1
    assert "SPL/overall_spl_csv[CH1,CH3]" in message
    assert "SPL/curve_csv[CH1,CH3]" in message
    assert "AI/ai_summary_csv[CH1,CH3]" in message
    assert "ignored" not in message
    assert "SPL" in window.csv_save_warning.toolTip() and "AI" not in window.csv_save_warning.toolTip()


def test_late_failures_keep_separate_reasons_and_use_task_identifiers(window):
    event = result("no space")
    del event["station_ordinal"], event["condition_name"]
    event["is_current"] = False
    event["payload"].update(station_id="station-x", condition_id="reverse")
    first, = event["payload"]["instance_results"]
    first.update(channel_index=1)
    first["artifacts"].append({
        "kind": "overall_spl_csv", "status": "failed",
        "error": {"type": "PermissionError", "message": "access\ndenied"},
    })
    window._on_analysis_event(event)
    window.default_logger.warning.assert_called_once()
    fmt, *args = window.default_logger.warning.call_args.args
    message = fmt % tuple(args)
    assert "station-x" in message and "reverse" in message and "files=2" in message
    assert "no space" in message and "PermissionError" in message and "denied" in message
    assert len(message.splitlines()) == 1
