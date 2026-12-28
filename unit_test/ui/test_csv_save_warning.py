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
