"""Regression coverage for result docking and per-configuration layouts."""

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import QEvent, QPoint, Qt
from PyQt5.QtGui import QContextMenuEvent, QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMenu, QVBoxLayout, QWidget

from ui.sequence.result_layout import SUMMARY, WAVE, groups, reconcile
from ui.sequence.result_workspace import ResultWorkspace
from ui.signal_analysis_window import AnalysisResultSummaryWindow, SplFrequency


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def workspace(app, tmp_path, monkeypatch):
    monkeypatch.setenv("SPEAKER_USER_ROOT", str(tmp_path))
    board = QWidget()
    QVBoxLayout(board)
    area = ResultWorkspace(QWidget(), SimpleNamespace(content_widget=board))
    area.resize(960, 620)
    area.show()
    board.show()
    publish(area)
    app.processEvents()
    yield area
    area.clear_results()
    area.close()
    board.close()
    app.processEvents()


def publish(area, config="demo", user="A"):
    results = {"SPLF 2--通道2": (False, 0.25), "SPLF 1": (True, 0.1)}
    area.present({
        "a": SplFrequency("SPLF 1"),
        "b": SplFrequency("SPLF 2--通道2"),
        "c": SplFrequency("SPLF 3"),
        SUMMARY: AnalysisResultSummaryWindow(results),
    }, results, config, user)


def drag(bar, start, dest):
    QTest.mousePress(bar, Qt.LeftButton, pos=start)
    QApplication.sendEvent(bar, QMouseEvent(
        QEvent.MouseMove, dest, bar.mapToGlobal(dest),
        Qt.NoButton, Qt.LeftButton, Qt.NoModifier,
    ))
    assert bar.pane.owner.indicator.isVisible()
    QTest.mouseRelease(bar, Qt.LeftButton, pos=dest)
    QApplication.processEvents()


def test_toolbar_and_initial_ng(workspace):
    w = workspace
    assert set(w.buttons) == {"merge", "h", "v", "grid"}
    for button in w.buttons.values():
        assert button.text() == "" and not button.icon().isNull()
        assert button.toolTip() == button.accessibleName() != ""
    assert w.save_button.text()
    assert len(w.panes) == 1
    assert w.panes[0].stack.currentWidget() is w.pages["b"]
    assert w.pages["b"].isVisible() and not w.pages["b"].isWindow()
    assert w.pages["b"].layout().menuBar().isHidden()
    assert w.pages["b"].layout().menuBar().grip.isHidden()
    w.ng.click()
    visible = [w.items.item(i).data(Qt.UserRole) for i in range(w.items.count()) if not w.items.item(i).isHidden()]
    assert visible == ["b"]


@pytest.mark.parametrize("mode,count", [("h", 2), ("v", 2), ("grid", 4)])
def test_presets_zoom_and_merge(workspace, app, mode, count):
    w = workspace
    original = dict(w.pages)
    w.buttons[mode].click()
    app.processEvents()
    assert len(w.panes) == count
    order = [pane.node["tabs"][:] for pane in w.panes]
    w.buttons[mode].click()
    app.processEvents()
    assert [pane.node["tabs"] for pane in w.panes] == order
    assert all(p.stack.currentWidget().isVisible() for p in w.panes)
    w.zoom(w.panes[-1])
    assert [p for p in w.panes if p.isVisible()] == [w.panes[-1]]
    w.unzoom()
    assert all(p.isVisible() for p in w.panes)
    w.buttons["merge"].click()
    assert len(w.panes) == 1 and w.pages == original
    assert set(w.panes[0].node["tabs"]) == set(original)


def test_drag_to_split_then_merge_and_reorder(workspace):
    w = workspace
    pane = w.panes[0]
    bar = pane.bar
    start = bar.tabRect(1).center()
    edge = QPoint(pane.width()-8, pane.height()//2)
    drag(bar, start, bar.mapFromGlobal(pane.mapToGlobal(edge)))
    assert len(w.panes) == 2 and w.panes[1].node["tabs"] == ["a"]
    left, right = w.panes
    bar = right.bar
    drag(bar, bar.tabRect(0).center(), bar.mapFromGlobal(left.mapToGlobal(left.rect().center())))
    assert len(w.panes) == 1 and w.panes[0].node["active"] == "a"
    bar = w.panes[0].bar
    drag(bar, bar.tabRect(bar.count()-1).center(), bar.tabRect(0).topLeft() + QPoint(4, 6))
    assert w.panes[0].node["tabs"][0] == "a"


def test_float_hide_and_recover(workspace, app):
    w = workspace
    w.move_tab(w.panes[0], None, "float")
    app.processEvents()
    assert w.pages["b"].window() is w.floats[0]
    w.floats[0].close()
    assert not w.floats and w.pages["b"].window() is w
    w.move_tab(w.panes[0], None, "hide")
    assert w.pages["b"].isHidden()
    w.reveal("b")
    assert w.pages["b"].isVisible()


def test_clear_retires_all_floats_and_open_menu(workspace, app):
    w = workspace
    for _ in range(2):
        w.move_tab(w.panes[0], None, "float")
    app.processEvents()
    assert len(w.floats) == 2
    bar = w.panes[0].bar
    point = bar.tabRect(0).center()
    QApplication.sendEvent(bar, QContextMenuEvent(QContextMenuEvent.Mouse, point, bar.mapToGlobal(point)))
    assert bar.findChild(QMenu).isVisible()
    w.clear_results()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    app.processEvents()
    assert not w.floats and not w.panes
    assert w.pages[WAVE].isVisible()


def test_layout_survives_retest_and_explicit_save_is_scoped(workspace, app):
    w = workspace
    w.arrange("h")
    app.processEvents()
    w.root.setSizes([340, 600])
    w.reveal(SUMMARY)
    w.save_button.click()
    assert w.path.exists()
    previous = w.pages["b"]
    w.clear_results()
    assert w.pages[WAVE].isVisible() and w.tools.isHidden()
    publish(w)
    assert len(w.panes) == 2 and w.pages["b"] is not previous
    publish(w, config="other")
    assert len(w.panes) == 1
    publish(w, user="B")
    assert len(w.panes) == 1
    w.sessions.clear()
    publish(w)
    app.processEvents()
    assert len(w.panes) == 2 and w.pages[SUMMARY].isVisible()
    assert w.root.sizes()[1] > 1.5 * w.root.sizes()[0]


def test_queue_change_prunes_empty_cells_and_corrupt_state_falls_back(workspace):
    w = workspace
    w.arrange("grid")
    updated = reconcile(w.state, [WAVE, "b", "new"], "b")
    cells = list(groups(updated["root"]))
    assert len(cells) == 2
    assert sorted(k for cell in cells for k in cell["tabs"]) == sorted([WAVE, "b", "new"])
    assert reconcile({"root": None}, [WAVE, "new"], "new")["root"]["active"] == "new"
