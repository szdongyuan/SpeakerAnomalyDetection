import os
from pathlib import Path
from time import monotonic

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from matplotlib import get_data_path
import numpy as np
import pyqtgraph as pg
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, QRect, Qt
from PyQt5.QtGui import QCursor, QFont, QFontDatabase, QFontMetricsF, QMouseEvent, QPainter, QPicture
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMenu, QWidget

from base.core_algorithm.response.frequency_band_analyzer import Band, BandAnalysisResult
from ui.signal_analysis_window import FrequencyBandAnalysis


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    widget = FrequencyBandAnalysis("FBA")
    widget.resize(420, 380)
    widget.show()
    app.processEvents()
    yield widget
    widget.close()
    app.processEvents()


@pytest.fixture
def italic_tick_font(window):
    # Offscreen Qt can have an empty font database.
    font_path = Path(get_data_path()) / "fonts" / "ttf" / "DejaVuSerif-Italic.ttf"
    font_id = QFontDatabase.addApplicationFont(str(font_path))
    try:
        font = QFont(QFontDatabase.applicationFontFamilies(font_id)[0])
        font.setItalic(True)
        font.setPixelSize(20)
        yield font
    finally:
        QFontDatabase.removeApplicationFont(font_id)


def make_result(labels, heights=None):
    bands = [
        Band(89 + i * 100, 112 + i * 100, 100 + i * 100, label)
        for i, label in enumerate(labels)
    ]
    levels = np.asarray(heights if heights is not None else [5.0] * len(bands))
    return BandAnalysisResult(bands, levels, levels, 5.0, 5.0, "Z")


def settle_plot(window):
    axis = window.analysis_plot.getAxis("bottom")
    deadline = monotonic() + 0.5
    last_state = None
    while monotonic() < deadline:
        QTest.qWait(1)
        timer = getattr(window, "_fba_tick_timer", None)
        state = (axis.width(), axis.height(), tuple(axis.range), axis._tickLevels)
        if state == last_state and (timer is None or not timer.isActive()):
            return
        last_state = state
    pytest.fail("FBA axis layout did not settle")


def visible_ticks(window):
    settle_plot(window)
    return window.analysis_plot.getAxis("bottom")._tickLevels[0]


def drawn_labels(window):
    settle_plot(window)
    axis = window.analysis_plot.getAxis("bottom")
    picture = QPicture()
    painter = QPainter(picture)
    try:
        _, _, text_specs = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    return [(rect, text) for rect, _, text in text_specs]


def test_dense_ticks_adapt_without_removing_bars(window):
    labels = [str(100 + i * 100) for i in range(20)]
    result = make_result(labels)
    window._plot_bar_chart(result, "Z")
    view = window.analysis_plot.getViewBox()
    view.setXRange(-3, len(labels) + 2, padding=0)
    narrow = visible_ticks(window)
    assert 0 < len(narrow) < len(labels)
    assert narrow[0] == (0, labels[0])
    assert narrow[-1] == (len(labels) - 1, labels[-1])
    drawn = drawn_labels(window)
    assert [text for _, text in drawn] == [text for _, text in narrow]
    assert all(left.right() <= right.left() for (left, _), (right, _) in zip(drawn, drawn[1:]))
    bars = [item for item in window.analysis_plot.items() if isinstance(item, pg.BarGraphItem)]
    assert len(bars) == 1
    np.testing.assert_array_equal(bars[0].opts["x"], np.arange(len(labels)))
    np.testing.assert_array_equal(bars[0].opts["height"], result.band_levels_weighted_db)

    window.resize(900, 380)
    assert len(visible_ticks(window)) > len(narrow)
    view.setXRange(6.5, 10.5, padding=0)
    assert visible_ticks(window) == [(i, labels[i]) for i in range(7, 11)]


def test_tick_is_omitted_when_its_drawn_width_does_not_fit_at_axis_edge(window, italic_tick_font):
    plot = window.analysis_plot
    axis = plot.getAxis("bottom")
    axis.setStyle(hideOverlappingLabels=True)
    axis.setTickFont(italic_tick_font)
    window._plot_bar_chart(make_result(["f", "100"]), "Z")
    view = plot.getViewBox()
    view.setXRange(-1, 2, padding=0)
    (edge_rect, _), _ = drawn_labels(window)

    advance = QFontMetricsF(italic_tick_font, QPicture()).horizontalAdvance("f")
    assert advance < edge_rect.width()
    # The glyph advance fits at this inset, but the drawing rectangle crosses the edge.
    edge_inset = (advance + edge_rect.width()) / 4
    units_per_pixel = 2 / axis.width()
    xmin = -edge_inset * units_per_pixel
    view.setXRange(xmin, xmin + 2, padding=0)

    assert visible_ticks(window) == [(1, "100")]
    drawn = drawn_labels(window)
    assert [text for _, text in drawn] == ["100"]
    rect, _ = drawn[0]
    assert 0 <= rect.left() < rect.right() <= axis.width()


def test_single_long_tick_can_be_omitted_and_empty_result_clears_ticks(window):
    label = "Custom frequency band " * 3
    window._plot_bar_chart(make_result([label]), "Z")
    assert visible_ticks(window) == []
    assert drawn_labels(window) == []
    window.resize(1500, 380)
    assert visible_ticks(window) == [(0, label)]
    (rect, text), = drawn_labels(window)
    assert text == label
    assert 0 <= rect.left() < rect.right() <= window.analysis_plot.getAxis("bottom").width()
    window._plot_bar_chart(make_result([]), "Z")
    assert visible_ticks(window) == []
    assert drawn_labels(window) == []


def visible_tooltip_text(window):
    tooltip = window._fba_tooltip
    return tooltip.text() if tooltip.isVisible() else None


def move_over_plot(window, x, y, *, buttons=Qt.NoButton):
    plot = window.analysis_plot
    viewport = plot.viewport()
    scene_pos = plot.getViewBox().mapViewToScene(QPointF(x, y))
    local_pos = plot.mapFromScene(scene_pos)
    event = QMouseEvent(
        QEvent.MouseMove, QPointF(local_pos), QPointF(viewport.mapToGlobal(local_pos)),
        Qt.NoButton, buttons, Qt.NoModifier,
    )
    QApplication.sendEvent(viewport, event)
    return local_pos


def test_hover_hides_in_gap_and_stays_visible_after_returning_to_same_bar(window):
    window._plot_bar_chart(make_result(["100", "200"]), "Z")
    settle_plot(window)

    move_over_plot(window, 0, 2)
    QTest.qWait(15)
    assert visible_tooltip_text(window) == "100 Hz"

    move_over_plot(window, 0.5, 2)
    assert visible_tooltip_text(window) is None
    QTest.qWait(30)
    move_over_plot(window, 0, 2)
    QTest.qWait(400)

    assert visible_tooltip_text(window) == "100 Hz"


def test_hover_fits_center_frequency_inside_screen(window, italic_tick_font):
    italic_tick_font.setPixelSize(32)
    window._fba_tooltip.setFont(italic_tick_font)
    result = make_result(["111.36"])
    result.bands[0] = Band(108.192070126, 114.625505401, 111.362339768, "111.36")
    window._plot_bar_chart(result, "Z")
    settle_plot(window)

    move_over_plot(window, 0, 0.2)
    assert visible_tooltip_text(window) == "111.362339768 Hz"
    tooltip = window._fba_tooltip
    assert tooltip.screen().availableGeometry().contains(tooltip.frameGeometry())


def test_hover_shows_center_frequency_in_a_short_narrow_window(window, italic_tick_font):
    italic_tick_font.setPixelSize(26)
    tooltip = window._fba_tooltip
    tooltip.setFont(italic_tick_font)
    result = make_result(["111.36"])
    result.bands[0] = Band(108.192070126, 114.625505401, 111.362339768, "111.36")
    window._plot_bar_chart(result, "Z")
    settle_plot(window)

    window.resize(160, 130)
    available = window.screen().availableGeometry()
    window.move(available.right() - window.width(), available.bottom() - window.height())
    settle_plot(window)
    move_over_plot(window, 0, 2)

    assert visible_tooltip_text(window) == "111.362339768 Hz"
    viewport = window.analysis_plot.viewport()
    visible_bounds = available if tooltip.isWindow() else QRect(viewport.mapToGlobal(QPoint()), viewport.size())
    assert visible_bounds.contains(QRect(tooltip.mapToGlobal(QPoint()), tooltip.size()))
    assert tooltip.height() >= tooltip.heightForWidth(tooltip.width())


def test_hover_hides_while_plot_context_menu_is_open(window):
    window._plot_bar_chart(make_result(["100", "200"]), "Z")
    settle_plot(window)
    viewport = window.analysis_plot.viewport()
    pos = move_over_plot(window, 0, 2)
    QCursor.setPos(viewport.mapToGlobal(pos))
    assert visible_tooltip_text(window) == "100 Hz"

    QTest.mouseClick(viewport, Qt.RightButton, pos=pos)
    QApplication.processEvents()
    menu = QApplication.activePopupWidget()
    assert isinstance(menu, QMenu) and menu.isVisible()
    try:
        assert visible_tooltip_text(window) is None
        move_over_plot(window, 0, 2)
        assert visible_tooltip_text(window) is None
    finally:
        menu.close()

    window.analysis_plot.getViewBox().setYRange(-1, 6, padding=0)
    settle_plot(window)
    assert visible_tooltip_text(window) is None
    move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "100 Hz"


def test_hover_clears_when_another_window_takes_focus(window):
    window._plot_bar_chart(make_result(["100"]), "Z")
    window.activateWindow()
    settle_plot(window)
    assert QApplication.activeWindow() is window
    move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "100 Hz"

    other = QWidget()
    other.move(500, 20)
    other.show()
    try:
        other.activateWindow()
        QApplication.processEvents()
        assert QApplication.activeWindow() is other
        assert visible_tooltip_text(window) is None
    finally:
        other.close()

    window.activateWindow()
    window.analysis_plot.getViewBox().setYRange(-1, 6, padding=0)
    settle_plot(window)
    assert visible_tooltip_text(window) is None
    move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "100 Hz"


def test_hover_does_not_return_during_plot_drag(window):
    window._plot_bar_chart(make_result(["100", "200"]), "Z")
    settle_plot(window)
    viewport = window.analysis_plot.viewport()
    pos = move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "100 Hz"

    QTest.mousePress(viewport, Qt.LeftButton, pos=pos)
    hidden_on_press = visible_tooltip_text(window) is None
    try:
        move_over_plot(window, 0.1, 2, buttons=Qt.LeftButton)
        hidden_during_drag = visible_tooltip_text(window) is None
    finally:
        QTest.mouseRelease(viewport, Qt.LeftButton, pos=pos)
    assert (hidden_on_press, hidden_during_drag) == (True, True)


def test_hover_rechecks_stationary_pointer_after_left_click(window):
    window._plot_bar_chart(make_result(["100", "200"]), "Z")
    settle_plot(window)
    viewport = window.analysis_plot.viewport()
    pos = move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "100 Hz"

    QTest.mousePress(viewport, Qt.LeftButton, pos=pos)
    assert visible_tooltip_text(window) is None
    QTest.mouseRelease(viewport, Qt.LeftButton, pos=pos)
    window.analysis_plot.getViewBox().setYRange(-1, 6, padding=0)
    settle_plot(window)

    assert visible_tooltip_text(window) == "100 Hz"


def test_hover_rechecks_stationary_pointer_after_right_drag_zoom(window):
    window._plot_bar_chart(make_result(["100", "200"]), "Z")
    settle_plot(window)
    viewport = window.analysis_plot.viewport()
    view = window.analysis_plot.getViewBox()
    original_range = tuple(view.viewRange()[1])
    start = end = move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "100 Hz"

    QTest.mousePress(viewport, Qt.RightButton, pos=start)
    try:
        QTest.qWait(30)
        end = move_over_plot(window, 0, 2.4, buttons=Qt.RightButton)
        assert visible_tooltip_text(window) is None
    finally:
        QTest.mouseRelease(viewport, Qt.RightButton, pos=end)
    settle_plot(window)

    assert tuple(view.viewRange()[1]) != original_range
    assert QApplication.activePopupWidget() is None
    assert visible_tooltip_text(window) == "100 Hz"


def test_y_range_refreshes_hover_without_remeasuring_x_ticks(window, monkeypatch):
    plot = window.analysis_plot
    plot.getAxis("left").setWidth(80)
    view = plot.getViewBox()
    window._plot_bar_chart(make_result(["100", "200"]), "Z")
    view.setRange(xRange=(-1, 2), yRange=(-1, 6), padding=0)
    settle_plot(window)
    geometry = view.geometry()

    axis = plot.getAxis("bottom")
    tick_updates = []
    set_ticks = axis.setTicks

    def record_ticks(ticks):
        tick_updates.append(ticks)
        set_ticks(ticks)

    monkeypatch.setattr(axis, "setTicks", record_ticks)
    move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "100 Hz"

    view.setYRange(10, 17, padding=0)
    settle_plot(window)
    assert view.geometry() == geometry
    assert visible_tooltip_text(window) is None
    assert tick_updates == []

    view.setXRange(0, 3, padding=0)
    settle_plot(window)
    assert tick_updates
    assert visible_ticks(window) == [(1, "200")]


def test_hover_uses_bar_geometry_and_current_band_frequencies(window):
    label = "Custom frequency band " * 5
    result = make_result([label] * 4, [4.0, -4.0, 0.0, np.nan])
    result.bands[1].f_high = None
    window._plot_bar_chart(result, "Z")
    view = window.analysis_plot.getViewBox()
    view.setRange(xRange=(-1, 4), yRange=(-5, 5), padding=0)
    assert visible_ticks(window) == []

    move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "100 Hz"
    move_over_plot(window, 1, -2)
    assert visible_tooltip_text(window) == "200 Hz"
    for x, y in [(0.5, 2), (1, 2), (2, 0), (3, 0), (0, 5.1)]:
        move_over_plot(window, x, y)
        assert visible_tooltip_text(window) is None
        move_over_plot(window, 0, 2)
        assert visible_tooltip_text(window) == "100 Hz"

    view.setXRange(0, 5, padding=0)
    settle_plot(window)
    assert visible_tooltip_text(window) is None
    move_over_plot(window, 1, -2)
    assert visible_tooltip_text(window) == "200 Hz"

    view.setYRange(0, 2, padding=0)
    settle_plot(window)
    assert visible_tooltip_text(window) is None

    view.setRange(xRange=(-1, 4), yRange=(-5, 5), padding=0)
    settle_plot(window)
    move_over_plot(window, 1, -2)
    assert visible_tooltip_text(window) == "200 Hz"
    window.resize(900, 380)
    settle_plot(window)
    assert visible_tooltip_text(window) is None

    move_over_plot(window, 1, -2)
    assert visible_tooltip_text(window) == "200 Hz"
    QApplication.sendEvent(window.analysis_plot.viewport(), QEvent(QEvent.Leave))
    assert visible_tooltip_text(window) is None

    move_over_plot(window, 1, -2)
    replacement = make_result(["Different band"], [4.0])
    replacement.bands[0] = Band(251.25, 378.5, 310.75, "Different band")
    window._plot_bar_chart(replacement, "Z")
    settle_plot(window)
    assert visible_tooltip_text(window) is None
    move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "310.75 Hz"

    window._plot_bar_chart(make_result([]), "Z")
    assert visible_tooltip_text(window) is None
    move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) is None


@pytest.mark.parametrize("boundary, value", [("f_low", np.nan), ("f_high", np.inf)])
def test_hover_shows_center_with_a_nonfinite_boundary(window, boundary, value):
    result = make_result(["100"])
    setattr(result.bands[0], boundary, value)
    window._plot_bar_chart(result, "Z")
    settle_plot(window)

    move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "100 Hz"


def test_hover_shows_center_with_an_absent_boundary(window):
    result = make_result(["100"])
    del result.bands[0].f_low
    window._plot_bar_chart(result, "Z")
    settle_plot(window)

    move_over_plot(window, 0, 2)
    assert visible_tooltip_text(window) == "100 Hz"
