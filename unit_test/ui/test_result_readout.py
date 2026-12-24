import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pyqtgraph as pg
import pytest
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtGui import QFontMetricsF, QMouseEvent, QStandardItem
from PyQt5.QtWidgets import QApplication

from base.core_algorithm.response.frequency_band_analyzer import BandAnalysisResult, compute_octave_bands
from base.language_manager import translate
from ui.graph_widget import plot_2d_image
from ui.operation_sequence import ContextMenu, OptionList
from ui.result_readout import ResultReadout
from ui.signal_analysis_window import FftAnalysis, Frequency, FrequencyBandAnalysis, Spl, SplFrequency


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def hover(plot, x, y):
    scene = plot.getViewBox().mapViewToScene(QPointF(x, y))
    event = QMouseEvent(QEvent.MouseMove, plot.mapFromScene(scene), Qt.NoButton, Qt.NoButton, Qt.NoModifier)
    QApplication.sendEvent(plot.viewport(), event)
    return plot._result_readout


def test_band_labels_fit_and_all_bars_remain_readable(app):
    window = FrequencyBandAnalysis("FBA")
    try:
        bands = compute_octave_bands()
        levels = np.arange(len(bands), dtype=float)
        result = BandAnalysisResult(bands, levels, levels, 64.2, 64.2, "A")
        window._plot_bar_chart(result, "A")
        window.resize(600, 530)
        window.show()
        app.processEvents()
        plot = window.analysis_plot
        axis = plot.getAxis("bottom")
        metrics = QFontMetricsF(axis.style["tickFont"])
        counts = []
        for width in (330, 515, 1100, 4000):
            (_, major), (_, minor) = axis.tickValues(-2, 32, width)
            assert sorted(major + minor) == list(range(len(bands)))
            for i in (0, len(bands) - 1):
                half_width = metrics.horizontalAdvance(bands[i].label) / 2
                assert (i in major) == (half_width <= 2 * width / 34)
            labels = axis.tickStrings(major, 1, 1)
            for i, j, left, right in zip(major, major[1:], labels, labels[1:]):
                label_width = (metrics.horizontalAdvance(left) + metrics.horizontalAdvance(right)) / 2
                assert (j - i) * width / 34 >= label_width + 9
            counts.append(len(major))
        assert counts == sorted(counts)
        assert counts[0] < counts[1] < counts[-1] == len(bands)
        idx = next(i for i, b in enumerate(bands) if b.f_center == 1000)
        readout = hover(plot, idx, 10)
        assert readout.isVisible()
        assert "1000 Hz" in readout.text() and f"{idx}.00 dB(A)" in readout.text()
        levels[idx] = np.nan
        window._plot_bar_chart(result, "A")
        assert not hover(plot, idx, 10).isVisible()
        window._plot_bar_chart(BandAnalysisResult([], [], [], 0, 0, "Z"), "Z")
        assert axis.tickValues(-2, 32, 515) == []
    finally:
        window.close()


@pytest.mark.parametrize("scale, target", [("log", 3), ("linear", 1000)])
def test_fft_hover_tracks_measurement_and_preserves_view(app, scale, target):
    window = FftAnalysis("FFT")
    try:
        window.plot_fft(
            np.array([10000, 1000, 100]), np.array([20, 34, 28]),
            x_axis_scale=scale, baseline_y=np.array([10, 11, 12]),
        )
        window.resize(600, 530)
        window.show()
        app.processEvents()
        plot = window.analysis_plot
        before = plot.viewRange()
        readout = hover(plot, target, 24)
        assert readout.isVisible() and readout.marker.isVisible()
        assert readout.text() == "1000 Hz  ·  34.00 dB SPL"
        assert readout.testAttribute(Qt.WA_TransparentForMouseEvents)
        assert plot.viewRange() == before and len(plot.listDataItems()) == 2
        QApplication.sendEvent(plot.viewport(), QEvent(QEvent.Leave))
        assert not readout.isVisible() and not readout.marker.isVisible()
    finally:
        window.close()


@pytest.mark.parametrize("window_type, render", [
    (SplFrequency, "plot_spl_frequency"),
    (Frequency, "plot_fr"),
])
def test_logarithmic_response_uses_frequency_in_hz(app, window_type, render):
    window = window_type("Result")
    try:
        getattr(window, render)(np.array([100, 1000, 10000]), np.array([10, 60, 40]))
        window.resize(600, 530)
        window.show()
        app.processEvents()
        readout = hover(window.analysis_plot, 3, 30)
        assert readout.isVisible()
        assert readout.text() == "1000 Hz  ·  60.00 dB"
    finally:
        window.close()


def test_weighted_spl_replot_and_empty_curve(app):
    window = Spl("SPL")
    try:
        window.analysis_config = {"weighting": "A"}
        window.plot_spl(np.arange(3), np.array([18, 30, 22]))
        window.show()
        app.processEvents()
        plot = window.analysis_plot
        assert hover(plot, 1, 24).text() == f"1.0000 s  ·  30.00 {window._get_spl_unit()}"
        plot.clear()
        assert not hover(plot, 1, 24).isVisible()
    finally:
        window.close()


def test_nonuniform_image_reads_original_bin_not_linear_axis(app):
    times = np.array([0, 0.5, 1])
    freqs = np.array([10, 40, 1000, 4000, 20000])
    levels = np.arange(15).reshape(3, 5)
    window, _ = plot_2d_image(times, freqs, levels, readout_units=("s", "Hz", "dB"))
    try:
        window.resize(600, 530)
        window.show()
        app.processEvents()
        plot = window.findChild(pg.PlotWidget)
        readout = hover(plot, 0.5, 10005)
        assert readout.text().replace("\n", "  ·  ") == "0.5000 s  ·  1000 Hz  ·  7.00 dB"
        assert ResultReadout.attach(plot) is readout
        assert plot.viewport().rect().contains(readout.geometry())
    finally:
        window.close()


@pytest.mark.parametrize("row", [0, 1])
def test_queue_menu_names_and_targets(app, monkeypatch, row):
    monkeypatch.setattr(OptionList, "load_model_config", lambda *_: None)
    queue = OptionList(None, "")
    selected = []
    monkeypatch.setattr(queue, "delete_item", lambda index: selected.append(index.row()))

    def inspect(menu, pos):
        open_item, rename, separator, remove = menu.actions()
        assert open_item.text() == translate("打开") and not open_item.icon().isNull()
        assert rename.isEnabled() == bool(row)
        assert separator.isSeparator()
        assert remove.text() == translate("删除" if row else "清空队列")
        remove.trigger()

    monkeypatch.setattr(ContextMenu, "exec_", inspect)
    try:
        for name in ("PLAY_AND_RECORD", "FFT 1"):
            queue.model().appendRow(QStandardItem(name))
        queue.show()
        app.processEvents()
        queue.show_context_menu(queue.visualRect(queue.model().index(row, 0)).center())
        assert selected == [row]
    finally:
        queue.close()
