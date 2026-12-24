import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QToolButton

from base.language_manager import translate
from ui.industrial_theme import DialogTitleBar
from ui.signal_analysis_window import AnalysisResultSummaryWindow, Spectrogram, SplFrequency


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.mark.parametrize("create", [
    lambda: SplFrequency("SPLF 1"),
    lambda: Spectrogram("Spec 1"),
    lambda: AnalysisResultSummaryWindow({"SPLF": (True, 0.12)}),
])
def test_result_frame_keeps_title_and_window_actions(app, create):
    result = create()
    try:
        result.resize(600, 530)
        result.show()
        app.processEvents()
        assert result.windowFlags() & Qt.FramelessWindowHint
        assert not result.isModal()
        header = result.layout().menuBar()
        assert isinstance(header, DialogTitleBar)
        assert header.title.text() == result.windowTitle()
        result.setWindowTitle("Channel 2")
        assert header.title.text() == "Channel 2"
        minimize = header.findChild(QToolButton, "DialogMinimize")
        maximize = header.findChild(QToolButton, "DialogMaximize")
        close = header.findChild(QToolButton, "DialogClose")
        controls = [minimize, maximize, close]
        assert all(button.isVisible() and button.size() == close.size() for button in controls)
        assert len({button.geometry().center().y() for button in controls}) == 1
        assert [button.accessibleName() for button in controls] == [
            translate("最小化"), translate("最大化"), translate("关闭")
        ]
        maximize.click()
        app.processEvents()
        assert result.isMaximized()
        assert maximize.toolTip() == translate("还原")
        maximize.click()
        app.processEvents()
        assert not result.isMaximized()
        assert result.width() == 600 and result.height() == 530
        assert maximize.toolTip() == translate("最大化")
        minimize.click()
        app.processEvents()
        assert result.isMinimized()
        result.showNormal()
        close.click()
        assert not result.isVisible()
    finally:
        result.close()


def test_styling_preserves_units_and_log_axis(app):
    result = SplFrequency("SPLF 1")
    try:
        plot = result.analysis_plot
        plot.setLabel("bottom", "Frequency", units="Hz")
        plot.setLogMode(x=True, y=False)
        result.set_plot_font_size(15)
        axis = plot.getAxis("bottom")
        assert axis.labelUnits == "Hz"
        assert axis.logMode
        assert axis.textPen().color().name() == "#536780"
    finally:
        result.close()
