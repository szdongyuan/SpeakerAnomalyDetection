import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import sip
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QMenu


@pytest.fixture(autouse=True)
def isolate_language_preferences(qt_app, tmp_path, monkeypatch):
    # A developer's saved English preference must not change Chinese test baselines.
    from base import application_preferences

    monkeypatch.setattr(application_preferences, "DEFAULT_DIR", str(tmp_path))
    old_manager = getattr(qt_app, "_language_manager", None)
    old_font = qt_app.font()
    yield
    manager = getattr(qt_app, "_language_manager", None)
    if manager is not old_manager:
        for translator in manager.translators:
            qt_app.removeTranslator(translator)
        manager.deleteLater()
        if old_manager is None:
            del qt_app._language_manager
        else:
            qt_app._language_manager = old_manager
    qt_app.setFont(old_font)


@pytest.fixture(autouse=True)
def isolate_workbench_round_state(tmp_path, monkeypatch):
    from base.workbench_round_store import WorkbenchRoundStore

    target = tmp_path / "workbench_round_state.json"
    monkeypatch.setattr(WorkbenchRoundStore, "default_path", staticmethod(lambda: target))
    return target


@pytest.fixture(autouse=True)
def isolate_workbench_summary_state(tmp_path, monkeypatch):
    from base.workbench_summary_store import WorkbenchSummaryStore

    target = tmp_path / "workbench_summary_state.json"
    monkeypatch.setattr(WorkbenchSummaryStore, "default_path", staticmethod(lambda: target))
    return target


@pytest.fixture(autouse=True)
def isolate_workbench_wav_details_state(tmp_path, monkeypatch):
    from base.workbench_wav_details_store import WorkbenchWavDetailsStore

    target = tmp_path / "workbench_wav_details_state.json"
    monkeypatch.setattr(WorkbenchWavDetailsStore, "default_path", staticmethod(lambda: target))
    return target


@pytest.fixture(autouse=True)
def isolate_recording_defaults(tmp_path, monkeypatch):
    from base.recording_defaults import RecordingDefaultsStore

    target = tmp_path / "recording_default_config.json"
    monkeypatch.setattr(RecordingDefaultsStore, "default_path", staticmethod(lambda: target))
    return target


@pytest.fixture(scope="session", autouse=True)
def ui_qapp(qt_app):
    yield qt_app
    _close_test_windows(qt_app.topLevelWidgets())
    qt_app.processEvents()


def _close_test_windows(windows):
    # Destroy remaining test windows while QApplication and Python wrappers live.
    # Parentlessness does not imply ownership: graphics proxies and Qt internals
    # can own top-level widgets. Leave those objects to their actual owners.
    # Qt/pyqtgraph menus likewise follow their framework/owner lifecycle.
    windows = [widget for widget in windows
               if widget.parent() is None and sip.ispyowned(widget)
               and not isinstance(widget, QMenu)]
    for window in windows:
        window.close()
        window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


@pytest.fixture
def main_ui_font(qt_app):
    """Load the configured main UI font for offscreen geometry and paint tests."""
    from pathlib import Path
    from PyQt5.QtGui import QFont, QFontDatabase, QFontInfo
    from consts.ui_style_const import MAIN_UI_SMALL_FONT_FAMILY_NAME

    # Native Windows Qt can enumerate 宋体 while resolving SimSun exactly.
    if (MAIN_UI_SMALL_FONT_FAMILY_NAME in QFontDatabase().families()
            or QFontInfo(QFont(MAIN_UI_SMALL_FONT_FAMILY_NAME)).exactMatch()):
        yield
        return
    font_path = Path('C:/Windows/Fonts/simsun.ttc')
    if not font_path.is_file():
        pytest.skip(f'{MAIN_UI_SMALL_FONT_FAMILY_NAME} is required for the tick layout regression')
    font_id = QFontDatabase.addApplicationFont(str(font_path))
    assert font_id >= 0
    try:
        assert MAIN_UI_SMALL_FONT_FAMILY_NAME in QFontDatabase.applicationFontFamilies(font_id)
        yield
    finally:
        QFontDatabase.removeApplicationFont(font_id)
