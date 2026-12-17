"""Restart selection never bypasses the application's shutdown barriers."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ui.appearance import restart


@pytest.mark.parametrize("ready,code,expected", [(False, 0, 0), (True, 1, 0), (True, 0, 1)])
def test_launch_only_after_successful_shutdown(monkeypatch, ready, code, expected):
    launch = Mock(return_value=(True, 123))
    monkeypatch.setattr(restart.QProcess, "startDetached", launch)
    app = SimpleNamespace(exec=lambda: code, _restart_ready=ready)
    assert restart.run_application(app) == code
    assert launch.call_count == expected


@pytest.mark.parametrize("frozen", [False, True])
def test_restart_preserves_entry_and_arguments(monkeypatch, frozen):
    monkeypatch.setattr(restart.sys, "frozen", frozen, raising=False)
    monkeypatch.setattr(restart.sys, "argv", ["main_window_Launcher.py", "--example", "path with spaces"])
    program, args = restart.restart_command()
    assert program == restart.sys.executable
    assert args == ([str(Path("main_window_Launcher.py").resolve())] if not frozen else []) + ["--example", "path with spaces"]


def test_failed_relaunch_shows_manual_reopen_message(monkeypatch):
    import ui.i18n
    notice = Mock()
    monkeypatch.setattr(ui.i18n, "show_language_notice", notice)
    monkeypatch.setattr(restart.QProcess, "startDetached", lambda *args: (False, 0))
    restart.run_application(SimpleNamespace(exec=lambda: 0, _restart_ready=True))
    assert notice.call_args.kwargs["warning"]
    assert "reopen" in notice.call_args.args[1]


def test_restart_waits_for_close_barrier(qt_app, monkeypatch):
    from PyQt5.QtGui import QCloseEvent
    from PyQt5.QtWidgets import QMainWindow
    from main_window import MainWindow

    # Exercise the actual closeEvent without starting devices or reading user data.
    window = QMainWindow()
    window._closing = True
    window._workbench_snapshot_save_state = "saving"
    window._audio_db_writer = Mock()
    window._restart_requested = True
    window._close_all_subwindows = lambda: None
    monkeypatch.setattr(qt_app, "_restart_ready", False, raising=False)
    event = QCloseEvent()
    MainWindow.closeEvent(window, event)
    assert not event.isAccepted()
    assert not qt_app._restart_ready
    window._workbench_snapshot_save_state = "attempted"
    MainWindow.closeEvent(window, event)
    assert event.isAccepted()
    assert qt_app._restart_ready


@pytest.mark.parametrize("blocked_by", ["busy", "dialog", "between_conditions", "pending_audio", None])
def test_restart_request_guards_busy_and_open_dialogs(qt_app, monkeypatch, blocked_by):
    from PyQt5.QtWidgets import QDialog
    import ui.i18n
    from main_window import MainWindow
    notice = Mock()
    monkeypatch.setattr(ui.i18n, "show_language_notice", notice)
    dialog = QDialog()
    monkeypatch.setattr(type(qt_app), "topLevelWidgets", lambda: [dialog])
    if blocked_by == "dialog":
        dialog.show()
    controller = SimpleNamespace(
        has_unfinished_round=blocked_by == "between_conditions",
        audio_tasks_pending=blocked_by == "pending_audio",
    )
    window = SimpleNamespace(
        _workbench_configuration_busy=lambda: blocked_by == "busy",
        workbench_controller=controller,
        close=Mock(),
    )
    try:
        MainWindow.request_language_restart(window)
        assert window.close.call_count == int(blocked_by is None)
        assert notice.call_count == int(blocked_by is not None)
    finally:
        dialog.close()
