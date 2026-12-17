"""Relaunch only after the main window has completed its normal shutdown."""

import os
from pathlib import Path
import sys

from PyQt5.QtCore import QProcess


def restart_command():
    if getattr(sys, "frozen", False):
        return sys.executable, list(sys.argv[1:])
    return sys.executable, [str(Path(sys.argv[0]).resolve()), *sys.argv[1:]]


def run_application(app):
    code = app.exec()
    if code == 0 and getattr(app, "_restart_ready", False):
        program, arguments = restart_command()
        started, _ = QProcess.startDetached(program, arguments, os.getcwd())
        if not started:
            from ui.i18n import show_language_notice
            show_language_notice(
                None, "自动重启失败，请手动重新打开软件。\n"
                "Could not restart automatically. Please reopen the application manually.",
                warning=True,
            )
    return code
