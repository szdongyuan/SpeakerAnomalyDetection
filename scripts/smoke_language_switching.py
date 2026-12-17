"""Render bilingual real widgets without connecting hardware or opening user data."""

import argparse
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=("zh_CN", "en_US"), default="en_US")
    parser.add_argument("--platform", choices=("offscreen", "windows"), default="offscreen")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    os.environ["QT_QPA_PLATFORM"] = args.platform
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from PyQt5.QtCore import QTimer
    from PyQt5.QtGui import QFont, QFontDatabase
    from PyQt5.QtWidgets import QApplication, QMainWindow, QMenuBar
    from base.application_preferences import ApplicationPreferences
    from ui.i18n import LanguageMenu, initialize_language, tr
    from ui.i18n.widgets import ask_restart
    from ui.login_window import LoginWindow
    from ui.sequence.motor_dashboard_panel import MotorDashboardPanel
    from ui.ui_analysis_config.fba_config_dialog import FbaConfigWindow

    args.output_dir.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    for name in ("msyh.ttc", "simsun.ttc", "segoeui.ttf"):
        path = Path("C:/Windows/Fonts") / name
        if path.exists():
            QFontDatabase.addApplicationFont(str(path))
    app.setFont(QFont("Microsoft YaHei UI", 10))
    store = ApplicationPreferences(args.output_dir / "test_preferences.json")
    store.save_language(args.language)
    manager = initialize_language(app, store)
    if manager.active_language != args.language:
        raise RuntimeError("Translation resource failed to load")

    class Config:
        def load_config(self):
            return {"FBA": {"band_strategy": "等宽"}}

    editor = FbaConfigWindow(Config(), "FBA")
    login = LoginWindow()
    window = QMainWindow()
    bar = QMenuBar(window)
    bar.addMenu(tr("功能"))
    bar.addMenu(tr("硬件"))
    window.language_menu = LanguageMenu(bar, window)
    window.setMenuBar(bar)
    dashboard = MotorDashboardPanel()
    dashboard.station_panel.show_workbench_stations(
        [("客户工位 A", ["SPL", "FFT"]), ("Station B", ["SPL"])],
        condition_names=("客户工况 A", "Condition B"),
    )
    dashboard.station_panel.set_station_row(1, 0, ["SPL", "63.1 dB(A)", "65.0 dB(A)"])
    dashboard.station_panel.set_station_row(1, 1, ["FFT", "分析完成", "分析完成"])
    window.setCentralWidget(dashboard)
    window.resize(560, 700)
    for name, widget in (("fba", editor), ("login", login), ("dashboard", window)):
        widget.show()
        app.processEvents()
        if not widget.grab().save(str(args.output_dir / f"{name}.png")):
            raise RuntimeError(f"Could not save {name}")
        widget.hide()
    assert editor.get_default_config()["band_strategy"] == "等宽"
    assert login.access_selection.currentData() == "Admin"
    assert manager.save_preference("zh_CN" if args.language == "en_US" else "en_US")
    assert manager.active_language == args.language
    captured = []
    def capture_notice():
        box = app.activeModalWidget()
        captured.append(box.grab().save(str(args.output_dir / "language_notice.png")))
        box.defaultButton().click()
    # This Windows Qt build crashes when even a stock QMessageBox is shown
    # with the offscreen plugin. Validate the modal flow on its native plugin.
    if args.platform == "windows":
        QTimer.singleShot(200, capture_notice)
        assert ask_restart(window) is False
        assert captured == [True]
    print(f"Language smoke passed: {args.language}; configuration values preserved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
