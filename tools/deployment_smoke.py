"""Exercise a fresh frozen deployment in temporary storage without audio I/O."""

from contextlib import closing
import importlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
import tempfile
import traceback


def run():
    report = {"success": False, "audio_io": False}
    output = Path(os.environ.get("SPEAKER_SMOKE_REPORT", "deployment-smoke-report.json")).resolve()
    original = {key: os.environ.get(key) for key in ("SPEAKER_DATA_ROOT", "SPEAKER_USER_ROOT", "QT_QPA_PLATFORM")}
    try:
        with tempfile.TemporaryDirectory(prefix="speaker-deployment-") as temporary:
            os.environ["SPEAKER_USER_ROOT"] = str(Path(temporary) / "user")
            os.environ["SPEAKER_DATA_ROOT"] = str(Path(temporary) / "business data")
            os.environ["QT_QPA_PLATFORM"] = "offscreen"
            from consts.app_paths import AppPaths
            from base.deployment.bootstrap import prepare, provision_administrator
            from base.deployment.state import deployment_lock
            paths = AppPaths.current()
            from PyQt5.QtWidgets import QApplication, QWidget
            from PyQt5.QtGui import QFontDatabase
            # Match the real launcher: QApplication exists before business UI imports.
            app = QApplication.instance() or QApplication([])
            font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/simsun.ttc"
            if font.exists():
                QFontDatabase.addApplicationFont(str(font))
            with deployment_lock(paths):
                assert prepare(paths) == "needs_account"
                password = secrets.token_urlsafe(24)
                provision_administrator(paths, "deployment-smoke", password)
                assert prepare(paths) == "ready"
                with closing(sqlite3.connect(paths.data_root / "database/audio_data.db")) as database:
                    database.execute("INSERT INTO audio_data_table(audio_data_id,file_path,product_model,sample_rate,record_date) VALUES ('smoke-missing','audio_data/unavailable.wav','model',48000,'2026-12-02')")
                    database.execute("INSERT INTO training_model_table(model_id,model_name,model_path,config_path,input_dim,output_dim,update_date) VALUES ('smoke-missing','Unavailable smoke model','models/unavailable.keras','configs/ai_model_config/config.yml','(1,)',1,'2026-12-02')")
                    database.commit()
                import numpy as np
                import pyqtgraph as pg
                from ui.adaptive_waveform import AdaptiveWaveformItem
                samples = np.zeros(101)
                samples[-1] = 7.0
                waveform = AdaptiveWaveformItem(np.arange(101, dtype=float), samples, streaming=True)
                waveform.setDownsampling(ds=12, auto=False, method="peak")
                assert 7.0 in waveform.getData()[1], "Frozen waveform display dropped the final partial peak bucket"
                assert np.array_equal(waveform.getOriginalDataset()[1], samples), "Frozen waveform changed original samples"
                waveform.clear()
                report.update(pyqtgraph_version=pg.__version__, tail_peak_preserved=True)
                from base.excel_result_exporter import export_analysis_to_csv_spool, build_excel_from_csv_spool
                from openpyxl import load_workbook
                export_target = str(paths.data_root / "polarity-export-smoke.xlsx")
                spool = str(paths.data_root / "export-spool")
                export_config = {"save_items": ["POL1"], "lock_files": False, "max_points": 2}
                exported = export_analysis_to_csv_spool(
                    export_config, sn="0001", date_text="2026/12/2 10:00:00",
                    analysis_items_data={"POL1": {"type": "POL", "result": {
                        "status": "inverted", "passed": False, "correlation": -.987,
                        "delay_ms": 1.235, "reason": ""}}},
                    analysis_config={"POL1": {"type": "POL"}},
                    analysis_result_dict={"POL1": (False, "")},
                    file_path=export_target, spool_dir=spool,
                )
                assert exported.ok, exported.message
                rebuilt = build_excel_from_csv_spool(export_config, file_path=export_target, spool_dir=spool)
                assert rebuilt.ok, rebuilt.message
                workbook = load_workbook(export_target)
                try:
                    assert list(workbook["POL1"].values)[1] == (
                        "0001", "2026/12/2 10:00:00", "inverted", "NG", -.99, 1.24, None)
                finally:
                    workbook.close()
                report["polarity_csv_export_checked"] = True
                from consts.running_consts import MODULES_LOAD
                report["imported"] = []
                for _, module in MODULES_LOAD:
                    if module:
                        importlib.import_module(module)
                        report["imported"].append(module)
                from ui.login_window import LoginWindow
                login = LoginWindow()
                login.access_selection.setCurrentText("管理员")
                login.username_input.setText("deployment-smoke")
                login.password_input.setText(password)
                assert login.check_credentials(), "Existing login workflow rejected target-PC credentials"
                login.close()
                from main_window import MainWindow
                from base.sound_device_manager import SoundDeviceManager
                from ui.custom_ui_widget.widgets import MessageBox
                LoginWindow.on_exec = lambda self: ("Admin", "deployment-smoke")
                SoundDeviceManager.get_startup_devices = lambda self: {"device_available": False, "mic_channels": []}
                MessageBox.exec_ = lambda self: MessageBox.Ok
                MainWindow._schedule_startup_device_recovery_if_needed = lambda self: None
                main = MainWindow()
                assert main.sequence_window.sequence_config
                from consts import ui_style_const
                board = main.sequence_window.count_board
                label_pixels = QWidget.font(board.total_line_edit).pixelSize()
                assert ui_style_const._FONT_SCALE == 1.0 and label_pixels == 20
                assert board.btn_width == 180 and board.btn_height == 80
                report.update(ui_scale=ui_style_const._FONT_SCALE, control_font_pixels=label_pixels, count_button_size=[board.btn_width, board.btn_height])
                main.showNormal()
                main.resize(1280, 800)
                app.processEvents()
                main.grab().save(str(output.with_suffix(".png")))
                main.close()
                app.processEvents()
                report.update(success=True, initialized=True, existing_login_verified=True, main_window_initialized=True, missing_file_startup_verified=True)
                # Logging handlers keep files open on Windows; close them before cleanup.
                import logging
                logging.shutdown()
    except Exception:
        report["error"] = traceback.format_exc()
    finally:
        for key, value in original.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["success"] else 1
