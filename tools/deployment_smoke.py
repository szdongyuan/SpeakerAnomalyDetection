"""Exercise a frozen deployment in temporary storage without audio hardware."""

from contextlib import ExitStack, closing
import importlib
import json
import logging
import os
from pathlib import Path
import secrets
import sqlite3
import sys
import tempfile
import traceback
import wave


def _assert_ai_dialog(app, main, *, model_name="", model_path="", train_path="", evaluate_path=""):
    from PyQt5.QtCore import QTimer
    from PyQt5.QtWidgets import QDialog
    from ui.custom_ui_widget.widgets import MessageBox

    action = main.function_action_ai_training
    assert action.isVisible() and action.isEnabled(), "AI training menu is unavailable"
    dialogs = []
    names = []
    messages = []
    qt_errors = []
    timed_out = False

    def close_active_modal():
        dialog = app.activeModalWidget()
        if dialog is not None and dialog not in dialogs:
            dialogs.append(dialog)
            names.append(dialog.objectName())
            if isinstance(dialog, QDialog):
                dialog.reject()
            else:
                dialog.close()

    def stop_modal_loop():
        nonlocal timed_out
        timed_out = True
        app.exit(1)

    def record_message(box):
        messages.append((box.windowTitle(), box.text()))
        return MessageBox.Ok

    def record_qt_error(_error_type, error, traceback_obj):
        qt_errors.append(error.with_traceback(traceback_obj))

    # The menu runs a nested event loop. Close each observed dialog once and
    # bound the loop in case a dialog ignores rejection.
    modal_poll = QTimer()
    modal_poll.timeout.connect(close_active_modal)
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(stop_modal_loop)
    original_hook = sys.excepthook
    original_message_exec = MessageBox.exec_
    sys.excepthook = record_qt_error
    MessageBox.exec_ = record_message
    try:
        modal_poll.start(10)
        deadline.start(5000)
        action.trigger()
    finally:
        modal_poll.stop()
        deadline.stop()
        sys.excepthook = original_hook
        MessageBox.exec_ = original_message_exec
    if qt_errors:
        raise qt_errors[0]

    assert not timed_out, f"AI training modal did not close within 5 seconds. Observed modals: {names}"
    assert not messages, f"AI training menu displayed unexpected messages: {messages}"
    assert names == ["AiWindow"], f"AI training menu opened unexpected modal widgets: {names}"
    dialog = dialogs[0]
    combo = dialog.base_model.base_model_combobox
    assert combo.currentText() == model_name, "AI model name was not restored"
    assert (combo.currentIndex() >= 0) == bool(model_name), "Unexpected AI model selection state"
    assert dialog.model_path == model_path, "AI model path was not restored"
    assert dialog.train_dir_lineedit.text() == train_path, "Training directory was not restored"
    assert dialog.evaluate_dir_lineedit.text() == evaluate_path, "Evaluation directory was not restored"
    assert app.activeModalWidget() is None, "AI training left a modal window open"
    assert main.isVisible() and main.isEnabled(), "AI dialog did not return control to the main window"


def _assert_main_window_receives_event(app, main):
    from PyQt5.QtCore import QEvent, QObject

    event_type = QEvent.Type(QEvent.registerEventType())

    class EventProbe(QObject):
        received = False

        def eventFilter(self, receiver, event):
            if receiver is main and event.type() == event_type:
                self.received = True
            return False

    probe = EventProbe()
    main.installEventFilter(probe)
    try:
        app.postEvent(main, QEvent(event_type))
        app.processEvents()
        assert probe.received, "Main window did not receive a queued event after closing AI training"
    finally:
        main.removeEventFilter(probe)


def _create_ai_model(data_root, model_path, model_name):
    from base.model_config import init_model_from_config
    from base.training_model_management import TrainingModelManagement
    from consts import error_code

    config_path = "configs/ai_model_config/deployment-smoke.yml"
    config = [{
        "module_name": "model",
        "module_config": {
            "model_name": "CNN1d",
            "model_init_config": {
                "input_len_1": 1,
                "input_len_2": 1,
                "layers_param": [
                    {"layer_name": "Flatten"},
                    {"layer_name": "Dense", "layer_kwargs": {"units": 2, "activation": "softmax"}},
                ],
            },
        },
    }]
    # JSON is valid YAML and uses the same loader as deployed model configs.
    (data_root / config_path).write_text(json.dumps(config), encoding="utf-8")
    model = init_model_from_config(config_path=str(data_root / config_path)).model
    model.optimizer.build(model.trainable_variables)
    model.save(data_root / model_path)
    code, message = TrainingModelManagement().register_new_model_info_to_db(
        model_name=model_name, config_path=config_path, input_dim="(1, 1)", output_dim="2", model_path=model_path,
    )
    assert code == error_code.OK, message


def _verify_ai_training(app, main, data_root, report):
    import onnxruntime as ort
    from consts.model_consts import NEGATIVE_SAMPLE_LABEL, POSITIVE_SAMPLE_LABEL

    assert "CPUExecutionProvider" in ort.get_available_providers()
    report["onnxruntime_version"] = ort.__version__
    preferences = data_root / "ui/ui_config"
    model_path = "models/deployment-smoke.keras"
    model_name = "Deployment smoke model"
    train_path = "audio_data/smoke training"
    evaluate_path = "audio_data/smoke evaluation"
    saved_paths = {
        preferences / "model_path.txt": model_path,
        preferences / "train_data_path.txt": train_path,
        preferences / "evaluate_data_path.txt": evaluate_path,
    }
    for path in saved_paths:
        assert not path.exists(), f"Fresh deployment unexpectedly contains {path}"
    _assert_ai_dialog(app, main)
    for path in saved_paths:
        assert not path.exists(), f"Opening AI training created {path}"
    _assert_main_window_receives_event(app, main)
    report["ai_training_fresh_deployment_verified"] = True

    for directory in (train_path, evaluate_path):
        for label in (POSITIVE_SAMPLE_LABEL, NEGATIVE_SAMPLE_LABEL):
            sample_directory = data_root / directory / label
            sample_directory.mkdir(parents=True)
            with wave.open(str(sample_directory / "sample.wav"), "wb") as sample:
                sample.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
                sample.writeframes(b"\x00\x00")
    _create_ai_model(data_root, model_path, model_name)
    original_preferences = {path: (value + "\r\n").encode("utf-8") for path, value in saved_paths.items()}
    for path, contents in original_preferences.items():
        path.write_bytes(contents)
    _assert_ai_dialog(
        app, main, model_name=model_name, model_path=(data_root / model_path).as_posix(),
        train_path=(data_root / train_path).as_posix(), evaluate_path=(data_root / evaluate_path).as_posix(),
    )
    for path, contents in original_preferences.items():
        assert path.read_bytes() == contents, f"Opening AI training changed {path}"
    _assert_main_window_receives_event(app, main)
    report["ai_training_existing_preferences_verified"] = True


def run():
    report = {
        "success": False,
        "audio_io": False,
        "ai_training_fresh_deployment_verified": False,
        "ai_training_existing_preferences_verified": False,
    }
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
            with deployment_lock(paths), ExitStack() as cleanup:
                # On Windows, logging handlers must release files before temporary data is removed.
                cleanup.callback(logging.shutdown)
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
                cleanup.callback(app.processEvents)
                cleanup.callback(main.close)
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
                _verify_ai_training(app, main, paths.data_root, report)
        report.update(success=True, initialized=True, existing_login_verified=True, main_window_initialized=True, missing_file_startup_verified=True)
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
