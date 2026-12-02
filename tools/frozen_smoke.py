"""Non-interactive frozen-package diagnostic; never starts audio acquisition."""

import importlib
import json
import os
from pathlib import Path
import sys
import traceback


def run():
    report = dict(success=False, frozen=bool(getattr(sys, "frozen", False)), imported=[])
    output = Path(os.environ.get("SPEAKER_SMOKE_REPORT", "smoke-report.json")).resolve()
    try:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PyQt5.QtWidgets import QApplication
        from PyQt5.QtGui import QFontDatabase
        app = QApplication.instance() or QApplication([])
        font = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/simsun.ttc"
        if font.exists():
            QFontDatabase.addApplicationFont(str(font))
        from consts.running_consts import MODULES_LOAD
        for _, module in MODULES_LOAD:
            if module:
                importlib.import_module(module)
                report["imported"].append(module)
        if getattr(sys, "frozen", False):
            from ui.sequence.sequence_widget import SequenceWindow
            selected, _ = SequenceWindow.get_sequence_config_from_registry(None)
            assert selected and Path(selected).is_file(), "Bundled trial configuration was not resolved"
            report["trial_config"] = selected
            from base.db_manager import ensure_system_database_ready
            ensure_system_database_ready()
            from ui.login_window import LoginWindow
            account = json.loads(Path("TEST_ACCOUNT.json").read_text(encoding="utf-8"))
            login = LoginWindow()
            login.access_selection.setCurrentText("工程师")
            login.username_input.setText(account["username"])
            login.password_input.setText(account["password"])
            assert login.check_credentials(), "Trial account could not log in"
            login.close()
            from main_window import MainWindow
            from ui.custom_ui_widget.widgets import MessageBox
            LoginWindow.on_exec = lambda self: ("Engineer", account["username"])
            MessageBox.exec_ = lambda self: MessageBox.Ok
            MainWindow._schedule_startup_device_recovery_if_needed = lambda self: None
            main = MainWindow()
            assert main.sequence_window.sequence_config, "Main window did not load the trial sequence"
            report["main_window_initialized"] = True
            main.close()
        import numpy as np
        from scipy.signal import chirp
        from types import SimpleNamespace
        from base.core_algorithm.polarity import compare_polarity
        from ui.ui_analysis_config.polarity_config_dialog import PolarityConfigWindow
        from ui.polarity_analysis_window import PolarityAnalysisWindow
        t = np.arange(12000) / 24000
        golden = .2 * chirp(t, 100, .5, 9000) * np.hanning(len(t))
        assert compare_polarity(golden, golden, 24000)["passed"]
        assert compare_polarity(golden, -golden, 24000)["status"] == "inverted"
        from base.pre_processing.swept_sine_chirps import StimulusSignal
        from base.stimulus_signal.frequency_stepped import generate_frequency_stepped
        from base.polarity_reference import is_supported_polarity_stimulus
        for method in ("step", "frequency_stepped"):
            assert is_supported_polarity_stimulus(method)
            if method == "step":
                raw, _ = StimulusSignal.generate_steps(sample_rate=24000, total_time=.6,
                    start_freq=100, stop_freq=8000, num_steps=10, stimulus_type="linear")
            else:
                generated = generate_frequency_stepped(sample_rate=24000, min_duration=.03, min_cycles=3,
                    frequency_mode="custom_log", start_freq=100, stop_freq=8000, num_steps=10)
                raw = generated.data[:generated.metadata["alignment_sample_count"]]
            step = .2 * raw
            shifted = np.fft.irfft(np.fft.rfft(step) *
                np.exp(-2j * np.pi * np.fft.rfftfreq(len(step)) * .5), n=len(step))
            assert compare_polarity(step, shifted, 24000)["passed"]
            assert compare_polarity(step, -shifted, 24000)["status"] == "inverted"
        report["stepped_polarity_checked"] = True
        # Exercise the release-review regressions in the actual frozen modules.
        raw, _ = StimulusSignal.generate_steps(sample_rate=24000, total_time=.5,
            start_freq=100, stop_freq=8000, num_steps=10, stimulus_type="linear")
        reference = .2 * raw
        reversed_late = -np.r_[np.zeros(200), reference[:-200]]
        assert compare_polarity(reference, reversed_late, 24000)["reason"] == "delay_out_of_range"
        assert compare_polarity(reference, reference, 24000, {"correlation_threshold": 1})["passed"]
        quiet = golden * 1e-4
        quiet[:120] = np.random.default_rng(42).normal(0, .1, 120)
        assert compare_polarity(golden, quiet, 24000)["reason"] == "low_level"
        try:
            compare_polarity(reference, reference, 24000, {"start_time": 1e308})
            raise AssertionError("Huge imported window was accepted")
        except ValueError as error:
            assert str(error) == "invalid_parameters"
        from base.polarity_reference import reference_wav_path_for_json
        if os.name == "nt":
            assert reference_wav_path_for_json("D:/golden.wav", "C:/trial/golden.json") == "D:/golden.wav"
        report["release_guards_checked"] = True
        # Exercise the production CSV-to-Excel path using the frozen exporter.
        import tempfile
        from openpyxl import load_workbook
        from base.excel_result_exporter import export_analysis_to_csv_spool, build_excel_from_csv_spool
        with tempfile.TemporaryDirectory() as temporary:
            target = str(Path(temporary) / "polarity.xlsx")
            spool = str(Path(temporary) / "spool")
            export_config = {"save_items": ["POL1"], "lock_files": False, "max_points": 2}
            exported = export_analysis_to_csv_spool(
                export_config, sn="0001", date_text="2026/12/2 10:00:00",
                analysis_items_data={"POL1": {"type": "POL", "result": {
                    "status": "inverted", "passed": False, "correlation": -.987,
                    "delay_ms": 1.235, "reason": ""}}},
                analysis_config={"POL1": {"type": "POL"}},
                analysis_result_dict={"POL1": (False, "")},
                file_path=target, spool_dir=spool,
            )
            assert exported.ok, exported.message
            rebuilt = build_excel_from_csv_spool(export_config, file_path=target, spool_dir=spool)
            assert rebuilt.ok, rebuilt.message
            workbook = load_workbook(target)
            try:
                assert list(workbook["POL1"].values)[1] == (
                    "0001", "2026/12/2 10:00:00", "inverted", "NG", -.99, 1.24, None)
            finally:
                workbook.close()
        report["polarity_csv_export_checked"] = True
        manager = SimpleNamespace(load_config=lambda: {}, save_default_config=lambda *args: True)
        config = PolarityConfigWindow(manager, "POL1")
        config.show()
        window = PolarityAnalysisWindow("POL1")
        app.processEvents()
        config.grab().save(str(output.with_suffix(".png")))
        report.update(success=True, defaults=config.get_default_config())
        config.close()
        window.close()
    except Exception:
        report["error"] = traceback.format_exc()
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if report["success"] else 1
