import sys
from datetime import datetime
from pathlib import Path

if __name__ == "__main__":
    # Frozen spawn children must be diverted before loading GUI/hardware modules.
    from multiprocessing import freeze_support
    freeze_support()

from base.qt_runtime import preload_system_msvcp

preload_system_msvcp()

from ui.i18n import LanguageMenu, initialize_language, show_startup_warnings, tr
from ui.i18n.recording import archive_error
from PyQt5.QtCore import Qt, QPoint, QUrl, QTimer, pyqtSignal
from PyQt5.QtGui import QIcon, QPixmap, QPainter, QColor, QDesktopServices
from PyQt5.QtWidgets import QAction, QApplication, QDialog, QDialogButtonBox, QLabel, QMainWindow, QStatusBar, QWidget, QVBoxLayout, QHBoxLayout
from PyQt5.QtWidgets import QHBoxLayout, QSpacerItem, QSizePolicy, QPushButton, QMenuBar, QMessageBox
from ui.appearance.typography import stylesheet
from ui.csv_save_warning import CsvSaveWarning

from base.log_manager import LogManager
from base.db_manager import DataSave, sqlite_is_busy
from base.audio_label_repository import AudioRecordNotFound, WorkbenchAudioLabelRepository
from base.hardware_selection import restore_or_default
from base.motor_workbench_config import MotorWorkbenchConfigRepository
from base.workbench_round_counter import WorkbenchRoundCounter
from base.workbench_round_store import WorkbenchRoundStore
from base.workbench_summary_store import WorkbenchSummaryStateError, WorkbenchSummaryStore
from base.workbench_wav_details_store import WorkbenchWavDetailsStateError, WorkbenchWavDetailsStore
from base.product_test_project_config import ProductTestProjectConfigManager
from base.sound_device_manager import SoundDeviceManager
from base.workbench_recording_archive import (
    RecordingRegistration, WorkbenchRecordingArchive, WorkbenchRecordingArchiveError,
)
from base.workbench_recording_protocol import WorkbenchRecordingCompletion
from consts import ui_style_const
from consts.model_consts import DATABASE_PATH
from consts.running_consts import DEFAULT_DIR
from ui.archive_audio_data_dialog import ArchiveAudioDataDialog, confirm_audio_manager_open
from ui.audio_label_sync_bridge import AudioLabelSyncBridge
from ui.calibration_window import CalibrationWindow
from ui.hardware_window import open_hardware_selection_window
from ui.login_window import AddAccountWindow, ChangePwdWindow, LoginWindow
from ui.operation_sequence import AnalysisModelSelect
from ui.product_test_project_config_dialog import ProductTestProjectConfigDialog
from ui.sequence.motor_workbench_controller import (
    MotorWorkbenchController, WorkbenchProductSelectionPorts, WorkbenchRecordingPorts,
)
from ui.sequence.sequence_widget import SequenceWindow
from ui.sequence.workbench_editor_context import WorkbenchEditorContext
from ui.vkinging_presentation import device_display_name, ve_failure_text
from ui.workbench_recording_archive_bridge import WorkbenchRecordingArchiveBridge
from ui.workbench_recording_error_dialog import (
    RecordingMoveNotice, confirm_plot_warning, confirm_vibration_warning, recording_error_dialog,
)
from ui.workbench_relocation_bridge import WorkbenchRelocationBridge
from base.workbench_database_executor import WorkbenchDatabaseExecutor
from base.workbench_recording_relocation import WorkbenchRecordingRelocation


# The executor copies each shared summary into every participating channel result.
# AI summaries, like curves, are separate files per WAV channel.
_SHARED_CSV_KINDS = {
    "overall_spl_csv", "loudness_summary_csv", "vibration_rms_summary_csv", "sound_quality_summary_csv",
}


def _csv_failure_summary(event, failures):
    by_reason = {}
    for item, artifact in failures:
        error = artifact["error"]
        reason = (error.get("type"), error["message"])
        key = item.get("config_key") or item.get("analysis_type", "?")
        kind = artifact.get("kind", "?")
        index = item.get("channel_index")
        channel = f"CH{index + 1}" if index is not None else "?"
        groups = by_reason.setdefault(reason, {})
        groups.setdefault((key, kind), set()).add(channel)

    count = 0
    details = []
    for (error_type, message), groups in by_reason.items():
        files = []
        for (key, kind), channels in groups.items():
            count += 1 if kind in _SHARED_CSV_KINDS else len(channels)
            files.append(f"{key}/{kind}[{','.join(sorted(channels))}]")
        reason = f"{error_type}: {message}" if error_type else message
        details.append(f"{', '.join(files)}: {reason}")

    result = event["payload"]
    station = event.get("station_ordinal") or event.get("station_id") or result.get("station_id", "?")
    condition = event.get("condition_name") or event.get("condition_id") or result.get("condition_id", "?")
    summary = f"station={station} condition={condition} files={count}; {'; '.join(details)}"
    return " ".join(summary.splitlines())


class RecordingExitDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle(tr("正在退出"))
        self.setWindowFlag(Qt.WindowCloseButtonHint, False)
        self.setWindowModality(Qt.ApplicationModal)
        self.message = QLabel(self)
        self.message.setTextFormat(Qt.PlainText)
        self.message.setWordWrap(True)
        self.message.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout = QVBoxLayout(self)
        layout.addWidget(self.message)
        self.setMinimumWidth(380)

    def reject(self):
        # Esc must not dismiss the only status view while the main window drains.
        pass


class MainWindow(QMainWindow):
    workbench_analysis_input_ready = pyqtSignal(object)
    workbench_recording_completed = pyqtSignal(WorkbenchRecordingCompletion)
    _workbench_archive_close_check = pyqtSignal()
    workbench_analysis_event = pyqtSignal(object)

    def __init__(self, *, ve_prewarm_lifetime=None, recording_bridge=None,
                 raw_audio_csv_bridge=None, analysis_service=None,
                 ve_profile_store=None, ve_calibration_store=None,
                 discovery_factory=None, hardware_selection_path=None):
        from base.vkinging_prewarm_lifetime import VePrewarmLifetime

        app = QApplication.instance()
        if ve_prewarm_lifetime is None:
            ve_prewarm_lifetime = getattr(app, "_ve_prewarm_lifetime", None)
            if ve_prewarm_lifetime is None:
                ve_prewarm_lifetime = VePrewarmLifetime()
        if not isinstance(ve_prewarm_lifetime, VePrewarmLifetime):
            raise TypeError("ve_prewarm_lifetime must be a VePrewarmLifetime")
        # The application owns the compatibility fallback across window rebuilds.
        # Explicit launcher injection also becomes the fallback for later callers.
        app._ve_prewarm_lifetime = ve_prewarm_lifetime
        super().__init__()
        self._audio_db_writer = WorkbenchDatabaseExecutor()
        self.analysis_service = analysis_service
        self._analysis_timer = None
        self._analysis_poll_in_progress = False
        self._analysis_service_closed_seen = False
        self._analysis_events_drained = True  # No producer until runtime assembly.
        self._workbench_snapshot_save_state = "pending"
        self.default_logger = LogManager.set_log_handler("core")
        self._configuration_editor_open = False
        self._audio_manager_open = False
        self._configuration_deletion_error = ""
        self.editor_context = WorkbenchEditorContext.load(self.default_logger)
        self.ve_prewarm_lifetime = ve_prewarm_lifetime
        if recording_bridge is None:
            recording_bridge = getattr(app, "_recording_bridge", None)
            if recording_bridge is None or recording_bridge.service.closed.is_set():
                from base.recording_service import RecordingService
                from ui.recording_service_bridge import RecordingServiceBridge
                recording_bridge = RecordingServiceBridge(RecordingService(), app)
                app._recording_bridge = recording_bridge
                app.aboutToQuit.connect(recording_bridge.shutdown)
        elif recording_bridge is not getattr(app, "_recording_bridge", None):
            from PyQt5.QtCore import Qt

            try:
                app.aboutToQuit.connect(recording_bridge.shutdown, Qt.UniqueConnection)
            except TypeError as exc:
                if str(exc) != "connection is not unique":
                    raise
        self.recording_bridge = recording_bridge
        self._owns_raw_audio_csv_service = raw_audio_csv_bridge is None
        if raw_audio_csv_bridge is None:
            from base.raw_audio_csv_service import RawAudioCsvService
            from ui.raw_audio_csv_service_bridge import RawAudioCsvServiceBridge
            raw_audio_csv_bridge = RawAudioCsvServiceBridge(RawAudioCsvService(), self)
            app.aboutToQuit.connect(raw_audio_csv_bridge.begin_shutdown)
        self.raw_audio_csv_bridge = raw_audio_csv_bridge
        self.raw_audio_csv_service = raw_audio_csv_bridge.service
        from base.vkinging_stores import VEInputProfileStore, VECalibrationStore
        self.ve_profile_store = ve_profile_store if ve_profile_store is not None else VEInputProfileStore()
        self.ve_calibration_store = ve_calibration_store if ve_calibration_store is not None else VECalibrationStore()
        self.ve_discovery_factory = discovery_factory
        self.hardware_selection_path = hardware_selection_path
        self._hardware_analysis_sync_pending = False
        self.ve_discovery = None
        # set up statusbar object data
        self.user_name = None
        self.access_lvl = None
        self.refresh_stimulus_flag = None
        # Restore the operator's last hardware choice from
        # ``configs/hardware_selection.json``. An ordinary input missing
        # from current hardware falls back to OS default + In1 only
        # (PaError-9998 safety). Explicit VE choices remain unavailable until
        # asynchronous discovery and profile validation confirm the identity.
        restored_soundcard = []
        (
            self.mic,
            _,
            self.mic_channels,
            _,
        ) = restore_or_default(path=self.hardware_selection_path, on_soundcard_selection=restored_soundcard.append)
        self._restored_soundcard = restored_soundcard[0] if restored_soundcard else (None, self.mic_channels or (0,))

        # set mouse drog date
        self.resize_direction = None
        self.last_pos = QPoint()
        self.wid = None
        self.heigh = None
        self.window_x = None
        self.window_y = None

        # reset mouse event
        self.mousePressEvent = self.mousepressevent
        self.mouseReleaseEvent = self.mousereleaseevent
        self.mouseMoveEvent = self.mousemoveevent

        # set the menubar action
        self.function_action_product_test_program = QAction(tr("产品测试程序配置"), self)
        self.function_action_ai_model_manager = QAction(tr("AI模型管理"), self)
        self.function_audio_manager = QAction(tr("音频数据管理"), self)
        self.function_action_exit = QAction(tr("退出"), self)
        self.hardware_action_selection = QAction(tr("硬件选择"), self)
        self.hardware_action_calibration = QAction(tr("校准"), self)
        self.user_action_switch_account = QAction(tr("切换用户"), self)
        self.user_action_add_account = QAction(tr("添加用户"), self)
        self.user_action_change_pwd = QAction(tr("修改密码"), self)
        # set the operator and engineer and admin power
        self.widget_list_operator = [
            self.user_action_change_pwd,
            self.function_audio_manager,
        ]
        self.widget_list_engineer = self.widget_list_operator + [
            self.function_action_product_test_program,
            self.function_action_ai_model_manager,
            self.hardware_action_selection,
            self.hardware_action_calibration,
        ]
        self.widget_list_admin = self.widget_list_engineer + [self.user_action_add_account]
        self._actions_by_role = {
            "Operator": self.widget_list_operator,
            "Engineer": self.widget_list_engineer,
            "Admin": self.widget_list_admin,
        }

        from ui.video_controller import VideoController
        self.video_controller = VideoController(
            self, can_configure=lambda: self.access_lvl in {"Engineer", "Admin"},
            start_automatically=False,
        )
        QApplication.instance().aboutToQuit.connect(self.video_controller.shutdown)

        self.init_ui()
        if self.ve_discovery is None:
            self._init_ve_hardware_runtime()
        if self._analysis_timer is not None:
            # Schedule only after construction: the login dialog runs a nested loop.
            QTimer.singleShot(0, self._activate_analysis_runtime)

    def _init_analysis_runtime(self):
        if self._analysis_timer is not None or getattr(self, "_closing", False):
            return
        if self.analysis_service is None:
            from base.analysis.service import AnalysisService
            self.analysis_service = AnalysisService()
        self.workbench_controller.bind_analysis_service(
            self.analysis_service, self._on_analysis_event)
        from ui.sequence.record_analysis_coordinator import RecordAnalysisCoordinator
        from ui.sequence.record_analysis_dialog import RecordAnalysisDialog
        from ui.sequence.record_analysis_presenter import RecordAnalysisPresenter

        def create_record_view(record, parent):
            dialog = RecordAnalysisDialog(parent)
            dialog.show_record(record)
            return dialog, RecordAnalysisPresenter(
                dialog, waveform_colors=self.workbench_controller.get_waveform_colors())

        self.audio_label_sync_bridge = AudioLabelSyncBridge(
            WorkbenchAudioLabelRepository(DATABASE_PATH, writer=self._audio_db_writer), self,
            archive=self._recording_archive)
        self.workbench_controller.bind_audio_label_sync(self.audio_label_sync_bridge.submit)
        self.audio_label_sync_bridge.failed.connect(self._on_audio_label_failed)
        self.audio_label_sync_bridge.closed.connect(self.close)
        self.wav_relocation = WorkbenchRelocationBridge(
            WorkbenchRecordingRelocation(DATABASE_PATH, writer=self._audio_db_writer), self.raw_audio_csv_service,
            self.workbench_controller.restored_wav_paths(), self,
        )
        record_analysis = RecordAnalysisCoordinator(
            self.analysis_service, self.workbench_controller.get_current_analysis_snapshot,
            create_record_view, file_ownership=self.raw_audio_csv_service,
            is_relocating_source=self.wav_relocation.is_relocating_source,
        )
        self.workbench_controller.bind_record_analysis(record_analysis)
        self.audio_label_sync_bridge.relocation_ready.connect(self.wav_relocation.submit)
        self.wav_relocation.moved.connect(self.workbench_controller.apply_wav_relocation)
        self.wav_relocation.moved.connect(record_analysis.apply_wav_relocation)
        self.wav_relocation.failed.connect(self._on_relocation_failed)
        self.wav_relocation.progress_changed.connect(self._refresh_relocation_exit_progress)
        self.wav_relocation.idle.connect(self.close)
        self._analysis_events_drained = False
        self._analysis_timer = QTimer(self)
        self._analysis_timer.setInterval(50)
        self._analysis_timer.timeout.connect(self._poll_analysis_events)
        self._refresh_audio_manager_action()

    def _poll_analysis_events(self):
        # A subscriber can enter a nested Qt loop or call close() during this batch.
        # Backend `closed` alone cannot prove every returned terminal was consumed.
        if self._analysis_poll_in_progress:
            return
        self._analysis_poll_in_progress = True
        try:
            self.workbench_controller.poll_analysis_events()
            day = datetime.now().date()
            self.workbench_controller.refresh_summary_counts(day)
            self.workbench_controller.refresh_wav_details(day)
            self._refresh_audio_manager_action()
        finally:
            self._analysis_poll_in_progress = False
        if self.analysis_service.closed and self._analysis_service_closed_seen:
            self._analysis_events_drained = True
            self._analysis_timer.stop()
            if getattr(self, "_closing", False):
                self.close()

    def _on_relocation_failed(self, reason):
        self.default_logger.warning("WAV 分类归档失败：%s", reason)
        notice = getattr(self, "_recording_move_notice", None)
        if notice is None:
            notice = self._recording_move_notice = RecordingMoveNotice(self)
            notice.setAttribute(Qt.WA_DeleteOnClose)
            notice.finished.connect(self._finish_recording_move_notice)
        notice.append_failure(reason)
        progress = getattr(self, "_recording_exit_dialog", None)
        if progress is not None:
            progress.hide()
        notice.setEnabled(True)
        notice.show()
        notice.raise_()

    def _finish_recording_move_notice(self):
        self._recording_move_notice = None
        if getattr(self, "_closing", False):
            QTimer.singleShot(0, self.close)

    def _disable_main_window_for_shutdown(self):
        self.setEnabled(False)
        notice = getattr(self, "_recording_move_notice", None)
        if notice is not None:
            notice.setEnabled(True)

    def _submit_recording_archive(self, completion, product, recorded_on, callback):
        def after_first_attempt(request_id, error):
            if isinstance(error, WorkbenchRecordingArchiveError) and sqlite_is_busy(error.__cause__):
                registration = RecordingRegistration.from_completion(completion, product, recorded_on)
                self.default_logger.warning("首次入库暂忙，后台重试：%s（%s）", registration.wav_paths, error)
                # Queue registration before analysis can submit a verdict for these WAVs.
                try:
                    self.audio_label_sync_bridge.submit(registration)
                except (RuntimeError, OSError) as submit_error:
                    error = submit_error
                else:
                    error = None
            callback(request_id, error)

        self._workbench_archive_bridge.submit(completion, product, recorded_on, after_first_attempt)

    def _on_audio_label_failed(self, job, error):
        if isinstance(job, RecordingRegistration):
            detail = tr("录音已保存，未能加入音频管理：{paths}（{error}）").format(
                paths=tr("、").join(job.wav_paths), error=archive_error(error))
            self.default_logger.error("%s", detail)
            self._report_recording_write_error(detail)
            return
        self.default_logger.warning("Audio label task %s (%s): %s", job.task_id, job.wav_path, error)
        if isinstance(error, AudioRecordNotFound):
            self._report_recording_write_error(tr("音频管理中没有这条录音，判定 {label} 未写入：{path}").format(
                label=job.label, path=job.wav_path))
        else:
            self._report_recording_write_error(tr("音频标签保存失败：{path}（{error}）").format(
                path=job.wav_path, error=archive_error(error)))

    def _activate_analysis_runtime(self):
        if self._analysis_timer.isActive() or getattr(self, "_closing", False):
            return
        self.workbench_controller.activate_analysis()
        self._analysis_timer.start()

    def _begin_analysis_shutdown(self):
        self.workbench_controller.begin_analysis_shutdown()
        # Closing before the first activation must still drive an empty service closed.
        if not self._analysis_events_drained:
            self._analysis_timer.start()

    def _report_analysis_result(self, event):
        result = event["payload"]
        failures = [
            (item, artifact)
            for item in result.get("instance_results", [])
            for artifact in item["artifacts"] if artifact["status"] == "failed"
        ]
        complete = result.get("execution_status") == "分析完成"
        if failures or (not complete and not result.get("error")):
            errors = _csv_failure_summary(event, failures) if failures else []
            self.default_logger.warning("Analysis task %s: %s; save errors: %s", event.get("task_id"),
                                        result.get("execution_status"), errors)
        if getattr(self, "_closing", False):
            return
        if failures:
            item, artifact = failures[0]
            self.csv_save_warning.show_failure(event, item, artifact["error"])
        if result.get("error"):
            return  # The runtime error takes priority over temporary status text.
        if not complete:
            self.statusBar().showMessage(tr('分析未全部完成，请检查返回的分析或文件保存错误。'))
        elif failures:
            self.statusBar().showMessage(tr('分析 CSV 文件保存错误。'), 3000)
        elif event.get("is_current", False):
            has_files = any(item.get("artifacts") for item in result.get("instance_results", []))
            self.statusBar().showMessage(
                tr('本任务分析 CSV 保存完成。') if has_files else tr('本任务分析完成，无需保存分析 CSV。'), 3000,
            )

    def _on_analysis_event(self, event):
        kind = event["event_type"]
        error = event["payload"].get("error")
        if kind == "task_result":
            self._report_analysis_result(event)
        if error:
            detail = error["message"]
            self.default_logger.warning("Analysis runtime: %s", error)
            self.statusBar().showMessage(tr('分析服务：{value0}').format(value0=detail))
        elif kind == "submission_result" and not event["payload"]["accepted"]:
            detail = "；".join(issue["message"] for issue in event["payload"]["issues"])
            self.default_logger.warning("Analysis submission %s rejected: %s", event["request_id"], detail)
            self.statusBar().showMessage(tr('音频已保存，分析任务未提交：{value0}').format(value0=detail))
            if event["payload"].get("precheck_failed") and not getattr(self, "_closing", False):
                issues = event["payload"]["issues"]
                message = "\n".join(issue["message"] for issue in issues)
                if any(issue["error_type"] == "InvalidCalibration" for issue in issues):
                    message += tr('\n\n请到「硬件 → 校准」完成校准后重新录音。')
                message += tr('\n\n录音已保存，本次未分析。')
                # show() returns immediately: finish recording callbacks without
                # entering a nested event loop. Qt owns and deletes the dialog.
                dialog = QMessageBox(QMessageBox.Warning, tr('分析前检查未通过'), message, QMessageBox.Ok, self)
                dialog.setTextFormat(Qt.PlainText)
                dialog.setAttribute(Qt.WA_DeleteOnClose)
                dialog.setWindowModality(Qt.WindowModal)
                dialog.show()
        elif kind == "judgement_ready" and event.get("is_current", False):
            self.statusBar().showMessage(tr('判定已返回，分析 CSV 保存状态待确认。'))
        elif kind == "station_status" and not getattr(self, "_closing", False):
            states = self.analysis_service.station_states
            ready = sum(state["state"] in {"ready", "busy"} for state in states.values())
            self.statusBar().showMessage(tr('分析进程就绪：{value0}/{value1}').format(value0=ready, value1=len(states)), 3000)
        self.workbench_analysis_event.emit(event)
        if kind == "service_closed":
            self._analysis_service_closed_seen = True

    def _init_ve_hardware_runtime(self, *, prepare_workbench=False):
        from PyQt5.QtCore import QTimer
        from ui.vkinging_hardware_controls import VEDiscoveryBridge
        self.ve_discovery = VEDiscoveryBridge(self, discovery_factory=self.ve_discovery_factory)
        self.ve_discovery.result_ready.connect(self._on_ve_discovery_result)
        QApplication.instance().aboutToQuit.connect(self._close_ve_discovery)
        self._hardware_busy_timer = QTimer(self)
        self._hardware_busy_timer.setInterval(100)
        self._hardware_busy_timer.timeout.connect(self._update_hardware_busy_state)
        self._hardware_busy_timer.start()
        is_ve = (self.mic or {}).get("backend") == "vkinging"
        if prepare_workbench:
            from ui.workbench_recording_device import WorkbenchRecordingDevice

            self.workbench_recording_device = WorkbenchRecordingDevice(
                self, bridge=self.recording_bridge, lifetime=self.ve_prewarm_lifetime,
                load_ve_profile=lambda device: self.ve_profile_store.load(device, self.ve_calibration_store),
                prewarm_ve=self._try_start_ve_prewarm, rediscover_ve=self.ve_discovery.start,
                logger=self.default_logger)
            self._bind_workbench_recording()
            if self.recording_bridge.ensure_resident() == "closing":
                self.workbench_recording_device.close()
                return
            if is_ve:
                self.workbench_recording_device.select_ve()
            else:
                self.workbench_recording_device.select_soundcard(*self._restored_soundcard)
        if is_ve:
            self.ve_discovery.start()

    def _bind_workbench_recording(self):
        controller = self.workbench_controller
        self._execution_timer = QTimer(self)
        self._execution_timer.setSingleShot(True)
        self._execution_timer.setTimerType(Qt.PreciseTimer)
        self._execution_callback = None
        self._execution_timer.timeout.connect(self._on_execution_timeout)
        controller.bind_execution_timer(self._schedule_execution, self._cancel_execution)
        sequence = self.sequence_window
        controller.tcp_result_callback = sequence.toolsbar.tcp_dialog.publish_result
        sequence.toolsbar.tcp_dialog.set_plc_controller(controller)
        device = self.workbench_recording_device
        self._recording_archive = WorkbenchRecordingArchive(DATABASE_PATH, timeout=0, writer=self._audio_db_writer)
        self._workbench_archive_bridge = WorkbenchRecordingArchiveBridge(self._recording_archive, self)
        self._workbench_archive_close_state = "new"
        self._workbench_archive_close_check.connect(self._finish_workbench_archive_close_check, Qt.QueuedConnection)
        self._workbench_archive_bridge.idle.connect(self._resume_close_after_workbench_archive)

        def set_button_state(enabled, detail, busy=False):
            sequence.set_workbench_recording_state(enabled, detail, busy)
            if busy:
                self.function_audio_manager.setEnabled(False)

        controller.bind_recording(WorkbenchRecordingPorts(
            bridge=self.recording_bridge, device=device,
            hardware_available=lambda snapshot: (
                self.ve_prewarm_lifetime.admission_for(snapshot.ve_signature) == "allowed"
                and not self._hardware_busy()
                and not self._configuration_editor_open
                and not self._audio_manager_open
            ),
            read_wav_identity=lambda: (
                sequence.lineedit_type.text(),
                sequence.toolsbar.sample_number_lineedit.text(),
                sequence.lineedit_s_or_n.text() if sequence.barcode_scanner_box.isChecked() else "",
            ),
            set_button_state=set_button_state,
            notify_error=lambda detail: recording_error_dialog(self, detail).exec_(),
            completed=self.workbench_recording_completed.emit,
            notify_cleanup_error=self._report_recording_write_error,
            submit_archive=self._submit_recording_archive,
            notify_archive_error=self._report_recording_write_error,
            is_closing=lambda: getattr(self, "_closing", False),
            ve_calibration_store=self.ve_calibration_store,
            read_station_sn_codes=lambda: sequence.toolsbar.tcp_dialog.active_station_sn_codes,
            clear_displayed_sn=sequence.clear_displayed_sn,
            confirm_plot_warning=lambda message: confirm_plot_warning(self, message),
            confirm_vibration_warning=lambda message: confirm_vibration_warning(self, message),
        ))
        controller.bind_analysis_input(self.workbench_analysis_input_ready.emit)
        sequence.player_btn.clicked.connect(controller.start_recording)
        device.changed.connect(controller.refresh_recording_state)

    def _schedule_execution(self, seconds, callback):
        import math
        self._execution_callback = callback
        self._execution_timer.start(min(2147483647, max(0, math.ceil(seconds * 1000))))

    def _cancel_execution(self):
        self._execution_timer.stop()
        self._execution_callback = None

    def _on_execution_timeout(self):
        callback, self._execution_callback = self._execution_callback, None
        if callback is not None:
            callback()

    def _automatic_execution_busy(self):
        controller = getattr(self, "workbench_controller", None)
        return bool(controller is not None and controller.automatic_execution_busy)

    def _hardware_busy(self):
        bridge = getattr(self, "recording_bridge", None)
        hardware_busy = getattr(bridge, "hardware_busy", None)
        if hardware_busy is None:
            hardware_busy = getattr(getattr(bridge, "service", None), "busy", False)
        return bool(hardware_busy)

    def _workbench_configuration_busy(self, *, include_editor=True):
        controller = getattr(self, "workbench_controller", None)
        lifetime = getattr(self, "ve_prewarm_lifetime", None)
        return bool(
            getattr(self, "_closing", False)
            or self._configuration_deletion_error
            or (include_editor and getattr(self, "_configuration_editor_open", False))
            or (controller is not None and controller.recording_busy)
            or self._hardware_busy()
            or getattr(getattr(self.recording_bridge, "service", None), "busy", False)
            or getattr(getattr(self, "analysis_service", None), "pending_task_count", 0)
            or (lifetime is not None and lifetime.admission_for(None) != "allowed")
        )

    def _hardware_selection_admission_available(self):
        return bool(not getattr(self, "_closing", False)
                    and not self._automatic_execution_busy()
                    and not getattr(self, "_configuration_editor_open", False)
                    and self.ve_prewarm_lifetime.snapshot().state != "pending"
                    and not self._hardware_busy())

    def _calibration_admission_available(self):
        """Calibration may overlap finalization once native hardware is free."""
        bridge = getattr(self, "recording_bridge", None)
        return bool(not getattr(self, "_closing", False)
                    and not self._automatic_execution_busy()
                    and not getattr(self, "_configuration_editor_open", False)
                    and self.ve_prewarm_lifetime.admission_for(None) == "allowed"
                    and not self._hardware_busy()
                    and getattr(getattr(bridge, "service", None), "can_start_recording", True))

    def _workbench_scanner_admission_available(self):
        return self._calibration_admission_available()

    def _configuration_deletion_busy(self):
        return bool(self._configuration_deletion_error
                    or self._workbench_configuration_busy(include_editor=False))

    def _configuration_deletion_failed(self, message):
        self._configuration_deletion_error = str(message)

    def _ve_signature(self, mic, channels):
        if (mic or {}).get("backend") != "vkinging":
            return None
        if not mic.get("available"):
            return None
        try:
            from base.vkinging_input import ve_acquisition_signature
            mic = self.editor_context.resolve_ve_device(
                mic, self.ve_profile_store, self.ve_calibration_store)
            signature = ve_acquisition_signature(mic, channels, mic["input_config"]["sample_rate"])
        except (ValueError, OSError) as exc:
            # Timer and late-result callers cannot propagate configuration I/O
            # into Qt. None blocks VK calibration and cannot authorize capture.
            error_context = (mic.get("machine_id"), str(exc))
            if error_context != getattr(self, "_ve_signature_error_context", None):
                self.default_logger.warning(
                    "VE acquisition configuration failed machine_id=%s: %s", *error_context)
            self._ve_signature_error_context = error_context
            self._show_ve_prewarm_status(ve_failure_text("configuration"))
            return None
        self._ve_signature_error_context = None
        return signature

    def _ve_prewarm_signature(self, mic, channels):
        """Return a capture-ready VE signature, never an unavailable choice."""
        if (mic or {}).get("backend") != "vkinging" or not mic.get("available"):
            return None
        return self._ve_signature(mic, channels)

    def _show_ve_prewarm_status(self, message):
        statusbar = self.statusBar()
        if statusbar is not None:
            statusbar.showMessage(message)

    def _refresh_ve_admission_controls(self):
        """Synchronize visible actions after a process-lifetime state change."""
        self.workbench_controller.refresh_recording_state()
        self._update_hardware_busy_state()

    def _try_start_ve_prewarm(self, device, channels, source, *, request=None):
        """Validate and atomically consume the process's one prewarm chance."""
        if (device or {}).get("backend") != "vkinging":
            return "not_ve"
        if not device.get("available"):
            return "invalid"
        from uuid import uuid4
        from base.recording_process_protocol import VePrewarmRequest

        token = f"ve-selection-{uuid4().hex}"
        if request is None:
            try:
                device = self.editor_context.resolve_ve_device(
                    device, self.ve_profile_store, self.ve_calibration_store)
                request = VePrewarmRequest.create(
                    f"ve-prewarm-{uuid4().hex}", device, channels, device["input_config"]["sample_rate"], attempt=1)
            except (TypeError, ValueError, OSError) as exc:
                self.default_logger.error(
                    "VE prewarm configuration failed machine_id=%s: %s",
                    device.get("machine_id"), exc)
                self._show_ve_prewarm_status(ve_failure_text("configuration"))
                return "invalid"
        signature = request.signature
        if not self.ve_prewarm_lifetime.claim(token, signature):
            return "consumed"

        context = (token, request.warmup_id, signature)
        self._ve_prewarm_context = context
        self._refresh_ve_admission_controls()
        if self._hardware_busy():
            self.ve_prewarm_lifetime.mark_skipped_busy(
                token, signature, f"{source}: hardware busy")
            self._ve_prewarm_context = None
            self.default_logger.info(
                "VE prewarm skipped because hardware is busy (%s)", source)
            self._show_ve_prewarm_status(tr('VE 设备初始化已跳过：硬件正忙'))
            self._refresh_ve_admission_controls()
            return "skipped_busy"

        def complete(completion, context=context):
            self._on_ve_prewarm_complete(context, completion)

        status = self.recording_bridge.prewarm_ve(request, complete)
        if status == "accepted":
            if (getattr(self, "_ve_prewarm_context", None) == context
                    and self.ve_prewarm_lifetime.snapshot().state == "pending"):
                self._show_ve_prewarm_status(tr('VE 设备正在初始化…'))
            return status
        if status == "busy":
            self.ve_prewarm_lifetime.mark_skipped_busy(
                token, signature, f"{source}: service busy")
            self._ve_prewarm_context = None
            self.default_logger.info(
                "VE prewarm skipped because service admission is busy (%s)", source)
            self._show_ve_prewarm_status(tr('VE 设备初始化已跳过：硬件正忙'))
            self._refresh_ve_admission_controls()
            return "skipped_busy"
        if status == "closing":
            self.ve_prewarm_lifetime.mark_skipped_busy(
                token, signature, f"{source}: application closing")
            self._ve_prewarm_context = None
            self._refresh_ve_admission_controls()
            return "closing"

        # The service contract currently exposes only accepted/busy/closing.
        # Treat any future rejection as a consumed deterministic failure.
        from types import SimpleNamespace
        fault = SimpleNamespace(
            stage="admission", code=None,
            detail=f"VE prewarm admission returned {status!r}", diagnostics=())
        self.ve_prewarm_lifetime.mark_failed(
            token, signature, fault, ownership_safe=True)
        self._ve_prewarm_context = None
        self._refresh_ve_admission_controls()
        self.default_logger.error(
            "VE prewarm admission failed signature=%s: %s", signature, fault.detail)
        self._render_ve_prewarm_failure(fault, ownership_safe=True)
        return str(status)

    def _on_ve_prewarm_complete(self, context, completion):
        """Apply one authenticated service terminal to the claimed selection."""
        if getattr(self, "_ve_prewarm_context", None) != context:
            return
        token, warmup_id, signature = context
        if (getattr(completion, "warmup_id", None) != warmup_id
                or getattr(completion, "signature", None) != signature):
            return
        snapshot = self.ve_prewarm_lifetime.snapshot()
        if (snapshot.state != "pending" or snapshot.token != token
                or snapshot.signature != signature):
            return

        if completion.success:
            changed = self.ve_prewarm_lifetime.mark_succeeded(token, signature)
        else:
            changed = self.ve_prewarm_lifetime.mark_failed(
                token, signature, completion,
                ownership_safe=completion.ownership_safe)
        if not changed:
            return
        self._ve_prewarm_context = None
        self._refresh_ve_admission_controls()

        if not completion.success:
            self.default_logger.error(
                "VE prewarm failed signature=%s: %s", signature, "; ".join((
                    f"{completion.stage}"
                    + (f" (code={completion.code})" if completion.code is not None else "")
                    + f": {completion.detail}",
                    *tuple(completion.diagnostics),
                )))

        # Shutdown terminals still consume the opportunity, but must never
        # mutate visible UI or raise a modal while the window is closing.
        if getattr(self, "_closing", False) or getattr(self, "_recording_close_requested", False):
            return
        workbench_device = getattr(self, "workbench_recording_device", None)
        current_signature = (workbench_device.ve_signature if workbench_device is not None
                             else self._ve_prewarm_signature(self.mic, self.mic_channels))
        if current_signature != signature:
            return
        if completion.success:
            self.statusBar().clearMessage()
            self.update_statusbar()
            return

        self.update_statusbar()
        self._show_ve_prewarm_status(tr('VE 设备初始化失败'))
        self._render_ve_prewarm_failure(
            completion, ownership_safe=completion.ownership_safe)

    def _render_ve_prewarm_failure(self, fault, *, ownership_safe):
        cause = ve_failure_text("prewarm", code=getattr(fault, "code", None))
        if ownership_safe:
            guidance = tr('请进入硬件设置重新选择设备或采集配置。')
        else:
            guidance = tr('硬件资源状态无法确认，请关闭并重启应用后再试。')
        QMessageBox.critical(
            self, tr('Vkinging 设备初始化失败'), f"{cause}\n{guidance}")

    def _on_ve_hardware_release_complete(self, status, diagnostics, *, machine_id=None):
        if status in ("released", "unchanged"):
            return
        self.default_logger.warning(
            "VE hardware release status=%s machine_id=%s: %s", status, machine_id,
            "; ".join(str(item) for item in diagnostics if item))
        if status == "failed":
            message = tr('新硬件设置已保存。旧 VE 资源回收失败，正在强制回收；完成前无法录音。')
        elif status == "busy":
            message = tr('新硬件设置已保存，但 VE 资源正在使用或回收；请等待完成后再录音。')
        else:
            message = tr('新硬件设置已保存；程序正在关闭，VE 资源由关闭流程回收。')
        QMessageBox.warning(self, tr('VE 资源回收'), message)

    def _update_hardware_busy_state(self):
        workbench_device = getattr(self, "workbench_recording_device", None)
        if workbench_device is not None:
            workbench_device.refresh()
        if getattr(self, "workbench_controller", None) is not None:
            self.workbench_controller.refresh_recording_state()
        privileged = self.access_lvl in ("Engineer", "Admin")
        self.hardware_action_selection.setEnabled(
            self._hardware_selection_admission_available() and privileged)
        self.hardware_action_calibration.setEnabled(
            self._calibration_admission_available() and privileged)

    def _on_ve_discovery_result(self, event):
        if getattr(self, "_closing", False) or (self.mic or {}).get("backend") != "vkinging":
            return
        from base.hardware_selection import resolve_ve_input
        diagnostic = "; ".join(event.result.diagnostics)
        # Keep physical discovery independent from acquisition configuration.
        # Workbench preparation loads the device profile, and legacy capture resolves its queue.
        self.mic = resolve_ve_input(self.mic, self.mic_channels,
            event.result.devices if event.handles_released else (),
            profile_store=self.ve_profile_store, calibration_store=self.ve_calibration_store,
            diagnostic=diagnostic, load_profile=False)
        if diagnostic:
            self.default_logger.warning(
                "VE discovery failed for MachineId %s: %s", self.mic.get("machine_id"), diagnostic)
        input_diagnostic = self.mic.get("diagnostic", "")
        if (event.result.devices or diagnostic) and input_diagnostic and input_diagnostic != diagnostic:
            self.default_logger.warning(
                "VE input unavailable for MachineId %s: %s", self.mic.get("machine_id"), input_diagnostic)
        self.update_statusbar()
        workbench_device = getattr(self, "workbench_recording_device", None)
        if workbench_device is None:
            self._try_start_ve_prewarm(self.mic, self.mic_channels, "startup discovery")
        else:
            workbench_device.prepare_ve(self.mic, self.mic_channels, "startup discovery")

    def _close_ve_discovery(self):
        if self.ve_discovery is not None:
            self.ve_discovery.close()
        if hasattr(self, "_hardware_busy_timer"):
            self._hardware_busy_timer.stop()

    def init_ui(self):
        # initialize the window layout
        self.set_title()
        self.init_menu()
        self.init_sequence_widget()
        self.sequence_window.close()
        self.on_access_lvl_changed()
        self.show_statusbar_layout()
        self._init_ve_hardware_runtime(prepare_workbench=True)
        self.showMaximized()
        self.on_login_window_init()
        self._init_analysis_runtime()

    def set_title(self):
        # hide the window title bar and reset the window title bar
        self.setWindowFlags(Qt.FramelessWindowHint)
        self.setWindowIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/logo_pic/ting.ico"))
        title_bar = QWidget()
        title_bar.setObjectName("mainWindowTitleRow")
        title_bar.setFixedHeight(31)
        title_bar.setStyleSheet(stylesheet(ui_style_const.main_window_title_row_style))
        title_layout = QHBoxLayout(title_bar)
        title_btn_layout = self.set_title_btn()
        icon_label = QLabel()
        icon_label.setStyleSheet(stylesheet("background-color: transparent"))
        title_icon = QPixmap(DEFAULT_DIR + "ui/ui_pic/logo_pic/ting.ico")
        icon_label.setPixmap(title_icon)
        icon_label.setFixedSize(25, 25)
        icon_label.setScaledContents(True)
        current_version = self.get_current_version()
        title_label = QLabel(tr('希听异音检测 -{value0} beta').format(value0=current_version))
        title_label.setStyleSheet(stylesheet(ui_style_const.main_window_title_label_style))
        h_spacer = QSpacerItem(10, 10, QSizePolicy.Expanding, QSizePolicy.Minimum)
        title_layout.addWidget(icon_label)
        title_layout.addWidget(title_label)
        title_layout.addItem(h_spacer)
        title_layout.addLayout(title_btn_layout)
        self.setMinimumSize(1030, 760)
        title_layout.setContentsMargins(10, 3, 15, 0)
        self.setStyleSheet(
            stylesheet(ui_style_const.main_window_base_style)
        )
        self.get_current_version()

        return title_bar

    @staticmethod
    def get_current_version():
        with DataSave(DATABASE_PATH) as db:
            current_version = db.query_matching_data([("current_version",)], "system_info_table", ["name"], ["value"])
            return current_version[0][0]

    def set_title_btn(self):
        # create three button, include minimize, switch size and close
        self.min_btn = QPushButton()
        self.min_btn.setIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/main_window_pic/minsize.svg"))
        self.min_btn.setStyleSheet(stylesheet(ui_style_const.main_window_title_button_style))
        self.min_btn.clicked.connect(self.showMinimized)
        self.max_flag = True
        self.max_btn = QPushButton()
        self.max_btn.setIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/main_window_pic/normalsize.svg"))
        self.max_btn.clicked.connect(self.show_window_size)
        self.max_btn.setStyleSheet(stylesheet(ui_style_const.main_window_title_button_style))
        self.close_btn = QPushButton()
        # Closing must not commit/validate the field that currently has focus.
        self.close_btn.setFocusPolicy(Qt.NoFocus)
        self.close_btn.setIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/main_window_pic/close.svg"))
        self.close_btn.setStyleSheet(stylesheet(ui_style_const.main_window_close_button_style))
        self.close_btn.clicked.connect(self.close)

        self.max_btn.setMouseTracking(True)
        self.min_btn.setMouseTracking(True)
        self.close_btn.setMouseTracking(True)

        title_btn_layout = QHBoxLayout()
        title_btn_layout.addWidget(self.min_btn)
        title_btn_layout.addWidget(self.max_btn)
        title_btn_layout.addWidget(self.close_btn)
        title_btn_layout.setSpacing(20)

        return title_btn_layout

    def show_window_size(self):
        # change the window size, and update the mouse tracking
        if self.max_flag:
            self.max_btn.setIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/main_window_pic/maxsize.svg"))
            self.showNormal()
            self.sequence_window.setMouseTracking(True)
            self.setMouseTracking(True)
            self.statusBar().setMouseTracking(True)
            self.max_flag = False
        else:
            self.max_btn.setIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/main_window_pic/normalsize.svg"))
            self.showMaximized()
            self.max_flag = True
            self.sequence_window.setMouseTracking(False)
            self.setMouseTracking(False)
            self.statusBar().setMouseTracking(False)

    def _show_product_selection_error(self, error):
        from base.workbench_configuration_loader import MissingQueueFile

        if not isinstance(error, MissingQueueFile):
            QMessageBox.warning(self, tr("工作台产品配置"), error)
            return
        box = QMessageBox(QMessageBox.Warning, tr("无法切换使用配置"), "", QMessageBox.Ok, self)
        box.setTextFormat(Qt.PlainText)
        box.setText(error.summary)
        box.setInformativeText(error.hint)
        box.setDetailedText(tr("文件位置：\n{path}").format(path=error.path))
        box.button(QMessageBox.Ok).setText(tr("确定"))
        box.exec_()
        box.deleteLater()

    def init_sequence_widget(self):
        # create sequence widget, and set main window layout
        main_window = QWidget()
        layout = QVBoxLayout()
        self.sequence_window = SequenceWindow(can_commit=self._workbench_scanner_admission_available)
        sequence = self.sequence_window
        card = self.video_controller.attach_panel(sequence.left_panel.video_monitor_panel)
        self.workbench_controller = MotorWorkbenchController(
            MotorWorkbenchConfigRepository(),
            sequence.left_panel.station_panel,
            sequence.plot_grid,
            sequence.set_workbench_active_product,
            self.video_controller.show_settings,
            show_ai_error=sequence.show_ai_error,
        )
        card.settings_requested.connect(self.workbench_controller.open_video_settings)
        controller = self.workbench_controller
        controller.bind_round_counter(
            WorkbenchRoundCounter(WorkbenchRoundStore()),
            sequence.show_workbench_round,
            lambda detail: QMessageBox.warning(self, tr('工作台轮次'), detail),
        )
        summary_store = WorkbenchSummaryStore()
        try:
            summary_baseline = summary_store.load()
        except WorkbenchSummaryStateError as exc:
            self.default_logger.warning("Workbench summary load failed: %s", exc)
            summary_baseline = None
        details_store = WorkbenchWavDetailsStore()
        try:
            details_baseline = details_store.load()
        except WorkbenchWavDetailsStateError as exc:
            self.default_logger.warning("Workbench WAV details load failed: %s", exc)
            details_baseline = None
        day = datetime.now().date()
        if summary_baseline is not None and summary_baseline.day != day:
            summary_baseline = None
        if details_baseline is not None and details_baseline.day != day:
            details_baseline = None
        controller.bind_summary_counts(sequence.left_panel.set_summary_counts, summary_baseline, day)
        self._workbench_summary_store = summary_store
        summary_panel = sequence.left_panel.dashboard_panel.summary_panel
        summary_panel.bind_wav_details_refresh(
            lambda: controller.refresh_wav_details_for_display(datetime.now().date())
        )
        controller.bind_wav_details(
            sequence.left_panel.set_daily_wav_records, baseline=details_baseline, day=day,
            is_visible=summary_panel.wav_details_visible,
        )
        self._workbench_wav_details_store = details_store
        summary_panel.record_analysis_requested.connect(controller.open_record_analysis)
        controller.bind_product_selection(WorkbenchProductSelectionPorts(
            product_manager=ProductTestProjectConfigManager(),
            show_catalog=sequence.show_workbench_products,
            set_enabled=sequence.set_workbench_product_selection_enabled,
            is_busy=self._workbench_configuration_busy,
            is_closing=lambda: (
                getattr(self, "_closing", False) or getattr(self, "_recording_close_requested", False)
            ),
            notify_error=self._show_product_selection_error,
        ))
        combo = sequence.using_file_combobox
        combo.before_show_popup = controller.refresh_product_catalog

        def select_product(index):
            if index >= 0:
                controller.select_product(combo.itemData(index))

        combo.currentIndexChanged.connect(select_product)
        self.workbench_controller.refresh_configuration()
        menu_bar = self.init_menu()
        title_bar = self.set_title()
        menu_row = self._create_menu_row(menu_bar)
        layout.addWidget(title_bar)
        layout.addWidget(menu_row)
        layout.addWidget(self.sequence_window)
        layout.setAlignment(Qt.AlignTop)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        main_window.setLayout(layout)
        main_window.setMouseTracking(True)  # local variable start mouse tracking
        self.setCentralWidget(main_window)

    def _expand_sequence_workspace(self):
        """Let the logged-in workspace consume the remaining window height."""
        main_layout = self.centralWidget().layout()
        sequence_index = main_layout.indexOf(self.sequence_window)
        main_layout.setAlignment(Qt.Alignment())
        main_layout.setStretch(sequence_index, 1)


    @staticmethod
    def _create_menu_row(menu_bar):
        menu_row = QWidget()
        menu_row.setObjectName("mainWindowMenuRow")
        menu_row.setMinimumHeight(29)
        menu_row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        menu_row.setStyleSheet(stylesheet(ui_style_const.main_window_menu_row_style))

        menu_bar.setObjectName("mainWindowMenuBar")
        menu_bar.setNativeMenuBar(False)
        menu_bar.setMinimumHeight(27)
        menu_bar.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        menu_bar.setContentsMargins(0, 0, 0, 0)

        menu_layout = QHBoxLayout(menu_row)
        menu_layout.setContentsMargins(0, 0, 0, 0)
        menu_layout.setSpacing(0)
        menu_layout.addWidget(menu_bar)
        return menu_row

    def init_menu(self):
        # create menu bar, and link the menu bar to action
        menu_bar = QMenuBar()
        menu_bar.setObjectName("mainWindowMenuBar")
        menu_bar.setNativeMenuBar(False)
        menu_bar.setStyleSheet(stylesheet(ui_style_const.main_window_yahei_menubar_style))
        function_menu = menu_bar.addMenu(tr('功能'))
        hardware_menu = menu_bar.addMenu(tr('硬件'))
        user_menu = menu_bar.addMenu(tr('用户'))
        help_action = menu_bar.addAction(tr('帮助'))
        help_action.triggered.connect(self.on_help_manual)
        self.language_menu = LanguageMenu(menu_bar, self, self.request_language_restart)

        function_menu.addAction(self.function_action_product_test_program)
        self.function_action_product_test_program.triggered.disconnect()
        self.function_action_product_test_program.triggered.connect(
            self.on_product_test_program_config
        )
        function_menu.addSeparator()
        function_menu.addAction(self.function_audio_manager)
        self.function_audio_manager.triggered.disconnect()
        self.function_audio_manager.triggered.connect(self.on_audio_manager_init)
        function_menu.addAction(self.function_action_ai_model_manager)
        self.function_action_ai_model_manager.triggered.disconnect()
        self.function_action_ai_model_manager.triggered.connect(self.on_ai_model_manager)
        function_menu.addSeparator()

        function_menu.addAction(self.function_action_exit)
        self.function_action_exit.triggered.disconnect()
        self.function_action_exit.triggered.connect(self.on_window_close)
        hardware_menu.addAction(self.hardware_action_selection)
        self.hardware_action_selection.triggered.disconnect()
        self.hardware_action_selection.triggered.connect(self.on_hardware_window_init)
        hardware_menu.addAction(self.hardware_action_calibration)
        self.hardware_action_calibration.triggered.disconnect()
        self.hardware_action_calibration.triggered.connect(self.on_calibration_window_init)

        user_menu.addAction(self.user_action_switch_account)
        self.user_action_switch_account.triggered.disconnect()
        self.user_action_switch_account.triggered.connect(self.on_login_window_init)
        user_menu.addAction(self.user_action_add_account)
        self.user_action_add_account.triggered.disconnect()
        self.user_action_add_account.triggered.connect(self.on_add_account_window_init)
        user_menu.addAction(self.user_action_change_pwd)
        self.user_action_change_pwd.triggered.disconnect()
        self.user_action_change_pwd.triggered.connect(self.on_change_pwd_window_init)

        return menu_bar

    def on_help_manual(self):
        root = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).parent
        manual_path = root / "ui" / "ui_config" / "希听异音测试系统用户使用手册.html"
        try:
            manual_path = manual_path.resolve()
            exists = manual_path.is_file()
        except OSError as exc:
            QMessageBox.warning(self, tr('帮助'), tr('无法访问用户使用手册：\n{value0}\n{value1}').format(value0=manual_path, value1=exc))
            return
        if not exists:
            QMessageBox.warning(self, tr('帮助'), tr('未找到用户使用手册：\n{value0}').format(value0=manual_path))
            return
        if not QDesktopServices.openUrl(QUrl.fromLocalFile(str(manual_path))):
            QMessageBox.warning(
                self,
                tr('帮助'),
                tr('无法打开用户使用手册，请检查默认浏览器设置或手动打开以下文件：\n{value0}').format(value0=manual_path),
            )

    def analysis_model_select(self):
        if self._workbench_configuration_busy():
            QMessageBox.information(self, tr('配置忙碌'), tr('当前工作台忙碌，请等待完成后再修改配置。'))
            return
        self._open_analysis_model_select(self.editor_context.selected_path)

    def _open_analysis_model_select(self, using_config_path, parent_draft_provider=None):
        if self._configuration_deletion_error or getattr(self, "_closing", False):
            QMessageBox.information(self, tr('配置忙碌'), tr('当前工作台忙碌，请等待完成后再修改配置。'))
            return
        context = ({"parent_draft_provider": parent_draft_provider}
                   if parent_draft_provider is not None else {})
        was_open = self._configuration_editor_open
        self._configuration_editor_open = True
        try:
            analysis_model_select_dialog = AnalysisModelSelect(
                using_config_path,
                mic=self.mic,
                mic_channels=self.mic_channels,
                ve_profile_provider=lambda device: self.ve_profile_store.load(
                    device, self.ve_calibration_store),
                deletion_busy=self._configuration_deletion_busy,
                deletion_completed=self._on_configuration_deleted,
                deletion_failed=self._configuration_deletion_failed,
                deletion_error=lambda: self._configuration_deletion_error,
                **context,
            )
            analysis_model_select_dialog.queue_committed.connect(self.on_workbench_configuration_committed)
            analysis_model_select_dialog.exec()
            if not using_config_path and parent_draft_provider is not None:
                return analysis_model_select_dialog.saved_queue_name
        finally:
            self._configuration_editor_open = was_open
            self.workbench_controller.refresh_recording_state()

    def on_product_test_program_config(self):
        if self._workbench_configuration_busy():
            QMessageBox.information(self, tr('配置忙碌'), tr('当前工作台忙碌，请等待完成后再修改配置。'))
            return
        self._configuration_editor_open = True
        try:
            dialog = ProductTestProjectConfigDialog(
                None,
                self._open_analysis_model_select,
                self,
                contextual_queue_editor_callback=self._open_analysis_model_select,
                input_state_provider=lambda: self.workbench_recording_device.configuration_state(self.mic),
                deletion_busy=self._configuration_deletion_busy,
                deletion_completed=self._on_configuration_deleted,
                deletion_failed=self._configuration_deletion_failed,
                deletion_error=lambda: self._configuration_deletion_error,
            )
            dialog.projects_changed.connect(self.on_workbench_configuration_committed)
            device_changed = self.workbench_recording_device.changed
            device_changed.connect(dialog.refresh_hardware_state)
            try:
                dialog.exec()
            finally:
                device_changed.disconnect(dialog.refresh_hardware_state)
                dialog.deleteLater()
        finally:
            self._configuration_editor_open = False
            self.workbench_controller.refresh_recording_state()

    def on_workbench_configuration_committed(self):
        """Apply committed files while preserving failed-deletion and exit state."""
        if self._configuration_deletion_error or getattr(self, "_closing", False):
            return
        # In-flight requests retain their frozen configuration during this refresh.
        self.workbench_controller.refresh_configuration()

    def _on_configuration_deleted(self, target):
        self.editor_context.configuration_deleted(target)
        self.on_workbench_configuration_committed()

    def show_statusbar_layout(self):
        # create status bar, show the user data and device data, and close drag status bar modify window size
        self.user_label = QLabel()
        self.user_label.setAlignment(Qt.AlignLeft)
        self.user_label.setStyleSheet(stylesheet(ui_style_const.main_window_status_label_style))
        self.device_label = QLabel()
        self.device_label.setStyleSheet(
            stylesheet(ui_style_const.main_window_status_label_style + ui_style_const.main_window_tooltip_style)
        )
        self.update_statusbar()

        statusbar = QStatusBar()
        statusbar.setSizeGripEnabled(False)
        statusbar.setStyleSheet(stylesheet(ui_style_const.main_window_statusbar_style))
        statusbar.addWidget(self.user_label)
        self.csv_save_warning = CsvSaveWarning(statusbar)
        statusbar.addPermanentWidget(self.csv_save_warning)
        statusbar.addPermanentWidget(self.device_label)
        self.setStatusBar(statusbar)

    def update_statusbar(self):
        # update the status bar data
        if (self.mic or {}).get("backend") == "vkinging":
            status = tr('可用') if self.mic.get("available") else tr('不可用')
            mic_name = f"{device_display_name(self.mic)} · {status}"
            self.device_label.setToolTip(ve_failure_text("unavailable") if self.mic.get("diagnostic") else "")
        else:
            mic_name = self.mic["name"] if self.mic else tr('无可用输入设备')
            self.device_label.setToolTip("")
        device_txt = tr('麦克风：{value0}').format(value0=mic_name)
        self.device_label.setText(device_txt)
        self.user_label.setText(
            tr('当前用户：{name}  用户等级：{level}').format(name=self.user_name, level=self.access_lvl)
        )

    def _refresh_audio_manager_action(self):
        controller = getattr(self, "workbench_controller", None)
        archive = getattr(self, "_workbench_archive_bridge", None)
        labels = getattr(self, "audio_label_sync_bridge", None)
        relocation = getattr(self, "wav_relocation", None)
        available = (
            self.function_audio_manager in self._actions_by_role.get(self.access_lvl, ())
            and not self._audio_manager_open
            and not getattr(self, "_closing", False)
            and not (controller and controller.audio_tasks_pending)
            and not getattr(self.analysis_service, "pending_task_count", 0)
            and not (archive and archive.pending)
            and not (labels and labels.pending)
            and not (relocation and relocation.busy)
        )
        self.function_audio_manager.setEnabled(available)
        return available

    def on_audio_manager_init(self):
        if not self._refresh_audio_manager_action():
            return
        controller = getattr(self, "workbench_controller", None)
        incomplete = controller is not None and controller.has_unfinished_round
        sequence = getattr(self, "sequence_window", None)
        if incomplete or (sequence is not None and sequence.toolsbar.tcp_dialog.has_connected_client):
            if not confirm_audio_manager_open(self, incomplete):
                return
            # PLC starts remain available while the operator decides.
            if not self._refresh_audio_manager_action():
                return
        self._audio_manager_open = True
        try:
            # TCP checks the button before clicking. Disable it before dialog
            # construction, which can itself enter a nested Qt event loop.
            self.function_audio_manager.setEnabled(False)
            if controller is not None:
                controller.refresh_recording_state()
            self._exec_audio_manager_dialog()
        finally:
            self._audio_manager_open = False
            self._refresh_audio_manager_action()
            if controller is not None:
                controller.refresh_recording_state()

    def _exec_audio_manager_dialog(self):
        relocation = getattr(self, "wav_relocation", None)
        bridge = getattr(self, "audio_label_sync_bridge", None)
        guards = {}
        controller = getattr(self, "workbench_controller", None)
        if controller is not None:
            guards["waveform_colors"] = controller.get_waveform_colors()
        if relocation is not None:
            guards["is_relocating"] = relocation.is_relocating
            guards["label_changed"] = relocation.moved.emit
        if bridge is not None:
            guards["is_saving"] = lambda path: (
                self.workbench_controller.is_saving_recording(path) or bridge.is_saving(path))
        dlg = ArchiveAudioDataDialog(
            LogManager.set_log_handler("core"),
            raw_audio_csv_service=self.raw_audio_csv_service,
            recording_service=self.recording_bridge.service,
            **guards)
        dlg.show_test_interlock_notice()
        if bridge is None:
            dlg.exec()
            return
        connection = bridge.changed.connect(dlg.apply_audio_label_update)
        if relocation is not None:
            relocation_connection = relocation.moved.connect(dlg.apply_wav_relocation)
        try:
            dlg.exec()
        finally:
            bridge.changed.disconnect(connection)
            if relocation is not None:
                relocation.moved.disconnect(relocation_connection)


    def on_ai_model_manager(self):
        from base.ai.model_catalog import AiModelCatalog, ModelCatalogError
        from base.ai.ai_model_contract import AiModelError
        from base.ai.model_service import AiModelService
        from consts.running_consts import SEQUENCE_CONFIG_REGISTRY_PATH
        from ui.ai.model_manager_dialog import AiModelManagerDialog
        from ui.ai import tr

        service = AiModelService(DATABASE_PATH, DEFAULT_DIR, SEQUENCE_CONFIG_REGISTRY_PATH)
        if service.database_path.exists():
            try:
                service.initialize_registry()
            except (AiModelError, ModelCatalogError, OSError) as error:
                QMessageBox.warning(self, tr("模型库初始化失败"), str(error))
                return

        def deletion_guard():
            controller = getattr(self, "workbench_controller", None)
            if controller and (controller.audio_tasks_pending or controller.has_unfinished_round
                               or getattr(self.analysis_service, "pending_task_count", 0)):
                return tr("请等待当前录音、分析或查看任务结束后再删除模型。")
            # A modal model dialog cannot inspect another editor's unsaved draft.
            from PyQt5.QtWidgets import QApplication, QDialog
            if any(isinstance(widget, QDialog) and widget.isVisible() and widget is not dialog
                   and not dialog.isAncestorOf(widget) for widget in QApplication.topLevelWidgets()):
                return tr('请先保存并关闭其他编辑窗口，再删除模型，以免遗漏未保存的引用。')
            return ""

        dialog = AiModelManagerDialog(AiModelCatalog(DATABASE_PATH, DEFAULT_DIR), self,
                                      service=service, deletion_guard=deletion_guard)
        dialog.exec()
        dialog.deleteLater()
        controller = getattr(self, "workbench_controller", None)
        if controller is not None:
            controller.refresh_ai_models()
            controller.refresh_recording_state()

    def on_access_lvl_changed(self):
        permitted = self._actions_by_role.get(self.access_lvl, ())
        for widget in self.widget_list_admin:
            if widget is not self.function_audio_manager:
                widget.setEnabled(widget in permitted)
        self._refresh_audio_manager_action()

    def on_login_window_init(self):
        # check the user info, if the user info is correct, then show the main window
        workbench_device = getattr(self, "workbench_recording_device", None)
        if workbench_device is not None:
            workbench_device.set_login_ready(False)
        dlg = LoginWindow()
        access_lvl, user_name = dlg.on_exec()
        if getattr(self, "_closing", False):
            return
        if access_lvl is not None:
            self.access_lvl, self.user_name = access_lvl, user_name
            self.video_controller.start_preview()
            self._expand_sequence_workspace()
            self.sequence_window.show()
            self.update_statusbar()
        self.on_access_lvl_changed()
        if workbench_device is not None:
            workbench_device.set_login_ready(self.access_lvl is not None)

    @staticmethod
    def on_add_account_window_init():
        # add a new user
        dlg = AddAccountWindow(LogManager.set_log_handler("core"))
        dlg.exec()

    def on_change_pwd_window_init(self):
        # change the password
        dlg = ChangePwdWindow(self.user_name, LogManager.set_log_handler("core"))
        dlg.exec()

    def on_hardware_window_init(self):
        from base.hardware_analysis_channel_sync import recording_input_selection_key

        # Prevent hardware changes during playback/recording
        if not self._hardware_selection_admission_available():
            QMessageBox.warning(self, tr('提示'), tr('播放或录音进行中，请等待完成后再修改硬件设置'))
            return
        previous_input = recording_input_selection_key(self.mic, self.mic_channels)
        old_was_ve = (self.mic or {}).get("backend") == "vkinging"
        old_ve_machine_id = (self.mic or {}).get("machine_id") if old_was_ve else None
        workbench_device = getattr(self, "workbench_recording_device", None)
        old_ve_signature = (workbench_device.ve_signature if workbench_device is not None
                            else self._ve_signature(self.mic, self.mic_channels))
        # 将当前驱动/设备/通道作为初始值回填到硬件选择窗口
        driver_name = None
        try:
            if self.mic and self.mic.get("backend") != "vkinging" and self.mic.get("hostapi") is not None:
                driver_name = SoundDeviceManager.get_api_info(int(self.mic.get("hostapi"))).get("name")
        except Exception:
            driver_name = None

        options = {}
        canceled_discovery = False
        if hasattr(self, "ve_profile_store"):
            options = dict(profile_store=self.ve_profile_store,
                calibration_store=self.ve_calibration_store,
                discovery_factory=self.ve_discovery_factory,
                selection_path=self.hardware_selection_path,
                busy_check=lambda: not self._hardware_selection_admission_available())
            canceled_discovery = self.ve_discovery.cancel()
        accepted, _, _, mic, mic_channels = open_hardware_selection_window(
            driver=driver_name,
            mic_device=self.mic,
            mic_channels=self.mic_channels,
            **options,
        )
        # Only persist on explicit OK. Cancel must be a strict no-op for
        # disk state, even when the JSON is currently missing/corrupt and
        # the in-memory state differs from what is on disk.
        if not accepted:
            needs_workbench_refresh = (canceled_discovery and workbench_device is not None
                                       and workbench_device.snapshot is None)
            if ((self.mic or {}).get("backend") == "vkinging"
                    and (not self.mic.get("available") or needs_workbench_refresh)
                    and not getattr(self.ve_discovery, "pending", False)):
                self.ve_discovery.start()
            return
        # Both backends persist successfully before the dialog accepts.
        # Worker recovery may have started a scan for the old selection inside the dialog.
        discovery = getattr(self, "ve_discovery", None)
        if getattr(discovery, "pending", False):
            discovery.cancel()
        self.mic, self.mic_channels = mic, mic_channels
        is_ve = (mic or {}).get("backend") == "vkinging"
        if workbench_device is not None:
            if is_ve:
                workbench_device.select_ve()
            else:
                workbench_device.invalidate_selection()
        self.update_statusbar()
        if (previous_input != recording_input_selection_key(mic, mic_channels)
                or self._hardware_analysis_sync_pending):
            self._hardware_analysis_sync_pending = (
                not self.editor_context.update_channels(self.mic_channels)
            )
        prewarm_owns_transition = False
        if is_ve:
            if workbench_device is None:
                prewarm_status = self._try_start_ve_prewarm(self.mic, self.mic_channels, "hardware confirmation")
            else:
                prewarm_status = workbench_device.prepare_ve(self.mic, self.mic_channels, "hardware confirmation")
            prewarm_owns_transition = prewarm_status in (
                "accepted", "skipped_busy", "closing")
        new_ve_signature = (workbench_device.ve_signature if workbench_device is not None and is_ve
                            else self._ve_signature(self.mic, self.mic_channels))
        if (old_was_ve and (
                not is_ve
                or old_ve_signature is None
                or new_ve_signature is None
                or old_ve_signature != new_ve_signature)
                and not prewarm_owns_transition):
            self.recording_bridge.release_ve(
                new_ve_signature,
                lambda status, diagnostics: self._on_ve_hardware_release_complete(
                    status, diagnostics, machine_id=old_ve_machine_id))
        if workbench_device is not None and not is_ve:
            accepted_mic = mic or {}
            workbench_device.select_soundcard(
                (accepted_mic.get("name"), accepted_mic.get("hostapi_name")), self.mic_channels)

    def on_calibration_window_init(self):
        if not self._calibration_admission_available():
            QMessageBox.warning(self, tr('提示'), tr('录音或校准进行中，请等待完成后再修改校准'))
            return
        if (self.mic or {}).get("backend") == "vkinging" and not self.mic.get("available"):
            self.default_logger.warning(
                "VE calibration input unavailable for MachineId %s: %s",
                self.mic.get("machine_id"), self.mic.get("diagnostic", ""))
            QMessageBox.warning(self, tr('VE 输入不可用'), ve_failure_text("unavailable"))
            return
        # Calibrate the selected input
        calibration_options = {}
        controller = getattr(self, "workbench_controller", None)
        input_device = self.mic
        if (self.mic or {}).get("backend") == "vkinging":
            peak = (controller.test_input_ranges(input_device) if controller is not None
                    else self.editor_context.test_full_scale_peak_volts())
            calibration_options = dict(ve_profile_store=self.ve_profile_store,
                                       ve_calibration_store=self.ve_calibration_store,
                                       test_full_scale_peak_volts=peak)
        if controller is not None:
            calibration_options["vibration_inputs"] = controller.vibration_only_inputs(input_device)
        dlg = CalibrationWindow(
            input_device=input_device,
            input_channels=self.mic_channels,
            recording_bridge=getattr(self, "recording_bridge", None),
            **calibration_options,
        )
        if (self.mic or {}).get("backend") == "vkinging":
            dlg.ve_profile_store = self.ve_profile_store
            dlg.ve_calibration_store = self.ve_calibration_store
        dlg.exec()

    def on_window_close(self):
        # close the window
        self.close()

    def request_language_restart(self):
        from ui.i18n import show_language_notice
        other_dialogs = any(
            isinstance(widget, QDialog) and widget.isVisible()
            for widget in QApplication.topLevelWidgets()
        )
        controller = self.workbench_controller
        if (other_dialogs or self._workbench_configuration_busy()
                or controller.audio_tasks_pending or controller.has_unfinished_round):
            show_language_notice(self, tr(
                "语言设置已保存。请先完成本轮测试及分析，并关闭配置窗口，再重启软件。"))
            return
        self._restart_requested = True
        self.close()

    def _close_all_subwindows(self):
        """
        Close all other top-level windows/dialogs besides the main window itself.

        This is a best-effort cleanup to avoid leaving orphan dialogs/tool windows
        alive when the main window exits.
        """
        try:
            top_levels = QApplication.topLevelWidgets()
        except Exception:
            top_levels = []

        for w in top_levels:
            if w is None or w is self:
                continue
            # Only close visible windows to avoid touching already-closed widgets
            # that may still be referenced by Qt/Python.
            try:
                if hasattr(w, "isVisible") and w.isVisible():
                    w.close()
            except Exception:
                # Best-effort: ignore any close errors
                pass

    def _report_recording_write_error(self, detail):
        detail = archive_error(detail)
        self.statusBar().showMessage(detail)
        if getattr(self, "_closing", False):
            self._recording_exit_errors.append(detail)

    def _refresh_relocation_exit_progress(self):
        if getattr(self, "_closing", False) and (
            self.wav_relocation.pending or self.wav_relocation.retry_message
            or getattr(self, "_recording_exit_dialog", None)
        ):
            self._show_recording_exit_progress()

    def _show_recording_exit_progress(self):
        if getattr(self, "_recording_move_notice", None) is not None:
            return
        relocation = getattr(self, "wav_relocation", None)
        dialog = getattr(self, "_recording_exit_dialog", None)
        if dialog is None:
            dialog = self._recording_exit_dialog = RecordingExitDialog(self)
        count = relocation.pending if relocation else 0
        retry_message = relocation.retry_message if relocation else ""
        lines = [retry_message] if retry_message else []
        if count:
            lines.append(tr("待完成归档的录音：{count} 条。").format(count=count))
        elif not lines:
            lines.append(tr("正在完成录音保存和退出准备。"))
        lines.append(tr("处理完成后将自动退出。"))
        dialog.message.setText("\n".join(lines))
        dialog.setEnabled(True)
        dialog.show()

    def closeEvent(self, event):
        if getattr(self, "_workbench_snapshot_save_state", None) == "saving":
            event.ignore()
            return
        if getattr(self, "_exit_cleanup_complete", False):
            event.accept()
            return
        sequence = getattr(self, "sequence_window", None)
        relocation = getattr(self, "wav_relocation", None)
        labels = getattr(self, "audio_label_sync_bridge", None)
        archive = getattr(self, "_workbench_archive_bridge", None)
        controller = getattr(self, "workbench_controller", None)
        if not getattr(self, "_closing", False):
            self._recording_exit_errors = []
            self._closing = True
            if relocation is not None:
                relocation.stop_discovery()
            if controller is not None:
                controller.stop_automatic_execution(finish_recording=True)
        if controller is not None and controller.recording_busy:
            self._show_recording_exit_progress()
            event.ignore()
            if not getattr(self, "_recording_exit_poll", False):
                self._recording_exit_poll = True
                QTimer.singleShot(100, self._poll_recording_exit)
            return
        if ((archive and archive.pending) or (labels and labels.pending)
                or (relocation and (relocation.pending or relocation.retry_message))):
            self._show_recording_exit_progress()
        if not getattr(self, "_shutdown_started", False):
            self._shutdown_started = True
            if getattr(self, "_analysis_timer", None) is not None:
                self._begin_analysis_shutdown()
            workbench_device = getattr(self, "workbench_recording_device", None)
            if workbench_device is not None:
                workbench_device.close()
            # Creation ownership is independent of application exit authority:
            # the launcher-injected service must drain here too.
            csv_bridge = getattr(self, "raw_audio_csv_bridge", None)
            if csv_bridge is not None:
                self._raw_audio_csv_close_subscription = csv_bridge.subscribe(
                    self._on_raw_audio_csv_close_event, owner=self)
                csv_bridge.closed.connect(self.close)
                self.raw_audio_csv_service.stop_accepting()
                if self.raw_audio_csv_service.snapshot().outstanding:
                    self._show_raw_audio_csv_close_status()
        if hasattr(self, "ve_discovery"):
            self._close_ve_discovery()
        video = getattr(self, "video_controller", None)
        if video is not None and not video.is_shutdown_complete:
            event.ignore()
            if not getattr(self, "_video_close_requested", False):
                self._video_close_requested = True
                self._disable_main_window_for_shutdown()
                video.closed.connect(self.close)
                video.shutdown()
            return
        bridge = getattr(self, "recording_bridge", None)
        if (bridge is not None and not bridge.service.closed.is_set()
                and not getattr(self, "_recording_shutdown_reported", False)):
            event.ignore()
            if not getattr(self, "_recording_close_requested", False):
                self._recording_close_requested = True
                self._disable_main_window_for_shutdown()
                bridge.shutdown(self._finish_recording_shutdown)
            return

        if archive is not None:
            if self._workbench_archive_close_state == "new":
                # Published recording completions can still be queued for GUI delivery.
                self._workbench_archive_close_state = "queued"
                self._workbench_archive_close_check.emit()
            if self._workbench_archive_close_state != "drained" or archive.pending:
                event.ignore()
                return

        analysis = getattr(self, "analysis_service", None)
        if (analysis is not None and self._analysis_timer is not None
                and (not self._analysis_events_drained or self._analysis_poll_in_progress)):
            if self.raw_audio_csv_service.snapshot().outstanding:
                self._show_raw_audio_csv_close_status()
            else:
                self.statusBar().showMessage(
                    tr('正在关闭分析进程（剩余任务 {count} 个），等待资源释放后退出…').format(count=analysis.pending_task_count))
            event.ignore()
            return

        if labels is not None:
            labels.begin_shutdown()
            if not labels.is_closed:
                self.statusBar().showMessage(
                    tr('正在保存音频标签（剩余任务 {value0} 个），等待资源释放后退出…').format(value0=labels.pending))
                event.ignore()
                return

        if relocation is not None and not relocation.shutdown():
            event.ignore()
            return

        self._audio_db_writer.shutdown(wait=False)

        csv_bridge = getattr(self, "raw_audio_csv_bridge", None)
        if csv_bridge is not None and not csv_bridge.service_closed:
            csv_bridge.begin_shutdown()
            self._show_raw_audio_csv_close_status()
            event.ignore()
            return

        if getattr(self, "_recording_move_notice", None) is not None:
            self._recording_move_notice.setEnabled(True)
            event.ignore()
            return
        if getattr(self, "_recording_exit_warning", None) is not None:
            event.ignore()
            return
        if getattr(self, "_recording_exit_errors", None):
            event.ignore()
            if getattr(self, "_recording_exit_dialog", None):
                self._recording_exit_dialog.hide()
            self._show_recording_exit_warning()
            return

        summary_store = getattr(self, "_workbench_summary_store", None)
        details_store = getattr(self, "_workbench_wav_details_store", None)
        if ((summary_store is not None or details_store is not None)
                and self._workbench_snapshot_save_state == "pending"):
            self._workbench_snapshot_save_state = "saving"
            try:
                self._save_workbench_snapshots(summary_store, details_store)
            finally:
                self._workbench_snapshot_save_state = "attempted"

        if sequence is not None:
            sequence.close_workbench_input()
            sequence.close()
        if getattr(self, "_recording_exit_dialog", None) is not None:
            self._recording_exit_dialog.accept()
        self._close_all_subwindows()

        self._exit_cleanup_complete = True
        if getattr(self, "_restart_requested", False):
            QApplication.instance()._restart_ready = True
        event.accept()

    def _show_recording_exit_warning(self):
        dialog = QDialog(self)
        dialog.setWindowTitle(tr("部分录音处理失败"))
        dialog.setWindowModality(Qt.ApplicationModal)
        layout = QVBoxLayout(dialog)
        detail = QLabel(dialog)
        detail.setTextFormat(Qt.PlainText)
        detail.setText(tr("请核对以下录音，必要时重新测试。\n\n") + "\n".join(self._recording_exit_errors))
        detail.setWordWrap(True)
        layout.addWidget(detail)
        buttons = QDialogButtonBox(dialog)
        buttons.addButton(tr("确认并退出"), QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(dialog.accept)
        layout.addWidget(buttons)
        self._recording_exit_errors.clear()
        self._recording_exit_warning = dialog
        dialog.finished.connect(self._finish_recording_exit_warning)
        dialog.setEnabled(True)
        dialog.show()

    def _finish_recording_exit_warning(self):
        self._recording_exit_warning = None
        QTimer.singleShot(0, self.close)

    def _poll_recording_exit(self):
        self._recording_exit_poll = False
        self.close()

    def _save_workbench_snapshots(self, summary_store, details_store):
        day = datetime.now().date()
        controller = self.workbench_controller
        summary = controller.refresh_summary_counts(day, force=True) if summary_store is not None else None
        details = controller.refresh_wav_details(day, force=True) if details_store is not None else None
        summary_error = details_error = None
        if summary_store is not None:
            try:
                summary_store.save(summary)
            except WorkbenchSummaryStateError as exc:
                summary_error = exc
        if details_store is not None:
            try:
                details_store.save(details)
            except WorkbenchWavDetailsStateError as exc:
                details_error = exc
        if summary_error is not None:
            self.default_logger.warning("Workbench summary save failed: %s", summary_error)
            QMessageBox.warning(self, tr('首页信息汇总保存失败'), tr('本次新增统计未保存。\n{value0}').format(value0=summary_error))
        if details_error is not None:
            self.default_logger.warning("Workbench WAV details save failed: %s", details_error)
            QMessageBox.warning(self, tr('WAV 明细保存失败'), tr('本次 WAV 明细未保存。\n{value0}').format(value0=details_error))

    def _finish_workbench_archive_close_check(self):
        self._workbench_archive_close_state = "drained"
        self.close()

    def _resume_close_after_workbench_archive(self):
        if getattr(self, "_closing", False) and self._workbench_archive_close_state == "drained":
            self.close()

    def _on_raw_audio_csv_close_event(self, event):
        if not self.raw_audio_csv_bridge.service_closed:
            self._show_raw_audio_csv_close_status()

    def _show_raw_audio_csv_close_status(self):
        count = self.raw_audio_csv_service.snapshot().outstanding
        self.statusBar().showMessage(
            tr('正在保存/压缩原始 CSV（剩余 {value0} 份），等待资源释放后退出…').format(value0=count))

    def _finish_recording_shutdown(self):
        self._recording_shutdown_reported = True
        if not self.recording_bridge.service.closed.is_set():
            # The bounded service callback confirms worker death, not every
            # parent reader/path release. Report honestly and permit app exit;
            # no pending audio is moved/deleted and no lease is fabricated.
            self.default_logger.warning(
                "Recording shutdown cleanup incomplete: %s",
                "\n".join(self.recording_bridge.service.diagnostics))
            QMessageBox.warning(self, tr("录音资源清理未完成"),
                tr("录音进程已停止，部分文件资源尚未释放。退出后请检查这些文件；本次不再移动或删除它们。"))
        QTimer.singleShot(0, self.close)

    def mousepressevent(self, event):
        # If the mouse is pressed, recoed mouse move data, start the window resizing
        if event.button() == Qt.LeftButton:
            self.drag_position = event.globalPos() - self.frameGeometry().topLeft()
            self.wid = self.width()
            self.heigh = self.height()
            self.window_x = self.x()
            self.window_y = self.y()
            self.last_pos = event.globalPos()
            event.accept()

    def mousereleaseevent(self, event):
        # If the mouse is released, stop the window resizing and clear the resize direction
        if event.button() == Qt.LeftButton:
            self.resize_direction = None
            event.accept()

    def geometry_window(
        self, window_x, window_y, pos: QPoint, is_update_width: bool, is_update_height: bool, resize_direction: str
    ):
        if resize_direction == "right":
            self.setGeometry(window_x, window_y, self.wid + pos.x(), self.heigh)
        elif resize_direction == "left" and is_update_width:
            self.setGeometry(window_x + pos.x(), window_y, self.wid - pos.x(), self.heigh)
        elif resize_direction == "bottom":
            self.setGeometry(window_x, window_y, self.wid, self.heigh + pos.y())
        elif resize_direction == "top" and is_update_height:
            self.setGeometry(window_x, window_y + pos.y(), self.wid, self.heigh - pos.y())
        elif resize_direction == "right_top" and is_update_height:
            self.setGeometry(window_x, window_y + pos.y(), self.wid + pos.x(), self.heigh - pos.y())
        elif resize_direction == "right_bottom":
            self.setGeometry(window_x, window_y, self.wid + pos.x(), self.heigh + pos.y())
        elif resize_direction == "left_top":
            if is_update_width and is_update_height:
                self.setGeometry(window_x + pos.x(), window_y + pos.y(), self.wid - pos.x(), self.heigh - pos.y())
            elif is_update_width and not is_update_height:
                self.setGeometry(window_x + pos.x(), window_y, self.wid - pos.x(), self.heigh)
            elif not is_update_width and is_update_height:
                self.setGeometry(window_x, window_y + pos.y(), self.wid, self.heigh - pos.y())
        elif resize_direction == "left_bottom" and is_update_width:
            self.setGeometry(window_x + pos.x(), window_y, self.wid - pos.x(), self.heigh + pos.y())

    def updata_cursor_base_direction(self, left: str, top: str, right: str, bottom: str):
        if right and top:
            self.resize_direction = "right_top"
            self.setCursor(Qt.SizeBDiagCursor)
        elif right and bottom:
            self.resize_direction = "right_bottom"
            self.setCursor(Qt.SizeFDiagCursor)
        elif left and top:
            self.resize_direction = "left_top"
            self.setCursor(Qt.SizeFDiagCursor)
        elif left and bottom:
            self.resize_direction = "left_bottom"
            self.setCursor(Qt.SizeBDiagCursor)
        elif right:
            self.resize_direction = "right"
            self.setCursor(Qt.SizeHorCursor)
        elif bottom:
            self.resize_direction = "bottom"
            self.setCursor(Qt.SizeVerCursor)
        elif left:
            self.resize_direction = "left"
            self.setCursor(Qt.SizeHorCursor)
        elif top:
            self.resize_direction = "top"
            self.setCursor(Qt.SizeVerCursor)
        else:
            self.resize_direction = None
            self.setCursor(Qt.ArrowCursor)

    def mousemoveevent(self, event):
        # record the window size, the window position, and the mouse position
        width = self.width()
        height = self.height()
        right = event.pos().x() >= width - 3 and event.pos().x() <= width
        left = event.pos().x() <= 3 and event.pos().x() >= 0
        top = event.pos().y() <= 3 and event.pos().y() >= 0
        bottom = event.pos().y() >= height - 3 and event.pos().y() <= height

        if event.buttons() & Qt.LeftButton:
            # Move the window
            if not self.max_flag and not self.resize_direction:
                self.move(event.globalPos() - self.drag_position)
            # clicked the window border, resize the window according to the direction
            pos = event.globalPos() - self.last_pos
            is_update_width = width - pos.x() > 1030
            is_update_height = height - pos.y() > 760
            self.geometry_window(
                self.window_x, self.window_y, pos, is_update_width, is_update_height, self.resize_direction
            )
        else:
            # Determine whether you can drag the window size, If so, record the drag direction and set the cursor stutle
            self.updata_cursor_base_direction(left, top, right, bottom)
        event.accept()

    def nativeEvent(self, eventType, message):
        if (sys.platform == "win32"
                and eventType == b"windows_generic_MSG"
                and self.windowFlags() & Qt.FramelessWindowHint):
            from ctypes.wintypes import MSG

            native_message = MSG.from_address(int(message))
            # WM_NCCALCSIZE: keep the frameless window's supplied client rectangle.
            if native_message.message == 0x0083:
                return True, 0
        return super().nativeEvent(eventType, message)

    def paintEvent(self, event):
        # Set the window Background-color
        painter = QPainter(self)
        width = self.width()
        height = self.height()
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(ui_style_const.COLOR_PAGE_BG))
        painter.drawRect(1, 1, width - 2, height - 2)
        painter.setBrush(QColor(ui_style_const.COLOR_TITLE_BAR_BG))
        painter.drawRect(1, 1, width - 2, 31)
        painter.setBrush(QColor(ui_style_const.COLOR_MENU_BAR_BG))
        painter.drawRect(1, 31, width - 2, 29)
        painter.setBrush(QColor(ui_style_const.COLOR_MENU_BAR_BG))
        painter.drawRect(1, height - 24, width - 2, 23)
        painter.end()


if __name__ == "__main__":
    from base.vkinging_prewarm_lifetime import VePrewarmLifetime

    app = QApplication(sys.argv)
    show_startup_warnings(initialize_language(app))
    ve_prewarm_lifetime = VePrewarmLifetime()
    window = MainWindow(ve_prewarm_lifetime=ve_prewarm_lifetime)
    window.show()
    from ui.appearance.restart import run_application
    sys.exit(run_application(app))
