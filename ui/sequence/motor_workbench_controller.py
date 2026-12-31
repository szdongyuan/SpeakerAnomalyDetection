"""Coordinate product configuration and user intents across workbench views.

Send cross-widget business updates through the controller. Views render data
and emit intents. The repository reads committed configuration, and the
configuration editors own writes and send commit notifications to the caller.
"""

from ui.i18n import tr
import logging
import math
import shutil
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass, field, replace
from datetime import date, datetime
from pathlib import Path
from time import monotonic, perf_counter
from uuid import uuid4

from base.ai.workbench_binding import ai_items, check_configuration
from base.audio_label_policy import (
    audio_label_for_results, judgement_enabled, judgement_summary, reconcile_terminal_judgement, required_judgements,
)
from base.analysis.input_adapter import build_analysis_batch, configured_analysis_items
from base.analysis.contracts import AnalysisInputError
from base.audio_label_sync import AudioLabelJob
from base.motor_daily_records import DailyRecordSummary
from base.motor_daily_wav_records import DailyWavRecord
from base.record_analysis_reference import RecordAnalysisReference
from base.workbench_config_values import WorkbenchChannel, WorkbenchCondition
from base.recording_device_state import recording_device_ref
from consts.vkinging_consts import VE_BACKEND
from base.wav_calibration_metadata import MAX_CALIBRATION_COMMENT_SIZE
from base.workbench_round_counter import WorkbenchRoundCounter
from base.workbench_wav_details_store import WavDetailsRow, WorkbenchWavDetailsSnapshot
from base.workbench_wav_state import WorkbenchWavState
from base.workbench_audio_paths import analysis_root
from base.workbench_round_store import RoundSnapshot, WorkbenchRoundStateError
from base.workbench_summary_store import WorkbenchSummarySnapshot
from base.workbench_configuration_loader import MissingQueueFile, WorkbenchConfiguration, WorkbenchConfigurationError
from base.workbench_analysis_input import (
    AnalysisRecordingContext, WorkbenchAnalysisInput, WorkbenchAnalysisInputError,
    build_analysis_payload, check_planned_analysis_input, check_recorded_analysis_input,
    make_analysis_recording_context, validate_workbench_limits,
)
from ui.sequence.workbench_run_timing import QueueTiming, RoundTiming
from ui.sequence.workbench_status import WorkbenchStatus as Status
from ui.sequence.workbench_ui_projection import build_ui_projection, WorkbenchUiProjection, _PlotBindings
from ui.sequence.workbench_plot_presenter import WorkbenchPlotPresenter
from ui.sequence.workbench_result_state import WorkbenchResultState, selected_station_scalars
from base.recording_service import RecordingCallbacks
from base.workbench_recording_protocol import WorkbenchRecordingCompletion
from base.workbench_recording_request import (
    WorkbenchRecordingRequestError,
    build_recording_request,
    recording_config_key,
)
from ui.recording_service_bridge import RecordingServiceBridge
from ui.workbench_recording_device import WorkbenchRecordingDevice, WorkbenchRecordingDeviceSnapshot


_PLC_REVERSE_WARNING_SECONDS = (1.0, 3.0)


def _plc_calibration(request):
    # Range and PCM step describe storage, independent of sensor calibration.
    calibration = []
    for station in request.station_group.stations:
        metadata = station.calibration_metadata
        channels = metadata.to_dict()["recorded_channels"] if metadata else []
        for channel in channels:
            for field in ("volts_per_count", "range_min", "range_max"):
                channel.pop(field, None)
        calibration.append(channels)
    return tuple(calibration)


def _tcp_spl_value(payload):
    items = [item for item in payload.get('instance_results', ())
             if item.get('analysis_type') == 'SPL']
    if len(items) != 1 or items[0].get('execution_status') != '分析完成':
        return None
    raw = items[0].get('metrics', {}).get('overall_spl')
    return raw if type(raw) in (int, float) and math.isfinite(raw) else None


@dataclass(frozen=True)
class WorkbenchRecordingPorts:
    bridge: RecordingServiceBridge
    device: WorkbenchRecordingDevice
    hardware_available: Callable[[WorkbenchRecordingDeviceSnapshot], bool]
    read_wav_identity: Callable[[], tuple[str, str, str]]
    set_button_state: Callable[[bool, str, bool], None]
    notify_error: Callable[[str | WorkbenchRecordingRequestError], None]
    completed: Callable[[WorkbenchRecordingCompletion], None]
    notify_cleanup_error: Callable[[str], None]
    submit_archive: Callable[[WorkbenchRecordingCompletion, str, date, Callable[[str, Exception | None], None]], None]
    notify_archive_error: Callable[[str], None]
    is_closing: Callable[[], bool] = lambda: False
    ve_calibration_store: object = None
    read_station_sn_codes: Callable[[], object] = lambda: None
    confirm_plot_warning: Callable[[str], bool] | None = None
    clear_displayed_sn: Callable[[], None] = lambda: None
    confirm_vibration_warning: Callable[[str], bool] | None = None


@dataclass(frozen=True)
class WorkbenchProductSelectionPorts:
    product_manager: object
    show_catalog: Callable[[tuple[tuple[str, str], ...], str], None]
    set_enabled: Callable[[bool], None]
    is_busy: Callable[[], bool]
    is_closing: Callable[[], bool]
    notify_error: Callable[[str | MissingQueueFile], None]


@dataclass(frozen=True)
class _RecordingRound:
    round_id: str
    analysis_version: str
    source_identity: str
    display_revision: int
    recorded_at: datetime
    condition_ids: tuple[str, ...]
    stations: tuple[tuple[str, int, tuple[str, ...]], ...]
    product_code: str
    round_snapshot: RoundSnapshot | None = None
    expected_analysis_keys: frozenset[tuple[str, str]] = frozenset()
    station_barcodes: tuple[tuple[str, str], ...] = ()
    timing: RoundTiming = field(kw_only=True, compare=False)


@dataclass(frozen=True)
class _InFlightRecording:
    request_id: str
    configuration_revision: int
    condition_name: str
    product_name: str
    recorded_on: date
    recorded_at: datetime
    round_context: _RecordingRound
    timing: QueueTiming
    analysis_context: AnalysisRecordingContext | None = None
    archiving: bool = False
    wav_ready_at: float | None = None
    plc: bool = False
    starts_round: bool = False
    condition_index: int = 0
    execution_token: str | None = None
    target_started_at: float | None = None


@dataclass
class _FullCycle:
    config: WorkbenchConfiguration
    identity: tuple[str, str, str]
    device_snapshot: WorkbenchRecordingDeviceSnapshot
    play_at: float
    token: str = field(default_factory=lambda: uuid4().hex)
    round_context: _RecordingRound | None = None
    # PLC and timed cycles share the same pending recordings and archive accounting.
    calibration: tuple = ()
    next_at: float | None = None
    last_reverse_warning: float = 0.0
    capture_done: bool = False
    pending: set[str] = field(default_factory=set)
    timings: set[str] = field(default_factory=set)
    archived: set[str] = field(default_factory=set)


class MotorWorkbenchController:
    """Apply validated snapshots and route intents on the caller's GUI thread.

    The caller owns Qt signal bindings. The product callback receives an empty
    string when no product is applied.
    """

    def __init__(
        self,
        repository,
        station_panel,
        plot_grid,
        set_active_product: Callable[[str], None],
        show_video_settings: Callable[[], None],
        show_ai_error: Callable[[str], None] = lambda message: None,
    ):
        self._repository = repository
        self._station_panel = station_panel
        self._plot_grid = plot_grid
        self._plot_presenter = WorkbenchPlotPresenter(plot_grid)
        self._plot_grid.set_mark_buttons_visible(False)
        self._set_active_product = set_active_product
        self._show_video_settings = show_video_settings
        self._show_ai_error = show_ai_error
        self._initialized = False
        # Compare reloads to the saved snapshot, not runtime-resolved AI identities.
        self._saved_config: WorkbenchConfiguration | None = None
        self._applied_config: WorkbenchConfiguration | None = None
        self._applied_source_identity = ""
        self._product_selection: WorkbenchProductSelectionPorts | None = None
        self._product_catalog: tuple[tuple[str, str], ...] = ()
        self._plot_bindings: tuple[tuple[_PlotBindings, ...], ...] = ()
        self._plot_warning = ""
        self._plot_warning_accepted = False
        self._confirming_start_warning = False
        self._recording: WorkbenchRecordingPorts | None = None
        self._configuration_valid = False
        self._analysis_version = None
        self._ai_check = None
        self._ai_uses_device_rate = False
        self._ai_device_rate = None
        self._ai_stamps = {}
        self._ai_models = {}
        self._ai_issue = ""
        self._ai_warmup_failed = False
        self._analysis_input_ready = None
        self._analysis_service = None
        self._record_analysis = None
        self._analysis_event_received = None
        self._submit_audio_label: Callable[[AudioLabelJob], None] | None = None
        self._analysis_active = False
        self._analysis_closing = False
        self._analysis_tasks = {}
        self._registering_wavs = set()
        self._latest_analysis_tasks = {}
        self._recording_key = None
        self._configuration_revision = 0
        self._condition_index = 0
        self._in_flight: _InFlightRecording | None = None
        self._recording_requests: dict[str, _InFlightRecording] = {}
        self._recording_started_ids: set[str] = set()
        self._full_cycle: _FullCycle | None = None
        self._execution_clock = monotonic
        self._schedule_execution = None
        self._cancel_execution_timer = None
        self._metric_keys = {}
        self._display_revision = 0
        self._recording_round: _RecordingRound | None = None
        self._current_round_id: str | None = None
        self._activated_round_ids: set[str] = set()
        self._result_state = WorkbenchResultState()
        self.tcp_result_callback = None
        self._pending_reverse_ack = False
        self._plc_config: WorkbenchConfiguration | None = None
        self._plc_initializing = False
        self._tcp_service_running = False
        self._plc_phase = 'idle'
        self._plc_request_id = None
        self._plc_round_id = None
        self._pending_plc_labels: list[AudioLabelJob] = []
        self._tcp_spl_values = {}
        self._plot_columns = {}
        self._set_daily_records = None
        self._set_summary_counts: Callable[[WorkbenchSummarySnapshot], None] | None = None
        self._summary_baseline: WorkbenchSummarySnapshot | None = None
        self._last_summary_day: date | None = None
        self._wav_state = WorkbenchWavState()
        self._set_daily_wav_records = None
        self._wav_details_visible: Callable[[], bool] | None = None
        self._wav_details_pending = False
        self._wav_details_baseline: WorkbenchWavDetailsSnapshot | None = None
        self._last_wav_details_day: date | None = None
        self._round_counter: WorkbenchRoundCounter | None = None
        self._show_round = None
        self._notify_round_error = None
        self._round_error = None

    @property
    def recording_busy(self) -> bool:
        """Capture and archive ownership remain in flight until completion."""
        return (self._in_flight is not None or bool(self._recording_requests)
                or self.automatic_execution_busy
                or self._plc_phase not in ('idle', 'needs_init'))

    @property
    def automatic_execution_busy(self) -> bool:
        return self._full_cycle is not None

    @property
    def audio_tasks_pending(self) -> bool:
        # Registration stays live across the handoff to analysis. A result may
        # also be out of the worker queue but still awaiting GUI delivery.
        return self.recording_busy or bool(self._registering_wavs or self._analysis_tasks)

    @property
    def has_unfinished_round(self) -> bool:
        return self._condition_index > 0 and self._recording_round is not None

    @property
    def unfinished_round_id(self) -> str | None:
        return self._recording_round.round_id if self.has_unfinished_round else None

    def tcp_start_block_reason(self) -> str:
        if self._recording is not None and self._recording.is_closing():
            return tr("应用正在退出。")
        if self._confirming_start_warning:
            return tr("正在确认测试设置。")
        if self.recording_busy or self._registering_wavs:
            return tr("正在录制、保存或归档，请在完成后启动 TCP 服务。")
        if self._analysis_tasks or getattr(self._analysis_service, "pending_task_count", 0):
            return tr("正在分析，请在完成后启动 TCP 服务。")
        return ""

    def set_tcp_service_running(self, running: bool) -> None:
        self._tcp_service_running = running
        if running:
            if self.has_unfinished_round:
                self._cancel_round_results(self._recording_round)
            self._reset_round_display()
        self.refresh_recording_state()

    @property
    def _manual_start_locked(self) -> bool:
        return self._tcp_service_running or self._plc_initializing or self._plc_config is not None

    def bind_execution_timer(self, schedule, cancel, *, clock=monotonic):
        """MainWindow owns the timer; only this controller decides its action."""
        self._schedule_execution = schedule
        self._cancel_execution_timer = cancel
        self._execution_clock = clock

    def stop_automatic_execution(self, detail="", *, finish_recording=False):
        run = self._full_cycle
        if run is None:
            return
        if self._plc_phase not in ('idle', 'needs_init'):
            self._end_plc_round(detail or '本轮录制或分析未完成', finish_recording=finish_recording)
            return
        self._stop_cycle(run, finish_recording)
        if detail and not self._recording.is_closing():
            self._recording.notify_cleanup_error(detail)

    def _stop_cycle(self, run, finish_recording):
        self._full_cycle = None
        if self._cancel_execution_timer:
            self._cancel_execution_timer()
        self._condition_index = 0
        attempt = self._in_flight
        if (not finish_recording and attempt is not None
                and attempt.execution_token == run.token and not attempt.archiving):
            self._recording.bridge.service.cancel(attempt.request_id)
        if run.round_context is not None:
            self._cancel_rejected_round(run.round_context)
        self.refresh_recording_state()

    def _schedule_next_condition(self):
        run = self._full_cycle
        if run is None or run.next_at is None or self._schedule_execution is None:
            return
        self._schedule_execution(max(0.0, run.next_at - self._execution_clock()),
                                 lambda token=run.token: self._continue_full_cycle(token))

    def _capture_wait_reason(self):
        ports = self._recording
        if self._in_flight is not None:
            return "capture_release"
        if not ports.bridge.service.can_start_recording:
            return "recording_service"
        snapshot = ports.device.snapshot
        if snapshot is None or not ports.hardware_available(snapshot):
            return "hardware_unavailable"
        return None

    def _log_reverse_wait(self, run, reason):
        # Only the PLC decides when to abandon a pending reverse request.
        elapsed = self._execution_clock() - run.next_at
        for threshold in _PLC_REVERSE_WARNING_SECONDS:
            if run.last_reverse_warning < threshold <= elapsed:
                run.last_reverse_warning = threshold
                logging.getLogger("core").warning(
                    "PLC reverse start delayed request_id=%r round=%s threshold_s=%.1f wait_s=%.3f reason=%s",
                    self._plc_request_id, self._plc_round_id, threshold, elapsed, reason or "ready",
                )

    def _stop_for_device_change(self):
        detail = "录制设备或登录状态变化，整轮测试已停止。"
        if self._plc_phase == 'reverse_pending':
            self._end_plc_round(start_error=detail)
        else:
            self.stop_automatic_execution(detail)

    def _continue_full_cycle(self, token):
        run = self._full_cycle
        if run is None or run.token != token or run.next_at is None:
            return
        ports = self._recording
        if ports.is_closing():
            self.stop_automatic_execution()
            return
        if not ports.device.login_ready or ports.device.snapshot is not run.device_snapshot:
            self._stop_for_device_change()
            return
        if self._execution_clock() < run.next_at:
            self._schedule_next_condition()
            return
        reason = self._capture_wait_reason()
        if self._plc_phase == 'reverse_pending':
            self._log_reverse_wait(run, reason)
        if reason:
            if self._schedule_execution:
                self._schedule_execution(0.05, lambda: self._continue_full_cycle(token))
            return
        target = run.next_at
        run.next_at = None
        if self._plc_phase == 'reverse_pending':
            self._plc_phase = 'reverse_running'
            self._start_current_condition(play_at=run.play_at)
            if self._plc_phase == 'reverse_running':
                self._reply_to_pending_reverse(True, '')
        else:
            self._start_current_condition(play_at=run.play_at, target_started_at=target)

    def _recording_capture_timing(self, session, timing):
        attempt = self._recording_requests.get(session.request.request_id)
        run = self._full_cycle
        if (attempt is None or run is None or attempt.execution_token != run.token
                or timing.request_id != attempt.request_id or attempt.request_id in run.timings):
            return
        # If startup delivery was missed, register this condition before a
        # later condition can start and finish ahead of this WAV.
        self._recording_started(session)
        run.timings.add(attempt.request_id)
        logging.getLogger("core").info(
            "Full cycle capture condition=%s start=%.6f end=%.6f",
            attempt.condition_name, timing.started_at, timing.ended_at,
        )
        if attempt.target_started_at is not None:
            logging.getLogger("core").info(
                "Full cycle first input block delay condition=%s milliseconds=%.3f",
                attempt.condition_name, (timing.started_at - attempt.target_started_at) * 1000,
            )
        self._condition_index = (attempt.condition_index + 1) % len(run.config.recording.context.conditions)
        if self._condition_index == 0:
            run.capture_done = True
            # 采集完成立即通知上位机，存档和分析仍在进行。
            if (self._plc_phase == 'reverse_running'
                    and attempt.round_context.round_id == self._plc_round_id):
                self._plc_phase = 'waiting_results'
                if self.tcp_result_callback:
                    self.tcp_result_callback({'type': 'reverse_complete', 'request_id': self._plc_request_id,
                                              'round_id': attempt.round_context.round_id})
        elif self._plc_phase == 'forward_running':
            self._plc_phase = 'waiting_reverse'
            if self.tcp_result_callback:
                self.tcp_result_callback({'type': 'forward_complete', 'request_id': self._plc_request_id,
                                          'round_id': attempt.round_context.round_id})
        else:
            run.next_at = timing.ended_at + run.config.recording.context.execution.condition_gap_seconds
            self._schedule_next_condition()
        self.refresh_recording_state()

    def _recording_capture_available(self, session, timing):
        self._recording_capture_timing(session, timing)
        attempt = self._recording_requests.get(session.request.request_id)
        if (attempt is not None and attempt.execution_token is not None
                and self._in_flight is not None and self._in_flight.request_id == attempt.request_id):
            self._in_flight = None
        run = self._full_cycle
        if run is not None and self._plc_phase == 'reverse_pending':
            self._continue_full_cycle(run.token)
        else:
            self._schedule_next_condition()
        self.refresh_recording_state()

    def bind_round_counter(self, counter, show_round, notify_error) -> None:
        """Attach the persisted daily number; standalone legacy callers may omit it."""
        self._round_counter = counter
        self._show_round = show_round
        self._notify_round_error = notify_error
        self.refresh_recording_state()

    def _update_round_counter(self, operation, *args) -> bool:
        """Handle the store's semantic errors at the GUI boundary, retaining retries."""
        try:
            operation(*args)
        except WorkbenchRoundStateError as error:
            message = str(error)
            changed = message != self._round_error
            # Modal notifications may pump the periodic GUI refresh themselves.
            self._round_error = message
            if changed:
                logging.getLogger("core").warning("Workbench round state: %s", message)
                self._notify_round_error(message)
            return False
        self._round_error = None
        self._show_round(self._round_counter.current_snapshot.number)
        return True

    def _refresh_round_counter(self, day=None) -> bool:
        if self._round_counter is not None and self._in_flight is not None:
            context = self._in_flight.round_context
            if context.round_id not in self._activated_round_ids:
                # Admission may pump GUI events before the bridge accepts. Keep
                # the already persisted WAV identity until acceptance/rejection.
                day = context.round_snapshot.day
        return (self._round_counter is None or self._update_round_counter(
            self._round_counter.refresh, day if day is not None else datetime.now().date(),
        ))

    def refresh_configuration(self) -> None:
        """Read the active configuration and replace both displays if it changed."""
        if not self._initialized:
            self._apply_configuration(None)
            self._initialized = True

        try:
            config = self._repository.load_active()
        except WorkbenchConfigurationError as error:
            logging.getLogger("core").warning("Motor workbench configuration: %s", error)
            self._configuration_valid = False
            self._show_ai_error("")
            self.stop_automatic_execution("配置不可用，整轮测试已停止。")
            self.refresh_recording_state()
            return

        source_identity = self._repository.source_identity if config is not None else ""
        source_changed = ((self._product_selection is not None or self._round_counter is not None)
                          and source_identity != self._applied_source_identity)
        if config != self._saved_config or source_changed:
            self._apply_configuration(config)
        else:
            self._applied_source_identity = source_identity
            if self._ai_issue and self._ai_check is None:
                self.refresh_ai_models()
        self._configuration_valid = True
        self.refresh_product_catalog()
        self._refresh_recording_configuration()
        self._sync_analysis_stations()

    def bind_product_selection(self, ports: WorkbenchProductSelectionPorts) -> None:
        self._product_selection = ports
        self.refresh_product_catalog()

    def _selected_product_file(self) -> str:
        return Path(self._applied_source_identity).name if self._applied_source_identity else ""

    def _product_selection_allowed(self) -> bool:
        ports = self._product_selection
        return (
            ports is not None and not self.recording_busy
            and not ports.is_closing() and not ports.is_busy()
        )

    def refresh_product_selection_state(self) -> None:
        if self._product_selection is not None:
            self._product_selection.set_enabled(self._product_selection_allowed())

    def _publish_product_selection(self) -> None:
        if self._product_selection is not None:
            self._product_selection.show_catalog(self._product_catalog, self._selected_product_file())
            self.refresh_product_selection_state()

    def _report_product_selection_error(self, message: str | MissingQueueFile) -> None:
        logging.getLogger("core").warning("Workbench product selection: %s", message)
        self._publish_product_selection()
        self._product_selection.notify_error(message)

    def refresh_product_catalog(self) -> None:
        if self._product_selection is None:
            return
        try:
            catalog = self._repository.load_product_catalog()
        except WorkbenchConfigurationError as error:
            self._report_product_selection_error(str(error))
            return
        self._product_catalog = catalog
        self._publish_product_selection()

    def select_product(self, file_name: str) -> None:
        """Prepare one candidate, persist its selection, then publish that snapshot."""
        if not self._product_selection_allowed():
            self._publish_product_selection()
            return
        try:
            catalog = self._repository.load_product_catalog()
            if not any(file == file_name for file, _ in catalog):
                raise WorkbenchConfigurationError(tr("产品配置 {file!r} 已不在配置列表中").format(file=file_name))
            self._product_catalog = catalog
            if file_name == self._selected_product_file():
                self._publish_product_selection()
                return
            candidate = self._repository.load_candidate(file_name)
            projection = build_ui_projection(candidate.ui, candidate.analysis)
        except MissingQueueFile as error:
            self._report_product_selection_error(error)
            return
        except WorkbenchConfigurationError as error:
            self._report_product_selection_error(str(error))
            return
        if not self._product_selection_allowed():
            self._publish_product_selection()
            return
        try:
            saved, message = self._product_selection.product_manager.set_active_product(file_name)
        except (OSError, ValueError) as error:
            self._report_product_selection_error(str(error))
            return
        if not saved:
            self._report_product_selection_error(message)
            return
        self._repository.accept_product_source(file_name)
        self._apply_configuration(candidate, projection)
        self._initialized = True
        self._configuration_valid = True
        self._refresh_recording_configuration()
        self._sync_analysis_stations()

    def bind_analysis_service(self, service, event_received: Callable[[dict], None]) -> None:
        """Attach the backend; activation waits until the main window is ready."""
        if self._analysis_service is not None:
            raise RuntimeError("Analysis service is already bound")
        self._analysis_service = service
        self._analysis_event_received = event_received
        self.refresh_recording_state()

    def bind_record_analysis(self, coordinator) -> None:
        """Borrow the optional record-view coordinator from the host runtime."""
        self._record_analysis = coordinator

    def open_record_analysis(self, record, parent):
        """Forward a saved-record intent without changing production state."""
        if self._record_analysis is not None:
            return self._record_analysis.open_record(record, parent)
        return None

    def bind_result_summary(self, set_daily_records: Callable | None) -> None:
        """Attach the optional complete daily snapshot consumer on the GUI thread."""
        self._set_daily_records = set_daily_records

    def bind_summary_counts(self, render: Callable[[WorkbenchSummarySnapshot], None],
                            baseline: WorkbenchSummarySnapshot | None, day: date) -> None:
        """Attach the home summary renderer and publish the current day's counts."""
        self._set_summary_counts = render
        self._summary_baseline = baseline
        self.refresh_summary_counts(day, force=True)

    def refresh_summary_counts(self, day: date, *, force: bool = False) -> WorkbenchSummarySnapshot | None:
        """Publish on a day change or explicit refresh and return the rendered snapshot."""
        if self._set_summary_counts is None or (day == self._last_summary_day and not force):
            return None
        summary = DailyRecordSummary.from_results(row["result"] for row in self._result_state.records_for(day))
        ok, ng, unmarked = summary.ok, summary.ng, summary.unmarked
        baseline = self._summary_baseline
        if baseline is not None and baseline.day == day:
            ok, ng, unmarked = ok + baseline.ok, ng + baseline.ng, unmarked + baseline.unmarked
        snapshot = WorkbenchSummarySnapshot(day, ok, ng, unmarked)
        self._set_summary_counts(snapshot)
        self._last_summary_day = day
        return snapshot

    def restored_wav_paths(self):
        baseline = self._wav_details_baseline
        return tuple(row.record.analysis_reference.wav_path for row in baseline.rows
                     if row.record.analysis_reference is not None) if baseline else ()

    def apply_wav_relocation(self, job):
        changed = self._wav_state.relocate(job.source, job.target, job.record_key)
        baseline = self._wav_details_baseline
        if baseline:
            rows = []
            for row in baseline.rows:
                ref = row.record.analysis_reference
                if ref and Path(ref.wav_path) == job.source and job.record_key in (None, row.key):
                    ref = replace(ref, wav_path=str(job.target))
                    row = replace(row, record=replace(row.record, analysis_reference=ref))
                    changed = True
                rows.append(row)
            if changed:
                self._wav_details_baseline = replace(baseline, rows=tuple(rows))
        if changed:
            self._refresh_live_wav_details(datetime.now().date())

    def bind_wav_details(
        self, set_daily_wav_records: Callable | None, *,
        is_visible: Callable[[], bool] | None = None,
        baseline: WorkbenchWavDetailsSnapshot | None = None, day: date | None = None,
    ) -> None:
        """Consumers without a visibility callback continue receiving every update."""
        self._set_daily_wav_records = set_daily_wav_records
        self._wav_details_visible = is_visible
        if baseline is not None:
            self._wav_details_baseline = baseline
        self._refresh_live_wav_details(datetime.now().date() if day is None else day, force=True)

    def refresh_wav_details_for_display(self, day: date) -> None:
        """Keep a current snapshot, including one supplied directly for historical analysis."""
        if self._wav_details_pending or day != self._last_wav_details_day:
            self._refresh_live_wav_details(day, force=True)

    def refresh_wav_details(self, day: date, *, force: bool = False) -> WorkbenchWavDetailsSnapshot | None:
        """Merge and publish the day's saved WAVs on rollover or explicit refresh."""
        if day == self._last_wav_details_day and not force:
            return None
        snapshot = WorkbenchWavDetailsSnapshot(day, tuple(
            WavDetailsRow(*key, DailyWavRecord(**fields))
            for key, fields in self._merged_wav_details(day).items()
        ))
        self._publish_wav_details(day, (row.to_display_dict() for row in snapshot.rows))
        return snapshot

    def _merged_wav_details(self, day: date):
        baseline = self._wav_details_baseline
        restored = baseline.rows if baseline is not None and baseline.day == day else ()
        merged = {row.key: row.to_display_dict() for row in restored}
        for key, fields in self._wav_state.identified_records_for(day):
            merged.setdefault(key, fields)
        return merged

    def _refresh_live_wav_details(self, day: date, *, force: bool = False) -> None:
        # Only defer display work. The ledger and the forced shutdown snapshot stay independent.
        if (not force and day == self._last_wav_details_day
                and self._wav_details_visible is not None and not self._wav_details_visible()):
            self._wav_details_pending = True
            return
        # The display consumer already validates rows. Only explicit refresh needs a typed snapshot.
        rows = self._merged_wav_details(day).values() if self._set_daily_wav_records is not None else ()
        self._publish_wav_details(day, rows)

    def _publish_wav_details(self, day: date, rows) -> None:
        if self._set_daily_wav_records is not None:
            self._set_daily_wav_records(list(rows), day)
        self._last_wav_details_day = day
        self._wav_details_pending = False

    def bind_audio_label_sync(self, submit: Callable[[AudioLabelJob], None] | None) -> None:
        """Attach the optional label job sink; persistence belongs to its owner."""
        self._submit_audio_label = submit

    def activate_analysis(self) -> None:
        if self._analysis_active or self._analysis_closing:
            return
        self._analysis_active = True
        self._sync_analysis_stations()

    def _sync_analysis_stations(self) -> None:
        if not self._analysis_active or self._analysis_closing or not self._configuration_valid:
            return
        analysis = self.get_analysis_config()
        station_ids = [station.station_id for station in analysis.context.stations] if analysis else []
        receipt = self._analysis_service.sync_stations(station_ids)
        if not receipt["accepted"]:
            self._analysis_event_received({
                "event_type": "configuration_rejected", "payload": receipt,
            })
        self.refresh_recording_state()

    def poll_analysis_events(self) -> None:
        """The host's sole timer polls the backend and delivers events on its thread."""
        events = self._analysis_service.poll_events()
        for event in events:
            if self._record_analysis is not None and self._record_analysis.handle_analysis_event(event):
                continue
            task_id = event.get("task_id")
            context = self._analysis_tasks.get(task_id)
            if context is not None:
                key = context["station_id"], context["condition_id"]
                current = (context["analysis_version"] == self._analysis_version
                           and self._latest_analysis_tasks.get(key) == task_id
                           and context["round_id"] == self._current_round_id
                           and self._plot_presenter.matches_request(context))
                timing = context.get("timing")
                if timing is not None:
                    station = context["station_id"]
                    if event["event_type"] == "task_started" and "started_at" in event["payload"]:
                        started_at = event["payload"]["started_at"]
                        context["analysis_started_at"] = started_at
                        timing.round.analysis_started(started_at)
                        timing.mark("analysis_start", started_at, since=context["submitted_at"], station=station)
                    elif event["event_type"] == "task_result":
                        timing.mark("analysis_result", since=context.get("analysis_started_at"), station=station)
                if event["event_type"] in {"judgement_ready", "task_result"}:
                    accepted = self._consume_analysis_event(event, context, current)
                    if event["event_type"] == "judgement_ready" and not accepted:
                        continue
                    # A terminal error may have invalidated this round during consumption.
                    current = current and context["round_id"] == self._current_round_id
                event = {**event, **context, "is_current": current}
                event.pop("selected_scalars", None)  # Local to the station detail table.
                event.pop("configured_instances", None)
                event.pop("plc", None)
                if event["event_type"] == "task_result":
                    del self._analysis_tasks[task_id]
                    if self._latest_analysis_tasks.get(key) == task_id:
                        del self._latest_analysis_tasks[key]
            self._plot_presenter.analysis_event(event)
            if "timing" in event or "vibration_rms" in event:
                event = dict(event)
                for key in ("timing", "submitted_at", "analysis_started_at", "vibration_rms"):
                    event.pop(key, None)
            self._analysis_event_received(event)
        if self._poll_ai_check() or events:
            self.refresh_recording_state()

    def is_saving_recording(self, path):
        return (path in self._registering_wavs or self._plot_presenter.waveforms.uses_path(path) or
                any(Path(job.wav_path) == path for job in self._pending_plc_labels) or
                any(Path(context["wav_path"]) == path for context in self._analysis_tasks.values()))

    def _authenticated_analysis_payload(self, event, context):
        """Authenticate raw identities before forwarding merges the task context."""
        task_id = event["task_id"]
        payload = event.get("payload", {})
        expected = {"task_id": task_id, "station_id": context["station_id"],
                    "condition_id": context["condition_id"]}
        if not isinstance(payload, dict):
            logging.getLogger("core").warning(
                "Workbench result task %s station %s condition %s: invalid payload %r",
                task_id, context["station_id"], context["condition_id"], payload,
            )
            return
        for source_name, source in (("event", event), ("payload", payload)):
            for field, identity in expected.items():
                required = source_name == "payload" and field in ("station_id", "condition_id")
                if (field in source or required) and source.get(field) != identity:
                    logging.getLogger("core").warning(
                        "Workbench result task %s station %s condition %s: %s.%s %r does not match %r",
                        task_id, context["station_id"], context["condition_id"],
                        source_name, field, source.get(field), identity,
                    )
                    return
        return payload

    def _consume_analysis_event(self, event, context, is_current):
        # Drain old PLC tasks without applying their verdicts to an aborted round.
        if context.get("plc") and context["round_id"] != self._plc_round_id:
            return False
        payload = self._authenticated_analysis_payload(event, context)
        if payload is None:
            return False
        if event["event_type"] == "judgement_ready":
            return self._consume_early_judgement(event, context, is_current, payload)
        self._consume_analysis_result(event, context, is_current, payload)
        return True

    def _consume_early_judgement(self, event, context, is_current, payload):
        expected_items = context.get("expected_judgements", [])
        if "early_judgements" in context or not expected_items:
            return False
        items = payload.get("instance_results", ())
        if not isinstance(items, (list, tuple)) or not all(isinstance(item, dict) for item in items):
            logging.getLogger("core").warning("Malformed early judgement for %s", event["task_id"])
            return False
        summary = judgement_summary(items, expected_items)
        if summary["missing_required"] or len(items) != len(expected_items):
            logging.getLogger("core").warning("Incomplete early judgement message for %s", event["task_id"])
            return False
        payload = {**payload, "judgement_summary": summary}
        snapshot = self._result_state.receive_judgement(
            context["round_id"], context["station_id"], context["condition_id"], payload,
        )
        if snapshot is None:
            return False
        context["early_judgements"] = deepcopy(items)
        event["payload"] = payload
        if is_current:
            self._show_analysis_snapshot(context, snapshot)
        return True

    def _consume_analysis_result(self, event, context, is_current, payload):
        task_id = event["task_id"]
        early_evidence = ()
        if "expected_judgements" in context:
            summary, conflict = reconcile_terminal_judgement(
                payload, context["expected_judgements"], context.get("early_judgements"),
            )
            payload = {**payload, "judgement_summary": summary}
            if conflict:
                evidence_fields = ("config_key", "analysis_type", "channel_index",
                                   "execution_status", "judgement_status", "judgement", "error")
                early_evidence, terminal_evidence = (
                    [{key: item.get(key) for key in evidence_fields} for item in items]
                    for items in (context["early_judgements"], payload.get("instance_results", ()))
                )
                logging.getLogger("core").error(
                    "Judgement conflict for task %s: early=%r terminal=%r original_error=%r",
                    task_id, early_evidence, terminal_evidence, payload.get("error"),
                )
                payload["error"] = {"stage": "judgement", "type": "JudgementConflict",
                                    "message": "提前判定与完整结果不一致，请检查分析诊断"}
            event["payload"] = payload
        snapshot = self._result_state.receive(
            context["round_id"], context["station_id"], context["condition_id"], payload,
            selected_scalars=context.get("selected_scalars"),
            configured_instances=context.get("configured_instances"), early_evidence=early_evidence,
        )
        if snapshot is None:
            return
        job = AudioLabelJob(
            task_id, context["wav_path"], audio_label_for_results(payload),
            context.get("result_directory", ""), payload.get("judgement_summary"),
            (context["request_id"], context["station_id"]),
        )
        if context.get("plc"):
            # PLC recordings enter the archive unlabelled. Only a committed round
            # may change that initial label or move its files.
            self._pending_plc_labels.append(job)
        elif self._submit_audio_label is not None:
            self._submit_audio_label(job)
        # Validate PLC results before the last task can advance the daily counter.
        if is_current:
            if self.tcp_result_callback is not None:
                self._publish_completed_tcp_round(context, payload)
            if context['round_id'] == self._current_round_id:
                self._show_analysis_snapshot(context, snapshot)
                # Publish the table immediately. Plot readouts join the same batch as SPL.
                rms = snapshot.vibration_rms.get(context["condition_id"])
                if rms:
                    context["vibration_rms"] = rms
        if self._round_counter is not None:
            self._update_round_counter(
                self._round_counter.analysis_completed, context["round_id"],
                (context["condition_id"], context["station_id"]), datetime.now().date(),
            )
        if snapshot.complete and (self._set_daily_records is not None or self._set_summary_counts is not None):
            today = datetime.now().date()
            if self._set_daily_records is not None:
                self._set_daily_records(self._result_state.records_for(today), today)
            self.refresh_summary_counts(today, force=True)
        if not context.get("plc") and self._wav_state.update_result(*job.record_key, payload):
            self._refresh_live_wav_details(datetime.now().date())

    def _commit_plc_audio_labels(self):
        jobs, self._pending_plc_labels = self._pending_plc_labels, []
        changed = False
        for job in jobs:
            if self._submit_audio_label is not None:
                self._submit_audio_label(job)
            if self._wav_state.update_result(*job.record_key, {"judgement_summary": job.judgement_summary}):
                changed = True
        if changed:
            self._refresh_live_wav_details(datetime.now().date())

    def _publish_completed_tcp_round(self, context, payload):
        if context['round_id'] != self._plc_round_id:
            return
        key = context['station_id'], context['condition_id']
        self._tcp_spl_values[key] = _tcp_spl_value(payload)
        stations = self._result_state.station_snapshots(context['round_id'])
        if self._plc_phase != 'waiting_results' or not all(
                snapshot.complete for _, _, snapshot in stations.values()):
            return
        directions = tuple(context['condition_ids'])
        messages = []
        ordinals = {item[0] for item in stations.values()}
        if (len(directions) != 2 or not 1 <= len(ordinals) <= 4 or ordinals != set(range(1, len(ordinals) + 1))
                or any(tuple(expected) != directions for _, expected, _ in stations.values())):
            error = 'PLC 回传需要一至四个连续工位及两个完整工况'
        else:
            error = ''
            for station_id, (ordinal, _, snapshot) in sorted(stations.items(), key=lambda item: item[1][0]):
                # Map inconclusive directions only for sorting. Missing SPL is JSON null.
                forward = 'OK' if snapshot.forward == 'OK' else 'NG'
                reverse = 'OK' if snapshot.reverse == 'OK' else 'NG'
                messages.append({
                    'type': 'station_result', 'round_id': context['round_id'], 'station': ordinal,
                    'forward': forward, 'reverse': reverse,
                    'result': 'OK' if forward == reverse == 'OK' else 'NG',
                    'forward_spl': self._tcp_spl_values.get((station_id, directions[0])),
                    'reverse_spl': self._tcp_spl_values.get((station_id, directions[1])),
                })
        if error:
            self._end_plc_round(error)
        else:
            self._result_state.commit_round(context['round_id'])
            self._plc_phase = 'idle'
            self._plc_round_id = None
            self._commit_plc_audio_labels()
            reply = {'type': 'plc_results', 'request_id': self._plc_request_id,
                     'round_id': context['round_id'], 'stations': messages}
            # 沿用分拣判定。缺少声压时保留有效方向，通知上位机标记缺项。
            for item in messages:
                if item['forward_spl'] is None or item['reverse_spl'] is None:
                    reply.update(type='plc_error', message=f"工位 {item['station']} 分析失败或结果不完整")
                    break
            self.tcp_result_callback(reply)
        timing = context.get("timing")
        if timing is not None:
            if error:
                timing.mark("tcp_failed", since=timing.round.first_analysis_at)
            else:
                ready = perf_counter()
                timing.round.tcp_at = ready
                timing.mark("tcp_ready", ready, since=timing.round.first_analysis_at)

    def _show_analysis_snapshot(self, context, snapshot):
        self._station_panel.show_condition_result(
            context["station_ordinal"], snapshot.condition_statuses,
            snapshot.result, snapshot.rows, snapshot.tooltips, snapshot.ng_ranges, snapshot.ok_ranges,
        )
        column = self._plot_columns.get(context["station_id"])
        if snapshot.judgement_complete and column is not None:
            self._plot_grid.set_station_result(column, snapshot.result)

    def _submit_saved_recording(self, item: WorkbenchAnalysisInput, round_context: _RecordingRound,
                                timing: QueueTiming | None = None, *, plc: bool = False) -> None:
        """Submit published file paths, never sample buffers or the current configuration."""
        context = item.context
        condition = context.analysis.context.get_condition(context.condition_id)
        if not context.analysis.test_queues[condition.test_queue].analysis_config["display_sequence"]:
            self._plot_presenter.recording_state(context, Status.NOT_CONFIGURED)
            self._analysis_event_received({
                "event_type": "analysis_skipped", "request_id": context.request_id,
                "analysis_version": context.analysis_version, "payload": {"reason": "no_analysis_items"},
            })
            return
        try:
            # The CSV result root is independent of the WAV category.
            directories = {
                (context.request_id, station.station_id): str(
                    analysis_root(station.path))
                for station in item.completion.stations
            }
            payload = build_analysis_payload((item,), result_directories=directories)
            current = context.analysis_version == self._analysis_version
            for task in payload["tasks"]:
                task["display_instances"] = self._plot_presenter.display_instances(
                    task["station_id"], task["condition_id"],
                ) if current else []
            batch = build_analysis_batch(payload)
            issues = check_recorded_analysis_input(item, batch)
            task_metrics = {
                t.task_id: (required_judgements(t.instances), selected_station_scalars(t.instances),
                            tuple((i.config_key, i.analysis_type, i.channel_index) for i in t.instances))
                for t in batch.tasks
            }
        except (WorkbenchAnalysisInputError, AnalysisInputError) as error:
            receipt = {"accepted": False, "precheck_failed": True, "accepted_task_ids": [], "issues": [{
                "task_id": None, "field_path": "$input", "error_type": type(error).__name__,
                "message": str(error),
            }]}
        else:
            submitted_at = perf_counter()
            if timing is not None and not issues:
                timing.mark("analysis_submit", submitted_at)
            receipt = ({"accepted": False, "precheck_failed": True, "accepted_task_ids": [],
                        "issues": [asdict(issue) for issue in issues]}
                       if issues else self._analysis_service.submit_batch(payload))
            if receipt["accepted"]:
                for task in payload["tasks"]:
                    task_id = task["task_id"]
                    expected_judgements, selected_scalars, configured_instances = task_metrics[task_id]
                    _, ordinal, keys = next(station for station in round_context.stations
                                            if station[0] == task["station_id"])
                    self._analysis_tasks[task_id] = {
                        "request_id": context.request_id, "analysis_version": context.analysis_version,
                        "timing": timing, "submitted_at": submitted_at, "plc": plc,
                        "wav_path": task["wav_path"],
                        "expected_judgements": expected_judgements,
                        "selected_scalars": selected_scalars,
                        "configured_instances": configured_instances,
                        "result_directory": task.get("analysis_result_directory", ""),
                        "station_id": task["station_id"], "condition_id": task["condition_id"],
                        "round_id": round_context.round_id,
                        "recorded_at": round_context.recorded_at,
                        "condition_name": condition.condition_name,
                        "source_identity": round_context.source_identity,
                        "condition_ids": round_context.condition_ids,
                        "station_ordinal": ordinal, "metric_keys": keys,
                        "product_code": round_context.product_code,
                    }
                    self._latest_analysis_tasks[task["station_id"], task["condition_id"]] = task_id
                if context.analysis_version == self._analysis_version and payload['tasks']:
                    self._plot_presenter.begin_batch(context.request_id, payload['tasks'])
                self._analysis_service.dispatch_if_idle(task["station_id"] for task in payload["tasks"])
        if not receipt['accepted']:
            self._cancel_rejected_round(round_context)
        if context.analysis_version == self._analysis_version:
            self._plot_presenter.recording_state(
                context, (Status.WAITING_FOR_ANALYSIS if receipt['accepted'] else
                          Status.PRECHECK_FAILED if receipt.get('precheck_failed') else Status.NOT_SUBMITTED),
                '\n'.join(issue['message'] for issue in receipt.get('issues', [])),
            )
        self._analysis_event_received({
            "event_type": "submission_result", "request_id": context.request_id,
            "analysis_version": context.analysis_version, "payload": receipt,
        })

    def begin_analysis_shutdown(self) -> None:
        if self._analysis_closing:
            return
        self._analysis_closing = True
        self._show_ai_error("")
        if self._ai_check is not None:
            self._ai_check.cancel()
            self._ai_check = None
        self._plot_presenter.waveforms.configure()
        if self._record_analysis is not None:
            self._record_analysis.begin_shutdown()
        self._analysis_service.shutdown()

    def _cancel_rejected_round(self, context):
        """A rejected attempt has no verdict and must not wait for a worker event."""
        if (self._plc_phase not in ('idle', 'needs_init')
                and context.round_id == self._plc_round_id):
            self._end_plc_round('分析任务未能提交，本轮已取消')
            return
        if self._full_cycle is not None and self._full_cycle.round_context is not None:
            if self._full_cycle.round_context.round_id == context.round_id:
                self.stop_automatic_execution()
                return
        self._cancel_round_results(context)

    def _cancel_round_results(self, context):
        cancelled = self._result_state.cancel_round(context.round_id)
        if self._round_counter is not None:
            self._update_round_counter(self._round_counter.cancel_round,
                                       context.round_id, datetime.now().date())
        if context.round_id != self._current_round_id:
            return
        self._condition_index = 0
        self._recording_round = None
        self._current_round_id = None
        self._plot_presenter.cancel_round(cancelled)
        result = "测试异常" if context.round_id == self._plc_round_id else "--"
        for station_id, ordinal, _ in context.stations:
            if station_id in cancelled:
                snapshot = cancelled[station_id]
                self._station_panel.show_condition_result(
                    ordinal, snapshot.condition_statuses, result, snapshot.rows,
                )
                column = self._plot_columns.get(station_id)
                if column is not None:
                    self._plot_grid.set_station_result(column, result)

    def bind_recording(self, ports: WorkbenchRecordingPorts) -> None:
        self._recording = ports
        self._refresh_recording_configuration()

    def _refresh_recording_configuration(self):
        if self._recording is None:
            self.refresh_recording_state()
            return
        config = self._applied_config
        key = recording_config_key(config.recording, source_identity=self._applied_source_identity) if config is not None else None
        if key != self._recording_key:
            self._recording_key = key
            self._configuration_revision += 1
            self._condition_index = 0
        self.refresh_recording_state()

    def _apply_configuration(
        self, config: WorkbenchConfiguration | None, projection: WorkbenchUiProjection | None = None,
    ) -> None:
        if self._plc_phase == 'waiting_results':
            self._end_plc_round('配置已变化，请重新初始化')
        self.stop_automatic_execution("配置已变化，整轮测试已停止。")
        source_identity = self._repository.source_identity if config is not None else ""
        if config is None:
            stations, names, cells, bindings, product_name = (), (), (), (), ""
        else:
            if projection is None:
                projection = build_ui_projection(config.ui, config.analysis)
            stations = projection.stations
            names, cells, bindings = projection.column_names, projection.cells, projection.bindings
            product_name = config.recording.context.project_name

        previous = self._saved_config.analysis if self._saved_config is not None else None
        analysis = config.analysis if config is not None else None
        analysis_version = self._analysis_version
        source_changed = ((self._product_selection is not None or self._round_counter is not None)
                          and source_identity != self._applied_source_identity)
        if analysis != previous or source_changed:
            analysis_version = uuid4().hex if analysis is not None else None
            self._latest_analysis_tasks.clear()

        logging.getLogger("core").info("Applying workbench configuration from %s", source_identity)
        self._station_panel.show_workbench_stations(
            stations, condition_names=tuple(c.condition_name for c in analysis.context.conditions)
            if analysis else (),
        )
        self._plot_grid.show_workbench_layout(names, cells)
        # Repeated station columns often describe the same conflict.
        warning = "\n\n".join(dict.fromkeys(
            cell.start_warning for row in cells for cell in row if cell.start_warning
        ))
        if warning != self._plot_warning or source_identity != self._applied_source_identity or (
                analysis and previous and analysis.context != previous.context):
            self._plot_warning_accepted = False
            self._plot_warning = warning
            if warning:
                logging.getLogger("core").warning("工作台绘图配置提示：%s", warning)
        self._plot_columns = {
            station.station_id: column
            for column, station in enumerate(analysis.context.stations if analysis else ())
            if column < len(names)
        }
        self._plot_presenter.configure(projection, invalidate_requests=analysis_version != self._analysis_version)
        if self._product_selection is None:
            self._set_active_product(product_name)
        self._saved_config = config
        self._applied_config = config
        self._applied_source_identity = source_identity
        self._analysis_version = analysis_version
        self._show_ai_error("")
        self.refresh_ai_models()
        self._plot_bindings = bindings
        self._metric_keys = projection.metric_keys if projection is not None else {}
        self._display_revision += 1
        if self._round_counter is not None:
            if self._recording_round is not None:
                pending = self._in_flight.round_context if self._in_flight is not None else None
                day = (pending.round_snapshot.day
                       if pending is not None and pending.round_id not in self._activated_round_ids
                       else datetime.now().date())
                self._update_round_counter(
                    self._round_counter.abandon_round,
                    self._recording_round.round_id, day,
                )
            self._condition_index = 0
            self._configuration_revision += 1
        self._recording_round = None
        self._current_round_id = None
        self._publish_product_selection()

    def _device_sample_rate(self):
        snapshot = self._recording.device.snapshot if self._recording else None
        return snapshot.sample_rate if snapshot else None

    def refresh_ai_models(self):
        self._ai_warmup_failed = False
        if self._ai_check is not None:
            self._ai_check.cancel()
        self._ai_check = None
        self._ai_issue = ""
        self._ai_stamps = {}
        self._ai_models = {}
        self._ai_uses_device_rate = False
        analysis = self.get_analysis_config()
        items = tuple(ai_items(analysis)) if analysis else ()
        if not items or self._analysis_closing:
            return
        self._ai_uses_device_rate = any(
            "sample_rate" not in self._applied_config.recording.parameters_for(condition.condition_id)
            for condition, _, _ in items
        )
        self._ai_device_rate = self._device_sample_rate() if self._ai_uses_device_rate else None
        if self._ai_uses_device_rate and self._ai_device_rate is None:
            self._ai_issue = "AI 分析等待录制设备提供采样率。"
            return
        self._ai_issue = "正在检查 AI 模型和输入通道…"
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ai-preflight")
        self._ai_check = executor.submit(
            check_configuration, self._applied_config, device_rate=self._ai_device_rate,
        )
        executor.shutdown(wait=False)

    def _poll_ai_check(self):
        if self._analysis_closing:
            return False
        previous = self._ai_issue
        if self._ai_uses_device_rate and self._ai_device_rate != self._device_sample_rate():
            self.refresh_ai_models()
        rechecked = False
        if self._ai_check is not None and self._ai_check.done():
            future, self._ai_check = self._ai_check, None
            try:
                self._applied_config, self._ai_stamps, self._ai_models = future.result()
            except Exception as error:
                # The host must fail closed if a background registry check fails.
                self._ai_issue = f"AI 分析检查未通过：{error}"
                self._show_ai_error(str(error) or "请检查 AI 模型及输入通道配置。")
                logging.getLogger("core").warning("%s", self._ai_issue)
            else:
                self._show_ai_error("")
                rechecked = True
        if self._ai_models and self._analysis_active:
            issues = []
            failed = False
            for station in self._applied_config.analysis.context.stations:
                models = self._ai_models.get(station.station_id)
                if models:
                    status = self._analysis_service.prepare_models(
                        station.station_id, models, retry_failed=rechecked,
                    )
                    if status.issue:
                        issues.append(f"{station.station_name}：{status.issue}")
                    failed |= status.failed
            self._ai_issue = "\n".join(issues)
            if failed != self._ai_warmup_failed:
                self._ai_warmup_failed = failed
                self._show_ai_error("AI 模型预热失败，请检查模型和录音参数。" if failed else "")
        return previous != self._ai_issue

    def _recording_admission(self, *, for_display=False):
        # PLC acknowledgements must retain their original messages in either UI language.
        def admission_text(source):
            return tr(source) if for_display else source

        ports = self._recording
        if ports.is_closing():
            return None, admission_text("应用正在退出。")
        if self._confirming_start_warning:
            return None, admission_text("正在确认测试设置。")
        attempt = self._in_flight
        if attempt is not None:
            if attempt.archiving:
                return (None, admission_text('正在将工况「{value0}」的音频入库。').format(value0=attempt.condition_name))
            return (None, admission_text('正在录制或保存工况「{value0}」的音频。').format(value0=attempt.condition_name))
        if not self._configuration_valid:
            return (None, admission_text('工作台配置不可用，请检查产品和测试队列配置。'))
        config = self._applied_config
        if config is None:
            return (None, admission_text('没有活动产品，请先在产品测试配置中选择产品。'))
        if not config.recording.context.conditions:
            return None, admission_text("当前产品没有工况，请先配置录制工况。")
        if self._ai_issue:
            return None, self._ai_issue
        condition = config.recording.context.conditions[self._condition_index]
        if (self._analysis_service is not None
                and config.analysis.test_queues[condition.test_queue].analysis_config['display_sequence']):
            states = self._analysis_service.station_states
            waiting = [station.station_name
                       for station in config.analysis.stations_for(condition.condition_id)
                       if states.get(station.station_id, {}).get('state') not in {'ready', 'busy'}]
            if waiting:
                return (None, admission_text('分析进程尚未就绪：') + '、'.join(waiting))
        device = ports.device
        if not device.login_ready:
            return (None, admission_text('登录后可以开始录制。'))
        snapshot = device.snapshot
        if snapshot is None:
            return None, device.detail or admission_text("录制设备不可用，请检查硬件设置。")
        if self._capture_wait_reason():
            return None, admission_text("录制资源正在使用或回收，请等待后重试。")
        return snapshot, admission_text("开始录制工况「{name}」").format(name=condition.condition_name)

    def refresh_recording_state(self) -> None:
        run = self._full_cycle
        if run is not None and (not self._recording.device.login_ready
                                or self._recording.device.snapshot is not run.device_snapshot):
            self._stop_for_device_change()
        self.refresh_product_selection_state()
        round_ready = self._refresh_round_counter()
        if self._recording is not None:
            snapshot, detail = self._recording_admission(for_display=True)
            if not round_ready:
                snapshot, detail = None, self._round_error
            if self._plc_initializing:
                snapshot, detail = None, tr("PLC 控制中，手动启动已禁用。")
            elif self._plc_config is not None:
                snapshot = None
                detail = tr("PLC 控制中，手动启动已禁用。")
                if self.plc_requires_initialization():
                    detail = tr("PLC 控制中，请重新初始化。")
                elif self._plc_config.recording.context.execution.mode == 'full_cycle':
                    detail = tr("PLC 控制中，按逐工况执行，产品的自动整轮配置不变。")
            elif self._tcp_service_running:
                snapshot, detail = None, tr("TCP 服务运行中，请先停止服务再手动录音。")
            elif self._full_cycle is not None:
                snapshot = None
                detail = (tr("整轮测试：等待下一工况。") if self._full_cycle.next_at is not None
                          else tr("整轮测试执行及收尾中。"))
            elif self._recording_requests:
                snapshot = None
            self._recording.set_button_state(snapshot is not None, detail, self.recording_busy)

    def _confirm_plot_start(self):
        confirm = self._recording.confirm_plot_warning
        if not self._plot_warning or self._plot_warning_accepted or confirm is None:
            return True
        snapshot, _ = self._recording_admission()
        if snapshot is None or not self._confirm_start_warning(confirm, self._plot_warning, snapshot):
            return False
        self._plot_warning_accepted = True
        return True

    def _confirm_vibration_start(self):
        ports = self._recording
        snapshot = ports.device.snapshot
        if (ports.confirm_vibration_warning is None or snapshot is None
                or snapshot.device.get("backend") != VE_BACKEND or self._recording_admission()[0] is None):
            return True
        context = self._applied_config.recording.context
        conditions = context.conditions
        if context.execution.mode != "full_cycle":
            conditions = (conditions[self._condition_index],)
        participating = {sid for condition in conditions for sid in condition.applicable_station_ids}
        device = snapshot.device.to_dict()
        reference = recording_device_ref(device)
        groups = []
        for station in context.stations:
            if station.station_id not in participating:
                continue
            inputs = [channel.hardware_channel.physical_channel_index for channel in station.channels
                      if channel.signal_type == "acceleration" and channel.hardware_channel.device_ref == reference
                      and channel.hardware_channel.physical_channel_index in snapshot.channels]
            if inputs:
                groups.append((station.station_name, inputs))
        if not groups:
            return True
        try:
            settings = ports.ve_calibration_store.vibration_sensitivities(device)
        except (ValueError, OverflowError, OSError):
            ports.notify_error(tr("无法读取振动灵敏度，请检查校准设置。"))
            return False
        rows = []
        for name, inputs in groups:
            missing = [f"AIN{index + 1}" for index in inputs if index not in settings]
            if missing:
                rows.append(f"{name}   {', '.join(missing)}")
        if not rows:
            return True
        return self._confirm_start_warning(ports.confirm_vibration_warning, "\n".join(rows), snapshot)

    def _confirm_start_warning(self, confirm, message, snapshot):
        revision = self._display_revision
        self._confirming_start_warning = True
        try:
            self.refresh_recording_state()
            accepted = confirm(message)
        finally:
            self._confirming_start_warning = False
            self.refresh_recording_state()
        # A modal dialog processes Qt events, including configuration and device changes.
        return (accepted and revision == self._display_revision and self._recording.device.snapshot is snapshot
                and self._recording.device.login_ready and not self._recording.is_closing()
                and not self._manual_start_locked)

    def start_recording(self) -> None:
        """Handle operator starts, including preflight warnings and timed full cycle."""
        if (self._recording is None or self.recording_busy or self._confirming_start_warning
                or self._manual_start_locked):
            return
        self._poll_ai_check()
        if not self._confirm_plot_start() or not self._confirm_vibration_start():
            return
        play_at = perf_counter()
        config = self._applied_config
        if config is not None and config.recording.context.execution.mode == "full_cycle":
            if self._schedule_execution is None:
                self._recording.notify_error("整轮测试定时器尚未就绪。")
                return
            snapshot, detail = self._recording_admission(for_display=True)
            if snapshot is None:
                self._recording.set_button_state(False, detail, False)
                return
            self._condition_index = 0
            self._full_cycle = _FullCycle(config, self._recording.read_wav_identity(), snapshot, play_at)
        self._start_current_condition(play_at=play_at)

    def plc_station_count(self):
        return len(self._applied_config.analysis.context.stations) if self._applied_config else 0

    def _plc_configuration_error(self):
        config = self._applied_config
        if (config is None or len(config.recording.context.conditions) != 2
                or not 1 <= self.plc_station_count() <= 4):
            return 'PLC 模式需要一至四个工位和两个工况（正转、反转）'
        queues = config.analysis.describe()["test_queues"]
        for condition in config.analysis.context.conditions:
            stations = config.analysis.stations_for(condition.condition_id)
            if len(stations) != self.plc_station_count():
                return '每个 PLC 工位都需要参与正转和反转'
            queue = queues[condition.test_queue]["analysis_config"]
            # The shared queue must fit even the station with the fewest WAV columns.
            channel_count = min(len(station.channels) for station in stations)
            try:
                items = list(configured_analysis_items(
                    queue, condition.test_queue, None, channel_count=channel_count,
                ))
            except AnalysisInputError as exc:
                return f'工况「{condition.condition_name}」分析配置无效：{exc}'
            if sum(len(channels) for _, kind, channels, _ in items if kind == "SPL") != 1:
                return f'工况「{condition.condition_name}」需要一个单通道 SPL 分析项'
            required = [(key, kind, item) for key, kind, _, item in items if judgement_enabled(kind, item)]
            if not required:
                return f'工况「{condition.condition_name}」需要启用判定'
            for key, kind, item in required:
                if kind == "AI":
                    # The model supplies the decision rule. Admission waits for its preflight.
                    continue
                try:
                    validate_workbench_limits(kind, item)
                except (ValueError, TypeError, OverflowError) as exc:
                    return f"工况「{condition.condition_name}」的「{key}」阈值无效：{exc}"
        return ''

    def _prepare_recording_plan(self, config, condition, snapshot, request_id, recorded_at, identity,
                                *, analysis_version, station_barcodes=(), timed, check_pair):
        """Validate both PLC directions without reserving hardware or creating audio files."""
        product_model, sample_number, serial_number = identity

        def prepare(target, rid):
            request = build_recording_request(
                config.recording, target.condition_id, snapshot, rid,
                recorded_at=recorded_at, product_model=product_model, sample_number=sample_number,
                serial_number=serial_number, station_barcodes=station_barcodes,
                report_capture_timing=timed,
                preview_time_mode=config.ui.preview_time_modes.get(target.test_queue),
                ve_calibration_store=self._recording.ve_calibration_store,
            )
            context = make_analysis_recording_context(config.analysis, analysis_version, request)
            if check_pair:
                try:
                    issues = check_planned_analysis_input(context, request)
                except AnalysisInputError as exc:
                    raise WorkbenchAnalysisInputError(f"工况「{target.condition_name}」：{exc}") from exc
                if issues:
                    raise WorkbenchAnalysisInputError(f"工况「{target.condition_name}」：{issues[0].message}")
            return request, context

        request, context = prepare(condition, request_id)
        if check_pair:
            reverse, _ = prepare(config.recording.context.conditions[1], uuid4().hex)
            if _plc_calibration(reverse) != _plc_calibration(request):
                raise WorkbenchAnalysisInputError("正反转校准参数不一致，请检查校准设置")
            self._check_plc_wav_space(request, reverse)
        return request, context

    @staticmethod
    def _check_plc_wav_space(forward, reverse):
        # Budget the PCM24 header, even-byte padding and LIST/INFO/ICMT calibration chunk.
        required = 0
        for request in (forward, reverse):
            frames = request.target_samples - request.trim_samples
            for station in request.station_group.stations:
                pcm_bytes = frames * len(station.channels) * 3
                required += 44 + pcm_bytes + pcm_bytes % 2
                if station.calibration_metadata is not None:
                    required += 20 + MAX_CALIBRATION_COMMENT_SIZE
        folder = Path(forward.station_group.final_path)
        try:
            while not folder.exists() and folder != folder.parent:
                folder = folder.parent
            if not folder.is_dir():
                raise WorkbenchRecordingRequestError("录音保存路径不可用，请检查保存目录")
            free = shutil.disk_usage(folder).free
        except OSError as exc:
            raise WorkbenchRecordingRequestError("无法检查录音目录的可用空间，请检查保存路径") from exc
        if free < required:
            raise WorkbenchRecordingRequestError("磁盘空间不足，无法为正反转录音和校准信息预留空间")

    def plc_initialize(self):
        if self._recording is None:
            return False, '录制服务尚未就绪'
        if self._analysis_service is None or self._analysis_closing:
            return False, '分析服务尚未就绪'
        if self.recording_busy or self.has_unfinished_round or any(
                task['round_id'] == self._current_round_id for task in self._analysis_tasks.values()):
            return False, '测试或收尾尚未完成'
        self._poll_ai_check()
        error = self._plc_configuration_error()
        if error:
            return False, error
        snapshot, detail = self._recording_admission()
        if snapshot is None:
            return False, detail
        if not self._refresh_round_counter():
            return False, self._round_error
        model, number, _ = self._recording.read_wav_identity()
        if self._round_counter is not None:
            number = str(self._round_counter.current_snapshot.number)
        config = self._applied_config
        try:
            self._prepare_recording_plan(
                config, config.recording.context.conditions[0], snapshot, uuid4().hex,
                datetime.now(), (model, number, ""), analysis_version=self._analysis_version,
                timed=True, check_pair=True,
            )
        except (WorkbenchRecordingRequestError, WorkbenchAnalysisInputError) as exc:
            return False, str(exc)

        self._plc_config = config
        self._plc_phase, self._plc_request_id, self._plc_round_id = 'idle', None, None
        self._reset_round_display()
        self._recording.clear_displayed_sn()
        self.refresh_recording_state()
        if self._plc_config.recording.context.execution.mode == 'full_cycle':
            return True, '产品配置为自动整轮，PLC 控制期间按逐工况执行，原配置不变。'
        return True, ''

    def _reset_round_display(self) -> None:
        self._condition_index = 0
        self._recording_round = None
        self._current_round_id = None
        self._tcp_spl_values.clear()
        self._plot_presenter.reset_display()
        config = self._applied_config
        if config is not None:
            self._reset_station_display(self._round_stations(config), len(config.analysis.context.conditions))

    def plc_requires_initialization(self):
        return (self._plc_config is None or self._plc_config is not self._applied_config
                or self._plc_phase == 'needs_init')

    def plc_start(self, direction, request_id):
        play_at = perf_counter()
        if direction not in ('forward', 'reverse') or not isinstance(request_id, str) or not request_id:
            return False, '无效指令'
        if self.plc_requires_initialization():
            return False, '请先初始化 PLC'
        if direction == 'reverse':
            if (request_id == self._plc_request_id
                    and self._plc_phase in ('reverse_pending', 'reverse_running', 'waiting_results')):
                # Only the first reverse command gets a reply, even across device release.
                return None, ''
            if self._plc_phase != 'waiting_reverse' or request_id != self._plc_request_id:
                return False, '阶段或轮次不匹配'
            device = self._recording.device
            if not device.login_ready or device.snapshot is not self._full_cycle.device_snapshot:
                detail = '录制设备或登录状态变化，请恢复后重新发送正转指令'
                self._end_plc_round(start_error=detail)
                return False, detail
            if self._capture_wait_reason():
                # Freeze the wait origin once. Duplicate reverse commands return above.
                self._plc_phase = 'reverse_pending'
                self._pending_reverse_ack = True
                self._full_cycle.play_at = play_at
                self._full_cycle.next_at = self._execution_clock()
                self._schedule_next_condition()
                return None, ''
            self._plc_phase = 'reverse_running'
        else:
            if self._plc_phase != 'idle' or self.recording_busy:
                return False, '当前轮次或录制收尾尚未结束'
            snapshot, detail = self._recording_admission()
            if snapshot is None:
                return False, detail
            self._full_cycle = _FullCycle(self._plc_config, self._recording.read_wav_identity(), snapshot, play_at)
            self._plc_request_id = request_id
            self._plc_phase = 'forward_running'
        reason = self._start_current_condition(play_at=play_at)
        if reason:
            return False, reason
        if self._plc_phase == 'idle' or self._plc_config is None:
            return False, '录制请求未被接收，本轮已终止'
        return True, ''

    def _reply_to_pending_reverse(self, ok, message):
        if self._pending_reverse_ack:
            self._pending_reverse_ack = False
            if self.tcp_result_callback:
                self.tcp_result_callback({'type': 'plc_ack', 'command': 'start_reverse',
                                          'request_id': self._plc_request_id, 'success': ok,
                                          'message': message})

    def _end_plc_round(self, error='', *, start_error='', finish_recording=False, require_init=False):
        # Losing a round does not relinquish control of the initialized connection.
        self._plc_phase = 'needs_init' if require_init else 'idle'
        if self._full_cycle is not None:
            self._stop_cycle(self._full_cycle, finish_recording)
        elif self._recording_round is not None and self._recording_round.round_id == self._plc_round_id:
            self._cancel_rejected_round(self._recording_round)
        self._condition_index = 0
        self._plc_round_id = None
        self._pending_plc_labels.clear()
        # Start refusals use only the command ACK. A fault in an already accepted
        # recording still needs its own alarm even if reverse is waiting.
        self._reply_to_pending_reverse(False, start_error or error or '测试已中止')
        if error and self.tcp_result_callback:
            self.tcp_result_callback({'type': 'plc_error', 'request_id': self._plc_request_id,
                                      'message': error})
        self._plc_request_id = None
        self.refresh_recording_state()

    def set_plc_initializing(self, initializing: bool) -> None:
        """Keep manual starts locked while the TCP service waits for the previous recording."""
        self._plc_initializing = initializing
        self.refresh_recording_state()

    @property
    def plc_finishing(self):
        """重新初始化时等待上一轮录音释放资源。"""
        return (self._recording is not None and
                (bool(self._recording_requests) or not self._recording.bridge.service.can_start_recording))

    def clear_plc_round(self):
        """断开或重新初始化时取消本轮，丢弃旧配置。"""
        if self._plc_phase == 'reverse_pending':
            self._log_reverse_wait(self._full_cycle, self._capture_wait_reason())
        if self._plc_phase not in ('idle', 'needs_init'):
            self._end_plc_round()
        self._plc_config = None
        self._plc_phase, self._plc_request_id, self._plc_round_id = 'idle', None, None
        self.refresh_recording_state()

    def _reject_start_check(self, detail):
        if self._plc_config is not None:
            self._end_plc_round(start_error=detail)
        else:
            self.stop_automatic_execution(detail)
        self._recording.set_button_state(False, detail, self._in_flight is not None)
        return detail

    def _start_current_condition(self, *, play_at, target_started_at=None) -> str | None:
        """Submit one frozen condition and return the reason for any start refusal."""
        recorded_at = datetime.now()
        ports = self._recording
        if ports is None:
            return "录制服务尚未就绪"
        if not self._refresh_round_counter(recorded_at.date()):
            return self._reject_start_check(self._round_error)
        snapshot, detail = self._recording_admission()
        if snapshot is None:
            return self._reject_start_check(detail)
        if self._ai_stamps:
            from base.ai.workbench_inference import package_signature
            try:
                changed = any(package_signature(path) != stamp for path, stamp in self._ai_stamps.items())
            except (OSError, ValueError):
                changed = True
            if changed:
                self.refresh_ai_models()
                return self._reject_start_check("AI 模型文件已变化，请等待重新检查。")
        run = self._full_cycle
        config = run.config if run is not None else self._applied_config
        analysis_version = self._analysis_version
        condition = config.recording.context.conditions[self._condition_index]
        product_model, sample_number, serial_number = run.identity if run is not None else ports.read_wav_identity()
        round_context = self._recording_round
        if self._condition_index == 0 or round_context is None:
            round_snapshot = None
            expected_keys = frozenset(
                (c.condition_id, station.station_id)
                for c in config.analysis.context.conditions
                if config.analysis.test_queues[c.test_queue].analysis_config["display_sequence"]
                for station in config.analysis.stations_for(c.condition_id)
            )
            if self._round_counter is not None:
                if not self._update_round_counter(self._round_counter.prepare_new_round, recorded_at.date()):
                    return self._reject_start_check(self._round_error)
                round_snapshot = self._round_counter.current_snapshot
                sample_number = str(round_snapshot.number)
            round_context = _RecordingRound(
                uuid4().hex, analysis_version, self._applied_source_identity, self._display_revision,
                recorded_at, tuple(c.condition_id for c in config.recording.context.conditions),
                self._round_stations(config),
                sample_number,
                round_snapshot, expected_keys,
                tuple((station.station_id, code) for station, code in zip(
                    config.analysis.context.stations, ports.read_station_sn_codes() or ())),
                timing=RoundTiming(play_at),
            )
        elif self._round_counter is not None:
            sample_number = str(round_context.round_snapshot.number)
        request_id = uuid4().hex
        timing = QueueTiming(round_context.timing, round_context.round_id, request_id,
                             condition.test_queue, condition.condition_name, play_at)
        attempt = _InFlightRecording(
            request_id, self._configuration_revision, condition.condition_name,
            config.recording.context.project_name, recorded_at.date(), recorded_at, round_context,
            timing=timing, starts_round=self._condition_index == 0, plc=self._plc_config is not None,
            condition_index=self._condition_index,
            execution_token=run.token if run is not None else None,
            target_started_at=target_started_at,
        )
        self._in_flight = attempt
        self._recording_requests[attempt.request_id] = attempt
        if run is not None:
            run.pending.add(attempt.request_id)
        self.refresh_recording_state()

        try:
            request, analysis_context = self._prepare_recording_plan(
                config, condition, snapshot, attempt.request_id, recorded_at,
                (product_model, sample_number, "" if attempt.plc else serial_number),
                analysis_version=analysis_version, station_barcodes=round_context.station_barcodes,
                timed=run is not None,
                check_pair=attempt.plc and attempt.starts_round,
            )
            if attempt.plc and attempt.starts_round:
                run.calibration = _plc_calibration(request)
            elif attempt.plc and _plc_calibration(request) != run.calibration:
                return self._reject_recording(attempt, '本轮校准参数已变化，请重新初始化 PLC', require_init=True)
        except WorkbenchRecordingRequestError as exc:
            return self._reject_recording(attempt, exc)
        except WorkbenchAnalysisInputError as exc:
            return self._reject_recording(attempt, str(exc))

        attempt = replace(attempt, analysis_context=analysis_context)
        self._in_flight = attempt
        self._recording_requests[attempt.request_id] = attempt

        # The worker can retire while calibration is read. Require the same
        # prepared device immediately before entering service admission.
        if ports.is_closing() or not ports.device.login_ready or ports.device.snapshot is not snapshot:
            return self._reject_recording(
                attempt, f"工况「{condition.condition_name}」的录制设备或登录状态已变化，请就绪后重试。",
            )
        try:
            timing.mark("recording_submit")
            ports.bridge.start(request, RecordingCallbacks(
                started=self._recording_started,
                workbench_completed=self._recording_completed,
                failed=self._recording_failed,
                cancelled=self._recording_cancelled,
                released=self._recording_released,
                release_failed=lambda session, detail: self._recording_release_failed(attempt, session, detail),
                capture_timing=self._recording_capture_timing,
                capture_available=self._recording_capture_available,
            ))
        except (RuntimeError, ValueError, OSError) as exc:
            if self._recording_requests.get(attempt.request_id) is not attempt:
                # A synchronous terminal callback already completed this request.
                # Consumer failures must not become recording admission errors.
                raise
            return self._reject_recording(attempt, f"工况「{condition.condition_name}」未能开始录制：{exc}")
        else:
            self._activate_recording_round(attempt)

    def _activate_recording_round(self, attempt):
        """Activate only admitted requests, once, before any terminal consumer runs."""
        context = attempt.round_context
        if self._full_cycle is not None and attempt.execution_token == self._full_cycle.token:
            self._full_cycle.round_context = context
            if self._plc_config is not None:
                self._plc_round_id = context.round_id
        if context.round_id in self._activated_round_ids:
            return
        self._activated_round_ids.add(context.round_id)
        if self._round_counter is not None:
            self._round_counter.open_round(
                context.round_id, context.round_snapshot, context.expected_analysis_keys,
            )
        self._result_state.open_round(
            context.round_id, analysis_version=context.analysis_version,
            source_identity=context.source_identity, recorded_at=context.recorded_at,
            condition_ids=context.condition_ids, stations=context.stations,
            product_code=context.product_code,
            expected_analysis_keys=context.expected_analysis_keys,
            defer_records=attempt.plc,
        )
        if context.display_revision != self._display_revision:
            if self._round_counter is not None:
                self._update_round_counter(
                    self._round_counter.abandon_round, context.round_id, datetime.now().date(),
                )
            return
        self._recording_round = context
        self._current_round_id = context.round_id
        self._tcp_spl_values = {}
        self._reset_station_display(context.stations, len(context.condition_ids))

    def _round_stations(self, config):
        return tuple((station.station_id, ordinal, self._metric_keys[station.station_id])
                     for ordinal, station in enumerate(config.analysis.context.stations, 1))

    def _reset_station_display(self, stations, condition_count):
        self._plot_grid.clear_station_results()
        empty = ("--",) * condition_count
        for _, ordinal, keys in stations:
            self._station_panel.show_condition_result(
                ordinal, empty, "--", [[key, *empty] for key in keys],
            )

    def _can_update_recording_plot(self, attempt: _InFlightRecording) -> bool:
        # Cancelled PLC requests remain until cleanup, even if Qt delivers started late.
        run = self._full_cycle
        return not attempt.plc or (run is not None and attempt.execution_token == run.token)

    def _recording_started(self, session):
        attempt = self._recording_requests.get(session.request.request_id)
        if (attempt is None or attempt.request_id != session.request.request_id
                or attempt.request_id in self._recording_started_ids
                or not self._can_update_recording_plot(attempt)
                or attempt.analysis_context is None
                or attempt.analysis_context.analysis_version != self._analysis_version):
            return
        self._recording_started_ids.add(attempt.request_id)
        self._plot_presenter.recording_started(attempt.analysis_context, starts_round=attempt.starts_round)

    def _reject_recording(self, attempt, detail, *, require_init=False):
        if self._in_flight is attempt:
            self._in_flight = None
            self._recording_requests.pop(attempt.request_id, None)
            self._recording_started_ids.discard(attempt.request_id)
            if attempt.plc:
                self._end_plc_round(start_error=str(detail), require_init=require_init)
            else:
                self.stop_automatic_execution()
            self.refresh_recording_state()
            self._report_recording_error(attempt, detail)
        return str(detail)

    def _report_recording_error(self, attempt, detail):
        logging.getLogger("core").warning("Workbench recording %s: %s", attempt.request_id, detail)
        if attempt.plc or self._recording.is_closing() or (
            attempt.execution_token is not None and not isinstance(detail, WorkbenchRecordingRequestError)
        ):
            message = detail.user_message if isinstance(detail, WorkbenchRecordingRequestError) else detail
            self._recording.notify_cleanup_error(message)
        else:
            self._recording.notify_error(detail)

    def _matching_recording_terminal(self, session, result):
        attempt = self._recording_requests.get(session.request.request_id)
        if attempt is None or attempt.archiving or attempt.request_id != session.request.request_id:
            return None
        if attempt.request_id != result.request_id:
            return None
        return attempt

    def _take_recording_terminal(self, session, result):
        attempt = self._matching_recording_terminal(session, result)
        if attempt is not None:
            self._recording_requests.pop(attempt.request_id, None)
            self._recording_started_ids.discard(attempt.request_id)
            if self._in_flight is not None and self._in_flight.request_id == attempt.request_id:
                self._in_flight = None
            self._activate_recording_round(attempt)
            if self._full_cycle is not None and attempt.execution_token == self._full_cycle.token:
                detail = getattr(result, 'message', '录制已取消') if self._plc_config is not None else ''
                self.stop_automatic_execution(detail)
            if self._round_counter is not None and attempt.starts_round:
                # A failed first condition has no saved WAV identity to continue.
                # A later condition retries the existing, partially saved round.
                self._update_round_counter(
                    self._round_counter.abandon_round,
                    attempt.round_context.round_id, datetime.now().date(),
                )
        return attempt

    def _recording_completed(self, session, result):
        attempt = self._matching_recording_terminal(session, result)
        if attempt is None:
            return
        published_at = perf_counter()
        if result.capture_interval is not None:
            first, last = result.capture_interval
            attempt.timing.mark("first_input", first, since=attempt.timing.play_at)
            attempt.timing.mark("last_input", last, since=first)
            attempt.timing.mark("wav_ready", published_at, since=last)
        # Completion also establishes ownership if no started notification was delivered.
        if self._can_update_recording_plot(attempt):
            self._recording_started(session)
            self._plot_presenter.recording_state(attempt.analysis_context, '保存中')
        archiving = replace(attempt, archiving=True, wav_ready_at=published_at)
        self._recording_requests[attempt.request_id] = archiving
        if self._in_flight is not None and self._in_flight.request_id == attempt.request_id:
            self._in_flight = archiving if attempt.execution_token is None else None
        self._activate_recording_round(attempt)
        run = self._full_cycle
        if run is not None and attempt.execution_token == run.token and attempt.request_id not in run.timings:
            self.stop_automatic_execution("未收到本工况采集完成时间，已停止自动续接；录音仍保存。")
        self.refresh_recording_state()
        station_numbers = {station_id: ordinal
                           for station_id, ordinal, _ in attempt.round_context.stations}
        if self._wav_state.register_recording(
            attempt.request_id, attempt.recorded_at, attempt.condition_name,
            tuple((station.station_id, station_numbers[station.station_id], station.path)
                  for station in result.stations),
            analysis_references={station.station_id: RecordAnalysisReference(
                result.request_id, station.station_id, result.condition_id, station.path, station.channels,
            ) for station in result.stations},
        ):
            self._refresh_live_wav_details(datetime.now().date())
        if attempt.configuration_revision == self._configuration_revision:
            self._plot_presenter.waveforms.submit(result, attempt.timing)
        paths = tuple(Path(station.path) for station in result.stations)
        self._registering_wavs.update(paths)

        def finish_registration(request_id, error):
            try:
                self._recording_archived(request_id, result, error)
            finally:
                self._registering_wavs.difference_update(paths)

        try:
            result = replace(result, station_barcodes=attempt.round_context.station_barcodes)
            self._recording.submit_archive(
                result, attempt.product_name, attempt.recorded_on, finish_registration,
            )
        except Exception as error:
            if self._recording_requests.get(attempt.request_id) is not archiving:
                # A synchronous callback already finished archival. Preserve consumer errors.
                raise
            logging.getLogger("core").exception("Could not submit workbench archive %s", result.request_id)
            finish_registration(result.request_id, error)

    def _recording_archived(self, request_id, result, error):
        attempt = self._recording_requests.get(request_id)
        if attempt is None or not attempt.archiving or attempt.request_id != request_id:
            return
        attempt.timing.mark("archive_failed" if error is not None else "archive_done", since=attempt.wav_ready_at)
        self._recording_requests.pop(request_id)
        self._recording_started_ids.discard(request_id)
        if self._in_flight is not None and self._in_flight.request_id == request_id:
            self._in_flight = None
        if attempt.execution_token is None and attempt.configuration_revision == self._configuration_revision:
            self._condition_index = (self._condition_index + 1) % len(self._applied_config.recording.context.conditions)
            if self._condition_index == 0 and self._round_counter is not None:
                self._update_round_counter(
                    self._round_counter.recordings_completed,
                    attempt.round_context.round_id, datetime.now().date(),
                )
        self.refresh_recording_state()
        if error is not None:
            logging.getLogger("core").warning(
                "Workbench archive %s failed for %s: %s", request_id,
                [station.path for station in result.stations], error,
            )
            reason = " ".join(str(error).split())[:160] or type(error).__name__
            self._recording.notify_archive_error(
                f"工况「{attempt.condition_name}」音频已保存，入库失败：{reason}"
            )
        if attempt.plc and attempt.round_context.round_id != self._plc_round_id:
            return
        item = WorkbenchAnalysisInput(attempt.analysis_context, result)
        if self._analysis_service is not None and not self._analysis_closing:
            # Submit before outward completion callbacks can start another round.
            self._submit_saved_recording(item, attempt.round_context, attempt.timing, plc=attempt.plc)
        run = self._full_cycle
        if run is not None and attempt.execution_token == run.token:
            run.pending.discard(request_id)
            run.archived.add(attempt.analysis_context.condition_id)
            if run.capture_done and not run.pending and len(run.archived) == len(run.config.recording.context.conditions):
                self._full_cycle = None
                if self._cancel_execution_timer:
                    self._cancel_execution_timer()
                self._condition_index = 0
                if self._round_counter is not None:
                    self._update_round_counter(self._round_counter.recordings_completed,
                                               attempt.round_context.round_id, datetime.now().date())
            else:
                self._schedule_next_condition()
        self.refresh_recording_state()
        self._recording.completed(result)
        if self._analysis_input_ready is not None and not self._recording.is_closing():
            self._analysis_input_ready(item)

    def _recording_failed(self, session, failure):
        attempt = self._take_recording_terminal(session, failure)
        if attempt is not None:
            self._plot_presenter.recording_state(attempt.analysis_context, Status.CAPTURE_FAILED, failure.message)
            self.refresh_recording_state()
            self._report_recording_error(
                attempt, tr("工况「{name}」录制失败（{stage}）：{detail}").format(
                    name=attempt.condition_name, stage=failure.stage, detail=failure.message),
            )

    def _recording_cancelled(self, session, cancellation):
        attempt = self._take_recording_terminal(session, cancellation)
        if attempt is not None:
            self._plot_presenter.recording_state(attempt.analysis_context, Status.CANCELLED)
            self.refresh_recording_state()

    def _recording_release_failed(self, attempt, session, detail):
        if attempt.request_id != session.request.request_id:
            return
        self.refresh_recording_state()
        message = tr("工况「{name}」录制暂存文件清理失败：{detail}").format(name=attempt.condition_name, detail=detail)
        logging.getLogger("core").warning("Workbench recording %s: %s", attempt.request_id, message)
        if not self._recording.is_closing():
            self._recording.notify_cleanup_error(message)

    def _recording_released(self, _session):
        self.refresh_recording_state()

    def get_plot_bindings(self, row: int, column: int) -> _PlotBindings:
        """Return the condition bindings at a zero-based plot position."""
        if 0 <= row < len(self._plot_bindings):
            bindings = self._plot_bindings[row]
            if 0 <= column < len(bindings):
                return bindings[column]
        return None, None

    def get_condition_config(self, condition_id: str) -> WorkbenchCondition | None:
        """Return the saved runtime configuration for a condition."""
        if self._applied_config is None:
            return None
        return self._applied_config.recording.context.get_condition(condition_id)

    def get_station_channels(self, station_id: str) -> tuple[WorkbenchChannel, ...] | None:
        """Return the ordered, shared channel mapping for a station."""
        if self._applied_config is None:
            return None
        station = self._applied_config.recording.context.get_station(station_id)
        return station.channels if station is not None else None

    def get_recording_config(self):
        return self._applied_config.recording if self._applied_config is not None else None

    def test_input_ranges(self, device):
        """Return only unambiguous physical input ranges from the active product."""
        from consts.vkinging_consts import VE_RANGE_LIMITS

        config = self.get_recording_config()
        reference = recording_device_ref(device)
        if not reference or not self._configuration_valid or config is None:
            return {}
        ranges = {}
        for station in config.context.stations:
            for channel in station.channels:
                hardware = channel.hardware_channel
                if hardware.device_ref == reference:
                    ranges.setdefault(hardware.physical_channel_index, set()).add(channel.ve_range_index)
        return {physical: VE_RANGE_LIMITS[next(iter(indices))] for physical, indices in ranges.items()
                if len(indices) == 1 and None not in indices}

    def vibration_only_inputs(self, device):
        """Physical inputs used exclusively for acceleration in the active product."""
        config = self.get_recording_config()
        reference = recording_device_ref(device)
        if not reference or not self._configuration_valid or config is None:
            return frozenset()
        uses = {}
        for station in config.context.stations:
            for channel in station.channels:
                hardware = channel.hardware_channel
                if hardware.device_ref == reference:
                    uses.setdefault(hardware.physical_channel_index, set()).add(channel.signal_type)
        return frozenset(index for index, types in uses.items() if types == {"acceleration"})

    def get_analysis_config(self):
        return self._applied_config.analysis if self._applied_config is not None else None

    def get_current_analysis_snapshot(self):
        """Return the valid applied analysis and version, without reloading files."""
        if not self._configuration_valid:
            return None, None
        return self.get_analysis_config(), self._analysis_version

    def get_ui_config(self):
        return self._applied_config.ui if self._applied_config is not None else None

    def get_waveform_colors(self):
        ui = self.get_ui_config()
        if ui is None:
            return self._repository.load_waveform_colors()
        return ui.layout.waveform_channel_colors if ui.layout is not None else None

    def bind_analysis_input(self, callback: Callable[[WorkbenchAnalysisInput], None] | None) -> None:
        """Observe completed inputs; the bound service already owns task submission."""
        self._analysis_input_ready = callback

    def open_video_settings(self) -> None:
        """Forward the video settings intent to the existing settings entry point."""
        self._show_video_settings()
