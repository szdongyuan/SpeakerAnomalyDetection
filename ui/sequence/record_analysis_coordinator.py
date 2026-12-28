"""Own record-view sessions while borrowing the host's resident analysis service."""

from collections import OrderedDict
from dataclasses import dataclass, field, replace
import logging
from pathlib import Path
from uuid import uuid4

from base.record_analysis_request import (
    RecordAnalysisConditionRequired, RecordAnalysisRequest, RecordAnalysisRequestError, build_record_analysis_request,
)
from base.workbench_audio_paths import classified_audio_root
from ui.sequence.record_analysis_results import build_record_analysis_results
from ui.sequence.record_waveform import WaveformReader
from ui.sequence.workbench_status import WorkbenchStatus as Status


@dataclass
class _WavReaders:
    """One file permit covers simultaneous analysis and waveform reads."""
    permit: object = None
    count: int = 0


@dataclass
class _Session:
    session_id: str
    parent_key: int
    record_key: object
    record: object
    reference: object
    analysis: object
    version: object
    dialog: object
    presenter: object
    items: tuple = ()
    pending_items: dict = field(default_factory=dict)
    connections: list = field(default_factory=list)
    waiting_for_file: bool = False
    startup_request: RecordAnalysisRequest | None = None
    selected_condition_id: str | None = None
    readers: _WavReaders | None = None


@dataclass
class _Task:
    task_id: str
    station_id: str
    condition_id: str
    session_id: str | None
    readers: _WavReaders | None = None
    provisional: bool = True
    buffered: list = field(default_factory=list)


class RecordAnalysisCoordinator:
    """Host-thread coordinator with injected service, snapshot and view factories.

    ``read_current_analysis()`` returns an immutable config (or None) and its
    version. ``create_view(record, parent)`` returns a dialog and presenter;
    neither this object nor its views owns the injected service's lifecycle.
    """

    def __init__(self, service, read_current_analysis, create_view, *, recent_task_capacity=128,
                 file_ownership=None, is_relocating_source=None):
        self._file_ownership = file_ownership
        self._is_relocating_source = is_relocating_source
        if type(recent_task_capacity) is not int or recent_task_capacity < 1:
            raise ValueError('recent_task_capacity must be a positive integer')
        self._service = service
        self._read_current_analysis = read_current_analysis
        self._create_view = create_view
        self._recent_capacity = recent_task_capacity
        self._sessions = {}
        self._waveform_readers = {}
        self._parents = {}
        self._tasks = {}
        self._recent = OrderedDict()
        self._logger = logging.getLogger(__name__)
        self._closing = False

    def open_record(self, record, parent):
        """Open/focus the parent's single view and submit at most one WAV task."""
        if self._closing:
            return None
        parent_key = id(parent)
        reference = record.analysis_reference
        record_key = reference.record_key if reference is not None else record
        previous = self._sessions.get(self._parents.get(parent_key))
        if previous is not None:
            if previous.record_key == record_key:
                previous.dialog.raise_()
                previous.dialog.activateWindow()
                if previous.waiting_for_file:
                    previous.reference = reference
                    self._retry(previous)
                return previous.dialog
            self._close_session(previous.session_id)
        dialog, presenter = self._create_view(record, parent)
        analysis, version = self._read_current_analysis()
        session_id = str(uuid4())
        session = _Session(session_id, parent_key, record_key, record, reference,
                           analysis, version, dialog, presenter)
        self._sessions[session_id] = session
        self._parents[parent_key] = session_id
        for signal, callback in (
            (dialog.retry_requested, lambda: self._retry(session)),
            (dialog.view_closed, lambda: self._detach(session_id)),
            (dialog.destroyed, lambda *_: self._detach(session_id, destroyed=True)),
            (parent.destroyed, lambda *_: self._detach(session_id)),
        ):
            signal.connect(callback)
            session.connections.append((signal, callback))
        dialog.show_record(record)
        dialog.show()
        if reference is not None:
            presenter.enable_waveform(lambda: self._load_waveform(session_id), reference.channels)
        self._submit_view(session)
        return dialog

    def _acquire_file(self, session):
        wav = Path(session.reference.wav_path)
        if self._file_ownership is None or not classified_audio_root(wav):
            return None
        if session.readers is None:
            session.readers = _WavReaders()
        readers = session.readers
        if not readers.count:
            if self._is_relocating_source and self._is_relocating_source(wav) and not wav.is_file():
                return Status.ARCHIVING
            readers.permit = self._file_ownership.try_acquire_mutation((session.reference.wav_path,))
            if readers.permit is None:
                return Status.RECORDING_IN_USE
        readers.count += 1
        return None

    def _release_reader(self, readers):
        readers.count -= 1
        if not readers.count and readers.permit is not None:
            self._file_ownership.release_mutation(readers.permit)
            readers.permit = None

    def _load_waveform(self, session_id):
        session = self._sessions[session_id]
        reason = self._acquire_file(session)
        if reason:
            session.presenter.show_waveform(None, reason)
            return
        readers = session.readers

        def finished(waveform, error):
            del self._waveform_readers[session_id]
            if readers is not None:
                self._release_reader(readers)
            current = self._sessions.get(session_id)
            if current is not None:
                current.presenter.show_waveform(waveform, error)

        # Keep the queued signal alive even when the dialog closes before the read completes.
        reader = self._waveform_readers[session_id] = WaveformReader()
        reader.start(session.reference, finished)

    def apply_wav_relocation(self, job):
        for session in self._sessions.values():
            if (session.reference is not None and job.record_key in (None, session.record_key)
                    and Path(session.reference.wav_path) == job.source):
                session.reference = replace(session.reference, wav_path=str(job.target))

    def _retry(self, session):
        if session.waiting_for_file and not self._closing:
            session.waiting_for_file = False
            session.dialog.set_retry_available(False)
            self._submit_view(session)

    def _submit_view(self, session):
        reference, presenter = session.reference, session.presenter
        task_id = str(uuid4())
        try:
            request = build_record_analysis_request(
                reference, session.analysis, task_id, record=session.record,
                selected_condition_id=session.selected_condition_id)
        except RecordAnalysisConditionRequired as error:
            presenter.show_status(str(error))

            def select_condition(condition_id):
                session.selected_condition_id = condition_id
                self._submit_view(session)

            session.dialog.condition_selected.connect(select_condition)
            session.connections.append((session.dialog.condition_selected, select_condition))
            session.dialog.show_condition_choices(error.choices)
            return
        except RecordAnalysisRequestError as error:
            presenter.show_status('无法分析该记录', str(error))
            return
        session.items = request.items
        session.pending_items = {item.config_key: item for item in request.items if item.available_channels}
        presenter.set_items(request.items)
        if not request.items:
            presenter.show_status('当前工况未配置分析项')
            return
        if not session.pending_items:
            return
        target, = request.payload['tasks']
        if self._service.station_states.get(target['station_id'], {}).get('state') in ('closed', 'starting'):
            session.startup_request = request
            presenter.show_status(Status.ANALYSIS_STARTING)
            return
        self._submit_ready(session, request)

    def _submit_ready(self, session, request):
        presenter, reference = session.presenter, session.reference
        session_id = session.session_id
        presenter.show_status('分析中')
        target, = request.payload['tasks']
        target['wav_path'] = reference.wav_path
        task_id = target['task_id']
        task = _Task(task_id, target['station_id'], target['condition_id'], session_id)
        reason = self._acquire_file(session)
        if reason:
            session.waiting_for_file = True
            presenter.show_status(Status.ANALYSIS_BUSY, reason)
            session.dialog.set_retry_available(True)
            return
        task.readers = session.readers
        self._tasks[task_id] = task
        try:
            receipt = self._service.submit_batch(request.payload)
        except Exception:
            self._tasks.pop(task_id, None)
            self._release_file(task)
            raise
        if not receipt['accepted']:
            del self._tasks[task_id]
            self._release_file(task)
            task.buffered.clear()
            detail = '\n'.join(
                f"{issue.get('field_path', '')}: {issue['error_type']}: {issue['message']}"
                for issue in receipt['issues'])
            current = self._sessions.get(session_id)
            if current is not None:
                current.presenter.show_status('分析未提交', detail)
            return
        task.provisional = False
        buffered, task.buffered = task.buffered, []
        for event in buffered:
            self.handle_analysis_event(event)
        if not self._closing and task_id in self._tasks:
            self._service.dispatch_if_idle((task.station_id,))

    def handle_analysis_event(self, event):
        """Consume only owned task events; preserve the host's service events."""
        kind = event.get('event_type')
        if kind == 'service_closed':
            self.begin_shutdown()
            for task in self._tasks.values():
                self._release_file(task)
            return False
        if kind == 'station_status':
            self._station_status(event)
            return False
        if kind not in ('task_started', 'item_result', 'task_result'):
            return False
        task_id = event.get('task_id')
        if task_id in self._recent:
            return True
        task = self._tasks.get(task_id)
        if task is None:
            return False
        if not self._authenticate(event, task, require_payload_identity=kind != 'task_started'):
            return True
        if task.provisional:
            task.buffered.append(event if task.session_id is not None else self._identity_event(event))
            return True
        if kind == 'task_result':
            # Complete ownership before calling the presentation port: Qt/user
            # callbacks can reenter the host event path while content is updated.
            del self._tasks[task_id]
            self._release_file(task)
            self._recent[task_id] = None
            while len(self._recent) > self._recent_capacity:
                self._recent.popitem(last=False)
        session = self._sessions.get(task.session_id)
        if session is not None and kind in ('item_result', 'task_result'):
            payload = event['payload']
            if kind == 'item_result':
                key = payload.get('config_key')
                item = session.pending_items.get(key) if isinstance(key, str) else None
                if item is None:
                    return True
                instances = payload.get('instance_results')
                if not isinstance(instances, list) or [
                    (row.get('config_key'), row.get('analysis_type'), row.get('channel_index'))
                    for row in instances if isinstance(row, dict)
                ] != [(key, item.analysis_type, index) for index in item.available_channels]:
                    self._logger.warning('Incomplete item result for %s/%s', task_id, key)
                    return True
                del session.pending_items[key]
                items = (item,)
            else:
                items = tuple(session.pending_items.values())
                session.pending_items.clear()
            session.presenter.show_result(build_record_analysis_results(
                items, payload, channel_names={
                    ch.wav_channel_index: ch.channel_name for ch in session.reference.channels},
            ))
        return True

    def _station_status(self, event):
        station_id = event.get('station_id')
        status = event['payload']
        for session in tuple(self._sessions.values()):
            request = session.startup_request
            if request is None or request.payload['tasks'][0]['station_id'] != station_id:
                continue
            state = status.get('state')
            if state in ('ready', 'busy'):
                if self._service.station_states.get(station_id, {}).get('state') in ('ready', 'busy'):
                    session.startup_request = None
                    self._submit_ready(session, request)
            elif state == 'draining' or (status.get('error') or {}).get('type') == 'WorkerUnavailable':
                session.startup_request = None
                session.presenter.show_status(Status.ANALYSIS_UNAVAILABLE,
                    Status.STATION_DRAINING if state == 'draining' else Status.SERVICE_FAILED)

    def _release_file(self, task):
        if task.readers is not None:
            self._release_reader(task.readers)
            task.readers = None

    def begin_shutdown(self):
        """Detach views without shutting down or reconfiguring the borrowed service."""
        self._closing = True
        for session_id in tuple(self._sessions):
            self._close_session(session_id)
        # Keep accepted identities until their terminal is consumed. service_closed
        # can precede a terminal in the host's current batch or in submit reentry;
        # moving all of them to bounded recent storage here would lose ownership.

    def _close_session(self, session_id):
        session = self._sessions.get(session_id)
        if session is not None:
            dialog = session.dialog
            self._detach(session_id)
            dialog.close()

    def _detach(self, session_id, *, destroyed=False):
        session = self._sessions.pop(session_id, None)
        if session is None:
            return
        session.startup_request = None
        self._parents.pop(session.parent_key, None)
        for signal, callback in session.connections:
            try:
                signal.disconnect(callback)
            except RuntimeError:
                # Qt can already have deleted the emitting QObject. Its native
                # connections are gone; our session is removed before cleanup.
                self._logger.debug('Record analysis session %s: QObject already destroyed', session_id)
        session.connections.clear()
        if not destroyed:
            session.presenter.dispose()
        for task in self._tasks.values():
            if task.session_id == session_id:
                task.session_id = None
                task.buffered = [self._identity_event(event) for event in task.buffered]

    @staticmethod
    def _identity_event(event):
        """Retain authenticated receipt-order information, never detached data."""
        keys = ('task_id', 'station_id', 'condition_id')
        return dict({key: event[key] for key in keys if key in event},
                    event_type=event['event_type'],
                    payload={key: event['payload'][key] for key in keys if key in event['payload']})

    def _authenticate(self, event, task, *, require_payload_identity):
        expected = dict(task_id=task.task_id, station_id=task.station_id,
                        condition_id=task.condition_id)
        payload = event.get('payload')
        if not isinstance(payload, dict):
            self._logger.warning('Record analysis task %s station %s condition %s: invalid payload %r',
                                 task.task_id, task.station_id, task.condition_id, payload)
            return False
        for source_name, source in (('event', event), ('payload', payload)):
            for key, value in expected.items():
                required = (require_payload_identity if source_name == 'payload' else key != 'condition_id')
                if (required or key in source) and source.get(key) != value:
                    self._logger.warning(
                        'Record analysis task %s station %s condition %s: %s.%s %r does not match %r',
                        task.task_id, task.station_id, task.condition_id,
                        source_name, key, source.get(key), value)
                    return False
        return True
