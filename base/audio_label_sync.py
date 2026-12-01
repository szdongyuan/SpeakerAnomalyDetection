"""Serialize deferred recording registration and verdict writes outside Qt."""

import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Event, Lock, Thread

from base.audio_label_repository import AudioLabelPersistenceError, AudioRecordNotFound
from base.db_manager import sqlite_is_busy
from base.workbench_recording_archive import (
    RecordingRegistration, WorkbenchRecordingArchive, WorkbenchRecordingArchiveError,
)


_MAX_WRITE_ATTEMPTS = 5
_DEFERRED = object()


@dataclass(frozen=True)
class AudioLabelJob:
    task_id: str
    wav_path: str
    label: str
    result_directory: str = ""
    judgement_summary: dict | None = None
    record_key: tuple[str, str] | None = None

    @property
    def wav_paths(self):
        return (self.wav_path,)


class AudioLabelSubmissionError(RuntimeError):
    """A label job could not be accepted because its worker failed to start."""


class AudioLabelSyncService:
    def __init__(self, repository, completed_callback, *, outbox=None):
        self._repository = repository
        # The owner supplies a queued signal emitter, never a UI consumer.
        self._completed = completed_callback
        self._outbox = outbox
        self._jobs = Queue()
        self._thread = None
        self._lock = Lock()
        self._pending_paths = {}
        self._recovery_indexed = Event()
        self._closing = False
        self._input_drained = Event()
        self._stop_retry = Event()
        # A locked archive must never hold up journaling later rounds.
        self._writer = None
        if outbox is not None:
            self._writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="label-outbox")
            self._writer.submit(self._recover)
        else:
            self._recovery_indexed.set()

    def _recover(self):
        try:
            for job in self._outbox.recover():
                with self._lock:
                    self._track(job)
                self._enqueue(job)
                logging.getLogger("core").info("恢复录音待办 %s：%s", job.task_id, job.wav_paths)
        except (OSError, sqlite3.Error, AudioLabelSubmissionError):
            logging.getLogger("core").exception("读取录音标签待办失败")
        finally:
            self._recovery_indexed.set()

    def _track(self, job):
        self._pending_paths[job.task_id] = tuple(Path(path) for path in job.wav_paths)

    def is_saving(self, path):
        path = Path(path)
        with self._lock:
            if any(path in paths for paths in self._pending_paths.values()):
                return True
            indexed = self._recovery_indexed.is_set()
        return not indexed and self._outbox.contains_path(path)

    def _finish_job(self, job, update, error):
        with self._lock:
            self._pending_paths.pop(job.task_id, None)
        self._completed(job, update, error)

    def _save_and_enqueue(self, job):
        try:
            self._outbox.save(job)
            self._enqueue(job)
        except (OSError, ValueError, TypeError, sqlite3.Error, AudioLabelSubmissionError) as error:
            logging.getLogger("core").exception("录音待办提交失败：%s", job.wav_paths)
            self._finish_job(job, None, error)

    def _enqueue(self, job):
        if self._thread is None:
            try:
                thread = Thread(target=self._run, name="audio-label-sync", daemon=False)
                thread.start()
            except (RuntimeError, OSError) as error:
                raise AudioLabelSubmissionError(
                    f"Cannot start audio label worker for task {job.task_id}: {error}"
                ) from error
            self._thread = thread
        self._jobs.put(job)

    def submit(self, job):
        with self._lock:
            if self._closing:
                raise RuntimeError("Audio label service is closing")
            if self._writer:
                self._writer.submit(self._save_and_enqueue, job)
            else:
                self._enqueue(job)
            self._track(job)

    def _finish_input(self):
        if self._thread is not None:
            self._jobs.put(None)
        self._input_drained.set()

    def begin_shutdown(self):
        with self._lock:
            if not self._closing:
                self._closing = True
                if self._writer:
                    self._stop_retry.set()
                    self._writer.submit(self._finish_input)
                    self._writer.shutdown(wait=False)
                else:
                    self._finish_input()

    @property
    def closed(self):
        with self._lock:
            return self._input_drained.is_set() and (self._thread is None or not self._thread.is_alive())

    def _persist(self, job):
        # update() closes its connection before waiting for another attempt.
        attempt = 0
        reason = "已达到尝试次数上限"
        while True:
            if self._outbox:
                attempt = self._outbox.reserve_attempt(job.task_id, _MAX_WRITE_ATTEMPTS)
                if attempt is None:
                    break
            else:
                attempt += 1
            try:
                if self._outbox:
                    if isinstance(job, RecordingRegistration):
                        archive = WorkbenchRecordingArchive(self._outbox.recording_database, timeout=0)
                        archive.register(job, outbox_entry=(self._outbox.path, job.task_id))
                        return None
                    return self._repository.update(
                        job.wav_path, job.label, outbox_entry=(self._outbox.path, job.task_id),
                    )
                return self._repository.update(job.wav_path, job.label)
            except (AudioLabelPersistenceError, WorkbenchRecordingArchiveError) as error:
                if not sqlite_is_busy(error.__cause__):
                    if self._outbox and isinstance(error, (AudioRecordNotFound, WorkbenchRecordingArchiveError)):
                        self._outbox.discard(job.task_id)
                    raise
                reason = str(error)
                if attempt == _MAX_WRITE_ATTEMPTS:
                    break
                if attempt == 1 and isinstance(job, AudioLabelJob):
                    logging.getLogger("core").warning(
                        "数据库暂忙，稍后重试录音标签 %s：%s（%s）", job.label, job.wav_path, error,
                    )
                if self._stop_retry.wait(0.25 * 2 ** (attempt - 1)):
                    logging.getLogger("core").info("录音库仍忙，已落盘的待办将在下次启动时恢复：%s", job.wav_paths)
                    return _DEFERRED
        if isinstance(job, RecordingRegistration):
            self._outbox.discard(job.task_id)
            raise WorkbenchRecordingArchiveError(f"入库已尝试 {_MAX_WRITE_ATTEMPTS} 次：{reason}")
        logging.getLogger("core").error(
            "录音已判为 %s，数据库标签写入最多尝试 %d 次，已停止自动重试：%s（%s）",
            job.label, _MAX_WRITE_ATTEMPTS, job.wav_path, reason,
        )
        if self._outbox:
            self._outbox.discard(job.task_id)
        return None

    def _run(self):
        defer_remaining = False
        while True:
            job = self._jobs.get()
            if job is None:
                return
            if defer_remaining:
                self._finish_job(job, None, None)
                continue
            try:
                update = self._persist(job)
            except (AudioLabelPersistenceError, WorkbenchRecordingArchiveError) as error:
                self._finish_job(job, None, error)
            except Exception as error:
                # Injected repository implementations may fail unexpectedly. Finish
                # this job with a diagnostic and keep later accepted writes running.
                logging.getLogger("core").exception(
                    "Unexpected audio label job failure: %s", job.task_id
                )
                self._finish_job(job, None, error)
            else:
                if update is _DEFERRED:
                    # On shutdown, all queued jobs have durable copies. Preserve FIFO on restart.
                    defer_remaining = True
                    update = None
                self._finish_job(job, update, None)
