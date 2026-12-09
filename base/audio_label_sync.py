"""Serialize deferred recording registration and verdict writes outside Qt."""

import logging
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Lock, Thread
from time import sleep

from base.audio_label_repository import AudioLabelPersistenceError
from base.db_manager import sqlite_is_busy
from base.workbench_recording_archive import (
    RecordingRegistration, WorkbenchRecordingArchiveError,
)


_MAX_WRITE_ATTEMPTS = 5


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
    def __init__(self, repository, completed_callback, *, archive=None):
        self._repository = repository
        # The owner supplies a queued signal emitter, never a UI consumer.
        self._completed = completed_callback
        self._archive = archive
        self._jobs = Queue()
        self._thread = None
        self._lock = Lock()
        self._pending_paths = {}
        self._closing = False

    def is_saving(self, path):
        path = Path(path)
        with self._lock:
            return any(path in paths for paths in self._pending_paths.values())

    def _finish_job(self, job, update, error):
        with self._lock:
            self._pending_paths.pop(job.task_id, None)
        self._completed(job, update, error)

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
            self._enqueue(job)
            self._pending_paths[job.task_id] = tuple(Path(path) for path in job.wav_paths)

    def begin_shutdown(self):
        with self._lock:
            if not self._closing:
                self._closing = True
                if self._thread is not None:
                    self._jobs.put(None)

    @property
    def closed(self):
        with self._lock:
            return self._closing and (self._thread is None or not self._thread.is_alive())

    def _persist(self, job):
        registration = isinstance(job, RecordingRegistration)
        # Registration is queued only after its first synchronous write was busy.
        first_attempt = 2 if registration else 1
        for attempt in range(first_attempt, _MAX_WRITE_ATTEMPTS + 1):
            try:
                if registration:
                    self._archive.register(job)
                    return None
                return self._repository.update(job.wav_path, job.label)
            except (AudioLabelPersistenceError, WorkbenchRecordingArchiveError) as error:
                if not sqlite_is_busy(error.__cause__):
                    raise
                if attempt == _MAX_WRITE_ATTEMPTS:
                    raise type(error)(f"写入已尝试 {attempt} 次：{error}") from error
                if attempt == first_attempt:
                    logging.getLogger("core").warning("数据库暂忙，稍后重试：%s", "，".join(job.wav_paths))
                sleep(0.25 * 2 ** (attempt - first_attempt))

    def _run(self):
        while True:
            job = self._jobs.get()
            if job is None:
                return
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
                self._finish_job(job, update, None)
