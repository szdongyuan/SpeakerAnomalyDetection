"""Schedule WAV relocation off the GUI and label threads; hand paths over on Qt."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3
from time import monotonic

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from base.db_manager import sqlite_is_busy
from base.workbench_recording_relocation import CommitCheckBusy, RelocationError, WavRelocation


_POLL_MS = 50
_MAX_RETRY_SECONDS = 30


@dataclass
class _PendingRelocation:
    job: WavRelocation
    delay: float = 0
    ready_at: float = 0
    retry_message: str = ""
    commit_error: str | None = None


class WorkbenchRelocationBridge(QObject):
    moved = pyqtSignal(object)
    failed = pyqtSignal(str)
    idle = pyqtSignal()
    progress_changed = pyqtSignal()

    def __init__(self, repository, ownership, restored_paths, parent):
        super().__init__(parent)
        self._repo = repository
        self._ownership = ownership
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wav-relocation")
        self._restored_paths = tuple(restored_paths)
        self._discovery_retry_at = None
        self._future = self._executor.submit(repository.discover, self._restored_paths)
        self._pending = OrderedDict()
        self._active = None
        self._closing = False
        self._timer = QTimer(self)
        self._timer.setInterval(_POLL_MS)
        self._timer.timeout.connect(self._step)
        self._timer.start()

    def submit(self, update, label_job=None):
        job = WavRelocation.from_label(update, label_job.record_key if label_job else None)
        if job is not None and not self._closing:
            self._queue(job)
            self.progress_changed.emit()

    def _queue(self, job):
        self._pending.setdefault(job.record.audio_data_id, _PendingRelocation(job))
        if not self._timer.isActive() or self._timer.interval() > _POLL_MS:
            self._timer.start(_POLL_MS)

    def is_relocating(self, record_id):
        return record_id in self._pending or (
            self._active is not None and self._active[0].job.record.audio_data_id == record_id
        )

    def is_relocating_source(self, wav: Path):
        # Daily details carry the original absolute path, including across startup recovery.
        return ((self._active is not None and self._active[0].job.source == wav)
                or any(pending.job.source == wav for pending in self._pending.values())
                or any(Path(path) == wav for path in self._restored_paths))

    @property
    def pending(self):
        return len(self._pending) + int(self._active is not None)

    @property
    def retry_message(self):
        if self._discovery_retry_at is not None:
            return "录音库暂忙，正在重试读取待归档录音。"
        return next((p.retry_message for p in self._pending.values() if p.retry_message), "")

    def shutdown(self):
        self._closing = True
        if self._future is not None or self._pending or self._discovery_retry_at is not None:
            return False
        self._timer.stop()
        self._executor.shutdown(wait=False)
        return True

    def _retry_later(self, pending, error):
        job = pending.job
        pending.retry_message = f"录音库暂忙，正在等待核对 {job.source.name} 的归档记录。"
        new_delay = min(_MAX_RETRY_SECONDS, max(0.5, pending.delay * 2))
        if new_delay == _MAX_RETRY_SECONDS and pending.delay != new_delay:
            logging.getLogger("core").warning(
                "WAV 归档等待重试：%s (%s)", pending.job.source, error)
        pending.delay = new_delay
        pending.ready_at = monotonic() + new_delay
        self._pending[pending.job.record.audio_data_id] = pending

    def _step(self):
        if self._future is not None:
            if not self._future.done():
                return
            future, self._future = self._future, None
            active, self._active = self._active, None
            try:
                result = future.result()
                if active is None:
                    pending, restored = result
                    self._restored_paths = ()
                    for job in restored:
                        self.moved.emit(job)
                    for job in pending:
                        self._queue(job)
                elif result is not None:
                    self.moved.emit(result)
            except (OSError, ValueError, sqlite3.Error, RelocationError) as exc:
                if active and isinstance(exc, CommitCheckBusy):
                    active[0].commit_error = str(exc)
                    self._retry_later(active[0], exc)
                elif active and sqlite_is_busy(exc):
                    self._retry_later(active[0], exc)
                elif active is None and sqlite_is_busy(exc):
                    self._discovery_retry_at = monotonic() + 1
                else:
                    if active:
                        job = active[0].job
                        self.failed.emit(f"{job.source.name} 未能完成移动。\n原路径：{job.source}\n"
                                         f"目标路径：{job.target}\n原因：{exc}")
                    else:
                        self._restored_paths = ()
                        self.failed.emit(f"无法读取待归档录音：{exc}")
            finally:
                if active:
                    self._ownership.release_mutation(active[1])
            self.progress_changed.emit()
        if not self._pending and self._discovery_retry_at is None:
            self._timer.stop()
            if self._closing:
                self.idle.emit()
            return
        now = monotonic()
        next_check = _MAX_RETRY_SECONDS
        if self._discovery_retry_at is not None:
            next_check = self._discovery_retry_at - now
            if next_check <= 0:
                self._discovery_retry_at = None
                self._future = self._executor.submit(self._repo.discover, self._restored_paths)
                self._timer.start(_POLL_MS)
                self.progress_changed.emit()
                return
        for key, pending in self._pending.items():
            if pending.ready_at > now:
                next_check = min(next_check, pending.ready_at - now)
                continue
            job = pending.job
            permit = self._ownership.try_acquire_mutation((str(job.source), str(job.target)))
            if permit is None:
                next_check = _POLL_MS / 1000
                continue
            del self._pending[key]
            self._active = pending, permit
            if pending.commit_error is None:
                self._future = self._executor.submit(self._repo.relocate, job)
            else:
                self._future = self._executor.submit(self._repo.verify_commit, job, pending.commit_error)
            self._timer.start(_POLL_MS)
            if pending.retry_message:
                self.progress_changed.emit()
            return
        self._timer.start(max(_POLL_MS, int(next_check * 1000)))
