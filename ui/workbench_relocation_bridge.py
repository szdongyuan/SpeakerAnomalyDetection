"""Schedule WAV relocation off the GUI and label threads; hand paths over on Qt."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import errno
import logging
from pathlib import Path
import sqlite3
from time import monotonic

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from base.db_manager import sqlite_is_busy
from base.workbench_recording_relocation import RelocationError, WavRelocation


_POLL_MS = 50
_MAX_RETRY_SECONDS = 30


@dataclass
class _PendingRelocation:
    job: WavRelocation
    delay: float = 0
    ready_at: float = 0


def _file_may_be_busy(error):
    # Windows also reports ACCESS_DENIED for a directory with an open CSV.
    return (getattr(error, "winerror", None) in (5, 32, 33)
            or isinstance(error, BlockingIOError) or error.errno == errno.EBUSY)


class WorkbenchRelocationBridge(QObject):
    moved = pyqtSignal(object)
    failed = pyqtSignal(str)
    idle = pyqtSignal()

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
            self._pending.setdefault(update.audio_data_id, _PendingRelocation(job))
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

    def shutdown(self):
        self._closing = True
        # Any deferred record is discoverable by its committed label and old path.
        self._pending.clear()
        if self._future is not None:
            return False
        self._timer.stop()
        self._executor.shutdown(wait=False)
        return True

    def _retry_later(self, pending, error):
        if self._closing:
            return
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
                        self.submit(job.record)
                elif result is not None:
                    self.moved.emit(result)
            except (OSError, ValueError, sqlite3.Error, RelocationError) as exc:
                if active and (sqlite_is_busy(exc) or isinstance(exc, OSError) and _file_may_be_busy(exc)):
                    self._retry_later(active[0], exc)
                elif active is None and sqlite_is_busy(exc):
                    self._discovery_retry_at = monotonic() + 1
                else:
                    if active is None:
                        self._restored_paths = ()
                    self.failed.emit(f"{active[0].job.source}: {exc}" if active else str(exc))
            finally:
                if active:
                    self._ownership.release_mutation(active[1])
        if self._closing or (not self._pending and self._discovery_retry_at is None):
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
            self._future = self._executor.submit(self._repo.relocate, job)
            self._timer.start(_POLL_MS)
            return
        self._timer.start(max(_POLL_MS, int(next_check * 1000)))
