"""Schedule WAV relocation off the GUI and label threads; hand paths over on Qt."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
from pathlib import Path
import sqlite3
from time import monotonic

from PyQt5.QtCore import QObject, QTimer, pyqtSignal

from ui.i18n import tr
from ui.i18n.recording import archive_error
from base.audio_label_repository import PendingClassification
from base.db_manager import sqlite_is_busy
from base.raw_audio_csv_protocol import CsvMutationPermit
from base.workbench_recording_relocation import (
    ClassificationRolledBack, CommitCheckBusy, RelocationError, UnverifiedRelocation, WavRelocation,
)


_POLL_MS = 50
_CHECK_DELAYS = (0.5, 1.0)
_MAX_DISCOVERY_ATTEMPTS = 3


@dataclass
class _PendingRelocation:
    job: WavRelocation
    permit: CsvMutationPermit | None = None
    retries: int = 0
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
        self._discovery_attempts = 1
        self._discovery_stopped = False
        self._unresolved = {}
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
        if self.is_relocating(job.record.audio_data_id):
            return
        self._pending.setdefault(job.record.audio_data_id, _PendingRelocation(job))
        if not self._timer.isActive() or self._timer.interval() > _POLL_MS:
            self._timer.start(_POLL_MS)

    def is_relocating(self, record_id):
        return record_id in self._pending or record_id in self._unresolved or (
            self._active is not None and self._active.job.record.audio_data_id == record_id
        )

    def is_relocating_source(self, wav: Path):
        # Daily details carry the original absolute path, including across startup recovery.
        return ((self._active is not None and self._active.job.source == wav)
                or wav in self._unresolved.values()
                or any(pending.job.source == wav for pending in self._pending.values())
                or any(Path(path) == wav for path in self._restored_paths))

    @property
    def pending(self):
        return len(self._pending) + int(self._active is not None)

    @property
    def busy(self):
        # Startup discovery can enqueue more work. Unresolved files remain
        # protected individually, without blocking access to other recordings.
        return bool(self.pending or self._future is not None or self._discovery_retry_at is not None)

    @property
    def retry_message(self):
        if self._discovery_retry_at is not None:
            return tr("录音库暂忙，正在重试读取待归档录音。")
        return next((p.retry_message for p in self._pending.values() if p.retry_message), "")

    def stop_discovery(self):
        # Outstanding labels may still enqueue new recordings during shutdown.
        self._discovery_stopped = True
        self._discovery_retry_at = None

    def shutdown(self):
        self.stop_discovery()
        self._closing = True
        if self._future is not None or self._pending or self._active is not None:
            return False
        self._timer.stop()
        self._executor.shutdown(wait=False)
        return True

    def _discovery_failed(self, error):
        if sqlite_is_busy(error):
            if self._discovery_stopped:
                self._restored_paths = ()
                return
            if self._discovery_attempts < _MAX_DISCOVERY_ATTEMPTS:
                self._discovery_retry_at = monotonic() + 1
                return
        self._restored_paths = ()
        self.failed.emit(tr("无法读取待归档录音，下次启动时将重新核对。\n{error}").format(error=archive_error(error)))

    def _relocation_failed(self, pending, error):
        job = pending.job
        uncertain = isinstance(error, CommitCheckBusy)
        legacy_busy = (
            not isinstance(job.record, PendingClassification)
            and sqlite_is_busy(error) and not self._discovery_stopped
        )
        if (uncertain or legacy_busy) and pending.retries < len(_CHECK_DELAYS):
            if uncertain:
                pending.commit_error = str(error)
            pending.ready_at = monotonic() + _CHECK_DELAYS[pending.retries]
            pending.retries += 1
            pending.retry_message = tr("录音库暂忙，正在等待核对 {file} 的归档记录。").format(file=job.source.name)
            self._pending[job.record.audio_data_id] = pending
            return
        if isinstance(error, UnverifiedRelocation):
            # Keep conflicting operations blocked without holding up other WAVs or exit.
            self._unresolved[job.record.audio_data_id] = job.source
            logging.getLogger("core").warning(
                "归档状态待核对，源文件 %s，目标文件 %s，原因 %s", job.source, job.target, error,
            )
            self.failed.emit(tr("{file} 归档状态待核对。\n请勿手动移动文件，下次启动时将重新核对。\n{error}").format(
                file=job.source.name, error=archive_error(error)))
        elif isinstance(job.record, PendingClassification):
            self.failed.emit(tr("{file} 归档失败。\n{error}").format(file=job.source.name, error=archive_error(error)))
        else:
            self.failed.emit(tr("{file} 未能完成移动。\n原路径：{source}\n目标路径：{target}\n原因：{error}").format(
                file=job.source.name, source=job.source, target=job.target, error=archive_error(error)))

    def _step(self):
        if self._future is not None:
            if not self._future.done():
                return
            future, self._future = self._future, None
            active = self._active
            try:
                result = future.result()
                if active is None:
                    pending, restored = result
                    self._restored_paths = ()
                    for job in restored:
                        self.moved.emit(job)
                    if not self._discovery_stopped:
                        for job in pending:
                            self._queue(job)
                elif result is not None:
                    self.moved.emit(result)
            except ClassificationRolledBack as exc:
                job = active.job
                logging.getLogger("core").info("录音归档回退详情：%s", exc)
                self.failed.emit(
                    tr("检测结果为 {label}，音频标签保留为未标记。\n文件名：{file}").format(
                        label=job.record.label, file=job.source.name)
                )
            except (OSError, ValueError, sqlite3.Error, RelocationError) as exc:
                if active is None:
                    self._discovery_failed(exc)
                else:
                    self._relocation_failed(active, exc)
            finally:
                # Keep both paths reserved across deferred commit checks. Other
                # recordings can run on the same worker while this one waits.
                if active and active.job.record.audio_data_id not in self._pending:
                    self._ownership.release_mutation(active.permit)
                self._active = None
            self.progress_changed.emit()
        if not self._pending and self._discovery_retry_at is None:
            self._timer.stop()
            if self._closing:
                self.idle.emit()
            return
        now = monotonic()
        next_check = max(_CHECK_DELAYS)
        if self._discovery_retry_at is not None:
            next_check = self._discovery_retry_at - now
            if next_check <= 0:
                self._discovery_retry_at = None
                self._discovery_attempts += 1
                self._future = self._executor.submit(self._repo.discover, self._restored_paths)
                self._timer.start(_POLL_MS)
                self.progress_changed.emit()
                return
        for key, pending in self._pending.items():
            if pending.ready_at > now:
                next_check = min(next_check, pending.ready_at - now)
                continue
            job = pending.job
            if pending.permit is None:
                pending.permit = self._ownership.try_acquire_mutation((str(job.source), str(job.target)))
                if pending.permit is None:
                    next_check = _POLL_MS / 1000
                    continue
            del self._pending[key]
            self._active = pending
            if pending.commit_error is None:
                self._future = self._executor.submit(self._repo.relocate, job)
            else:
                self._future = self._executor.submit(self._repo.verify_commit, job, pending.commit_error)
            self._timer.start(_POLL_MS)
            if pending.retry_message:
                self.progress_changed.emit()
            return
        self._timer.start(max(_POLL_MS, int(next_check * 1000)))
