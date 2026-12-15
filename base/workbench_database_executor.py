"""Serialize short workbench database operations outside the GUI thread."""
import logging
from concurrent.futures import ThreadPoolExecutor
from threading import current_thread
from time import perf_counter


class WorkbenchDatabaseExecutor:
    def __init__(self):
        self._worker = None
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="workbench-db")

    def submit(self, fn, /, *args, **kwargs):
        # Repository calls wait on their futures. A worker cannot wait on its own queue.
        if current_thread() is self._worker:
            raise RuntimeError("Cannot submit nested workbench database operations")
        return self._pool.submit(self._execute, perf_counter(), fn, args, kwargs)

    def _execute(self, queued_at, fn, args, kwargs):
        self._worker = current_thread()
        started = perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            elapsed = perf_counter() - started
            logging.getLogger("core").info(
                "WorkbenchDB operation=%s wait_ms=%.3f execute_ms=%.3f",
                getattr(fn, "__qualname__", type(fn).__name__),
                (started - queued_at) * 1000, elapsed * 1000,
            )

    def shutdown(self, wait=True):
        self._pool.shutdown(wait=wait)
