"""Qt polling owner for one offline process; imports no numerical runtime."""

import multiprocessing
from queue import Empty, SimpleQueue
from threading import Event, Thread
from time import monotonic

from PyQt5.QtCore import QObject, QTimer, pyqtSignal
from PyQt5.QtWidgets import QApplication

from ui.ai import tr
from base.ai.management_worker import run_management_job


def _receive(connection, messages, stopped):
    try:
        while True:
            if connection.poll(0.1):
                messages.put(connection.recv())
            elif stopped.is_set():
                break
    except (EOFError, OSError) as error:
        messages.put(("transport_closed", str(error)))
    finally:
        connection.close()


class AiJobController(QObject):
    progress = pyqtSignal(object)
    completed = pyqtSignal(str, object)

    def __init__(self, service, parent=None, timeout=120):
        super().__init__(parent)
        self.settings = {
            "database_path": str(service.database_path), "model_root": str(service.model_root),
            "queue_registry_path": str(service.queue_registry_path) if service.queue_registry_path else None,
        }
        self.timeout = timeout
        self.process = None
        self.connection = None
        self.terminal = None
        self.timer = QTimer(self)
        self.timer.setInterval(40)
        self.timer.timeout.connect(self.poll)
        QApplication.instance().aboutToQuit.connect(self.shutdown)

    @property
    def busy(self):
        return self.process is not None

    def start(self, action, payload):
        if self.busy:
            raise RuntimeError(tr('已有模型任务正在运行'))
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe(duplex=False)
        self.cancel_event = context.Event()
        process = context.Process(target=run_management_job, args=(child, self.cancel_event, self.settings, action, payload))
        try:
            process.start()
        except Exception:
            parent.close()
            child.close()
            raise
        child.close()
        self.process, self.connection = process, parent
        self.messages = SimpleQueue()
        self.receiver_stopped = Event()
        self.reader = Thread(target=_receive, args=(parent, self.messages, self.receiver_stopped), daemon=True)
        self.reader.start()
        self.terminal = None
        self.last_progress = monotonic()
        self.cancel_deadline = None
        self.timer.start()

    def cancel(self):
        if self.busy and self.cancel_deadline is None:
            self.cancel_event.set()
            self.cancel_deadline = monotonic() + 10

    def poll(self):
        if not self.busy:
            return
        try:
            for _ in range(100):
                kind, value = self.messages.get_nowait()
                self.last_progress = monotonic()
                if kind == "progress":
                    self.progress.emit(value)
                elif kind != "transport_closed":
                    self.terminal = (kind, value)
        except Empty:
            pass
        if self.process.is_alive() and (
            monotonic() - self.last_progress > self.timeout or
            (self.cancel_deadline is not None and monotonic() > self.cancel_deadline)
        ):
            self.process.terminate()
            self.terminal = ("failed", {"message": tr('模型任务超时并已停止；未提交的模型操作将在下次写入时恢复。')})
        if not self.process.is_alive():
            # Early termination may happen before spawn consumes its pipe handle.
            # Do not require EOF from that unused handle to finish the UI job.
            self.receiver_stopped.set()
        if not self.process.is_alive() and not self.reader.is_alive() and self.messages.empty():
            self.process.join(timeout=0)
            self.process.close()
            self.process = None
            self.connection = None
            self.timer.stop()
            kind, value = self.terminal or ("failed", {"message": tr('模型任务异常退出，未返回完成结果')})
            self.completed.emit(kind, value)

    def shutdown(self):
        """Last-resort application-exit boundary, not the normal cancel path."""
        self.timer.stop()
        if self.process is not None:
            self.cancel_event.set()
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(timeout=2)
            if not self.process.is_alive():
                self.process.close()
                self.process = None
            self.receiver_stopped.set()
            self.reader.join(timeout=1)
