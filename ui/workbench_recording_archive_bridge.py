"""Write one workbench archive batch off the GUI thread and return its result."""

import logging
from threading import Thread

from PyQt5.QtCore import QObject, Qt, pyqtSignal, pyqtSlot

from ui.i18n import tr
from ui.i18n.recording import vibration_error
from base.vibration_recording import save_vibration_csv
from base.workbench_recording_archive import WorkbenchRecordingArchiveError


class WorkbenchRecordingArchiveBridge(QObject):
    idle = pyqtSignal()
    csv_failed = pyqtSignal(str)
    _finished = pyqtSignal(str, object)

    def __init__(self, archive, parent=None):
        super().__init__(parent)
        self._archive = archive
        self._pending = {}
        self._finished.connect(self._deliver, Qt.QueuedConnection)

    @property
    def pending(self):
        return bool(self._pending)

    def submit(self, completion, product_name, recorded_on, callback):
        if completion.request_id in self._pending:
            raise RuntimeError("A workbench archive batch is already pending")
        thread = Thread(
            target=self._write,
            args=(completion, product_name, recorded_on),
            name="workbench-recording-archive",
        )
        self._pending[completion.request_id] = callback
        started = False
        try:
            thread.start()
            started = True
        finally:
            if not started:
                del self._pending[completion.request_id]

    def _write(self, completion, product_name, recorded_on):
        failure = None
        try:
            for station in completion.stations:
                try:
                    save_vibration_csv(station)
                except Exception as error:
                    # A result-export failure must not prevent registration of published WAVs.
                    logging.getLogger("core").exception("Failed to save vibration CSV for %s", station.path)
                    self.csv_failed.emit(tr("工位 {station} 振动 CSV 保存失败：{error}").format(
                        station=station.station_id, error=vibration_error(error)))
            self._archive.save(completion, product_name, recorded_on)
        except WorkbenchRecordingArchiveError as error:
            failure = error
        except Exception as error:
            logging.getLogger("core").exception("Unexpected workbench archive writer failure")
            failure = error
        self._finished.emit(completion.request_id, failure)

    @pyqtSlot(str, object)
    def _deliver(self, request_id, failure):
        callback = self._pending.pop(request_id, None)
        if callback is None:
            return
        try:
            callback(request_id, failure)
        except Exception:
            logging.getLogger("core").exception("Workbench archive result consumer failed")
        finally:
            if not self.pending:
                self.idle.emit()
