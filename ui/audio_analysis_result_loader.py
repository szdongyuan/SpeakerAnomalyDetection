"""Serial, latest-request-wins loading owned independently of the viewer widget."""

from collections import OrderedDict
from dataclasses import replace

from PyQt5.QtCore import QObject, QThread, Qt, pyqtSignal
from PyQt5.QtGui import QImageReader
from PyQt5.QtWidgets import QApplication

from base.audio_analysis_result_source import (
    SavedWaveform, discover_recording_results, read_item_scalars, read_saved_selection, read_saved_waveform,
)
from base.saved_analysis_csv_reader import check_cancel, file_signature, read_saved_csv
from base.saved_analysis_plot_style import apply_saved_plot_styles


class SavedCsvCache:
    """File cache accessed by serial read workers only; no QWidget ownership."""

    def __init__(self, max_bytes=32 * 1024 * 1024, max_entries=128):
        self.max_bytes = max_bytes
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.array_bytes = 0

    def read(self, descriptor, cancel_requested):
        check_cancel(cancel_requested)
        key = descriptor
        reader = read_saved_waveform if isinstance(descriptor, SavedWaveform) else read_saved_csv
        try:
            signature = file_signature(descriptor.path)
        except OSError:
            self._remove(key)
            return reader(descriptor, cancel_requested=cancel_requested)
        cached = self.entries.get(key)
        if cached is not None and cached[0] == signature:
            self.entries.move_to_end(key)
            return cached[1]
        self._remove(key)
        result = reader(descriptor, cancel_requested=cancel_requested)
        check_cancel(cancel_requested)
        # Errors remain retryable, and metadata is validated again on every hit.
        if result.read_ok and result.array_bytes <= self.max_bytes:
            self.entries[key] = signature, result
            self.array_bytes += result.array_bytes
            while self.array_bytes > self.max_bytes or len(self.entries) > self.max_entries:
                self._remove(next(iter(self.entries)))
        return result

    def _remove(self, key):
        entry = self.entries.pop(key, None)
        if entry is not None:
            self.array_bytes -= entry[1].array_bytes

    def clear(self):
        self.entries.clear()
        self.array_bytes = 0


def load_result(kind, payload, cancel_requested):
    if kind == "discover":
        result = discover_recording_results(payload, cancel_requested=cancel_requested)
        return replace(result, items=apply_saved_plot_styles(
            result.wav_path, result.items, cancel_requested=cancel_requested))
    if kind == "scalars":
        return read_item_scalars(payload, cancel_requested=cancel_requested)
    if kind == "selection":
        item, channel, cache = payload
        return read_saved_selection(item, channel, cancel_requested=cancel_requested, read_file=cache.read)
    if kind == "image":
        reader = QImageReader(payload)
        reader.setAutoTransform(True)
        result = reader.read()
        if result.isNull():
            raise ValueError(f"图片读取失败：{reader.errorString()}")
        return result
    raise ValueError(f"未知读取请求：{kind}")


class _ReadThread(QThread):
    def __init__(self, request, parent):
        super().__init__(parent)
        self.request = request
        self.result = None
        self.error = ""

    def run(self):
        _, kind, payload = self.request
        try:
            self.result = load_result(kind, payload, self.isInterruptionRequested)
        except InterruptedError:
            pass
        except Exception as error:
            # A Qt thread entry point cannot propagate exceptions to the GUI.
            self.error = str(error) or type(error).__name__


class AudioAnalysisResultLoader(QObject):
    completed = pyqtSignal(int, str, object, str)
    released = pyqtSignal()

    def __init__(self):
        # QApplication owns the loader through worker completion even if a parent
        # window is destroyed. No running QThread is owned by the viewer widget.
        super().__init__(QApplication.instance())
        self._thread = None
        self.pending = None
        self.generation = 0
        self.closing = False
        self.cache = SavedCsvCache()
        QApplication.instance().aboutToQuit.connect(self.shutdown)

    def submit(self, kind, payload):
        self.generation += 1
        if kind == "selection":
            payload = (*payload, self.cache)
        self.pending = (self.generation, kind, payload)
        if self._thread is not None:
            # The same WAV supplies both tabs. Let its decode finish and populate the
            # cache; the generation check still discards the old channel selection.
            _, active_kind, active = self._thread.request
            reuse = (kind == active_kind == "selection" and payload[0].waveform is not None
                     and payload[0].waveform == active[0].waveform)
            if not reuse:
                self._thread.requestInterruption()
        else:
            self._start_pending()
        return self.generation

    def _start_pending(self):
        request, self.pending = self.pending, None
        self._thread = _ReadThread(request, self)
        self._thread.finished.connect(self._finished, Qt.QueuedConnection)
        self._thread.start()

    def invalidate(self):
        self.generation += 1
        self.pending = None
        if self._thread is not None:
            self._thread.requestInterruption()
        return self.generation

    def _finished(self):
        thread, self._thread = self._thread, None
        thread.wait()
        generation, kind, _ = thread.request
        result, error = thread.result, thread.error
        thread.deleteLater()
        if self.closing:
            self.cache.clear()
            self.released.emit()
            self.deleteLater()
            return
        if generation == self.generation:
            self.completed.emit(generation, kind, result, error)
        # A completed handler may already have submitted the next request.
        if self.pending is not None and self._thread is None:
            self._start_pending()

    def cancel(self):
        if self.closing:
            return
        self.closing = True
        self.pending = None
        if self._thread is not None:
            self._thread.requestInterruption()
        else:
            self.cache.clear()
            self.released.emit()
            self.deleteLater()

    def shutdown(self):
        """Join only at application exit; ordinary window close never waits."""
        self.closing = True
        self.pending = None
        if self._thread is not None:
            self._thread.requestInterruption()
            self._thread.wait()
        self.cache.clear()
