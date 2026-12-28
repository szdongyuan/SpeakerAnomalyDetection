"""Read completed station files off the GUI thread and route waveform results."""
from pathlib import Path
from time import perf_counter

from PyQt5.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal

from base.vibration_recording import read_waveforms


class _WaveformJob(QRunnable):
    def __init__(self, key, station, channels, callback):
        super().__init__()
        self.key, self.station, self.channels, self.callback = key, station, channels, callback

    def run(self):
        try:
            values = read_waveforms(self.station.path, self.station.channels, self.channels)
        except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
            self.callback.emit(self.key, None, str(exc))
        else:
            self.callback.emit(self.key, values, "")


class WaveformPresenter(QObject):
    ready = pyqtSignal(object, object, str)

    def __init__(self, grid, matches_request):
        super().__init__()
        self.grid = grid
        self.matches_request = matches_request
        self.targets = []
        self.pending = {}
        self.cancelled_stations = set()
        self.revision = 0
        self.ready.connect(self._finish)

    def configure(self):
        self.targets.clear()
        self.revision += 1

    def uses_path(self, path):
        return any(key[-1] == path for key in self.pending)

    def show_rms(self, context, results):
        station, condition = context["station_id"], context["condition_id"]
        if station in self.cancelled_stations or not self.matches_request(context):
            return
        for row, column, target, key, _ in self.targets:
            if (target, key) == (station, condition):
                self.grid.set_vibration_rms(row, column, condition, results)

    def submit(self, result, timing=None):
        for station in result.stations:
            if station.station_id in self.cancelled_stations:
                continue
            targets = [t for t in self.targets if t[2:4] == (station.station_id, result.condition_id)]
            # The table supplies the RMS for the configured analysis interval.
            requested = {number: False for _, _, _, _, channels in targets for number, _ in channels}
            if not requested:
                continue
            key = (self.revision, result.request_id, station.station_id, result.condition_id, Path(station.path))
            if key in self.pending:
                continue
            self.pending[key] = targets, timing, perf_counter()
            QThreadPool.globalInstance().start(_WaveformJob(key, station, requested, self.ready))

    def _finish(self, key, values, error):
        targets, timing, submitted = self.pending.pop(key)
        revision, request, station, condition, _ = key
        if station in self.cancelled_stations or revision != self.revision or not self.matches_request(dict(
                request_id=request, station_id=station, condition_id=condition)):
            return
        if timing is not None:
            timing.mark("waveform_load_failed" if error else "waveform_loaded", since=submitted, station=station)
        for row, column, _, _, channels in targets:
            if error:
                self.grid.set_condition_state(row, column, condition, "波形不可用", error, clear=True)
            else:
                started = perf_counter()
                widget = self.grid.set_vibration_data(
                    row, column, condition, [values[number] for number, _ in channels])
                if timing is not None:
                    timing.observe_plot(widget, started, station, row, column)
