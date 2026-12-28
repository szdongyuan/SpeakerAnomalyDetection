"""Monotonic timings shared by one recording request and its station tasks."""
import logging
from dataclasses import dataclass
from time import perf_counter


@dataclass
class RoundTiming:
    play_at: float
    first_analysis_at: float | None = None
    tcp_at: float | None = None

    def analysis_started(self, at):
        if self.first_analysis_at is None or at < self.first_analysis_at:
            self.first_analysis_at = at


@dataclass(frozen=True)
class QueueTiming:
    round: RoundTiming
    round_id: str
    request_id: str
    queue: str
    condition: str
    play_at: float

    def observe_plot(self, widget, started, station, row, column):
        if widget is not None and widget.isVisible():
            widget.pending_result_paint = (self, started, station, f"{row + 1},{column + 1}")

    def mark(self, stage, at=None, *, since=None, station="-", cell="-", paint_started=None):
        at = perf_counter() if at is None else at

        def milliseconds(start):
            return "-" if start is None else f"{(at - start) * 1000:.3f}"

        logging.getLogger("core").info(
            "QueueTiming round=%s request=%s queue=%s condition=%s station=%s cell=%s "
            "stage=%s play_ms=%s stage_ms=%s since_tcp_ms=%s round_ms=%s paint_ms=%s",
            self.round_id, self.request_id, self.queue, self.condition, station, cell,
            stage, milliseconds(self.play_at), milliseconds(since), milliseconds(self.round.tcp_at),
            milliseconds(self.round.play_at), milliseconds(paint_started),
        )
