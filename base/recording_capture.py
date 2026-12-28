"""Child-local capture and WAV ownership. Importing this module opens no device.

``start`` and ``cancel`` never wait for native calls. The worker polls ``started``
and ``done`` and enforces its own process-level deadlines. ``wait`` is only for
non-GUI owners/tests. No callbacks, queues or raw audio are sent through IPC here.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
import os
import stat
import sys
import threading
import time

import numpy as np
import soundfile as sf

from base.log_manager import LogManager
from base.multichannel_waveform_session import MultichannelWaveformSession
from base.recording_final_envelope import FinalEnvelopeAccumulator
from base.recording_quality_accumulator import RecordingQualityAccumulator
from base.recording_input_device import validate_input_device
from base.recording_process_protocol import (
    RecordingCancelled, RecordingFailure, RecordingPreview, RecordingRequest, RecordingResult,
    RecordingFinalizationTiming, RecordingFinalEnvelope, RecordingQualityEvidence,
)
from base.station_wav_output import StationWavOutput
from base.streaming_file_writer import (
    SoundFileVirtualIO, StreamingWavWriter, WavWriterInitializationError, verify_wav_file,
)
from base.wav_calibration_metadata import (
    WavCalibrationMetadataAppendResult,
    WavCalibrationMetadataReadStatus,
    append_owned_recording_calibration_metadata_result,
    inspect_wav_calibration_metadata,
    normalize_wav_calibration_metadata,
    verify_recording_wav_identity,
)
from consts.recording_preview_consts import (
    MAIN_RECORDING_LIVE_MAX_POINTS,
    MAIN_RECORDING_FINAL_MAX_POINTS,
    MAIN_RECORDING_LIVE_WINDOW_SECONDS,
    PREVIEW_TIME_MODE_RELATIVE_LATEST,
)
from consts.vkinging_consts import VE_BACKEND
from consts.recording_result_consts import RECORDING_SAMPLE_DIGEST_ALGORITHM, RECORDING_FINAL_ENVELOPE_VERSION
from consts.wav_format_consts import WAV_PCM24_SUBTYPE


def capture_queue_capacity(sample_rate, channels, *, blocksize=2048, seconds=7.0):
    """Return (frames, bytes), excluding at most one consumer-owned callback block."""
    if sample_rate <= 0 or channels <= 0 or blocksize <= 0 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("queue dimensions and duration must be positive")
    frames = max(math.ceil(sample_rate * seconds), blocksize)
    return frames, frames * channels * np.dtype(np.float32).itemsize


def sounddevice_backend():
    # Set before the child first imports sounddevice; never use parent sd.default.
    os.environ["SD_ENABLE_ASIO"] = "1"
    import sounddevice
    return sounddevice


@dataclass(frozen=True)
class CaptureSlotState:
    """Request-local proof that VE capture and WAV writing have ended."""

    target_reached_at: float
    raw_frames: int
    adapter_released: bool
    writer_released: bool

    def __post_init__(self):
        if (type(self.target_reached_at) not in (int, float)
                or not math.isfinite(self.target_reached_at)
                or self.target_reached_at < 0):
            raise ValueError("target_reached_at must be a finite nonnegative time")
        if type(self.raw_frames) is not int or self.raw_frames <= 0:
            raise ValueError("raw_frames must be a positive integer")
        if type(self.adapter_released) is not bool or type(self.writer_released) is not bool:
            raise ValueError("capture-slot release flags must be booleans")


class RecordingCapture:
    def __init__(self, request: RecordingRequest, *, backend=None,
                 ve_stream_factory=None, startup_budget=None, on_retry=None,
                 writer_factory=StreamingWavWriter,
                 metadata_appender=append_owned_recording_calibration_metadata_result,
                 blocksize=2048, queue_seconds=None, diagnostics=None, stage_identity=None,
                 stage_ownership=None, stage_reservations=None):
        self.request = request
        self.stage_identity = stage_identity
        self.stage_ownership = stage_ownership
        self.stage_reservations = stage_reservations
        self.input_device = request.device
        self._backend = backend
        self._is_ve = request.device.get("backend") == VE_BACKEND
        self._diagnostics = diagnostics if self._is_ve else None
        self._consume_lane = (self._diagnostics.new_lane(request=request.request_id)
                              if self._diagnostics is not None else None)
        self._diagnostic_blocks = 0
        self._tail_started_ns = None
        # Request-local tail only; the shared helper's maxima span a generation.
        self._tail_stats = {}
        self._ve_stream_factory = ve_stream_factory
        self._startup_budget = startup_budget
        self._on_retry = on_retry
        self._native_stream = None
        self._writer_factory = writer_factory
        self._metadata_appender = metadata_appender
        self._blocksize = blocksize
        queue_options = {} if queue_seconds is None else {"seconds": queue_seconds}
        self.queue_capacity_frames, self.queue_capacity_bytes = capture_queue_capacity(
            request.sample_rate, len(request.channels), blocksize=blocksize, **queue_options)
        self.started = threading.Event()
        self.done = threading.Event()
        self.capture_slot_released = threading.Event()
        self.capture_slot = None
        self._wake = threading.Event()
        self._cancelled = threading.Event()
        self._stop_requested = threading.Event()
        self._queue_lock = threading.Lock()
        self._waveform_lock = threading.Lock()
        self._blocks = deque()
        self._queued_frames = 0
        self.raw_frames = 0
        self.consumed_frames = 0
        self._sample_digest = hashlib.sha256() if request.purpose != "main" else None
        self._target_sample_arrival = None
        self._first_block_at = None
        # Keep high-resolution measurements independent of the full-cycle scheduling clock.
        self._first_input_perf = None
        self._capture_interval = None
        self.sample_timing = None
        self._file_closed_at = None
        self.written_frames = 0
        self._final_frames = 0
        self.outcome = None
        self._failure = None
        self._thread = None
        self._stream = None
        self._native_start_failed = False
        self._writer = None
        self._station_output = None
        self._station_file_identities = {}
        self._writer_finalization_logs = []
        self._cleanup_errors = []
        self._stream_close_diagnostics = ()
        self._stream_close_attempted = False
        self._writer_close_attempted = False
        self._adapter_released = False
        self._writer_released = False
        self._handles_released = True
        self._unreleased_finalization_handles = []
        self._owned_temporary_paths = set()
        self._owned_temporary_identities = {}
        self._stage = "starting"
        self._warnings = []
        self._status_warning = None
        self._logger = LogManager.set_log_handler("core")
        self._last_callback_warning = None
        self._last_queue_wait_warning = None
        self._callback_queue_wait = None
        self._effective_trim = request.trim_samples if request.purpose == "main" else 0
        # For a known overlarge trim, finalization retains all audio too.
        if self._effective_trim >= request.target_samples:
            self._effective_trim = 0
        self._final_envelope = None
        self._quality = None
        self._display_error = None
        self._envelope_seconds = 0.0
        if request.purpose == "main" and request.station_group is None:
            if self._is_ve:
                self._ve_file_limits = np.array(
                    [ch["range_max"] for ch in request.calibration_metadata["recorded_channels"]], dtype=np.float32,
                )
            self._quality = RecordingQualityAccumulator(len(request.channels), 1.0 if self._is_ve else None)
            try:
                self._final_envelope = FinalEnvelopeAccumulator(
                    request.target_samples - self._effective_trim, len(request.channels),
                    MAIN_RECORDING_FINAL_MAX_POINTS)
            except Exception as exc:
                # Display allocation is optional; quality and saved audio remain authoritative.
                self._disable_final_envelope(exc)
        self._preview_enabled = request.effective_streaming
        self._waveforms = None
        if self._preview_enabled:
            try:
                self._waveforms = MultichannelWaveformSession(
                    max_points=MAIN_RECORDING_LIVE_MAX_POINTS,
                    rolling_window_seconds=(
                        MAIN_RECORDING_LIVE_WINDOW_SECONDS
                        if request.preview_time_mode == PREVIEW_TIME_MODE_RELATIVE_LATEST
                        else None
                    ),
                )
                self._waveforms.begin(
                    channels=request.channels,
                    sample_rate=request.sample_rate,
                    startup_trim_samples=self._effective_trim,
                )
            except Exception as exc:
                # Preview setup is optional and cannot own authoritative capture.
                self._disable_preview(exc)

    @property
    def queued_frames(self):
        with self._queue_lock:
            return self._queued_frames

    @property
    def started_at(self):
        """Native start time, not worker-poll time; None for legacy capture."""
        return self._native_stream.started_at if self._native_stream is not None else None

    def progress_snapshot(self):
        """Keep final native progress after the active stream has been closed."""
        if self._native_stream is None:
            return None
        snapshot = self._native_stream.progress_snapshot
        return snapshot() if callable(snapshot) else snapshot

    @property
    def native_diagnostics(self):
        return self._native_stream.diagnostics if self._native_stream is not None else ()

    def start(self):
        if self._thread is not None:
            raise RuntimeError("a capture can only be started once")
        self._thread = threading.Thread(target=self._run, name=f"capture-{self.request.request_id}", daemon=True)
        self._thread.start()

    def cancel(self):
        self._cancelled.set()
        self._stop_requested.set()
        self._wake.set()
        if self.stage_ownership is not None:
            self.stage_ownership.cancel()

    def wait(self, timeout=None):
        if not self.done.wait(timeout):
            raise TimeoutError(f"capture {self.request.request_id} is still {self._stage}")
        return self.outcome

    def join(self, timeout=0):
        """Confirm thread exit; ``done`` alone is published just before return."""
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    @property
    def stream_closed(self):
        """Read after joining: no stream remains with uncertain native ownership."""
        return self._stream is None

    @property
    def retryable_device_failure(self):
        """Read after joining: a native open/start failed without owning audio."""
        return (self._native_start_failed and not self._is_ve
                and isinstance(self.outcome, RecordingFailure)
                and self.outcome.stage == "device" and self._handles_released
                and not self._cancelled.is_set() and not self.started.is_set()
                and self.raw_frames == self.written_frames == 0
                and self.stream_closed and self._writer is None
                and self._writer_released)

    def verify_retry_station_files(self):
        """The next attempt can reset only the same reserved WAVs after all closes."""
        if self.request.station_group is None:
            return
        if (not self.retryable_device_failure or not self.stage_reservations
                or self._station_file_identities != self.stage_reservations):
            raise OSError("recording attempt cannot prove ownership of all station WAVs")
        self._verify_stage_identity()
        for path, identity in self.stage_reservations.items():
            verify_wav_file(path, identity)

    def snapshot(self, *, generation, sequence):
        """Copy only the selected bounded envelope; skip a busy consumer."""
        if not self._preview_enabled or self._waveforms is None:
            return None
        with self._diagnostic_phase("snapshot"):
            return self._snapshot(generation=generation, sequence=sequence)

    def _snapshot(self, *, generation, sequence):
        with self._diagnostic_phase("waveform_lock_wait", emit_slow=False):
            acquired = self._waveform_lock.acquire(blocking=False)
        if not acquired:
            return None
        preview_error = None
        try:
            with self._diagnostic_phase("waveform_lock_hold", emit_slow=False):
                snapshots = tuple(self._waveforms.snapshots().values())
                return RecordingPreview(
                    self.request.request_id, generation, sequence,
                    snapshots[0].sample_stop, self.request.channels,
                    snapshots, self.request.preview_time_mode)
        except Exception as exc:
            # Presentation boundary: reducer/snapshot faults disable preview only.
            preview_error = exc
            return None
        finally:
            self._waveform_lock.release()
            if preview_error is not None:
                self._disable_preview(preview_error)

    @contextmanager
    def _diagnostic_phase(self, stage, *, emit_slow=True):
        diagnostic = self._diagnostics
        if diagnostic is None:
            yield
            return
        token = diagnostic.begin(stage, request=self.request.request_id)
        try:
            yield
        finally:
            diagnostic.end(token, emit_slow=emit_slow)

    def _diagnostic_milestone(self, stage, **fields):
        if self._diagnostics is None:
            return
        progress = self.progress_snapshot()
        self._diagnostics.milestone(
            stage, request=self.request.request_id,
            target_samples=self.request.target_samples, raw_frames=self.raw_frames,
            consumed_frames=self.consumed_frames, written_frames=self.written_frames,
            queued_frames=self.queued_frames, adapter_released=self._adapter_released,
            writer_released=self._writer_released,
            target_reached_at=(progress.last_frame_at if progress is not None
                               and progress.frames == self.request.target_samples else None),
            **fields)

    def _diagnostic_tail_summary(self):
        if self._diagnostics is None:
            return
        fields = {}
        for stage, values in self._tail_stats.items():
            for name, value in zip(("count", "total_ns", "max_ns", "max_start_ns", "max_end_ns"), values):
                fields[f"{stage}_{name}"] = value
        self._diagnostics.milestone(
            "capture_tail", request=self.request.request_id,
            scope="request_tail", tail_started_ns=self._tail_started_ns, **fields)
        self._diagnostics.summary("capture_summary", request=self.request.request_id,
                                  scope="generation_cumulative", capture_detail_stride=32,
                                  capture_max_scope="sampled_plus_all_slow",
                                  tail_started_ns=self._tail_started_ns)

    def _disable_preview(self, exc):
        if self._preview_enabled:
            self._preview_enabled = False
            self._waveforms = None
            self._warnings.append(f"preview disabled: {exc}")
            self._logger.exception("Preview failed for %s", self.request.request_id,
                                   exc_info=(type(exc), exc, exc.__traceback__))

    def _disable_final_envelope(self, exc):
        self._final_envelope = None
        self._display_error = f"{type(exc).__name__}: {exc}"[:1024]
        self._logger.exception("Final envelope failed for %s", self.request.request_id,
                               exc_info=(type(exc), exc, exc.__traceback__))

    def _fail(self, stage, message):
        with self._queue_lock:
            if self._failure is None:
                self._failure = (stage, message)
        self._stop_requested.set()
        self._wake.set()

    def _accept(self, indata, frames, status):
        if self._stop_requested.is_set():
            return None
        if getattr(status, "input_overflow", False):
            identity = self.request.device["machine_id"] if self._is_ve else self.request.device["index"]
            self._fail("capture", f"input overflow on device {identity}")
            return None
        if status and self._status_warning is None:
            self._status_warning = str(status)
        if (not isinstance(indata, np.ndarray) or indata.ndim != 2 or indata.shape[0] != frames
                or indata.shape[1] <= max(self.request.channels) or frames <= 0
                or (self._is_ve and type(frames) is not int)):
            self._fail("capture", "driver input shape does not match frame/channel contract")
            return None
        wait_started = time.perf_counter() if self._is_ve else None
        self._queue_lock.acquire()
        wait_finished = time.perf_counter() if self._is_ve else None
        try:
            if self._stop_requested.is_set():
                return None
            accepted = min(frames, self.request.target_samples - self.raw_frames)
            if self._queued_frames + accepted > self.queue_capacity_frames:
                self._failure = ("capture", f"audio queue capacity exceeded ({self.queue_capacity_bytes} bytes)")
                self._stop_requested.set()
                self._wake.set()
                return None
            # Driver memory is borrowed. Never queue a view of it.
            with np.errstate(over="ignore", invalid="ignore"):
                owned = np.array(indata[:accepted, self.request.channels], dtype=np.float32, order="C", copy=True)
            if self._is_ve and not np.isfinite(owned).all():
                self._failure = ("capture", "driver returned non-finite float32 voltage samples")
                self._stop_requested.set()
                self._wake.set()
                return None
            self._blocks.append(owned)
            self._queued_frames += accepted
            if self.raw_frames == 0:
                if self.request.report_capture_timing:
                    self._first_block_at = time.monotonic()
                if self.request.station_group is not None:
                    self._first_input_perf = time.perf_counter()
            self.raw_frames += accepted
            if self.raw_frames == self.request.target_samples:
                self._target_sample_arrival = time.monotonic()
                if self._first_input_perf is not None:
                    self._capture_interval = (self._first_input_perf, time.perf_counter())
                if self.request.report_capture_timing:
                    self.sample_timing = (self._first_block_at, self._target_sample_arrival)
                self._stop_requested.set()
        finally:
            self._queue_lock.release()
            if wait_started is not None:
                self._callback_queue_wait = wait_finished - wait_started
        self._wake.set()
        return owned

    def _input_callback(self, indata, frames, time_info, status):
        started = time.perf_counter() if self._is_ve else None
        self._callback_queue_wait = None
        try:
            self._accept(indata, frames, status)
        except Exception as exc:
            # PortAudio otherwise suppresses callback exceptions. Record once and
            # wake the owner to stop/close before optional logger delivery.
            self._fail("capture", f"audio callback failed: {exc}")
            if self._is_ve:
                try:
                    self._logger.exception("VE audio_callback_failed request=%s", self.request.request_id)
                except Exception:
                    # Keep the original capture failure if the borrowed logger fails.
                    pass
        finally:
            if started is not None:
                finished = time.perf_counter()
                queue_wait = self._callback_queue_wait
                if (queue_wait is not None and queue_wait >= .1
                        and (self._last_queue_wait_warning is None
                             or finished - self._last_queue_wait_warning >= 5)):
                    self._last_queue_wait_warning = finished
                    try:
                        self._logger.warning(
                            "VE callback_queue_wait_slow request=%s elapsed_ms=%.3f",
                            self.request.request_id, queue_wait * 1000)
                    except Exception:
                        # Queue lock is released and any capture failure is already latched.
                        pass
                if (finished - started >= .1 and (self._last_callback_warning is None
                        or finished - self._last_callback_warning >= 5)):
                    self._last_callback_warning = finished
                    try:
                        self._logger.warning("VE audio_callback_slow request=%s elapsed_ms=%.3f",
                                             self.request.request_id, (finished - started) * 1000)
                    except Exception:
                        # Optional logging cannot stop healthy capture or replace its failure.
                        pass

    def _create_writer(self, path, *, sample_rate, channels):
        options = {}
        if self.stage_reservations is not None:
            options["reserved_identity"] = self.stage_reservations[path]
        elif self.request.station_group is not None and self._writer_factory is StreamingWavWriter:
            # Preserve the path-based injected factory signature. The default
            # grouped writer takes exclusive ownership at the filesystem.
            options["exclusive"] = True
        try:
            writer = self._writer_factory(path, sample_rate=sample_rate, channels=channels, **options)
        except WavWriterInitializationError as exc:
            if exc.file_identity is not None and self.request.station_group is not None:
                self._station_file_identities[path] = exc.file_identity
            if exc.handles:
                self._handles_released = False
                self._unreleased_finalization_handles.extend((exc.path, handle) for handle in exc.handles)
            raise
        if self.request.station_group is not None:
            identity = getattr(writer, "file_identity", None)
            if identity is not None:
                self._station_file_identities[path] = identity
        if isinstance(writer, StreamingWavWriter):
            # Capture reports writer failures after closing all files. The
            # base policy does not dispatch to optional subclass diagnostics.
            StreamingWavWriter.defer_finalization_log(writer)
        return writer

    def _verify_stage_identity(self):
        if self.stage_identity is None:
            return
        path = self.request.path
        info = os.lstat(path)
        attributes = getattr(info, "st_file_attributes", 0)
        if (not stat.S_ISDIR(info.st_mode) or attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or (info.st_dev, info.st_ino) != self.stage_identity):
            raise OSError(f"station staging directory identity changed: {path}")

    def _open_writer(self):
        req = self.request
        self._stage = "open_wav"
        started = time.perf_counter()
        self._logger.info("Recording timing request=%s process=child stage=wav_open event=begin", req.request_id)
        if req.station_group is None:
            self._writer = self._create_writer(req.path, sample_rate=req.sample_rate, channels=len(req.channels))
        else:
            self._verify_stage_identity()
            range_max = req.device["input_config"]["range_max"] if self._is_ve else None
            self._station_output = StationWavOutput(req, range_max)
            self._station_output.open(self._create_writer, self._cancelled.is_set,
                                      reserved=self.stage_reservations is not None)
        self._logger.info("Recording timing request=%s process=child stage=wav_open event=end seconds=%.6f",
                          req.request_id, time.perf_counter() - started)
        if self.stage_ownership is not None and not self._cancelled.is_set():
            self.stage_ownership.publish(self.stage_file_evidence(include_temporary=False))
        self._stage = "device"

    def _open(self):
        req = self.request
        self._stage = "device"
        if self._is_ve:
            from base.vkinging_capture import VkingingInputStream

            self._open_writer()
            if self._cancelled.is_set():
                return
            factory = self._ve_stream_factory or VkingingInputStream
            startup_options = {}
            if self._startup_budget is not None:
                startup_options["startup_budget"] = self._startup_budget
            if self._on_retry is not None:
                startup_options["on_retry"] = self._on_retry
            started = time.perf_counter()
            self._logger.info("Recording timing request=%s process=child stage=bind event=begin", req.request_id)
            self._stream = self._native_stream = factory(
                request=req, callback=self._input_callback, fail=self._fail,
                stop_event=self._stop_requested, **startup_options,
            )
            self._logger.info("Recording timing request=%s process=child stage=bind event=end seconds=%.6f",
                              req.request_id, time.perf_counter() - started)
            started = time.perf_counter()
            self._logger.info("Recording timing request=%s process=child stage=start event=begin", req.request_id)
            if not self._cancelled.is_set() and self._stream.start():
                self.started.set()
            self._logger.info("Recording timing request=%s process=child stage=start event=end seconds=%.6f",
                              req.request_id, time.perf_counter() - started)
            return
        if self._backend is None:
            self._backend = sounddevice_backend()
        self.input_device = validate_input_device(self._backend, self.input_device, req.channels)
        self._open_writer()
        if self._cancelled.is_set():
            return
        config = dict(samplerate=req.sample_rate, dtype="float32", blocksize=self._blocksize)
        try:
            started = time.perf_counter()
            self._logger.info("Recording timing request=%s process=child stage=bind event=begin", req.request_id)
            self._stream = self._backend.InputStream(**config, channels=max(req.channels) + 1,
                                                     device=self.input_device["index"], callback=self._input_callback)
            self._logger.info("Recording timing request=%s process=child stage=bind event=end seconds=%.6f",
                              req.request_id, time.perf_counter() - started)
            if not self._cancelled.is_set():
                started = time.perf_counter()
                self._logger.info("Recording timing request=%s process=child stage=start event=begin", req.request_id)
                self._stream.start()
                self._logger.info("Recording timing request=%s process=child stage=start event=end seconds=%.6f",
                                  req.request_id, time.perf_counter() - started)
                self.started.set()
        except Exception:
            # Native open/start may raise backend-specific exceptions. Record the
            # source, then let the capture boundary diagnose and close all handles.
            self._native_start_failed = True
            raise

    def _pop_block(self):
        with self._queue_lock:
            if not self._blocks:
                return None
            block = self._blocks.popleft()
            self._queued_frames -= len(block)
            return block

    def _consume(self, block):
        lane = self._consume_lane
        if lane is None:
            self._consume_block(block)
            return
        self._diagnostic_blocks += 1
        measured = self._tail_started_ns is not None or self._diagnostic_blocks % 32 == 1
        phase = lane.enter("consume")
        intervals = []
        try:
            self._consume_block(block, lane, phase, intervals)
        finally:
            ended = lane.perf_ns()
            lane.active = None
            # A slow sub-operation necessarily makes the complete consume slow.
            # Aggregate after all business locks, retaining every slow interval.
            if measured or ended - phase[1] >= 100_000_000:
                intervals.append((phase, ended))
                for current, end in intervals:
                    elapsed = lane.finish(current, ended_ns=end)
                    self._record_tail(current[0], current[1], elapsed)

    def _record_tail(self, stage, started, elapsed):
        if self._tail_started_ns is None or started < self._tail_started_ns:
            return
        stats = self._tail_stats.setdefault(stage, [0, 0, 0, 0, 0])
        stats[0] += 1
        stats[1] += elapsed
        if elapsed > stats[2]:
            stats[2:] = [elapsed, started, started + elapsed]

    def _consume_block(self, block, lane=None, consume_phase=None, intervals=None):
        self._stage = "write"
        skip = min(len(block), max(0, self._effective_trim - self.consumed_frames))
        self.consumed_frames += len(block)
        retained = block[skip:]
        if len(retained):
            if self.written_frames == 0:
                self._logger.info("Recording timing request=%s process=child stage=first_data",
                                  self.request.request_id)
            if self._is_ve and self._station_output is None and self.request.purpose == "main":
                retained = retained / self._ve_file_limits
            writer = self._station_output if self._station_output is not None else self._writer
            if lane is None:
                quantized = writer.write_chunk(retained)
            else:
                # Publish an immutable current phase; count complete blocks
                # once in _consume, not a dictionary counter per sub-stage.
                lane.active = phase = ("write", lane.perf_ns())
                try:
                    quantized = writer.write_chunk(retained)
                finally:
                    intervals.append((phase, lane.perf_ns()))
                    lane.active = consume_phase
            self.written_frames += len(retained)
            self._final_frames = self.written_frames
            if self._station_output is not None:
                return
            if (not isinstance(quantized, np.ndarray) or quantized.dtype != np.float32
                    or quantized.shape != retained.shape):
                raise ValueError("writer must return saved float32 samples with the retained shape")
            if self._quality is not None:
                self._quality.append(quantized)
                if self._final_envelope is not None:
                    started = time.perf_counter()
                    try:
                        self._final_envelope.append(quantized)
                    except Exception as exc:
                        # Reducer/allocation boundary: abandon display, continue WAV and quality.
                        self._disable_final_envelope(exc)
                    finally:
                        self._envelope_seconds += time.perf_counter() - started
            else:
                self._sample_digest.update(quantized.astype("<f4", copy=False).tobytes(order="C"))
        if self._preview_enabled and self._waveforms is not None:
            preview_error = None
            if lane is not None:
                lane.active = waiting = ("waveform_lock_wait", lane.perf_ns())
            self._waveform_lock.acquire()
            if lane is not None:
                lane.active = holding = ("waveform_lock_hold", lane.perf_ns())
            try:
                try:
                    self._waveforms.append(block)
                except Exception as exc:
                    # A display reducer is not an audio-integrity dependency.
                    preview_error = exc
            finally:
                self._waveform_lock.release()
                if lane is not None:
                    intervals.append((holding, lane.perf_ns()))
                    intervals.append((waiting, holding[1]))
                    lane.active = consume_phase
            if preview_error is not None:
                self._disable_preview(preview_error)

    def _close_stream(self):
        stream = self._stream
        if stream is None or self._stream_close_attempted:
            return
        self._stream_close_attempted = True
        self._diagnostic_milestone("close_stream_begin")
        try:
            with self._diagnostic_phase("close_stream"):
                self._close_stream_once(stream)
        finally:
            self._diagnostic_milestone("close_stream_end", status=(
                "success" if self._stream is None else "error"))

    def _close_stream_once(self, stream):
        released = True
        operations = [stream.stop]
        if not self._is_ve:
            operations.append(stream.close)
        for operation in operations:
            try:
                operation()
            except Exception as exc:
                # Native backend cleanup can raise arbitrary backend exceptions;
                # still attempt close after stop fails, and forbid successful delivery.
                self._handles_released = False
                released = False
                self._fail("close_stream", str(exc))
                self._cleanup_errors.append(("Stream cleanup failed for %s", (self.request.request_id,), exc))
        if self._is_ve:
            if stream.handles_released:
                try:
                    stream.close()
                except Exception as exc:
                    released = False
                    self._handles_released = False
                    self._fail("close_stream", str(exc))
                    self._cleanup_errors.append(("Stream cleanup failed for %s", (self.request.request_id,), exc))
            else:
                released = False
                self._handles_released = False
                if not (self._cancelled.is_set() and not self.started.is_set()
                        and self._failure is None):
                    self._fail("close_stream", "VE native handles are not released: " + "; ".join(stream.diagnostics))
                # A cancelled cold start can return while its revoked owner is
                # still cleaning up. Keep ownership unconfirmed, but preserve
                # cancellation so the parent can protect older finalizers and
                # defer retirement. Actual native failures still win above.
            self._stream_close_diagnostics = tuple(stream.diagnostics)
            self._adapter_released = released and stream.handles_released
        else:
            self._adapter_released = released
        if released:
            self._stream = None

    def _close_writer(self):
        if ((self._writer is None and self._station_output is None)
                or self._writer_close_attempted):
            return
        self._writer_close_attempted = True

        def close_one(writer, path, label=""):
            try:
                writer.finalize()
            except Exception as exc:
                # Record uncertain release now. Report errors only after every
                # writer had a chance to close, even if the sink blocks.
                self._handles_released = False
                self._unreleased_finalization_handles.append((path, writer))
                self._fail("close_wav", f"{label}{exc}")
                self._cleanup_errors.append(("WAV close failed for %s (%s)", (self.request.request_id, path), exc))
                return False
            if isinstance(writer, StreamingWavWriter):
                self._writer_finalization_logs.append(writer)
            return True

        self._diagnostic_milestone("close_wav_begin")
        try:
            with self._diagnostic_phase("close_wav"):
                if self._station_output is not None:
                    released = self._station_output.finalize(close_one)
                    self._writer_released = released and not self._unreleased_finalization_handles
                else:
                    self._writer_released = close_one(self._writer, self.request.path)
                    if self._writer_released:
                        self._writer = None
        finally:
            self._diagnostic_milestone("close_wav_end", status=(
                "success" if self._writer_released else "error"), finalize_returned=self._writer_released)

    def _log_terminal_error(self, message, *args, exc):
        try:
            self._logger.error(message, *args, exc_info=exc)
        except Exception as log_error:
            # Terminal state is already latched. Preserve the primary error
            # and include the failed delivery in the returned diagnosis.
            with self._queue_lock:
                stage, failure = self._failure
                self._failure = (stage, f"{failure} (capture diagnostic failed: {log_error})")

    def _emit_cleanup_diagnostics(self):
        errors, self._cleanup_errors = self._cleanup_errors, []
        for message, args, exc in errors:
            self._log_terminal_error(message, *args, exc=exc)
        diagnostics, self._stream_close_diagnostics = self._stream_close_diagnostics, ()
        for diagnostic in diagnostics:
            try:
                self._logger.warning("VE capture %s: %s", self.request.request_id, diagnostic)
            except Exception as exc:
                # The diagnostic sink cannot change the stream's release proof.
                self._warnings.append(f"VE stream cleanup diagnostic failed: {type(exc).__name__}: {exc}"[:512])
        writers = self._writer_finalization_logs
        self._writer_finalization_logs = []
        for writer in writers:
            try:
                writer.emit_finalization_log()
            except Exception as exc:
                # External optional logger boundary, after proven physical close.
                # Retain one bounded warning per writer without a recursive log.
                self._warnings.append(f"WAV finalization log failed: {type(exc).__name__}: {exc}"[:512])

    def _publish_capture_slot(self):
        if (self.capture_slot_released.is_set()
                or not self._adapter_released or not self._writer_released
                or self.raw_frames != self.request.target_samples
                or self.queued_frames != 0
                or (not self._is_ve and (self._failure is not None or self._cancelled.is_set()))):
            return
        if self._is_ve:
            progress = self.progress_snapshot()
            if (progress is None or progress.frames != self.raw_frames
                    or progress.last_frame_at is None):
                return
            end = progress.last_frame_at
        else:
            if self.sample_timing is None:
                return
            end = self.sample_timing[1]
        self.capture_slot = CaptureSlotState(
            target_reached_at=end,
            raw_frames=self.raw_frames,
            adapter_released=True,
            writer_released=True,
        )
        self.capture_slot_released.set()
        self._diagnostic_milestone("capture_slot_published")

    def _discard_failed_blocks(self):
        with self._queue_lock:
            self._blocks.clear()
            self._queued_frames = 0

    def _run(self):
        capture_error = None
        try:
            if not self._cancelled.is_set():
                self._open()
            while not self._stop_requested.is_set():
                self._wake.wait()
                self._wake.clear()
                while not self._stop_requested.is_set():
                    block = self._pop_block()
                    if block is None:
                        break
                    self._consume(block)
            self._stage = "finalizing"
            self._tail_started_ns = time.perf_counter_ns()
            self._diagnostic_milestone("finalizing")
            self._close_stream()
            self._diagnostic_milestone("final_drain_begin")
            try:
                with self._diagnostic_phase("final_drain"):
                    while self._writer is not None or self._station_output is not None:
                        block = self._pop_block()
                        if block is None:
                            break
                        self._consume(block)
            finally:
                self._diagnostic_milestone("final_drain_end", status=(
                    "success" if sys.exception() is None else "error"))
            self._close_writer()
            file_closed_at = time.monotonic()
            self._publish_capture_slot()
            if self._target_sample_arrival is not None and self._file_closed_at is None:
                self._file_closed_at = file_closed_at
            self._emit_cleanup_diagnostics()
            if (self._file_closed_at is not None and self._failure is None
                    and not self._cancelled.is_set()):
                # Cancellation has a bounded worker shutdown deadline. Avoid
                # optional file-log I/O after its cleanup has already begun.
                self._logger.info("Recording timing request=%s process=child stage=target_samples child_monotonic=%.6f",
                    self.request.request_id, self._target_sample_arrival)
                self._logger.info("Recording timing request=%s process=child stage=drain_file_close seconds=%.6f",
                    self.request.request_id, self._file_closed_at - self._target_sample_arrival)
            if self._failure is None:
                self._finish_audio()
        except Exception as exc:
            # Capture thread's external device/file boundary. Unexpected backend,
            # writer and validator faults become one diagnostic failure, never success.
            self._fail(self._stage, str(exc))
            capture_error = exc
        finally:
            self._stop_requested.set()
            self._close_stream()
            if self._failure is not None:
                self._discard_failed_blocks()
            self._close_writer()
            self._publish_capture_slot()
            self._emit_cleanup_diagnostics()
            if capture_error is not None:
                self._log_terminal_error("Capture %s failed during %s (%s)",
                                         self.request.request_id, self._stage, self.request.path,
                                         exc=capture_error)
            if self._failure is not None:
                stage, message = self._failure
                self.outcome = RecordingFailure(self.request.request_id, stage, self.request.path,
                                                message, self.raw_frames, self.written_frames,
                                                self._handles_released,
                                                cleanup_paths=tuple(sorted(self._owned_temporary_paths)),
                                                owned_stage_files=self.stage_file_evidence())
            elif self._cancelled.is_set():
                self.outcome = RecordingCancelled(self.request.request_id, self.request.path,
                                                  self.raw_frames, self._final_frames,
                                                  handles_released=self._handles_released,
                                                  cleanup_paths=tuple(sorted(self._owned_temporary_paths)),
                                                  owned_stage_files=self.stage_file_evidence())
            self.done.set()
            if self._consume_lane is not None:
                self._consume_lane.close()
            self._diagnostic_tail_summary()

    def stage_file_evidence(self, *, include_temporary=True):
        identities = self._station_file_identities
        if include_temporary:
            identities = self._owned_temporary_identities | identities
        return tuple((path, *identity) for path, identity in identities.items())

    def _finish_audio(self):
        req = self.request
        self._stage = "counts"
        if self.raw_frames != self.consumed_frames:
            raise ValueError("accepted and consumed raw frame counts differ")
        if self.written_frames != max(0, self.consumed_frames - self._effective_trim):
            raise ValueError("written frame count differs from streaming trim")
        if self._cancelled.is_set():
            return
        if self.raw_frames != req.target_samples:
            raise ValueError("recording ended before its target sample count")
        quality = None
        station_files = ()
        files = ((req.path, len(req.channels), req.calibration_metadata, ""),)
        if self._station_output is not None:
            stations = self._station_output.files
            station_files = tuple(station.descriptor for station in stations)
            files = tuple(
                (station.descriptor.path, len(station.columns), station.metadata, station.label)
                for station in stations
            )
            for station in stations:
                self._check_quality(station.quality, station.label)
        elif self._quality is not None:
            quality = self._check_quality(self._quality)
        self._stage = "read_wav"
        for path, channel_count, _, label in files:
            self._check_wav(path, channel_count, label)
        if req.purpose == "main" and req.trim_samples >= self.raw_frames:
            self._warnings.append("startup trim skipped: trim is not smaller than recorded audio")
        if self._cancelled.is_set():
            return
        metadata_started = time.monotonic()
        metadata_appended = req.purpose == "main"
        if req.purpose == "main":
            self._stage = "metadata"
            metadata_appended = self._finalize_metadata(files)
            if metadata_appended is None:
                return
        # Metadata append/readback may outlast a cancellation request. Preserve
        # its ownership and error checks above, then avoid optional success I/O
        # while the worker is completing bounded cancellation cleanup.
        if self._cancelled.is_set():
            return
        metadata_seconds = time.monotonic() - metadata_started
        self._logger.info("Recording timing request=%s process=child stage=metadata seconds=%.6f applicable=%s",
            req.request_id, metadata_seconds, req.purpose == "main")
        if self._status_warning:
            self._warnings.append(self._status_warning)
        final_envelope = None
        if quality is not None:
            started = time.perf_counter()
            columns = ()
            if self._final_envelope is not None:
                try:
                    columns = self._final_envelope.finish()
                except Exception as exc:
                    # Final display materialization can fail independently of saved audio.
                    self._disable_final_envelope(exc)
            self._final_envelope = None
            final_envelope = RecordingFinalEnvelope(
                RECORDING_FINAL_ENVELOPE_VERSION, self.written_frames, req.channels,
                columns, self._display_error,
                RecordingQualityEvidence(quality.count, quality.status, quality.peak,
                                         quality.rms, quality.variance, quality.voltage_finite))
            self._logger.info(
                "Recording timing request=%s process=child stage=final_envelope accumulate_seconds=%.6f materialize_seconds=%.6f",
                req.request_id, self._envelope_seconds, time.perf_counter() - started)
        timing = None
        if self._target_sample_arrival is not None and self._file_closed_at is not None:
            timing = RecordingFinalizationTiming(
                self._file_closed_at - self._target_sample_arrival, metadata_seconds,
                time.monotonic() - self._target_sample_arrival)
            self._logger.info("Recording timing request=%s process=child stage=descriptor_ready target_elapsed_seconds=%.6f",
                req.request_id, timing.target_to_descriptor)
        self.outcome = RecordingResult(req.request_id, req.purpose, req.path, req.sample_rate,
                                       req.channels, self.raw_frames, self.written_frames, metadata_appended,
                                       tuple(self._warnings),
                                       cleanup_paths=tuple(sorted(self._owned_temporary_paths)),
                                       digest_algorithm=(RECORDING_SAMPLE_DIGEST_ALGORITHM if self._sample_digest is not None else None),
                                       sample_digest=(self._sample_digest.hexdigest() if self._sample_digest is not None else None),
                                       finalization_timing=timing, final_envelope=final_envelope,
                                       station_files=station_files,
                                       capture_interval=self._capture_interval,
                                       owned_stage_files=self.stage_file_evidence())

    def _check_quality(self, accumulator, label=""):
        self._stage = "quality"
        quality = accumulator.finish(self.request.validation_thresholds.to_dict())
        if quality.status == "failed":
            raise ValueError(f"{label}{quality.reason} {quality.detail}")
        return quality

    def _check_wav(self, path, channel_count, label, *, after_metadata=False):
        with self._finalization_file(path) as source:
            if (source.subtype != WAV_PCM24_SUBTYPE or source.samplerate != self.request.sample_rate
                    or source.channels != channel_count or len(source) != self.written_frames
                    or (self._station_output is not None and source.format != "WAV")):
                message = ("WAV audio became invalid during metadata finalization" if after_metadata
                           else "saved WAV shape, rate or PCM24 format differs from request")
                raise ValueError(f"{label}{message}")

    def _finalize_metadata(self, files):
        # One slot per closed WAV, never per input channel. Only the capture
        # thread adopts handles, reports failures and verifies the finished group.
        results = [None] * len(files)

        def append(index):
            if not self._cancelled.is_set():
                path, _, snapshot, _ = files[index]
                results[index] = self._append_metadata(path, snapshot)

        try:
            if len(files) == 1:
                append(0)
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(files)), thread_name_prefix="wav-metadata") as pool:
                    list(pool.map(append, range(len(files))))
        finally:
            # Even on cancellation or an exception, join all writers before
            # collecting ownership. One failure must not hide another open file.
            for (_, _, _, label), result in zip(files, results, strict=True):
                if isinstance(result, WavCalibrationMetadataAppendResult):
                    self._adopt_metadata_result(result, label)

        if self._failure is not None:
            return None
        complete = True
        for file, result in zip(files, results, strict=True):
            if result is None and self._cancelled.is_set():
                continue
            appended = result.appended if isinstance(result, WavCalibrationMetadataAppendResult) else bool(result)
            self._verify_metadata(*file, appended)
            if self._failure is not None:
                return None
            complete = complete and appended
        return complete

    def _append_metadata(self, path, snapshot):
        metadata = snapshot.to_dict() if snapshot is not None else None
        expected_identity = self._station_file_identities.get(path)
        identity_options = {} if expected_identity is None else {"expected_file_identity": expected_identity}
        append_options = (
            identity_options if self._metadata_appender is append_owned_recording_calibration_metadata_result else {}
        )
        return self._metadata_appender(path, metadata, logger=self._logger, **append_options)

    def _adopt_metadata_result(self, result, label):
        self._owned_temporary_paths.update(result.cleanup_paths)
        if self.request.station_group is not None:
            for temporary, device, inode in result.cleanup_file_identities:
                if temporary in result.cleanup_paths:
                    self._owned_temporary_identities[temporary] = (device, inode)
        self._unreleased_finalization_handles.extend(result.retained_handles)
        self._warnings.extend(result.close_errors)
        self._warnings.extend(result.rollback_errors)
        if not result.handles_released or result.retained_handles:
            self._handles_released = False
            self._fail("metadata", label + (
                result.primary_error or "; ".join(result.close_errors)
                or "WAV metadata file handles were not released"))
        elif result.target_identity_verified is False:
            self._fail("metadata", label + (
                result.primary_error or "WAV metadata target identity was not verified"))
        elif result.rollback_succeeded is False:
            self._fail("metadata", label + (
                "; ".join(filter(None, (result.primary_error, *result.rollback_errors)))
                or "WAV metadata rollback could not be confirmed"))
        elif self._is_ve and result.primary_error is not None:
            self._fail("metadata", label + result.primary_error)

    def _verify_metadata(self, path, channel_count, snapshot, label, metadata_appended):
        if not metadata_appended:
            if self._is_ve:
                raise ValueError(f"{label}required VE WAV calibration metadata was not appended")
            self._warnings.append(f"{label}WAV calibration metadata was not appended")
        # Optional metadata failure is a warning only while audio remains readable.
        self._check_wav(path, channel_count, label, after_metadata=True)
        if metadata_appended:
            expected_identity = self._station_file_identities.get(path)
            identity_options = {} if expected_identity is None else {"expected_file_identity": expected_identity}
            diagnostic = inspect_wav_calibration_metadata(path, logger=self._logger, **identity_options)
            self._unreleased_finalization_handles.extend(diagnostic.retained_handles)
            self._warnings.extend(diagnostic.close_errors)
            if not diagnostic.handles_released or diagnostic.retained_handles:
                self._handles_released = False
                self._fail("metadata", label + (
                    diagnostic.primary_error or "; ".join(diagnostic.close_errors)
                    or "WAV metadata reader handle was not released"))
                return
            if diagnostic.primary_error is not None:
                self._fail("metadata", label + diagnostic.primary_error)
                return
            # Compare against the immutable request, not the writer's mutable copy.
            expected = normalize_wav_calibration_metadata(snapshot.to_dict() if snapshot is not None else None)
            if (diagnostic.status is not WavCalibrationMetadataReadStatus.VALID
                    or expected is None or diagnostic.metadata != expected
                    or (self._is_ve and diagnostic.declared_backend != VE_BACKEND)):
                raise ValueError(f"{label}final WAV calibration metadata differs from frozen request")

    def _close_finalization_handle(self, handle, path, close):
        try:
            close()
        except Exception as exc:
            # Native/library close operations may fail without releasing their
            # handles. Keep ownership until worker retirement, and let the thread
            # boundary report one failure with the exact affected file path.
            self._handles_released = False
            self._unreleased_finalization_handles.append((path, handle))
            raise OSError(f"Finalization file close failed for {path}: {exc}") from exc

    @contextmanager
    def _finalization_file(self, path, **kwargs):
        expected_identity = self._station_file_identities.get(path)
        if expected_identity is None:
            with self._hold_finalization_handle(path, sf.SoundFile(path, **kwargs)) as source:
                yield source
            return

        with self._hold_finalization_handle(path, open(path, "rb")) as raw:
            verify_recording_wav_identity(raw, path, expected_identity)
            virtual_io = SoundFileVirtualIO(raw)
            try:
                with self._hold_finalization_handle(path, sf.SoundFile(virtual_io, **kwargs)) as source:
                    virtual_io.check_error()
                    yield source
            finally:
                virtual_io.check_error()

    @contextmanager
    def _hold_finalization_handle(self, path, handle):
        try:
            yield handle
        finally:
            original = sys.exception()
            try:
                self._close_finalization_handle(handle, path, handle.close)
            except OSError as cleanup:
                # The close helper already retains uncertain file ownership.
                # Preserve earlier VE and grouped processing errors in the
                # terminal outcome while retaining secondary close diagnostics.
                if original is None or (not self._is_ve and path not in self._station_file_identities):
                    raise
                original.add_note(str(cleanup))
