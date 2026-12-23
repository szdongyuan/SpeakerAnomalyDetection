import os
import logging
import threading
import pickle
import subprocess
import sys
import time

import numpy as np
import pytest
import soundfile as sf

from base.recording_capture import RecordingCapture, capture_queue_capacity
from base.rolling_waveform_accumulator import RollingWaveformAccumulator
from base.recording_process_protocol import (
    RecordingCancelled, RecordingEvent, RecordingFailure, RecordingPreview, RecordingRequest, RecordingResult,
)
from base.streaming_waveform_accumulator import (
    StreamingWaveformAccumulator,
    StreamingWaveformSnapshot,
)
from base.wav_calibration_metadata import read_wav_calibration_metadata, append_wav_calibration_metadata_result
from consts.recording_preview_consts import (
    MAIN_RECORDING_LIVE_MAX_POINTS,
    MAIN_RECORDING_LIVE_WINDOW_SECONDS,
    PREVIEW_TIME_LOWER_BOUND_TOLERANCE,
    PREVIEW_TIME_MODE_CUMULATIVE,
    PREVIEW_TIME_MODE_RELATIVE_LATEST,
)
from unit_test.base.recording_process_fakes import (
    ControlledMetadataAppender, ControlledWriter, FakeBackend, FakeStatus, MetadataFileFaults,
    device_info, known_audio,
)


@pytest.mark.parametrize("log_failure", [False, True])
def test_closed_writer_publishes_slot_before_blocked_success_log(tmp_path, log_failure):
    from base.streaming_file_writer import StreamingWavWriter
    from base.wav_pcm24 import quantize_pcm24
    from unit_test.base.test_vkinging_capture import start_persistent_capture

    entered, unblock = threading.Event(), threading.Event()
    writers, records, finalized = [], [], []

    class Handler(logging.Handler):
        def emit(self, record):
            if record.msg.startswith("StreamingWavWriter finalized."):
                records.append(record)
                entered.set()
                assert unblock.wait(5)
                if log_failure:
                    raise OSError("optional-writer-log-failed")

    logger = logging.Logger("writer-finalization-gate", logging.INFO)
    logger.addHandler(Handler())

    class Writer(StreamingWavWriter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.logger = logger
            writers.append(self)

        def finalize(self):
            finalized.append(self)
            return super().finalize()

    capture, controller, _, _ = start_persistent_capture(tmp_path, writer_factory=Writer)
    try:
        assert entered.wait(3)
        assert writers[0].sf_file.closed
        saved, rate = sf.read(capture.request.path, dtype="float32", always_2d=True)
        expected_volts = np.tile([8.25, 2.5], (7, 1))
        np.testing.assert_array_equal(saved, quantize_pcm24(expected_volts / 10.0))
        assert not unblock.wait(.65)
        assert capture.capture_slot_released.is_set(), "closed WAV proof is waiting for logging"
        slot = capture.capture_slot
        assert slot.writer_released and slot.adapter_released
        assert slot.raw_frames == capture.request.target_samples
        assert not capture.done.is_set()
    finally:
        unblock.set()
        outcome = capture.wait(3)
        assert capture.join(3)
        assert controller.release(.5).success
    assert isinstance(outcome, RecordingResult) and outcome.handles_released
    assert finalized == writers and len(records) == 1
    assert sum("optional-writer-log-failed" in item for item in outcome.warnings) == int(log_failure)
    assert rate == capture.request.sample_rate
    np.testing.assert_array_equal(sf.read(outcome.path, dtype="float32")[0], saved)


@pytest.mark.parametrize("fault", ["before_super", "physical_close", "after_super"])
def test_capture_deferral_preserves_subclass_finalize_failure_ownership(tmp_path, monkeypatch, fault):
    from base.streaming_file_writer import StreamingWavWriter
    from unit_test.base.test_vkinging_capture import start_persistent_capture

    writers, calls, closers = [], [], []

    class Writer(StreamingWavWriter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            writers.append(self)
            closers.append(self.sf_file.close)
            if fault == "physical_close":
                def fail_close():
                    raise OSError("physical-close-probe")
                monkeypatch.setattr(self.sf_file, "close", fail_close)

        def finalize(self):
            calls.append(self)
            if fault == "before_super":
                raise OSError("before-super-probe")
            super().finalize()
            if fault == "after_super":
                raise OSError("after-super-probe")

    capture, controller, _, _ = start_persistent_capture(tmp_path, writer_factory=Writer)
    try:
        outcome = capture.wait(3)
        assert isinstance(outcome, RecordingFailure) and outcome.stage == "close_wav"
        assert not outcome.handles_released
        assert not capture.capture_slot_released.is_set()
        assert not capture._writer_released and capture._writer is writers[0]
        assert calls == writers
    finally:
        assert capture.join(3)
        assert controller.release(.5).success
        for close in closers:
            close()


def request(tmp_path, **overrides):
    values = dict(request_id="capture-1", purpose="main", sample_rate=100,
                  target_samples=9, channels=(0, 2), device=device_info(),
                  path=str(tmp_path / "recording.wav"), streaming=True,
                  trim_samples=2, monitor={}, calibration_metadata=None,
                  validation_thresholds={"enabled": False})
    values.update(overrides)
    return RecordingRequest(**values)


def direct_anomaly_capture(tmp_path, monkeypatch):
    from base import recording_capture as module
    from unit_test.base.vkinging_fakes import capture_request, DiscoveryClock
    from unit_test.base.test_ve_resource_diagnostics import sink
    capture = RecordingCapture(capture_request(tmp_path / "direct.wav", target_samples=512000),
                               backend=FakeBackend())
    logger, records = sink()
    capture._logger = logger
    clock = DiscoveryClock()
    monkeypatch.setattr(module.time, "perf_counter", clock)
    return capture, clock, logger, records


@pytest.mark.parametrize("logger_fails", [False, True])
def test_direct_anomaly_callback_healthy_silence_and_slow_limit(tmp_path, monkeypatch, logger_fails):
    capture, clock, logger, records = direct_anomaly_capture(tmp_path, monkeypatch)
    if logger_fails:
        class FailingLog(logging.Handler):
            def emit(self, record):
                raise OSError("optional-slow-log-probe")
        logger.addHandler(FailingLog())
    data = np.zeros((1, 8))
    capture._input_callback(data, 1, None, None)
    assert records == [] and capture.raw_frames == 1
    accept = capture._accept

    def slow_accept(*args):
        clock.advance(.125)
        return accept(*args)

    monkeypatch.setattr(capture, "_accept", slow_accept)
    for _ in range(2):
        capture._input_callback(data, 1, None, None)
    clock.advance(5)
    capture._input_callback(data, 1, None, None)
    assert capture.raw_frames == 4
    assert len(records) == 2
    assert all("audio_callback_slow" in r.getMessage() and "elapsed_ms=125" in r.getMessage()
               and "request=" + capture.request.request_id in r.getMessage() for r in records)


@pytest.mark.parametrize("logger_fails", [False, True])
def test_direct_anomaly_callback_error_preserves_failure_and_traceback(
        tmp_path, monkeypatch, logger_fails):
    capture, _, logger, records = direct_anomaly_capture(tmp_path, monkeypatch)
    observations = []

    def reject(*args):
        raise ValueError("callback-probe")

    class CheckFailure(logging.Handler):
        def emit(self, record):
            observations.append((capture._failure, capture._queue_lock.locked()))
            if logger_fails:
                raise OSError("optional-callback-log-probe")

    logger.addHandler(CheckFailure())
    monkeypatch.setattr(capture, "_accept", reject)
    capture._input_callback(None, 1, None, None)
    assert capture._failure == ("capture", "audio callback failed: callback-probe")
    assert capture._stop_requested.is_set()
    assert observations == [(("capture", "audio callback failed: callback-probe"), False)]
    assert len(records) == 1 and records[0].exc_info
    assert "audio_callback_failed" in records[0].getMessage()


@pytest.mark.parametrize("copy_fails", [False, True])
def test_direct_anomaly_queue_wait_logs_after_unlock_with_independent_limit(tmp_path, monkeypatch, copy_fails):
    capture, clock, logger, records = direct_anomaly_capture(tmp_path, monkeypatch)
    lock = threading.Lock()
    observations = []

    class SlowLock:
        def __enter__(self):
            self.acquire()
            return self

        def __exit__(self, *args):
            self.release()

        def acquire(self):
            clock.advance(.125)
            return lock.acquire()

        def release(self):
            lock.release()

    class CheckUnlocked(logging.Handler):
        def emit(self, record):
            observations.append((lock.locked(), capture._failure))

    capture._queue_lock = SlowLock()
    logger.addHandler(CheckUnlocked())
    if copy_fails:
        def fail_copy(*args, **kwargs):
            raise ValueError("copy-probe")
        monkeypatch.setattr(np, "array", fail_copy)
        capture._input_callback(np.zeros((1, 8)), 1, None, None)
        assert capture._failure == ("capture", "audio callback failed: copy-probe")
        # The first queued diagnostic must already see the business failure.
        assert "audio_callback_failed" in records[0].getMessage()
        assert observations and all(observation == (False, capture._failure) for observation in observations)
        return
    for _ in range(2):
        capture._input_callback(np.zeros((1, 8)), 1, None, None)
    clock.advance(5)
    capture._input_callback(np.zeros((1, 8)), 1, None, None)
    assert capture.raw_frames == 3
    assert sum("callback_queue_wait_slow" in r.getMessage() for r in records) == 2
    assert sum("audio_callback_slow" in r.getMessage() for r in records) == 2
    assert observations and all(observation == (False, None) for observation in observations)


@pytest.fixture
def captures():
    active = []
    def make(req, **kwargs):
        backend = kwargs.pop("backend", FakeBackend())
        capture = RecordingCapture(req, backend=backend, **kwargs)
        active.append((capture, kwargs.get("writer_factory")))
        capture.start()
        assert capture.started.wait(3) or capture.done.is_set()
        return capture, backend
    yield make
    for capture, writer in active:
        if isinstance(writer, ControlledWriter):
            writer.release.set()
        capture.cancel()
        capture.wait(5)
        capture._thread.join(3)
        assert not capture._thread.is_alive()


def feed_all(backend, *, mutate=False):
    data = known_audio()
    for chunk in (data[:2], data[2:5], data[5:]):
        backend.stream.feed(chunk, mutate=mutate)
    return data


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("channels", [(0,), (0, 2), (2, 0)])
@pytest.mark.parametrize("trim_samples", [0, 2, 6])
def test_capture_owns_input_and_trims_once(tmp_path, captures, streaming, channels, trim_samples):
    writer = ControlledWriter(pause=True)
    capture, backend = captures(request(
        tmp_path, streaming=streaming, channels=channels, trim_samples=trim_samples),
        writer_factory=writer)
    expected = feed_all(backend, mutate=True)[:9, channels][trim_samples:]
    writer.release.set()
    result = capture.wait(3)
    assert isinstance(result, RecordingResult)
    audio, rate = sf.read(result.path, dtype="float32", always_2d=True)
    np.testing.assert_array_equal(audio, expected)
    np.testing.assert_array_equal(audio.mean(axis=1), expected.mean(axis=1))
    assert (result.raw_frames, result.final_frames, rate) == (9, 9 - trim_samples, 100)
    assert result.channels == channels
    assert result.handles_released and backend.stream.closed and writer.closed
    assert sf.info(result.path).subtype == "PCM_24"
    assert sf.info(result.path).frames == 9 - trim_samples
    assert backend.stream.capture_pid == writer.writer_pid == os.getpid()


def test_request_is_validated_picklable_snapshot(tmp_path):
    device = device_info()
    thresholds = {"enabled": False}
    req = request(tmp_path, device=device, validation_thresholds=thresholds)
    device["name"] = "changed"
    thresholds["enabled"] = True
    assert req.device["name"] == "fake recording device"
    assert req.validation_thresholds["enabled"] is False
    with pytest.raises(TypeError):
        req.device["name"] = "changed"
    assert pickle.loads(pickle.dumps(req)) == req
    for override in ({"channels": (0, 0)}, {"channels": (3,)}, {"target_samples": 0},
                     {"sample_rate": True}, {"path": "relative.wav"}, {"trim_samples": -1}):
        with pytest.raises(ValueError):
            request(tmp_path, **override)


def test_request_preview_mode_defaults_validates_and_freezes_source_detail(tmp_path):
    assert request(tmp_path).preview_time_mode == PREVIEW_TIME_MODE_RELATIVE_LATEST

    detail = {"recording_preview_time_mode": PREVIEW_TIME_MODE_CUMULATIVE}
    cumulative = request(tmp_path, preview_time_mode=detail["recording_preview_time_mode"])
    detail["recording_preview_time_mode"] = PREVIEW_TIME_MODE_RELATIVE_LATEST
    assert cumulative.preview_time_mode == PREVIEW_TIME_MODE_CUMULATIVE
    assert pickle.loads(pickle.dumps(cumulative)) == cumulative

    relative = request(tmp_path, preview_time_mode=PREVIEW_TIME_MODE_RELATIVE_LATEST)
    assert pickle.loads(pickle.dumps(relative)).preview_time_mode == PREVIEW_TIME_MODE_RELATIVE_LATEST

    for invalid in (None, True, 1, 1.0, "", "CUMULATIVE", "unknown", [], {}):
        with pytest.raises(ValueError, match="recording_preview_time_mode"):
            request(tmp_path, preview_time_mode=invalid)


def test_queue_capacity_is_explicit_and_saturation_fails(tmp_path, captures):
    assert capture_queue_capacity(100, 2, blocksize=8, seconds=2.0) == (200, 1600)
    assert capture_queue_capacity(100, 2, blocksize=300, seconds=2.0) == (300, 2400)
    writer = ControlledWriter(pause=True)
    capture, backend = captures(
        request(tmp_path, target_samples=500), writer_factory=writer, blocksize=8, queue_seconds=2.0,
    )
    backend.stream.feed(known_audio(4))
    assert writer.entered.wait(3)
    backend.stream.feed(known_audio(200))
    backend.stream.feed(known_audio(1))
    assert capture.queued_frames <= capture.queue_capacity_frames == 200
    writer.release.set()
    result = capture.wait(3)
    assert isinstance(result, RecordingFailure)
    assert result.stage == "capture" and "queue" in result.message
    assert result.request_id == "capture-1" and result.path == str(tmp_path / "recording.wav")
    assert result.handles_released and backend.stream.closed


@pytest.mark.parametrize("overflow", [True, False])
def test_input_overflow_fails_but_output_warning_does_not(tmp_path, captures, overflow):
    capture, backend = captures(request(tmp_path))
    backend.stream.feed(known_audio(), FakeStatus(input_overflow=overflow, output_underflow=not overflow))
    result = capture.wait(3)
    assert isinstance(result, RecordingFailure if overflow else RecordingResult)
    if overflow:
        assert "overflow" in result.message
    else:
        assert any("output underflow" in text for text in result.warnings)


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("settings", [
    {"enabled": True, "device": device_info(), "channels": (1,), "gain_db": 6.0},
    {"enabled": True, "device": None, "gain_db": "corrupt", "fade_in_samples": {}},
    {"enabled": False, "gain_db": "corrupt", "fade_in_samples": float("nan")},
])
def test_legacy_monitor_settings_never_activate_output_or_preview(tmp_path, captures, streaming, settings):
    capture, backend = captures(request(tmp_path, streaming=streaming, monitor=settings))
    assert dict(capture.request.monitor) == {}
    assert capture.request.effective_streaming is streaming
    assert isinstance(backend.stream.config["channels"], int)
    expected = feed_all(backend)[:9, [0, 2]][2:]
    result = capture.wait(3)
    assert isinstance(result, RecordingResult)
    np.testing.assert_array_equal(sf.read(result.path, dtype="float32")[0], expected)
    assert (capture.snapshot(generation=1, sequence=1) is not None) is streaming


@pytest.mark.parametrize("fail_at", ["write", "close"])
def test_wav_failures_never_complete(tmp_path, captures, fail_at):
    capture, backend = captures(request(tmp_path), writer_factory=ControlledWriter(fail_at=fail_at))
    feed_all(backend)
    result = capture.wait(3)
    assert isinstance(result, RecordingFailure)
    assert "injected" in result.message


def test_sound_card_finalizer_never_opens_early_capture_slot(tmp_path, captures):
    finalizer = ControlledMetadataAppender()
    capture, backend = captures(request(tmp_path), metadata_appender=finalizer)
    feed_all(backend)
    try:
        assert finalizer.entered.wait(3)
        assert not capture.done.is_set()
        assert not capture.capture_slot_released.is_set()
        assert capture.capture_slot is None
    finally:
        finalizer.release.set()
    assert isinstance(capture.wait(3), RecordingResult)
    assert not capture.capture_slot_released.is_set()


def test_missing_or_rejected_metadata_is_warning(tmp_path, captures):
    capture, backend = captures(request(tmp_path), metadata_appender=lambda *args, **kwargs: False)
    feed_all(backend)
    result = capture.wait(3)
    assert isinstance(result, RecordingResult) and not result.metadata_appended
    assert any("metadata" in text for text in result.warnings)


@pytest.mark.parametrize("stage", ["source", "temporary", "validation"])
@pytest.mark.parametrize("close_fails", [True, False])
def test_actual_metadata_file_failures_preserve_capture_ownership(
    tmp_path, captures, monkeypatch, stage, close_fails,
):
    faults = MetadataFileFaults(stage, close_fails=close_fails)
    faults.install(monkeypatch)
    metadata = {"recorded_channels": [
        {"wav_channel_index": 0, "physical_input_channel": 0, "calibrated": False},
        {"wav_channel_index": 1, "physical_input_channel": 2, "calibrated": False},
    ]}
    capture, backend = captures(request(tmp_path, trim_samples=0, calibration_metadata=metadata),
                                metadata_appender=append_wav_calibration_metadata_result)
    feed_all(backend)
    try:
        outcome = capture.wait(3)
        assert isinstance(outcome, RecordingFailure if close_fails else RecordingResult)
        assert outcome.handles_released is not close_fails
        assert outcome.path == str(tmp_path / "recording.wav")
        assert all(boundary.close_attempts == 1 for boundary in faults.files)
        if close_fails:
            assert outcome.stage == "metadata"
            assert f"metadata {stage} close failure" in outcome.message
            assert outcome.cleanup_paths == tuple(faults.temporary_paths)
            assert pickle.loads(pickle.dumps(outcome)).cleanup_paths == outcome.cleanup_paths
            assert all(os.path.exists(path) for path in outcome.cleanup_paths)
            assert any(not boundary.wrapped.closed for boundary in faults.files)
        else:
            assert not outcome.metadata_appended
            assert any("metadata" in warning for warning in outcome.warnings)
            assert all(boundary.wrapped.closed for boundary in faults.files)
            assert not any(os.path.exists(path) for path in faults.temporary_paths)
        np.testing.assert_array_equal(sf.read(outcome.path, dtype="float32")[0], known_audio()[:9, [0, 2]])
    finally:
        faults.release_all()


@pytest.mark.parametrize("cancel", [False, True])
def test_metadata_cleanup_failure_keeps_warning_and_owned_paths(
    tmp_path, captures, monkeypatch, cancel,
):
    from base import wav_calibration_metadata as module
    faults = MetadataFileFaults("temporary", close_fails=False)
    faults.install(monkeypatch)
    real_unlink = module.os.unlink

    def fail_owned_unlink(path):
        if os.fspath(path) in faults.temporary_paths:
            if cancel:
                capture.cancel()
            raise OSError("injected metadata cleanup failure")
        return real_unlink(path)

    monkeypatch.setattr(module.os, "unlink", fail_owned_unlink)
    metadata = {"recorded_channels": [{"wav_channel_index": 0, "calibrated": False}]}
    capture, backend = captures(request(tmp_path, trim_samples=0, channels=(0,), calibration_metadata=metadata),
                                metadata_appender=append_wav_calibration_metadata_result)
    feed_all(backend)
    try:
        outcome = capture.wait(3)
        assert isinstance(outcome, RecordingCancelled if cancel else RecordingResult)
        assert outcome.handles_released
        assert outcome.cleanup_paths == tuple(faults.temporary_paths)
        assert outcome.path not in outcome.cleanup_paths
        assert pickle.loads(pickle.dumps(outcome)).cleanup_paths == outcome.cleanup_paths
        assert all(boundary.wrapped.closed for boundary in faults.files)
        assert all(os.path.exists(path) for path in outcome.cleanup_paths)
        if not cancel:
            assert not outcome.metadata_appended
            assert any("metadata" in warning for warning in outcome.warnings)
    finally:
        faults.release_all()


def test_quality_gate_runs_after_trim(tmp_path, captures):
    capture, backend = captures(request(tmp_path, validation_thresholds={"enabled": True}))
    data = np.zeros((9, 3), dtype=np.float32)
    data[:2] = 1
    backend.stream.feed(data)
    result = capture.wait(3)
    assert isinstance(result, RecordingFailure)
    assert result.stage == "quality" and "weak_signal" in result.message
    np.testing.assert_array_equal(sf.read(result.path, dtype="float32")[0], np.zeros((7, 2)))


def test_calibration_skips_product_trim_quality_and_preview(tmp_path, captures):
    capture, backend = captures(request(tmp_path, purpose="calibration", channels=(2,),
                                       validation_thresholds={"enabled": True}))
    backend.stream.feed(np.zeros((9, 3), dtype=np.float32))
    result = capture.wait(3)
    assert isinstance(result, RecordingResult)
    assert result.raw_frames == result.final_frames == 9
    assert result.purpose == "calibration" and not result.warnings
    assert capture.snapshot(generation=1, sequence=1) is None


def test_cancel_drains_accepted_audio_without_success(tmp_path, captures):
    writer = ControlledWriter(pause=True)
    capture, backend = captures(request(tmp_path), writer_factory=writer)
    backend.stream.feed(known_audio(5))
    assert writer.entered.wait(3)
    capture.cancel()
    backend.stream.feed(known_audio(5))
    writer.release.set()
    result = capture.wait(3)
    assert isinstance(result, RecordingCancelled)
    assert result.raw_frames == 5 and result.final_frames == 3
    np.testing.assert_array_equal(sf.read(result.path, dtype="float32")[0], known_audio(5)[2:, [0, 2]])


@pytest.mark.parametrize("key,value", [("name", "different device at same index"), ("hostapi", 4)])
def test_wrong_device_identity_fails_before_open(tmp_path, captures, key, value):
    backend = FakeBackend()
    backend.device[key] = value
    writer = ControlledWriter()
    req = request(tmp_path)
    capture, backend = captures(req, backend=backend, writer_factory=writer)
    result = capture.wait(3)
    assert isinstance(result, RecordingFailure) and result.stage == "device"
    assert result.message.startswith(f"input device identity changed at index 7: {key}")
    for field in ("name", "hostapi", "max_input_channels"):
        assert f"expected {field}={req.device[field]!r}" in result.message
        assert f"actual {field}={backend.device[field]!r}" in result.message
    assert "reselect" in result.message and "restart" in result.message
    assert writer.writer is None
    assert backend.stream is None


def test_callback_exception_becomes_diagnostic_failure(tmp_path, captures):
    class UnreadableDriverArray(np.ndarray):
        def __getitem__(self, key):
            raise RuntimeError("injected borrowed-buffer read failure")
    capture, backend = captures(request(tmp_path))
    data = known_audio().view(UnreadableDriverArray)
    # A PortAudio callback must not just escape and leave its owner waiting forever.
    backend.stream.config["callback"](data, len(data), None, FakeStatus())
    outcome = capture.wait(3)
    assert isinstance(outcome, RecordingFailure)
    assert outcome.stage == "capture" and "borrowed-buffer" in outcome.message
    assert outcome.handles_released and backend.stream.closed


@pytest.mark.parametrize(
    "preview_time_mode,accumulator_type",
    [
        (PREVIEW_TIME_MODE_RELATIVE_LATEST, RollingWaveformAccumulator),
        (PREVIEW_TIME_MODE_CUMULATIVE, StreamingWaveformAccumulator),
    ],
)
def test_preview_selects_one_owned_bounded_reducer_and_is_nonblocking(
        tmp_path, captures, preview_time_mode, accumulator_type):
    capture, backend = captures(
        request(tmp_path, sample_rate=1000, target_samples=12000,
                preview_time_mode=preview_time_mode), queue_seconds=20,
    )
    assert len(capture._waveforms._accumulators) == len(capture.request.channels)
    assert all(
        type(accumulator) is accumulator_type
        for accumulator in capture._waveforms._accumulators.values()
    )
    data = known_audio(12000)
    backend.stream.feed(data[:6000])
    deadline = time.monotonic() + 3
    preview = None
    while time.monotonic() < deadline:
        preview = capture.snapshot(generation=2, sequence=1)
        if preview is not None and preview.sample_stop == 5998:
            break
        time.sleep(.005)
    assert preview.sample_stop == 5998 and preview.channels == (0, 2)
    assert preview.time_mode == preview_time_mode
    saved = preview.waveforms[0].amplitude.copy()
    backend.stream.feed(data[6000:])
    outcome = capture.wait(3)
    assert isinstance(outcome, RecordingResult)
    final = capture.snapshot(generation=2, sequence=2)
    assert final.sample_stop == 11998
    for waveform in final.waveforms:
        assert 0 < len(waveform.time) <= MAIN_RECORDING_LIVE_MAX_POINTS
        if preview_time_mode == PREVIEW_TIME_MODE_RELATIVE_LATEST:
            assert waveform.time[-1] == 0.0
            assert np.all(waveform.time <= 0.0)
            assert waveform.time[0] >= (
                -MAIN_RECORDING_LIVE_WINDOW_SECONDS - PREVIEW_TIME_LOWER_BOUND_TOLERANCE
            )
        else:
            assert waveform.time[0] == 0.0
            assert waveform.time[-1] > 0.0
            assert np.all(np.diff(waveform.time) > 0.0)
        assert not waveform.time.flags.writeable and not waveform.amplitude.flags.writeable
    np.testing.assert_array_equal(preview.waveforms[0].amplitude, saved)
    saved_audio, sample_rate = sf.read(outcome.path, dtype="float32", always_2d=True)
    assert sample_rate == 1000 and len(saved_audio) == outcome.final_frames == 11998
    np.testing.assert_array_equal(saved_audio, np.minimum(data[:12000, (0, 2)][2:], 8388607 / 8388608))
    # The sender never waits for the consumer's accumulator mutation lock.
    with capture._waveform_lock:
        assert capture.snapshot(generation=2, sequence=3) is None


def test_capture_dependencies_import_without_qt_or_device_initialization():
    code = """
import sys
import base.recording_capture
import base.multichannel_waveform_session
assert not any(name == 'ui' or name.startswith(('ui.', 'PyQt', 'PySide')) for name in sys.modules)
assert 'sounddevice' not in sys.modules
"""
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=20)
    assert completed.returncode == 0, completed.stderr


def test_preview_protocol_owns_arrays_and_validates_shape_after_pickle():
    time_axis = np.array([0, .1], dtype=np.float64)
    amplitude = np.array([.2, .3], dtype=np.float32)
    waveform = StreamingWaveformSnapshot(time_axis, amplitude, 2)
    preview = RecordingPreview("one", 1, 1, 2, (0,), (waveform,))
    assert preview.time_mode == PREVIEW_TIME_MODE_CUMULATIVE
    amplitude.fill(99)
    np.testing.assert_array_equal(preview.waveforms[0].amplitude, np.array([.2, .3], dtype=np.float32))
    restored = pickle.loads(pickle.dumps(preview))
    assert restored.time_mode == PREVIEW_TIME_MODE_CUMULATIVE
    assert not restored.waveforms[0].amplitude.flags.writeable
    with pytest.raises(ValueError):
        RecordingPreview("one", 1, 1, 2, (0, 2), (waveform,))
    with pytest.raises(ValueError):
        RecordingEvent(1, "one", "start", payload=object())


def test_relative_preview_protocol_preserves_mode_owned_arrays_and_boundary_after_pickle():
    time_axis = np.array(
        [-MAIN_RECORDING_LIVE_WINDOW_SECONDS - PREVIEW_TIME_LOWER_BOUND_TOLERANCE, 0.0],
        dtype=np.float64,
    )
    amplitude = np.array([-.25, .75], dtype=np.float32)
    waveform = StreamingWaveformSnapshot(time_axis, amplitude, 12_000)
    preview = RecordingPreview(
        "one", 1, 1, 12_000, (0,), (waveform,), PREVIEW_TIME_MODE_RELATIVE_LATEST,
    )
    time_axis.fill(99)
    amplitude.fill(99)
    assert preview.time_mode == PREVIEW_TIME_MODE_RELATIVE_LATEST
    np.testing.assert_array_equal(
        preview.waveforms[0].time,
        np.array([-10.000000000001, 0.0], dtype=np.float64),
    )
    restored = pickle.loads(pickle.dumps(preview))
    assert restored.time_mode == PREVIEW_TIME_MODE_RELATIVE_LATEST
    assert not restored.waveforms[0].time.flags.writeable
    assert not restored.waveforms[0].amplitude.flags.writeable


@pytest.mark.parametrize("time_axis,amplitude", [
    (np.array([-.1, 1e-15], dtype=np.float64), np.ones(2, dtype=np.float32)),
    (np.array([-.1, .1, 0.0], dtype=np.float64), np.ones(3, dtype=np.float32)),
    (np.array([-10.0 - 2e-12, 0.0], dtype=np.float64), np.ones(2, dtype=np.float32)),
    (np.array([float("nan"), 0.0], dtype=np.float64), np.ones(2, dtype=np.float32)),
    (np.array([-.1, -.1, 0.0], dtype=np.float64), np.ones(3, dtype=np.float32)),
    (np.array([-.1, 0.0], dtype=np.float32), np.ones(2, dtype=np.float32)),
    (np.array([-.1, 0.0], dtype=np.float64), np.ones(2, dtype=np.float64)),
    (np.linspace(-10.0, 0.0, MAIN_RECORDING_LIVE_MAX_POINTS + 1, dtype=np.float64),
     np.ones(MAIN_RECORDING_LIVE_MAX_POINTS + 1, dtype=np.float32)),
])
def test_relative_preview_protocol_rejects_invalid_waveforms(time_axis, amplitude):
    waveform = StreamingWaveformSnapshot(time_axis, amplitude, 12_000)
    with pytest.raises(ValueError, match="relative_latest"):
        RecordingPreview(
            "one", 1, 1, 12_000, (0,), (waveform,), PREVIEW_TIME_MODE_RELATIVE_LATEST,
        )


def test_relative_preview_protocol_rejects_mode_and_channel_mismatch():
    waveform = StreamingWaveformSnapshot(
        np.array([-.1, 0.0], dtype=np.float64),
        np.ones(2, dtype=np.float32),
        12_000,
    )
    with pytest.raises(ValueError, match="time mode"):
        RecordingPreview("one", 1, 1, 12_000, (0,), (waveform,), "inferred")
    with pytest.raises(ValueError, match="counts differ"):
        RecordingPreview(
            "one", 1, 1, 12_000, (0, 2), (waveform,), PREVIEW_TIME_MODE_RELATIVE_LATEST,
        )


def test_cancel_during_streaming_write_reports_actual_final_frames(tmp_path, captures):
    writer = ControlledWriter(pause=True)
    capture, backend = captures(request(tmp_path), writer_factory=writer)
    feed_all(backend)
    assert writer.entered.wait(3)
    capture.cancel()
    writer.release.set()
    outcome = capture.wait(3)
    assert isinstance(outcome, RecordingCancelled)
    assert outcome.final_frames == sf.info(outcome.path).frames == 7


def test_real_metadata_and_overlarge_trim_keep_samples(tmp_path, captures):
    metadata = {"recorded_channels": [
        {"wav_channel_index": 0, "physical_input_channel": 0, "calibrated": False},
        {"wav_channel_index": 1, "physical_input_channel": 2, "calibrated": False},
    ]}
    capture, backend = captures(request(tmp_path, trim_samples=9, calibration_metadata=metadata))
    feed_all(backend)
    outcome = capture.wait(3)
    assert isinstance(outcome, RecordingResult)
    assert outcome.final_frames == 9 and outcome.metadata_appended
    assert any("trim skipped" in message for message in outcome.warnings)
    assert read_wav_calibration_metadata(outcome.path) is not None
    np.testing.assert_array_equal(sf.read(outcome.path, dtype="float32")[0], known_audio()[:9, [0, 2]])


def test_streaming_write_failure_preserves_unrelated_file(tmp_path, captures):
    unrelated = tmp_path / "unrelated.wav"
    unrelated.write_bytes(b"keep me")
    capture, backend = captures(request(tmp_path), writer_factory=ControlledWriter(fail_at="write"))
    feed_all(backend)
    outcome = capture.wait(3)
    assert isinstance(outcome, RecordingFailure) and outcome.stage == "write"
    assert outcome.written_frames == 0
    assert not list(tmp_path.glob(".recording-trim-*"))
    assert unrelated.read_bytes() == b"keep me"


@pytest.mark.parametrize("target,close_fails,processing_fails", [
    ("initial_reader", True, False),
    ("metadata_reader", True, False),
    ("initial_reader", False, True),
    ("metadata_reader", False, True),
    ("initial_reader", True, True),
    ("metadata_reader", True, True),
])
def test_finalization_file_ownership_tracks_close_separately(
    tmp_path, captures, monkeypatch, target, close_fails, processing_fails,
):
    import base.recording_capture as module
    real_sound_file = sf.SoundFile
    opened = []
    read_count = 0

    class ControlledSoundFile:
        def __init__(self, wrapped):
            self.wrapped = wrapped
            self.close_attempts = 0

        def __getattr__(self, name):
            return getattr(self.wrapped, name)

        def __len__(self):
            if processing_fails:
                raise OSError("injected metadata verification failure")
            return len(self.wrapped)

        def close(self):
            self.close_attempts += 1
            if close_fails:
                raise OSError("injected finalization close failure")
            self.wrapped.close()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def open_file(path, *args, **kwargs):
        nonlocal read_count
        wrapped = real_sound_file(path, *args, **kwargs)
        mode = kwargs.get("mode", args[0] if args else "r")
        if mode == "r":
            read_count += 1
            current = "initial_reader" if read_count == 1 else "metadata_reader"
        else:
            current = "capture_writer"
        if current == target:
            controlled = ControlledSoundFile(wrapped)
            opened.append(controlled)
            return controlled
        return wrapped

    monkeypatch.setattr(module.sf, "SoundFile", open_file)
    capture, backend = captures(request(tmp_path))
    feed_all(backend)
    try:
        outcome = capture.wait(3)
        assert isinstance(outcome, RecordingFailure)
        assert outcome.handles_released is not close_fails
        assert len(opened) == 1 and opened[0].close_attempts == 1
        assert opened[0].wrapped.closed is not close_fails
        retained = tuple(str(path) for path in tmp_path.glob(".recording-trim-*"))
        assert outcome.cleanup_paths == retained
        assert outcome.path == str(tmp_path / "recording.wav")
        assert outcome.path not in outcome.cleanup_paths
        assert pickle.loads(pickle.dumps(outcome)).cleanup_paths == retained
    finally:
        for controlled in opened:
            controlled.wrapped.close()


def test_failure_cleanup_paths_default_to_no_owned_temporary_files():
    outcome = RecordingFailure("one", "device", "recording.wav", "device unavailable")
    assert outcome.cleanup_paths == ()


@pytest.mark.parametrize("preview_time_mode", [
    PREVIEW_TIME_MODE_RELATIVE_LATEST,
    PREVIEW_TIME_MODE_CUMULATIVE,
])
def test_preview_append_failure_after_valid_block_does_not_invalidate_audio(
        tmp_path, captures, preview_time_mode):
    writer = ControlledWriter()
    written = []
    real_write = writer.write_chunk
    writer.write_chunk = lambda block: (written.append(block.copy()), real_write(block))[1]
    capture, backend = captures(
        request(tmp_path, preview_time_mode=preview_time_mode), writer_factory=writer)
    data = known_audio()
    real_append = capture._waveforms.append
    calls = 0

    def fail_second_append(block):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected preview append failure")
        return real_append(block)

    capture._waveforms.append = fail_second_append
    for chunk in (data[:2], data[2:5], data[5:]):
        backend.stream.feed(chunk)
    outcome = capture.wait(3)
    assert isinstance(outcome, RecordingResult)
    assert sum("preview disabled" in warning for warning in outcome.warnings) == 1
    assert capture.snapshot(generation=1, sequence=1) is None
    assert capture._waveforms is None
    assert calls == 2
    np.testing.assert_array_equal(np.concatenate(written), data[2:9, (0, 2)])
    saved, _ = sf.read(outcome.path, dtype="float32", always_2d=True)
    np.testing.assert_array_equal(saved, data[:9, (0, 2)][2:])


def test_preview_serialization_failure_after_valid_waveform_does_not_invalidate_audio(
        tmp_path, captures, monkeypatch):
    from base import recording_capture as module

    writer = ControlledWriter()
    written = []
    real_write = writer.write_chunk
    writer.write_chunk = lambda block: (written.append(block.copy()), real_write(block))[1]
    capture, backend = captures(request(tmp_path), writer_factory=writer)
    data = known_audio()
    backend.stream.feed(data[:5])
    deadline = time.monotonic() + 3
    valid = None
    while time.monotonic() < deadline:
        valid = capture.snapshot(generation=1, sequence=1)
        if valid is not None and valid.sample_stop == 3:
            break
        time.sleep(.005)
    assert valid is not None and valid.waveforms[0].time[-1] == 0.0

    def fail_preview(*args, **kwargs):
        raise ValueError("injected preview validation failure")

    monkeypatch.setattr(module, "RecordingPreview", fail_preview)
    assert capture.snapshot(generation=1, sequence=2) is None
    backend.stream.feed(data[5:])
    outcome = capture.wait(3)
    assert isinstance(outcome, RecordingResult)
    assert sum("preview disabled" in warning for warning in outcome.warnings) == 1
    np.testing.assert_array_equal(np.concatenate(written), data[2:9, (0, 2)])
    saved, _ = sf.read(outcome.path, dtype="float32", always_2d=True)
    np.testing.assert_array_equal(saved, data[:9, (0, 2)][2:])


@pytest.mark.parametrize("failure_at", ["construct", "begin", "snapshot"])
@pytest.mark.parametrize("preview_time_mode", [
    PREVIEW_TIME_MODE_RELATIVE_LATEST,
    PREVIEW_TIME_MODE_CUMULATIVE,
])
def test_preview_setup_and_snapshot_faults_do_not_change_capture_result(
        tmp_path, captures, monkeypatch, failure_at, preview_time_mode):
    from base import recording_capture as module

    real_session = module.MultichannelWaveformSession
    constructions = []

    class FaultySession(real_session):
        def __init__(self, **kwargs):
            constructions.append(kwargs.copy())
            if failure_at == "construct":
                raise RuntimeError("injected preview construction failure")
            super().__init__(**kwargs)

        def begin(self, **kwargs):
            if failure_at == "begin":
                raise RuntimeError("injected preview begin failure")
            return super().begin(**kwargs)

        def snapshots(self):
            if failure_at == "snapshot":
                raise RuntimeError("injected preview snapshot failure")
            return super().snapshots()

    monkeypatch.setattr(module, "MultichannelWaveformSession", FaultySession)
    writer = ControlledWriter()
    written = []
    real_write = writer.write_chunk
    writer.write_chunk = lambda block: (written.append(block.copy()), real_write(block))[1]
    capture, backend = captures(
        request(tmp_path, preview_time_mode=preview_time_mode), writer_factory=writer)
    data = known_audio()
    backend.stream.feed(data[:5])
    if failure_at == "snapshot":
        deadline = time.monotonic() + 3
        while capture.written_frames < 3 and time.monotonic() < deadline:
            time.sleep(.005)
        assert capture.snapshot(generation=1, sequence=1) is None
    backend.stream.feed(data[5:])
    outcome = capture.wait(3)

    assert isinstance(outcome, RecordingResult)
    assert constructions == [{
        "max_points": MAIN_RECORDING_LIVE_MAX_POINTS,
        "rolling_window_seconds": (
            MAIN_RECORDING_LIVE_WINDOW_SECONDS
            if preview_time_mode == PREVIEW_TIME_MODE_RELATIVE_LATEST else None
        ),
    }]
    assert capture._waveforms is None
    assert capture.snapshot(generation=1, sequence=2) is None
    assert (capture.raw_frames, capture.written_frames) == (9, 7)
    assert (outcome.raw_frames, outcome.final_frames) == (9, 7)
    assert sum("preview disabled" in warning for warning in outcome.warnings) == 1
    np.testing.assert_array_equal(np.concatenate(written), data[2:9, (0, 2)])
    saved, rate = sf.read(outcome.path, dtype="float32", always_2d=True)
    assert rate == 100
    np.testing.assert_array_equal(saved, data[:9, (0, 2)][2:])


@pytest.mark.parametrize("preview_time_mode", [
    PREVIEW_TIME_MODE_RELATIVE_LATEST,
    PREVIEW_TIME_MODE_CUMULATIVE,
])
def test_non_live_capture_does_not_construct_preview_and_keeps_full_audio(
        tmp_path, captures, monkeypatch, preview_time_mode):
    from base import recording_capture as module

    def forbidden_session(*args, **kwargs):
        pytest.fail("non-live capture must not construct a preview session")

    monkeypatch.setattr(module, "MultichannelWaveformSession", forbidden_session)
    capture, backend = captures(request(
        tmp_path, streaming=False, monitor={"enabled": False},
        preview_time_mode=preview_time_mode,
    ))
    assert capture._waveforms is None
    data = feed_all(backend)
    outcome = capture.wait(3)
    assert isinstance(outcome, RecordingResult)
    assert capture.snapshot(generation=1, sequence=1) is None
    saved, _ = sf.read(outcome.path, dtype="float32", always_2d=True)
    np.testing.assert_array_equal(saved, data[:9, (0, 2)][2:])
