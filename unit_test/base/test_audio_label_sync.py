"""Serial label work and shutdown without any Qt event loop."""

from contextlib import closing
from dataclasses import FrozenInstanceError
import sqlite3
from threading import Event, current_thread
from time import monotonic

import pytest

from base import audio_label_sync as sync_module
from base.audio_label_outbox import AudioLabelOutbox
from base.audio_label_repository import AudioLabelPersistenceError, AudioLabelRepository, AudioLabelUpdate
from base.audio_label_sync import AudioLabelJob, AudioLabelSubmissionError, AudioLabelSyncService


def wait_until(predicate):
    deadline = monotonic() + 5
    while not predicate() and monotonic() < deadline:
        Event().wait(0.002)
    assert predicate()


def test_job_is_frozen():
    job = AudioLabelJob("one", "/one.wav", "NG")
    with pytest.raises(FrozenInstanceError):
        job.label = "OK"


def test_recovery_logs_and_skips_a_replaced_wav(tmp_path, caplog):
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"original recording")
    outbox = AudioLabelOutbox(tmp_path / "audio.db")
    outbox.save(AudioLabelJob("replaced", str(wav), "NG"))
    wav.rename(tmp_path / "original.wav")
    wav.write_bytes(b"new recording")
    assert list(outbox.recover()) == []
    assert any("replaced" in message and "录音身份" in message for message in caplog.messages)
    wav.unlink()
    (tmp_path / "original.wav").rename(wav)
    assert [job.task_id for job in outbox.recover()] == ["replaced"]


def test_lazy_single_non_daemon_worker_returns_immediately_and_drains_in_order():
    entered, release = Event(), Event()
    calls, completed = [], []

    class Repository:
        def update(self, path, label):
            calls.append((path, label, current_thread()))
            if len(calls) == 1:
                entered.set()
                assert release.wait(5)
            return AudioLabelUpdate(path, path, label)

    service = AudioLabelSyncService(Repository(), lambda *args: completed.append(args))
    assert service._thread is None
    assert not service.closed
    jobs = [AudioLabelJob(str(i), f"/{i}.wav", "OK") for i in range(3)]
    try:
        started = monotonic()
        service.submit(jobs[0])
        assert monotonic() - started < 0.5
        assert entered.wait(5)
        service.submit(jobs[1])
        service.submit(jobs[2])
        service.begin_shutdown()
        service.begin_shutdown()
        assert not service.closed
        assert not completed
        assert [call[0] for call in calls] == [jobs[0].wav_path]
        with pytest.raises(RuntimeError, match="clos"):
            service.submit(AudioLabelJob("late", "/late.wav", "NG"))
    finally:
        release.set()
        service.begin_shutdown()
        wait_until(lambda: service.closed)
    assert [call[:2] for call in calls] == [(job.wav_path, job.label) for job in jobs]
    assert [result[0] for result in completed] == jobs
    assert all(result[1] == AudioLabelUpdate(job.wav_path, job.wav_path, job.label)
               and result[2] is None for result, job in zip(completed, jobs))
    workers = {call[2] for call in calls}
    assert len(workers) == 1
    worker = workers.pop()
    assert worker is not current_thread()
    assert not worker.daemon
    assert not worker.is_alive()


@pytest.mark.parametrize("failure", [AudioLabelPersistenceError("missing WAV"), ValueError("bad writer")])
def test_failed_job_preserves_error_and_next_job_runs(failure, caplog):
    completed = []

    class Repository:
        def update(self, path, label):
            if path == "/bad.wav":
                raise failure
            return AudioLabelUpdate("good", path, label)

    service = AudioLabelSyncService(Repository(), lambda *args: completed.append(args))
    bad, good = AudioLabelJob("bad", "/bad.wav", "NG"), AudioLabelJob("good", "/good.wav", "OK")
    try:
        service.submit(bad)
        service.submit(good)
    finally:
        service.begin_shutdown()
        wait_until(lambda: service.closed)
    assert completed == [(bad, None, failure), (good, AudioLabelUpdate("good", "/good.wav", "OK"), None)]
    if isinstance(failure, AudioLabelPersistenceError):
        assert not caplog.records
    else:
        assert any(record.name == "core" and record.exc_info and "bad" in record.message
                   for record in caplog.records)


def test_no_work_repeated_shutdown_is_closed_without_starting_a_thread():
    service = AudioLabelSyncService(object(), lambda *args: pytest.fail("no job accepted"))
    service.begin_shutdown()
    service.begin_shutdown()
    assert service.closed
    assert service._thread is None


def test_shutdown_drains_retry_before_next_label():
    busy = Event()
    calls, completed = [], []
    class Repository:
        def update(self, path, label):
            calls.append(label)
            if len(calls) == 1:
                error = sqlite3.OperationalError("table locked")
                error.sqlite_errorcode = sqlite3.SQLITE_LOCKED_SHAREDCACHE
                busy.set()
                raise AudioLabelPersistenceError("write failed") from error
            return AudioLabelUpdate("id", path, label)

    service = AudioLabelSyncService(Repository(), lambda *args: completed.append(args))
    first = AudioLabelJob("first", "/same.wav", "NG")
    second = AudioLabelJob("second", "/same.wav", "OK")
    try:
        service.submit(first)
        assert busy.wait(5)
        service.submit(second)
    finally:
        service.begin_shutdown()
        wait_until(lambda: service.closed)
    assert calls == ["NG", "NG", "OK"]
    assert completed == [(job, AudioLabelUpdate("id", job.wav_path, job.label), None)
                         for job in (first, second)]


@pytest.mark.parametrize("unlock_on_fifth", [False, True])
def test_five_label_attempts_across_restart_then_next_job_runs(tmp_path, caplog, unlock_on_fifth):
    directory = tmp_path / "audio" / "not_labeled"
    directory.mkdir(parents=True)
    jobs = []
    database = tmp_path / "audio.db"
    outbox = AudioLabelOutbox(database)
    # An existing installation has a pending table without an attempt counter.
    with closing(sqlite3.connect(outbox.path)) as db:
        db.execute("CREATE TABLE pending(task_id TEXT PRIMARY KEY, payload TEXT, wav_identity TEXT)")
    counts = {"NG": 0, "OK": 0}
    completed = []
    first_failure = Event()
    with closing(sqlite3.connect(database, check_same_thread=False)) as lock:
        lock.execute("CREATE TABLE audio_data_table(audio_data_id TEXT, file_path TEXT, labels TEXT)")
        for label in counts:
            wav = directory / f"{label}.wav"
            wav.write_bytes(b"audio")
            jobs.append(AudioLabelJob(label, str(wav), label))
            lock.execute("INSERT INTO audio_data_table VALUES (?, ?, 'not_labeled')", (label, wav.as_posix()))
        lock.commit()
        lock.execute("BEGIN EXCLUSIVE")

        class Repository(AudioLabelRepository):
            def update(self, path, label, **kwargs):
                counts[label] += 1
                if label == "OK" or (unlock_on_fifth and counts[label] == 5):
                    lock.rollback()
                try:
                    return super().update(path, label, **kwargs)
                except AudioLabelPersistenceError:
                    first_failure.set()
                    raise

        def start():
            return AudioLabelSyncService(Repository(database), lambda *args: completed.append(args), outbox=outbox)

        service = start()
        try:
            service.submit(jobs[0])
            assert first_failure.wait(5)
        finally:
            service.begin_shutdown()
            wait_until(lambda: service.closed)
        assert counts["NG"] == 1
        completed.clear()
        service = start()
        try:
            service.submit(jobs[1])
            wait_until(lambda: len(completed) == 2)
        finally:
            service.begin_shutdown()
            wait_until(lambda: service.closed)
        assert counts == {"NG": 5, "OK": 1}
        assert [job for job, _, _ in completed] == jobs
        assert (completed[0][1] is not None) == unlock_on_fifth
        assert completed[0][2] is None
        assert completed[1][1].label == "OK"
        assert lock.execute("SELECT labels FROM audio_data_table ORDER BY audio_data_id").fetchall() == [
            ("NG" if unlock_on_fifth else "not_labeled",), ("OK",),
        ]
        assert list(outbox.recover()) == []
        if not unlock_on_fifth:
            assert (directory / "NG.wav").is_file()
            assert any("5" in msg and "停止" in msg and jobs[0].wav_path in msg for msg in caplog.messages)


def test_restart_after_fifth_attempt_was_reserved_does_not_write_again(tmp_path):
    wav = tmp_path / "A.wav"
    wav.write_bytes(b"audio")
    job = AudioLabelJob("last", str(wav), "NG")
    outbox = AudioLabelOutbox(tmp_path / "audio.db")
    outbox.save(job)
    for expected in range(1, 6):
        assert outbox.reserve_attempt(job.task_id, 5) == expected
    # Simulate shutdown between reserving the final attempt and receiving its result.
    completed = []
    service = AudioLabelSyncService(object(), lambda *args: completed.append(args), outbox=outbox)
    try:
        wait_until(lambda: bool(completed))
    finally:
        service.begin_shutdown()
        wait_until(lambda: service.closed)
    assert completed == [(job, None, None)]
    assert list(outbox.recover()) == []


def test_start_failure_is_diagnostic_accepts_no_job_and_can_retry(monkeypatch):
    failure = RuntimeError("cannot start new thread")
    completed, calls = [], []

    class Repository:
        def update(self, path, label):
            calls.append(path)
            return AudioLabelUpdate("id", path, label)

    service = AudioLabelSyncService(Repository(), lambda *args: completed.append(args))
    job = AudioLabelJob("start-failed", "/bad.wav", "NG")

    def fail_start(thread):
        raise failure

    with monkeypatch.context() as patch:
        patch.setattr(sync_module.Thread, "start", fail_start)
        with pytest.raises(AudioLabelSubmissionError, match="start-failed") as captured:
            service.submit(job)
    assert captured.value.__cause__ is failure
    assert not completed
    good = AudioLabelJob("good", "/good.wav", "OK")
    try:
        service.submit(good)
    finally:
        service.begin_shutdown()
        wait_until(lambda: service.closed)
    assert calls == [good.wav_path]
    assert [result[0] for result in completed] == [good]
