import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event, current_thread

import pytest

from base.audio_label_repository import WorkbenchAudioLabelRepository
from base.workbench_database_executor import WorkbenchDatabaseExecutor
from base.workbench_recording_archive import RecordingRegistration, WorkbenchRecordingArchive
from base.workbench_recording_relocation import WavRelocation, WorkbenchRecordingRelocation


def test_serial_execution_exception_and_shutdown(caplog):
    executor = WorkbenchDatabaseExecutor()
    order = []
    caplog.set_level(logging.INFO, logger="core")
    try:
        executor.submit(order.append, 1)
        error = executor.submit(int, "invalid")
        executor.submit(order.append, 2).result(timeout=2)
        with pytest.raises(ValueError):
            error.result()
        assert order == [1, 2]
        with pytest.raises(RuntimeError, match="nested"):
            executor.submit(executor.submit, int, 3).result(timeout=2)
        assert "wait_ms=" in caplog.text and "execute_ms=" in caplog.text
    finally:
        executor.shutdown()
    executor.shutdown()
    with pytest.raises(RuntimeError):
        executor.submit(int, 4)


def test_label_and_relocation_reads_do_not_overlap_registration(tmp_path, monkeypatch):
    db = tmp_path / "audio.db"
    path = tmp_path / "audio" / "not_labeled" / "first.wav"
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE audio_data_table(audio_data_id TEXT PRIMARY KEY, file_path TEXT UNIQUE, "
                     "labels, product_model, sample_rate, record_date, barcode, stimulus_id)")
        conn.execute("INSERT INTO audio_data_table(audio_data_id, file_path, labels) "
                     "VALUES ('a', ?, 'not_labeled')", (path.as_posix(),))

    reading, release, submitted = Event(), Event(), Event()
    threads = []
    connect = sqlite3.connect

    class PausedRead(sqlite3.Connection):
        def execute(self, sql, *args):
            cursor = super().execute(sql, *args)
            if sql.startswith("SELECT") or sql.startswith("INSERT"):
                threads.append(current_thread())
            if sql.startswith("SELECT audio_data_id"):
                reading.set()
                assert release.wait(5)
            return cursor

    def traced_connect(*args, **kwargs):
        return connect(*args, factory=PausedRead, **kwargs)

    executor = WorkbenchDatabaseExecutor()
    archive = WorkbenchRecordingArchive(db, writer=executor, timeout=0)
    labels = WorkbenchAudioLabelRepository(db, writer=executor)
    mover = WorkbenchRecordingRelocation(db, writer=executor)
    new = RecordingRegistration("r", (str(path.with_name("second.wav")),), "motor", 48000, "2026-01-01")
    submit = executor.submit

    def watch_submit(fn, *args):
        future = submit(fn, *args)
        if fn == archive._register:
            submitted.set()
        return future

    monkeypatch.setattr(executor, "submit", watch_submit)
    monkeypatch.setattr(sqlite3, "connect", traced_connect)
    try:
        with ThreadPoolExecutor(2) as workers:
            read = workers.submit(labels.update, path, "OK")
            try:
                assert reading.wait(3)
                registration = workers.submit(archive.register, new)
                assert submitted.wait(3)
                assert not registration.done()
            finally:
                release.set()
            registration.result(timeout=3)
            job = WavRelocation.from_label(read.result(timeout=3))
            assert mover._row(job) == (path.as_posix(), "not_labeled")
            assert len(threads) == 3 and len(set(threads)) == 1
        with closing(connect(db)) as conn:
            assert conn.execute("SELECT count(*) FROM audio_data_table").fetchone() == (2,)
    finally:
        executor.shutdown()
