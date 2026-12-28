import json
import os
from contextlib import closing
from dataclasses import replace
from datetime import date
from pathlib import Path
import sqlite3
from threading import Event
from time import perf_counter

import pytest
from PyQt5.QtNetwork import QHostAddress, QTcpSocket

from base.audio_label_repository import (
    AudioLabelPersistenceError, AudioLabelRepository, AudioLabelUpdate, PendingClassification,
)
from base.audio_record_delete import delete_audio_recordings, deletion_wav_path, plan_audio_record_deletion
from base.raw_audio_csv_tasks import CsvTaskLedger
from base.recording_management import RecordingManager
from base.workbench_recording_archive import WorkbenchRecordingArchive
from base.workbench_recording_relocation import WorkbenchRecordingRelocation, relocation_journal
from ui import workbench_relocation_bridge as relocation_module
from ui.audio_label_sync_bridge import AudioLabelSyncBridge
from ui.sequence.tcp_service_dialog import TcpServiceDialog
from ui.workbench_relocation_bridge import WorkbenchRelocationBridge
from unit_test.ui.test_plc_handoff import capture, spl_queue
from unit_test.ui.test_plc_tcp_service import plc_command
from unit_test.ui.test_motor_workbench_controller import (
    config, configuration_with, paired_recording_workbench, recording_workbench, workbench,
)
from unit_test.ui.test_workbench_analysis_lifecycle import wait_until
from unit_test.ui.test_workbench_recording_startup import AnalysisServiceStub
from unit_test.ui.test_workbench_result_state import instance
from unit_test.ui.test_workbench_result_sync import result_event


def test_busy_wav_does_not_block_other_archives(ui_qapp, tmp_path):
    db = tmp_path / "recordings.db"
    folder = tmp_path / "product" / "audio" / "not_labeled"
    folder.mkdir(parents=True)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE audio_data_table(audio_data_id TEXT PRIMARY KEY, file_path TEXT UNIQUE, labels)")
        for name, label in (("first", "OK"), ("second", "NG")):
            wav = folder / f"{name}.wav"
            wav.write_bytes(name.encode())
            conn.execute("INSERT INTO audio_data_table VALUES(?,?,?)", (name, wav.as_posix(), label))
    ledger = CsvTaskLedger()
    reading = ledger.try_acquire_mutation((str(folder / "first.wav"),))
    bridge = WorkbenchRelocationBridge(WorkbenchRecordingRelocation(db), ledger, (), None)
    moved = []
    bridge.moved.connect(lambda job: moved.append(job.record.audio_data_id))
    try:
        wait_until(lambda: bool(moved))
        assert moved == ["second"] and (folder / "first.wav").exists()
        assert bridge.is_relocating("first") and not bridge.is_relocating("second")
        assert bridge.is_relocating_source(folder / "first.wav")
        assert not bridge.is_relocating_source(folder / "second.wav")
        assert not bridge.shutdown()
        ledger.release_mutation(reading)
        wait_until(lambda: len(moved) == 2)
        assert not bridge.is_relocating("first")
        assert (folder.parent / "OK" / "first.wav").read_bytes() == b"first"
        assert (folder.parent / "NG" / "second.wav").read_bytes() == b"second"
    finally:
        ledger.release_mutation(reading)
        wait_until(bridge.shutdown)


@pytest.mark.parametrize("lock_at", ["startup", "commit"])
def test_database_lock_retries_and_protects_moved_files(ui_qapp, tmp_path, monkeypatch, lock_at):
    db = tmp_path / "recordings.db"
    wav = tmp_path / "product" / "audio" / "not_labeled" / "A.wav"
    wav.parent.mkdir(parents=True)
    wav.write_bytes(b"recording")
    csv = tmp_path / "product" / "csv" / "not_labeled" / "A" / "fft.csv"
    csv.parent.mkdir(parents=True)
    csv.write_text("spectrum")
    repo = WorkbenchRecordingRelocation(db)
    manager = RecordingManager()
    manager.db_path = str(db)
    with closing(sqlite3.connect(db, isolation_level=None, check_same_thread=False)) as locker:
        locker.execute("CREATE TABLE audio_data_table(audio_data_id TEXT PRIMARY KEY, file_path TEXT, labels TEXT)")
        locker.execute("INSERT INTO audio_data_table VALUES(?,?,?)", ("A", wav.as_posix(), "NG"))
        old_plan = plan_audio_record_deletion([("A", str(wav))])
        if lock_at == "startup":
            locker.execute("BEGIN EXCLUSIVE")
        else:
            commit = repo._commit
            def lock_first_commit(job):
                monkeypatch.setattr(repo, "_commit", commit)
                locker.execute("BEGIN EXCLUSIVE")
                commit(job)
            monkeypatch.setattr(repo, "_commit", lock_first_commit)
        bridge = WorkbenchRelocationBridge(repo, CsvTaskLedger(), (str(wav),), None)
        moved, errors = [], []
        bridge.moved.connect(moved.append)
        bridge.failed.connect(errors.append)
        target = wav.parents[1] / "NG" / wav.name
        target_csv = csv.parents[2] / "NG" / "A" / csv.name
        try:
            wait_until(lambda: bridge._timer.interval() > 100 or errors)
            assert not errors
            assert bridge.is_relocating_source(wav)
            if lock_at == "commit":
                assert target.is_file() and target_csv.is_file() and not wav.exists()
                deleted, messages = delete_audio_recordings(old_plan, manager)
                assert not deleted and "正在归档" in messages[0]
            locker.rollback()
            if lock_at == "commit":
                with pytest.raises(ValueError, match="路径尚未同步"):
                    deletion_wav_path("A", str(wav), db)
            wait_until(lambda: moved or errors)
            if lock_at == "commit":
                assert not moved and len(errors) == 1 and "已保留在原路径" in errors[0]
                assert not bridge.is_relocating("A") and "待核对" not in errors[0]
                assert wav.read_bytes() == b"recording" and csv.read_text() == "spectrum"
                assert not target.exists() and not target_csv.exists()
                assert locker.execute("SELECT file_path FROM audio_data_table").fetchone() == (wav.as_posix(),)
                assert delete_audio_recordings(old_plan, manager) == (["A"], [])
                return
            assert len(moved) == 1 and not errors
            assert not bridge.is_relocating_source(wav)
            assert locker.execute("SELECT file_path FROM audio_data_table").fetchone() == (target.as_posix(),)
            deleted, messages = delete_audio_recordings(old_plan, manager)
            assert not deleted and "重新确认" in messages[0]
            current = deletion_wav_path("A", str(wav), db)
            plans = plan_audio_record_deletion([("A", current)])
            assert plans[0].files["analysis_csv"] == (str(target_csv),)
            assert delete_audio_recordings(plans, manager) == (["A"], [])
            assert not target.exists() and not target_csv.exists()
            assert locker.execute("SELECT count(*) FROM audio_data_table").fetchone() == (0,)
            # A previously committed label can reach Qt after deletion finishes.
            bridge.submit(moved[0].record)
            wait_until(lambda: not bridge.is_relocating("A"))
            assert len(moved) == 1 and not errors
        finally:
            locker.rollback()
            wait_until(bridge.shutdown)


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing semantics")
@pytest.mark.parametrize("held_file", ["wav", "csv"])
def test_external_file_lock_reports_once_and_other_jobs_finish(ui_qapp, tmp_path, held_file):
    db = tmp_path / "recordings.db"
    source = tmp_path / "product" / "audio" / "not_labeled"
    source.mkdir(parents=True)
    csv_root = tmp_path / "product" / "csv"
    first = source / "first.wav"
    first.write_bytes(b"first")
    csv = csv_root / "not_labeled" / first.stem / "spl.csv"
    csv.parent.mkdir(parents=True)
    csv.write_text("spectrum")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE audio_data_table(audio_data_id TEXT PRIMARY KEY, file_path TEXT UNIQUE, labels)")
        conn.execute("INSERT INTO audio_data_table VALUES(?,?,?)", ("first", first.as_posix(), "NG"))
    bridge = WorkbenchRelocationBridge(WorkbenchRecordingRelocation(db), CsvTaskLedger(), (), None)
    moved, failures = [], []
    bridge.moved.connect(lambda job: moved.append(job.record.audio_data_id))
    bridge.failed.connect(failures.append)
    target = source.parent / "NG" / first.name
    try:
        with (first if held_file == "wav" else csv).open("rb"):
            wait_until(lambda: bool(failures))
            second = source / "second.wav"
            second.write_bytes(b"second")
            with closing(sqlite3.connect(db)) as conn, conn:
                conn.execute("INSERT INTO audio_data_table VALUES(?,?,?)", ("second", second.as_posix(), "OK"))
            bridge.submit(AudioLabelUpdate("second", second.as_posix(), "OK"))
            wait_until(lambda: "second" in moved)
        wait_until(bridge.shutdown)
        assert moved == ["second"] and len(failures) == 1
        assert str(first) in failures[0] and str(target) in failures[0]
        assert first.read_bytes() == b"first" and not target.exists()
        assert csv.read_text() == "spectrum"
        with closing(sqlite3.connect(db)) as conn:
            row = conn.execute("SELECT file_path FROM audio_data_table WHERE audio_data_id='first'").fetchone()
            assert row == (first.as_posix(),)
    finally:
        wait_until(bridge.shutdown)


def test_held_file_move_does_not_delay_tcp_display_or_labels(paired_recording_workbench, workbench, tmp_path, caplog):
    caplog.set_level("INFO", logger="core")
    w = paired_recording_workbench
    stations = w.config.recording.context.stations
    stations = (*stations, replace(stations[-1], station_id="fourth", station_name="第四工位"))
    conditions = tuple(replace(c, applicable_station_ids=tuple(s.station_id for s in stations))
                       for c in w.config.recording.context.conditions)
    layout = replace(w.config.ui.layout, column_source="product_stations")
    w.repository.result = configuration_with(
        w.config, stations=stations, conditions=conditions, plot_layout=layout,
        test_queues={'queue-a': spl_queue()},
    )
    w.controller.refresh_configuration()
    db = tmp_path / "test.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE audio_data_table(audio_data_id TEXT PRIMARY KEY, file_path TEXT UNIQUE,"
                     "product_model TEXT,sample_rate INTEGER,record_date TEXT,labels TEXT,barcode TEXT,stimulus_id TEXT)")
    archive = WorkbenchRecordingArchive(db)
    def save(result, product, day, callback):
        archive.save(result, product, day)
        callback(result.request_id, None)
    w.controller.bind_recording(replace(w.controller._recording, submit_archive=save))
    service = AnalysisServiceStub()
    w.controller.bind_analysis_service(service, lambda _: None)
    w.controller.activate_analysis()
    busy = Event()

    class ObservedLabelRepository(AudioLabelRepository):
        def update(self, wav_path, label):
            try:
                return super().update(wav_path, label)
            except AudioLabelPersistenceError:
                busy.set()
                raise

    labels = AudioLabelSyncBridge(ObservedLabelRepository(db, timeout=0))
    w.controller.bind_audio_label_sync(labels.submit)
    started, resume = Event(), Event()
    repo = WorkbenchRecordingRelocation(db)
    move = repo.relocate
    def pause(job):
        started.set()
        assert resume.wait(15)
        return move(job)
    repo.relocate = pause
    relocation = WorkbenchRelocationBridge(repo, CsvTaskLedger(), (), None)
    moved, errors = [], []
    labels.failed.connect(lambda job, error: errors.append(str(error)))
    labels.relocation_ready.connect(relocation.submit)
    relocation.moved.connect(w.controller.apply_wav_relocation)
    relocation.moved.connect(moved.append)
    relocation.failed.connect(errors.append)
    tcp = TcpServiceDialog()
    tcp.set_plc_controller(w.controller)
    w.controller.bind_recording(replace(
        w.controller._recording, read_station_sn_codes=lambda: tcp.active_station_sn_codes))
    client = QTcpSocket()
    writer = sqlite3.connect(db)
    try:
        assert tcp.server.listen(QHostAddress.LocalHost, 0)
        client.connectToHost(QHostAddress.LocalHost, tcp.server.serverPort())
        wait_until(lambda: bool(tcp._clients))
        w.controller.tcp_result_callback = tcp.publish_result
        tasks = []
        assert plc_command(client, wait_until, 'initialize', 'init')['success']
        for index in range(2):
            if index == 0:
                reply = plc_command(client, wait_until, 'start_forward', 'r1', sn_codes=list('ABCD'))
            else:
                reply = plc_command(client, wait_until, 'start_reverse', 'r1')
            assert reply['success'], reply
            capture(w, index)
            wait_until(client.canReadLine)
            done = json.loads(bytes(client.readLine()))
            assert done['type'] == ('forward_complete' if index == 0 else 'reverse_complete')
            assert done['request_id'] == 'r1'
            group = w.requests[-1].station_group
            Path(group.final_path).mkdir(parents=True, exist_ok=True)
            for station in group.stations:
                (Path(group.final_path) / station.filename).write_bytes(b"simulated WAV")
            w.complete()
            tasks.extend(service.submissions[-1]["tasks"])
        assert len(tasks) == 8
        writer.execute("BEGIN EXCLUSIVE")
        for task in tasks:
            service.events.append(dict(event_type="task_started", task_id=task["task_id"],
                                       station_id=task["station_id"], payload={"started_at": perf_counter()}))
            wav = Path(task["wav_path"])
            csv_dir = wav.parents[2] / "csv" / "not_labeled" / wav.stem
            csv_dir.mkdir(parents=True, exist_ok=True)
            (csv_dir / "SPL_总体声压级.csv").write_text("70.0", encoding="utf-8")
            service.events.append(result_event(task, [instance(judgement="NG", metrics={"overall_spl": 70.0})]))
            w.controller.poll_analysis_events()
        wait_until(client.canReadLine)
        packet = json.loads(bytes(client.readLine()))
        assert packet['type'] == 'plc_results' and packet['request_id'] == 'r1'
        lines = packet['stations']
        assert len(lines) == 4
        ready, = (m for m in caplog.messages if "stage=tcp_ready " in m)
        assert "stage_ms=-" not in ready and f"round={lines[0]['round_id']}" in ready
        assert sum("stage=analysis_start " in m for m in caplog.messages) == 8
        assert all(row["type"] == "station_result" and row["result"] == "NG" for row in lines)
        assert workbench.panel.get_station_data(1)["result"] == "NG"
        wait_until(busy.is_set)
        assert labels.pending == 8 and not moved and not errors
        assert plc_command(client, wait_until, 'start_forward', 'r2', sn_codes=list('EFGH'))['success']
        capture(w, 2)
        assert len(w.requests) == 3 and w.controller.recording_busy
        writer.rollback()
        wait_until(lambda: not labels.pending)
        assert not errors
        wait_until(started.is_set)
        with closing(sqlite3.connect(db)) as conn:
            assert conn.execute("SELECT count(*) FROM audio_data_table WHERE labels='NG'").fetchone() == (8,)
        assert not moved and Path(tasks[0]["wav_path"]).exists()
        for task in tasks:
            wav = Path(task["wav_path"])
            assert not (wav.parents[2] / "csv" / "not_labeled" / wav.stem / "analysis_judgement.csv").exists()
        resume.set()
        wait_until(lambda: len(moved) == 8 or errors)
        assert not errors
        assert all(job.target.is_file() and not job.source.exists() for job in moved)
        for job in moved:
            root = job.target.parents[2] / "csv"
            assert (root / "NG" / job.target.stem / "SPL_总体声压级.csv").read_text(encoding="utf-8") == "70.0"
            assert not (root / "NG" / job.target.stem / "analysis_judgement.csv").exists()
            assert not (root / "not_labeled" / job.target.stem).exists()
        recording_day = date.fromisoformat(moved[0].source.name[:10])
        snapshot = w.controller.refresh_wav_details(recording_day, force=True)
        assert {Path(row.record.analysis_reference.wav_path) for row in snapshot.rows} == {
            job.target for job in moved
        }
    finally:
        writer.close()
        resume.set()
        labels.begin_shutdown()
        wait_until(lambda: labels.is_closed)
        wait_until(relocation.shutdown)
        client.abort()
        tcp.stop_service()
        tcp.close()


@pytest.mark.parametrize("committed,exhausted", [(False, False), (True, False), (False, True)])
def test_new_recording_only_rechecks_uncertain_commit(ui_qapp, tmp_path, monkeypatch, committed, exhausted):
    db = tmp_path / "audio.db"
    folder = tmp_path / "product" / "audio" / "not_labeled"
    folder.mkdir(parents=True)
    records = []
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE audio_data_table(audio_data_id TEXT PRIMARY KEY, file_path TEXT, labels TEXT)")
        for name in ("first", "second"):
            path = folder / f"{name}.wav"
            path.write_bytes(name.encode())
            conn.execute("INSERT INTO audio_data_table VALUES(?,?,'not_labeled')", (name, path.as_posix()))
            records.append(PendingClassification(name, path.as_posix(), "OK"))

    repo = WorkbenchRecordingRelocation(db)
    ledger = CsvTaskLedger()
    bridge = WorkbenchRelocationBridge(repo, ledger, (), None)
    wait_until(lambda: not bridge._timer.isActive())
    first, second = records
    moves, errors, commits, checks = [], [], [], []
    bridge.moved.connect(lambda job: moves.append(job.record.audio_data_id))
    bridge.failed.connect(errors.append)
    source = Path(first.file_path)
    target = folder.parent / "OK" / source.name
    journal = relocation_journal(folder.parent, "first")
    commit, verify = repo._commit, repo.verify_commit
    now = [100.0]
    monkeypatch.setattr(relocation_module, "monotonic", lambda: now[0])

    with closing(sqlite3.connect(db, isolation_level=None, check_same_thread=False)) as lock:
        def interrupt(job):
            commits.append(job.record.audio_data_id)
            if job.record != first:
                return commit(job)
            if committed:
                commit(job)
            lock.execute("BEGIN EXCLUSIVE")
            raise sqlite3.OperationalError("unknown commit result")

        def check(job, reason):
            checks.append(job.record.audio_data_id)
            return verify(job, reason)

        monkeypatch.setattr(repo, "_commit", interrupt)
        monkeypatch.setattr(repo, "verify_commit", check)
        try:
            bridge.submit(first)
            wait_until(lambda: bridge.retry_message or errors)
            assert not errors and not moves and journal.is_file() and target.is_file()
            assert ledger.paths_busy((str(source),)) and ledger.paths_busy((str(target),))
            bridge.submit(first)
            if exhausted:
                assert not bridge.shutdown()
            else:
                lock.rollback()
                bridge.submit(second)
                wait_until(lambda: moves == ["second"])
                assert bridge.is_relocating("first")
            for attempt in range(2 if exhausted else 1):
                now[0] += 2
                bridge._step()
                wait_until(lambda: len(checks) == attempt + 2 and bridge._active is None)
            assert not bridge.pending
            assert not bridge.busy
            assert commits.count("first") == 1
            assert not ledger.paths_busy((str(source), str(target)))
            if exhausted:
                assert len(checks) == 3 and journal.exists()
                assert len(errors) == 1 and "待核对" in errors[0] and "保留为未标记" not in errors[0]
                assert bridge.is_relocating("first")
                assert target.exists() and not source.exists()
            elif committed:
                assert moves == ["second", "first"] and not errors
                assert target.exists() and not source.exists() and not journal.exists()
            else:
                assert moves == ["second"] and len(errors) == 1 and "保留为未标记" in errors[0]
                assert source.exists() and not target.exists() and not journal.exists()
        finally:
            lock.rollback()
            now[0] += 10
            wait_until(bridge.shutdown)


@pytest.mark.parametrize("close_at", ["in_flight", "waiting", "exhausted"])
def test_discovery_busy_is_bounded_and_closing_does_not_restart_it(ui_qapp, tmp_path, monkeypatch, close_at):
    db = tmp_path / "recordings.db"
    now = [100.0]
    monkeypatch.setattr(relocation_module, "monotonic", lambda: now[0])
    repo = WorkbenchRecordingRelocation(db)
    calls, failures = [], []
    discover = repo.discover

    def scan(paths):
        calls.append(paths)
        return discover(paths)

    monkeypatch.setattr(repo, "discover", scan)
    with closing(sqlite3.connect(db, isolation_level=None)) as lock:
        lock.execute("CREATE TABLE audio_data_table(audio_data_id TEXT, file_path TEXT, labels TEXT)")
        lock.execute("BEGIN EXCLUSIVE")
        bridge = WorkbenchRelocationBridge(repo, CsvTaskLedger(), (), None)
        bridge.failed.connect(failures.append)
        bridge._timer.stop()
        try:
            assert bridge.busy and not bridge.pending
            if close_at == "in_flight":
                assert not bridge.shutdown()
            count = 3 if close_at == "exhausted" else 1
            for i in range(count):
                if i:
                    now[0] += 2
                    bridge._step()
                bridge._future.exception(timeout=3)
                bridge._step()
            assert len(calls) == count
            assert len(failures) == int(close_at == "exhausted")
            assert bridge.busy == (close_at == "waiting")
            assert bridge.shutdown() and bridge.shutdown()
            assert not bridge.retry_message and not bridge._timer.isActive()
        finally:
            lock.rollback()
            if bridge.pending or bridge._future is not None:
                bridge._timer.start(10)
            wait_until(bridge.shutdown)


def test_stopping_discovery_drains_new_recordings_but_defers_late_history(ui_qapp, tmp_path):
    db = tmp_path / "audio.db"
    folder = tmp_path / "motor" / "audio" / "not_labeled"
    folder.mkdir(parents=True)
    old, new = folder / "old.wav", folder / "new.wav"
    old.write_bytes(b"old")
    new.write_bytes(b"new")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE audio_data_table(audio_data_id TEXT PRIMARY KEY, file_path TEXT, labels TEXT)")
        conn.execute("INSERT INTO audio_data_table VALUES('old',?,'NG')", (old.as_posix(),))
        conn.execute("INSERT INTO audio_data_table VALUES('new',?,'not_labeled')", (new.as_posix(),))
    repo = WorkbenchRecordingRelocation(db)
    bridge = WorkbenchRelocationBridge(repo, CsvTaskLedger(), (), None)
    bridge.stop_discovery()
    bridge.submit(PendingClassification("new", new.as_posix(), "OK"))
    wait_until(bridge.shutdown)
    assert old.is_file() and not new.exists()
    assert (folder.parent / "OK" / new.name).read_bytes() == b"new"
    [deferred], _ = repo.discover()
    assert deferred.source == old
