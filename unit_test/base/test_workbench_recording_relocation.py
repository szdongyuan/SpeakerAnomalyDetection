import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from base.audio_label_repository import AudioLabelUpdate, PendingClassification
from base.audio_analysis_result_source import discover_recording_results
from base.audio_record_delete import delete_audio_recordings, deletion_wav_path, plan_audio_record_deletion
from base.audio_record_package import collect_audio_package_files
from base.recording_management import RecordingManager
from base.workbench_recording_relocation import (
    ClassificationRolledBack, RelocationError, WavRelocation, WorkbenchRecordingRelocation,
    checked_recording_path, relocation_journal,
)


@pytest.fixture
def archive(tmp_path):
    db = tmp_path / "audio.db"
    source = tmp_path / "motor" / "audio" / "not_labeled" / "A.wav"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"test recording")
    update = AudioLabelUpdate("stable-id", source.as_posix(), "NG")
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE audio_data_table(audio_data_id PRIMARY KEY, file_path UNIQUE, labels)")
        conn.execute("INSERT INTO audio_data_table VALUES(?,?,?)", (update.audio_data_id, update.file_path, update.label))
    return WorkbenchRecordingRelocation(db), WavRelocation.from_label(update)


def test_move_keeps_csv_and_identity_and_can_be_replayed(archive):
    repo, job = archive
    csv = job.source.parents[2] / "csv" / "A" / "analysis_judgement.csv"
    csv.parent.mkdir(parents=True)
    csv.write_bytes(b"NG")
    assert repo.discover() == ([job], [])
    repo.relocate(job)
    repo.relocate(job)
    assert repo._row(job) == (job.target.as_posix(), "NG")
    assert not job.source.exists() and job.target.read_bytes() == b"test recording"
    assert csv.read_bytes() == b"NG"
    pending, restored = repo.discover([job.record.file_path])
    assert not pending and restored == [job]
    files = collect_audio_package_files([str(job.target)])
    assert [entry.source for entry in files["analysis_csv"]] == [str(csv)]


def test_journal_cleanup_failure_reports_success(archive, monkeypatch, caplog):
    repo, job = archive
    unlink = Path.unlink

    def unlink_except_journal(path, *args, **kwargs):
        if path.match(".relocate-*.json"):
            raise PermissionError("journal is locked")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink_except_journal)
    assert repo.relocate(job) == job
    assert job.target.read_bytes() == b"test recording" and not job.source.exists()
    assert repo._row(job) == (job.new_db_path, "NG")
    assert repo.discover()[0] == []
    assert "journal is locked" in caplog.text


@pytest.fixture(params=["OK", "NG"])
def classified_with_journal(archive, monkeypatch, request):
    repo, old = archive
    job = WavRelocation.from_label(PendingClassification("stable-id", old.record.file_path, request.param))
    with closing(sqlite3.connect(repo.database_path)) as db, db:
        db.execute("UPDATE audio_data_table SET labels='not_labeled'")
    csv = job.source.parents[2] / "csv" / "not_labeled" / job.source.stem / "fft.csv"
    csv.parent.mkdir(parents=True)
    csv.write_bytes(b"analysis")
    monkeypatch.setattr("base.workbench_recording_relocation._clear_journal", lambda *_: None)
    repo.relocate(job)
    journal = relocation_journal(job.target.parents[1], job.record.audio_data_id)
    assert journal.is_file()
    return repo, job, journal, csv.parents[2] / request.param / job.target.stem / csv.name


def test_confirmed_archive_with_leftover_journal_can_be_deleted(classified_with_journal):
    repo, job, _, csv = classified_with_journal
    record_id = job.record.audio_data_id
    path = deletion_wav_path(record_id, job.new_db_path, repo.database_path)
    manager = RecordingManager()
    manager.db_path = str(repo.database_path)
    plans = plan_audio_record_deletion([(record_id, path)])
    assert delete_audio_recordings(plans, manager) == ([record_id], [])
    assert not job.target.exists() and not csv.exists() and repo._row(job) is None


@pytest.mark.parametrize("change", ["wav", "csv", "journal", "label", "verdict", "source"])
def test_unverified_archive_blocks_delete_before_and_after_confirmation(classified_with_journal, change):
    repo, job, journal, csv = classified_with_journal
    record_id = job.record.audio_data_id
    path = deletion_wav_path(record_id, job.new_db_path, repo.database_path)
    plans = plan_audio_record_deletion([(record_id, path)])
    if change == "wav":
        job.target.write_bytes(b"replacement recording")
    elif change == "csv":
        csv.parent.rename(csv.parent.with_name("original"))
        csv.parent.mkdir()
        csv.write_bytes(b"replacement analysis")
    elif change == "journal":
        journal.write_text("{", encoding="utf-8")
    elif change == "verdict":
        manifest = json.loads(journal.read_text(encoding="utf-8"))
        manifest["verdict"] = "NG" if job.record.label == "OK" else "OK"
        journal.write_text(json.dumps(manifest), encoding="utf-8")
    elif change == "label":
        with closing(sqlite3.connect(repo.database_path)) as db, db:
            db.execute("UPDATE audio_data_table SET labels='not_labeled'")
    else:
        job.source.write_bytes(b"unexpected file")

    before = (job.target.read_bytes(), csv.read_bytes(), repo._row(job))
    manager = RecordingManager()
    manager.db_path = str(repo.database_path)
    deleted, errors = delete_audio_recordings(plans, manager)
    assert (job.target.exists(), csv.exists(), journal.exists()) == (True, True, True)
    assert (job.target.read_bytes(), csv.read_bytes(), repo._row(job)) == before
    assert not deleted and len(errors) == 1 and "归档记录" in errors[0]
    with pytest.raises(ValueError, match="归档记录"):
        deletion_wav_path(record_id, path, repo.database_path)


def test_delete_rechecks_each_confirmed_record_independently(classified_with_journal):
    repo, job, journal, csv = classified_with_journal
    other = job.target.with_name("B.wav")
    other.write_bytes(b"other recording")
    with closing(sqlite3.connect(repo.database_path)) as db, db:
        db.execute("INSERT INTO audio_data_table VALUES(?,?,?)", ("other", other.as_posix(), job.record.label))
    plans = plan_audio_record_deletion([(job.record.audio_data_id, job.new_db_path), ("other", other.as_posix())])
    job.target.write_bytes(b"changed after confirmation")
    manager = RecordingManager()
    manager.db_path = str(repo.database_path)
    deleted, errors = delete_audio_recordings(plans, manager)
    assert deleted == ["other"] and len(errors) == 1
    assert not other.exists() and repo._row(job) is not None
    assert job.target.read_bytes() == b"changed after confirmation" and csv.is_file() and journal.is_file()


def test_delete_verified_archive_with_relative_path(classified_with_journal, monkeypatch, tmp_path):
    repo, job, _, csv = classified_with_journal
    (tmp_path / "consts").mkdir()
    root = str(tmp_path / "consts" / "..")
    monkeypatch.setattr("consts.running_consts.DEFAULT_DIR", root)
    monkeypatch.setattr("base.audio_record_delete.DEFAULT_DIR", root)
    relative = job.target.relative_to(tmp_path).as_posix()
    with closing(sqlite3.connect(repo.database_path)) as db, db:
        db.execute("UPDATE audio_data_table SET file_path=?", (relative,))
    record_id = job.record.audio_data_id
    path = deletion_wav_path(record_id, relative, repo.database_path)
    plans = plan_audio_record_deletion([(record_id, path)], application_root=root)
    manager = RecordingManager()
    manager.db_path = str(repo.database_path)
    assert delete_audio_recordings(plans, manager) == ([record_id], [])
    assert not job.target.exists() and not csv.exists() and repo._row(job) is None


def test_delete_does_not_pick_up_unrelated_legacy_csv(archive, monkeypatch):
    repo, old = archive
    job = WavRelocation.from_label(PendingClassification("stable-id", old.record.file_path, "OK"))
    with closing(sqlite3.connect(repo.database_path)) as db, db:
        db.execute("UPDATE audio_data_table SET labels='not_labeled'")
    monkeypatch.setattr("base.workbench_recording_relocation._clear_journal", lambda *_: None)
    repo.relocate(job)
    assert deletion_wav_path(job.record.audio_data_id, job.new_db_path, repo.database_path) == job.new_db_path
    csv = job.target.parents[2] / "csv" / job.target.stem / "other.csv"
    csv.parent.mkdir(parents=True)
    csv.write_bytes(b"another recording")
    with pytest.raises(ValueError, match="归档记录"):
        deletion_wav_path(job.record.audio_data_id, job.new_db_path, repo.database_path)
    assert job.target.is_file() and csv.is_file() and repo._row(job) is not None


def test_relative_database_paths_are_resolved_from_application_root(archive, monkeypatch, tmp_path):
    from consts import running_consts

    repo, job = archive
    monkeypatch.setattr(running_consts, "DEFAULT_DIR", str(tmp_path))
    relative = job.source.relative_to(tmp_path).as_posix()
    with closing(sqlite3.connect(repo.database_path)) as db, db:
        db.execute("UPDATE audio_data_table SET file_path=?", (relative,))
    [job], _ = repo.discover()
    repo.relocate(job)
    assert repo._row(job) == ("motor/audio/NG/A.wav", "NG")
    assert job.target.is_file()


@pytest.mark.parametrize("verdict", ["OK", "NG"])
def test_csv_group_follows_verdict_and_can_be_packaged(archive, verdict):
    repo, old = archive
    with closing(sqlite3.connect(repo.database_path)) as db, db:
        db.execute("UPDATE audio_data_table SET labels=?", (verdict,))
    [job], _ = repo.discover()
    root = old.source.parents[2] / "csv"
    pending = root / "not_labeled" / "A"
    pending.mkdir(parents=True)
    for name in ("fft.csv", "spl.csv"):
        (pending / name).write_text(name)
    repo.relocate(job)
    repo.relocate(job)
    assert not pending.exists()
    directory = root / verdict / "A"
    assert {p.name: p.read_text() for p in directory.iterdir()} == {"fft.csv": "fft.csv", "spl.csv": "spl.csv"}
    assert {entry.source for entry in collect_audio_package_files([str(job.target)])["analysis_csv"]} == {
        str(directory / name) for name in ("fft.csv", "spl.csv")
    }


def test_conflict_never_overwrites(archive):
    repo, job = archive
    job.target.parent.mkdir()
    job.target.write_bytes(b"another")
    with pytest.raises(RelocationError):
        repo.relocate(job)
    assert job.target.read_bytes() == b"another" and job.source.exists()


def test_restart_between_wav_and_csv_renames(archive, monkeypatch):
    repo, job = archive
    source = job.source.parents[2] / "csv" / "not_labeled" / "A"
    source.mkdir(parents=True)
    (source / "spl.csv").write_text("SPL")

    class SimulatedProcessExit(BaseException):
        pass

    def stop_before_csv(*_):
        raise SimulatedProcessExit()

    with monkeypatch.context() as patch:
        patch.setattr("base.workbench_recording_relocation._move_csv_directory", stop_before_csv)
        with pytest.raises(SimulatedProcessExit):
            repo.relocate(job)
    assert job.target.is_file() and source.is_dir()
    restarted = WorkbenchRecordingRelocation(repo.database_path)
    [pending], _ = restarted.discover()
    restarted.relocate(pending)
    assert (source.parents[1] / "NG" / "A" / "spl.csv").read_text() == "SPL"
    assert not source.exists() and restarted._row(job) == (job.new_db_path, "NG")


def test_existing_csv_target_does_not_overwrite_either_group(archive):
    repo, job = archive
    csv = job.source.parents[2] / "csv"
    for label in ("not_labeled", "NG"):
        directory = csv / label / "A"
        directory.mkdir(parents=True)
        (directory / "fft.csv").write_text(label)
    with pytest.raises(RelocationError):
        repo.relocate(job)
    assert job.source.is_file() and not job.target.exists()
    for label in ("not_labeled", "NG"):
        assert (csv / label / "A" / "fft.csv").read_text() == label


@pytest.mark.parametrize("legacy", [False, True])
def test_view_and_delete_only_matching_csv_folder(archive, legacy):
    repo, job = archive
    root = job.source.parents[2] / "csv"
    original = (root if legacy else root / "not_labeled") / "A"
    original.mkdir(parents=True)
    (original / "SPL_CH1_总体值.csv").write_bytes(b"1")
    sibling = root / "OK" / "B"
    sibling.mkdir(parents=True)
    (sibling / "fft.csv").write_text("keep")
    repo.relocate(job)
    expected = original if legacy else root / "NG" / "A"
    assert ("分析数据", str(expected)) in discover_recording_results(job.target).directories
    manager = RecordingManager()
    manager.db_path = str(repo.database_path)
    plans = plan_audio_record_deletion([(job.record.audio_data_id, job.new_db_path)])
    deleted, errors = delete_audio_recordings(plans, manager)
    assert deleted == [job.record.audio_data_id] and not errors
    assert not expected.exists() and not job.target.exists()
    assert (sibling / "fft.csv").read_text() == "keep"


def test_database_failure_compensates_then_retries(archive, monkeypatch):
    repo, job = archive
    csv = job.source.parents[2] / "csv" / "not_labeled" / "A"
    csv.mkdir(parents=True)
    (csv / "spl.csv").write_text("original")
    def fail(_job):
        raise sqlite3.OperationalError("locked")
    with monkeypatch.context() as patch:
        patch.setattr(repo, "_commit", fail)
        with pytest.raises(RelocationError, match="录音已保留在原路径"):
            repo.relocate(job)
    assert job.source.is_file() and not job.target.exists()
    assert repo._row(job) == (job.record.file_path, "NG")
    assert (csv / "spl.csv").read_text() == "original"
    assert not (csv.parents[1] / "NG" / "A").exists()
    repo.relocate(job)
    assert job.target.is_file() and not job.source.exists()


def test_interruption_before_rename_is_recovered(archive, monkeypatch):
    repo, job = archive

    class SimulatedProcessExit(BaseException):
        pass

    def interrupt(*_):
        raise SimulatedProcessExit()

    with monkeypatch.context() as patch:
        patch.setattr("base.workbench_recording_relocation._move", interrupt)
        with pytest.raises(SimulatedProcessExit):
            repo.relocate(job)
    assert job.source.exists() and not job.target.exists()
    [pending], _ = repo.discover()
    repo.relocate(pending)
    assert repo._row(job) == (job.new_db_path, "NG")
    assert not list(job.source.parents[1].glob(".relocate-*.json"))


@pytest.mark.parametrize("conflict", ["wav", "csv"])
def test_failed_rollback_identifies_wav_and_protects_partial_files(archive, monkeypatch, conflict):
    repo, job = archive
    csv = job.source.parents[2] / "csv" / "not_labeled" / "A"
    csv.mkdir(parents=True)
    (csv / "fft.csv").write_bytes(b"original")

    def reject_commit(_job):
        if conflict == "wav":
            job.source.write_bytes(b"other recording")
        else:
            csv.mkdir()
            (csv / "fft.csv").write_bytes(b"other data")
        raise sqlite3.IntegrityError("write failed")

    monkeypatch.setattr(repo, "_commit", reject_commit)
    with pytest.raises(RelocationError, match="录音路径尚未同步") as caught:
        repo.relocate(job)
    actual = job.target if conflict == "wav" else job.source
    assert f"WAV 当前位置：{actual}" in str(caught.value)
    assert actual.read_bytes() == b"test recording"
    if conflict == "wav":
        assert job.source.read_bytes() == b"other recording"
        assert not csv.exists()
        assert (csv.parents[1] / "NG" / "A" / "fft.csv").read_bytes() == b"original"
    else:
        assert (csv / "fft.csv").read_bytes() == b"other data"
        assert (csv.parents[1] / "NG" / "A" / "fft.csv").read_bytes() == b"original"
    with pytest.raises(ValueError, match="路径尚未同步"):
        deletion_wav_path(job.record.audio_data_id, job.record.file_path, repo.database_path)


def test_commit_error_after_database_updated_keeps_archived_recording(archive, monkeypatch):
    repo, job = archive
    commit = repo._commit

    def commit_then_report_error(job):
        commit(job)
        raise sqlite3.OperationalError("commit acknowledgement failed")

    monkeypatch.setattr(repo, "_commit", commit_then_report_error)
    assert repo.relocate(job) == job
    assert not job.source.exists() and job.target.read_bytes() == b"test recording"
    assert repo._row(job) == (job.new_db_path, "NG")


def test_crash_after_rename_is_recovered_without_second_row(archive, monkeypatch):
    repo, job = archive
    csv = job.source.parents[2] / "csv" / "not_labeled" / "A"
    csv.mkdir(parents=True)
    (csv / "fft.csv").write_text("data")
    def interrupt(_job):
        raise InterruptedError("simulated process death")
    monkeypatch.setattr(repo, "_commit", interrupt)
    with pytest.raises(InterruptedError):
        repo.relocate(job)
    assert not job.source.exists() and job.target.is_file()
    restarted = WorkbenchRecordingRelocation(repo.database_path)
    pending, _ = restarted.discover()
    restarted.relocate(pending[0])
    assert restarted._row(job) == (job.new_db_path, "NG")
    assert (csv.parents[1] / "NG" / "A" / "fft.csv").read_text() == "data"
    assert not csv.exists()


@pytest.mark.parametrize("commit_first", [False, True])
def test_interrupted_classification_reconciles_files_and_verdict(archive, monkeypatch, commit_first):
    repo, old = archive
    update = PendingClassification(old.record.audio_data_id, old.record.file_path, "NG")
    job = WavRelocation.from_label(update)
    with closing(sqlite3.connect(repo.database_path)) as db, db:
        db.execute("UPDATE audio_data_table SET labels='not_labeled'")
    csv = job.source.parents[2] / "csv" / "not_labeled" / job.source.stem / "fft.csv"
    csv.parent.mkdir(parents=True)
    csv.write_bytes(b"spectrum")

    class Interrupted(BaseException):
        pass

    commit = repo._commit

    def interrupt(job):
        if commit_first:
            commit(job)
        raise Interrupted()

    monkeypatch.setattr(repo, "_commit", interrupt)
    with pytest.raises(Interrupted):
        repo.relocate(job)
    restarted = WorkbenchRecordingRelocation(repo.database_path)
    [pending], _ = restarted.discover()
    if commit_first:
        restarted.relocate(pending)
        assert repo._row(job) == (job.new_db_path, "NG")
        assert job.target.is_file() and not job.source.exists()
        assert (csv.parents[2] / "NG" / job.source.stem / csv.name).read_bytes() == b"spectrum"
    else:
        with pytest.raises(RelocationError, match="按未标记"):
            restarted.relocate(pending)
        assert repo._row(job) == (job.record.file_path, "not_labeled")
        assert job.source.is_file() and not job.target.exists()
        assert csv.read_bytes() == b"spectrum"
    assert restarted.discover() == ([], [])


@pytest.mark.parametrize("with_csv", [True, False])
def test_rollback_with_leftover_journal_allows_safe_access_and_restart(archive, monkeypatch, with_csv):
    repo, old = archive
    job = WavRelocation.from_label(PendingClassification("stable-id", old.record.file_path, "NG"))
    journal = relocation_journal(job.source.parents[1], "stable-id")
    csv = job.source.parents[2] / "csv" / "not_labeled" / "A" / "fft.csv"
    if with_csv:
        csv.parent.mkdir(parents=True)
        csv.write_bytes(b"analysis")
    with closing(sqlite3.connect(repo.database_path)) as db, db:
        db.execute("UPDATE audio_data_table SET labels='not_labeled'")

    unlink = Path.unlink

    def deny_cleanup(path, *args, **kwargs):
        if path == journal:
            raise PermissionError("cleanup failed")
        return unlink(path, *args, **kwargs)

    def fail_commit(job):
        raise sqlite3.OperationalError("write failed")

    path = job.record.file_path
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", deny_cleanup)
        patch.setattr(repo, "_commit", fail_commit)
        with pytest.raises(ClassificationRolledBack):
            repo.relocate(job)
        assert journal.exists()
        assert checked_recording_path("stable-id", path, repo.database_path) == path
        assert deletion_wav_path("stable-id", path, repo.database_path) == path

    # A foreign target or missing companion must still block destructive actions.
    job.target.write_bytes(b"unrelated")
    with pytest.raises(ValueError, match="路径尚未同步"):
        deletion_wav_path("stable-id", path, repo.database_path)
    job.target.unlink()
    if with_csv:
        csv.parent.rename(csv.parent.with_name("held"))
        with pytest.raises(ValueError, match="路径尚未同步"):
            deletion_wav_path("stable-id", path, repo.database_path)
        csv.parent.with_name("held").rename(csv.parent)

    restarted = WorkbenchRecordingRelocation(repo.database_path)
    [pending], _ = restarted.discover()
    assert restarted.relocate(pending) is None
    assert not journal.exists() and not job.target.exists()
    assert job.source.read_bytes() == b"test recording"
    assert restarted._row(job) == (path, "not_labeled")
    assert restarted.discover() == ([], [])
