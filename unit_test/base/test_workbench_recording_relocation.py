import sqlite3
from contextlib import closing

import pytest

from base.audio_label_repository import AudioLabelUpdate
from base.audio_analysis_result_source import discover_recording_results
from base.audio_record_delete import delete_audio_recordings, plan_audio_record_deletion
from base.audio_record_package import collect_audio_package_files
from base.recording_management import RecordingManager
from base.workbench_recording_relocation import RelocationError, WavRelocation, WorkbenchRecordingRelocation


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
        with pytest.raises(sqlite3.OperationalError):
            repo.relocate(job)
    assert job.source.is_file() and not job.target.exists()
    assert repo._row(job) == (job.record.file_path, "NG")
    assert (csv / "spl.csv").read_text() == "original"
    assert not (csv.parents[1] / "NG" / "A").exists()
    repo.relocate(job)
    assert job.target.is_file() and not job.source.exists()


def test_interruption_before_rename_is_recovered(archive, monkeypatch):
    repo, job = archive

    def interrupt(*_):
        raise InterruptedError("simulated process death")

    with monkeypatch.context() as patch:
        patch.setattr("base.workbench_recording_relocation._move", interrupt)
        with pytest.raises(InterruptedError):
            repo.relocate(job)
    assert job.source.exists() and not job.target.exists()
    [pending], _ = repo.discover()
    repo.relocate(pending)
    assert repo._row(job) == (job.new_db_path, "NG")
    assert not list(job.source.parents[1].glob(".relocate-*.json"))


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
