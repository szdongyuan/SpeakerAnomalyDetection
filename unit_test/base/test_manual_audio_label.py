import sqlite3
from contextlib import closing

import pytest

from base.manual_audio_label import change_audio_label, recover_manual_audio_labels, _identity, _schema
import json


@pytest.mark.parametrize("folder,label", [("not_labeled", "OK"), ("OK", "NG"), ("NG", "not_labeled"), ("", "OK")])
def test_manual_label_moves_wav_csv_and_database(tmp_path, folder, label):
    audio = tmp_path / "product" / "audio"
    source = audio / folder / "record.wav"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"wav")
    csv = tmp_path / "product" / "csv" / folder / "record" / "result.csv"
    csv.parent.mkdir(parents=True)
    csv.write_bytes(b"csv")
    db_path = tmp_path / "test.db"
    old_path = source.as_posix()
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE audio_data_table(audio_data_id TEXT, file_path TEXT, labels TEXT)")
        db.execute("INSERT INTO audio_data_table VALUES ('id', ?, ?)", (old_path, folder or "not_labeled"))
    new_path = change_audio_label(db_path, "id", old_path, folder or "not_labeled", label, application_root=tmp_path)
    assert not source.exists()
    assert (audio / label / "record.wav").read_bytes() == b"wav"
    assert (tmp_path / "product" / "csv" / label / "record" / "result.csv").read_bytes() == b"csv"
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT file_path, labels FROM audio_data_table").fetchone() == (new_path, label)


def test_manual_label_rejects_existing_target(tmp_path):
    audio = tmp_path / "audio"
    source, target = audio / "NG" / "record.wav", audio / "OK" / "record.wav"
    source.parent.mkdir(parents=True)
    target.parent.mkdir(parents=True)
    source.write_bytes(b"source")
    target.write_bytes(b"target")
    with pytest.raises(ValueError, match="同名"):
        change_audio_label(tmp_path / "db", "id", str(source), "NG", "OK", application_root=tmp_path)
    assert source.read_bytes() == b"source" and target.read_bytes() == b"target"


def test_failed_database_update_restores_files(tmp_path):
    audio = tmp_path / "audio"
    source = audio / "NG" / "record.wav"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"wav")
    db_path = tmp_path / "test.db"
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE audio_data_table(audio_data_id TEXT, file_path TEXT, labels TEXT)")
        db.execute("INSERT INTO audio_data_table VALUES ('id', ?, 'NG')", (source.as_posix(),))
        db.execute("CREATE TRIGGER reject_update BEFORE UPDATE ON audio_data_table BEGIN SELECT RAISE(ABORT, 'blocked'); END")
    with pytest.raises(sqlite3.IntegrityError):
        change_audio_label(db_path, "id", source.as_posix(), "NG", "OK", application_root=tmp_path)
    assert source.read_bytes() == b"wav"
    assert not (audio / "OK" / "record.wav").exists()


@pytest.mark.parametrize("stage", ["journal", "wav", "csv", "committed"])
def test_recovers_interrupted_label_change(tmp_path, stage):
    audio = tmp_path / "product" / "audio"
    source, target = audio / "NG" / "record.wav", audio / "OK" / "record.wav"
    source.parent.mkdir(parents=True)
    target.parent.mkdir(parents=True)
    source.write_bytes(b"wav")
    old_csv = tmp_path / "product" / "csv" / "NG" / "record"
    new_csv = tmp_path / "product" / "csv" / "OK" / "record"
    old_csv.mkdir(parents=True)
    new_csv.parent.mkdir(parents=True)
    (old_csv / "data.csv").write_bytes(b"csv")
    db_path = tmp_path / "test.db"
    from base.recording_management import RecordingManager
    new_path = RecordingManager.normalize_audio_path_for_db(str(target))
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute("CREATE TABLE audio_data_table(audio_data_id TEXT, file_path TEXT, labels TEXT)")
        db.execute("INSERT INTO audio_data_table VALUES ('id', ?, 'NG')", (source.as_posix(),))
        _schema(db)
        db.execute("INSERT INTO manual_label_pending VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                   ("id", source.as_posix(), "NG", new_path, "OK", str(old_csv),
                    json.dumps(_identity(source)), json.dumps(_identity(old_csv))))
        if stage != "journal":
            source.rename(target)
        if stage in ("csv", "committed"):
            old_csv.rename(new_csv)
        if stage == "committed":
            db.execute("UPDATE audio_data_table SET file_path=?, labels='OK'", (new_path,))
    recover_manual_audio_labels(db_path, application_root=tmp_path)
    assert (target if stage == "committed" else source).read_bytes() == b"wav"
    assert ((new_csv if stage == "committed" else old_csv) / "data.csv").read_bytes() == b"csv"
    with closing(sqlite3.connect(db_path)) as db:
        assert db.execute("SELECT count(*) FROM manual_label_pending").fetchone() == (0,)


def test_recover_before_first_recording(tmp_path):
    database = tmp_path / "database" / "audio.db"
    recover_manual_audio_labels(database, application_root=tmp_path)
    assert not database.exists()
