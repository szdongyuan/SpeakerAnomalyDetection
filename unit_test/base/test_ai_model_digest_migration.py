"""Lossless migration of model metadata, independent of the ONNX runtime."""

from contextlib import closing
import sqlite3

import pytest

from base.db_manager import DataSave
from consts import error_code


MODEL_COLUMNS = (
    "model_id,model_name,model_path,config_path,input_dim,output_dim,"
    "accuracy,update_date,model_description"
)


def legacy_database(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""CREATE TABLE training_model_table (
            model_id TEXT PRIMARY KEY, model_name TEXT NOT NULL UNIQUE,
            model_path TEXT NOT NULL UNIQUE, config_path TEXT NOT NULL,
            input_dim TEXT NOT NULL, output_dim INTEGER NOT NULL, accuracy REAL,
            update_date DATETIME NOT NULL, model_description TEXT
        )""")
        db.executemany(
            f"INSERT INTO training_model_table ({MODEL_COLUMNS}) VALUES (?,?,?,?,?,?,?,?,?)",
            [
                ("a", "model", "models/a/model.onnx", "models/a/config.yml", "[1,16]", 1,
                 None, "2026-11-26", "keep note"),
                ("b", "legacy", "old.keras", "old.yml", "[1,16]", 1,
                 .9, "2026-11-12", "legacy note"),
            ],
        )
        db.execute("CREATE TABLE ai_model_integrity (model_id TEXT PRIMARY KEY, digest TEXT NOT NULL)")
        db.execute("INSERT INTO ai_model_integrity VALUES (?,?)", ("a", "a" * 64))


def initialize(path):
    database = DataSave(str(path))
    try:
        return database.create_table()
    finally:
        if database.connection is not None:
            database.close()


@pytest.mark.parametrize("columns", [(), ("package_digest",), ("model_package_hash",),
                                      ("model_package_hash", "package_digest")])
@pytest.mark.parametrize("side_table", [False, True])
def test_removal_preserves_metadata_and_is_repeatable(tmp_path, columns, side_table):
    path = tmp_path / "legacy.db"
    legacy_database(path)
    with closing(sqlite3.connect(path)) as db, db:
        if not side_table:
            db.execute("DROP TABLE ai_model_integrity")
        for column in columns:
            db.execute(f"ALTER TABLE training_model_table ADD COLUMN {column} TEXT")
            db.execute(f"UPDATE training_model_table SET {column}=? WHERE model_id='a'", ("b" * 64,))
        before = db.execute(f"SELECT {MODEL_COLUMNS} FROM training_model_table ORDER BY model_id").fetchall()
    assert initialize(path)[0] == error_code.OK
    assert initialize(path)[0] == error_code.OK
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT * FROM training_model_table ORDER BY model_id").fetchall() == before
        assert [row[1] for row in db.execute("PRAGMA table_info(training_model_table)")] == MODEL_COLUMNS.split(",")
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='ai_model_integrity'").fetchone()
        assert db.execute("PRAGMA quick_check").fetchone() == ("ok",)


def test_failed_removal_rolls_back_all_digest_storage(tmp_path):
    path = tmp_path / "blocked.db"
    legacy_database(path)
    with closing(sqlite3.connect(path)) as db, db:
        for column in ("model_package_hash", "package_digest"):
            db.execute(f"ALTER TABLE training_model_table ADD COLUMN {column} TEXT")
            db.execute(f"UPDATE training_model_table SET {column}='keep'")
        # The second DROP fails; the first must roll back as well.
        db.execute("CREATE INDEX external_digest_index ON training_model_table(package_digest)")
        before_columns = db.execute("PRAGMA table_info(training_model_table)").fetchall()
        before_rows = db.execute("SELECT * FROM training_model_table ORDER BY model_id").fetchall()
        before_digests = db.execute("SELECT * FROM ai_model_integrity ORDER BY model_id").fetchall()
    assert initialize(path)[0] == error_code.INVALID_CREATE_TABLE
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("PRAGMA table_info(training_model_table)").fetchall() == before_columns
        assert db.execute("SELECT * FROM training_model_table ORDER BY model_id").fetchall() == before_rows
        assert db.execute("SELECT * FROM ai_model_integrity ORDER BY model_id").fetchall() == before_digests


def test_new_database_has_no_digest_storage(tmp_path):
    path = tmp_path / "new.db"
    assert initialize(path)[0] == error_code.OK
    with closing(sqlite3.connect(path)) as db:
        assert [row[1] for row in db.execute("PRAGMA table_info(training_model_table)")] == MODEL_COLUMNS.split(",")
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='ai_model_integrity'").fetchone()
