"""Explicit SQLite schema versions and read-only compatibility checks."""

from contextlib import closing
from pathlib import Path
import sqlite3

from base.deployment.state import DeploymentError
from consts.app_paths import resource_path


SCHEMA_VERSION = 1
DATABASES = {"system_data.db": {"users_table", "system_info_table"},
             "audio_data.db": {"audio_data_table", "stimulus_signal_table", "training_model_table"}}


def readonly(path):
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)


def inspect_database(path, required):
    if not Path(path).is_file():
        raise DeploymentError(f"Missing established database: {path}; restore or locate the original data")
    with closing(readonly(path)) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise DeploymentError(f"Database format {version} is newer than supported {SCHEMA_VERSION}: {path}")
        if connection.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise DeploymentError(f"Database integrity check failed: {path}")
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not required.issubset(tables):
            raise DeploymentError(f"Unrecognized database schema: {path}")
        expected = {"users_table": {"user_id", "user_name", "password", "access_level", "user_created_time", "user_updated_time"},
                    "system_info_table": {"name", "value"},
                    "audio_data_table": {"audio_data_id", "file_path", "product_model", "sample_rate", "record_date", "labels", "barcode", "stimulus_id"},
                    "stimulus_signal_table": {"stimulus_id", "stimulus_method", "stimulus_type", "repeat_times", "start_freq", "stop_freq", "sample_rate", "total_time", "num_steps", "is_default", "stimulus_name"},
                    "training_model_table": {"model_id", "model_name", "model_path", "config_path", "input_dim", "output_dim", "accuracy", "update_date", "model_description"}}
        for table in required:
            columns = {row[1] for row in connection.execute(f'PRAGMA table_info("{table}")')}
            if not expected[table].issubset(columns):
                raise DeploymentError(f"Unrecognized columns in {path}: {table}")
        if "users_table" in required and version == SCHEMA_VERSION:
            if connection.execute("SELECT 1 FROM system_info_table WHERE name='current_version'").fetchone() is None:
                raise DeploymentError(f"Missing required system metadata: {path}")
        if "stimulus_signal_table" in required and version == SCHEMA_VERSION:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(stimulus_signal_table)")}
            if not {"voltage", "voltage_type", "stimulus_metadata_json"}.issubset(columns):
                raise DeploymentError(f"Incomplete versioned audio schema: {path}")
        if connection.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise DeploymentError(f"Database has broken foreign-key references: {path}")
        return version


def create_database(path, kind):
    guard_version(path)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    schema = Path(resource_path(f"deployment/{kind}_schema.sql")).read_text(encoding="utf-8")
    with closing(sqlite3.connect(path)) as connection:
        connection.executescript("BEGIN IMMEDIATE;\n" + schema)
        if kind == "system":
            connection.execute("INSERT OR IGNORE INTO system_info_table(name,value) VALUES ('current_version',?)", (app_version(),))
        connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
        connection.commit()


def guard_version(path):
    """Reject newer formats before routine code opens any writable connection."""
    if str(path) == ":memory:" or not Path(path).is_file():
        return 0
    with closing(readonly(path)) as connection:
        version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        raise DeploymentError(f"Database format {version} is newer than supported {SCHEMA_VERSION}: {path}")
    return version


def app_version():
    import json
    return json.loads(Path(resource_path("deployment/version.json")).read_text(encoding="utf-8"))["version"]


def migrate_database(path, kind):
    """Upgrade a recognized legacy database in one explicit transaction."""
    with closing(sqlite3.connect(path)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        try:
            if kind == "system":
                schema = Path(resource_path("deployment/system_schema.sql")).read_text(encoding="utf-8")
                statement = ""
                for line in schema.splitlines(keepends=True):
                    statement += line
                    if sqlite3.complete_statement(statement):
                        connection.execute(statement)
                        statement = ""
                connection.execute("INSERT OR IGNORE INTO system_info_table(name,value) VALUES ('current_version',?)", (app_version(),))
            else:
                columns = {row[1] for row in connection.execute("PRAGMA table_info(stimulus_signal_table)")}
                for name, definition in (("voltage_type", "TEXT NOT NULL DEFAULT 'RMS'"),
                                         ("voltage", "REAL NOT NULL DEFAULT 1.0"),
                                         ("stimulus_metadata_json", "TEXT")):
                    if name not in columns:
                        connection.execute(f"ALTER TABLE stimulus_signal_table ADD COLUMN {name} {definition}")
            connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
