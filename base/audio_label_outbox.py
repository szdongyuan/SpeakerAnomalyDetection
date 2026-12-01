"""Durable FIFO of label jobs, independent of locks on the recording database."""

import json
import logging
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from base.audio_label_sync import AudioLabelJob
from base.workbench_recording_archive import RecordingRegistration


def _wav_identity(path):
    stat = Path(path).stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


class AudioLabelOutbox:
    def __init__(self, recording_database):
        self.recording_database = recording_database
        self.path = Path(str(recording_database) + ".pending-labels.db")

    @staticmethod
    def _ensure_schema(db):
        db.execute("BEGIN IMMEDIATE")
        columns = {row[1] for row in db.execute("PRAGMA table_info(pending)")}
        if not columns:
            db.execute("CREATE TABLE pending (task_id TEXT PRIMARY KEY, payload TEXT, wav_identity TEXT,"
                       " attempts INTEGER NOT NULL DEFAULT 0)")
        elif "attempts" not in columns:
            db.execute("ALTER TABLE pending ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0")

    def save(self, job):
        try:
            identity = ([_wav_identity(p) for p in job.wav_paths] if isinstance(job, RecordingRegistration)
                        else _wav_identity(job.wav_path))
        except FileNotFoundError:
            identity = None
        payload = json.dumps(asdict(job), ensure_ascii=False)
        with closing(sqlite3.connect(self.path)) as db, db:
            self._ensure_schema(db)
            # A registration is queued only after its first INSERT was busy.
            db.execute("INSERT INTO pending(task_id, payload, wav_identity, attempts) VALUES (?, ?, ?, ?)",
                       (job.task_id, payload, json.dumps(identity), int(isinstance(job, RecordingRegistration))))

    def reserve_attempt(self, task_id, limit):
        # Commit the count before writing the recording DB so a killed process
        # cannot repeat its final attempt on restart.
        with closing(sqlite3.connect(self.path)) as db, db:
            row = db.execute("UPDATE pending SET attempts = attempts + 1 "
                             "WHERE task_id = ? AND attempts < ? RETURNING attempts",
                             (task_id, limit)).fetchone()
        return row[0] if row else None

    def discard(self, task_id):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM pending WHERE task_id = ?", (task_id,))

    def contains_path(self, path):
        """Delete can be requested before the startup recovery scan has finished."""
        if not self.path.exists():
            return False
        with closing(sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0)) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE name='pending'").fetchone():
                return False
            for payload, in db.execute("SELECT payload FROM pending"):
                data = json.loads(payload)
                paths = data["wav_paths"] if "wav_paths" in data else (data["wav_path"],)
                if any(Path(candidate) == path for candidate in paths):
                    return True
        return False

    def recover(self):
        if not self.path.exists():
            return
        with closing(sqlite3.connect(self.path)) as db, db:
            self._ensure_schema(db)
            rows = db.execute("SELECT task_id, payload, wav_identity FROM pending ORDER BY rowid").fetchall()
        for task_id, payload, identity in rows:
            try:
                data = json.loads(payload)
                if "wav_paths" in data:
                    data["wav_paths"] = tuple(data["wav_paths"])
                    job = RecordingRegistration(**data)
                    current = [_wav_identity(p) for p in job.wav_paths]
                else:
                    if data["record_key"] is not None:
                        data["record_key"] = tuple(data["record_key"])
                    job = AudioLabelJob(**data)
                    current = _wav_identity(job.wav_path)
                if job.task_id != task_id or current != json.loads(identity):
                    raise ValueError("录音身份与待办记录不一致")
            except (OSError, ValueError, KeyError, TypeError) as error:
                logging.getLogger("core").error("无法恢复录音标签待办 %s，已保留记录：%s", task_id, error)
                continue
            yield job
