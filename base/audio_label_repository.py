"""Persist labels of existing archived WAVs without changing their metadata."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass

from base.recording_management import RecordingManager


@dataclass(frozen=True)
class AudioLabelUpdate:
    audio_data_id: str
    file_path: str
    label: str


class AudioLabelPersistenceError(RuntimeError):
    """An existing WAV record's label could not be committed."""


class AudioRecordNotFound(AudioLabelPersistenceError):
    """No registered recording exists at the path of this verdict."""


class AudioLabelRepository:
    def __init__(self, database_path, *, timeout=5.0):
        self._database_path = database_path
        self._timeout = timeout

    def update(self, wav_path, label, *, outbox_entry=None) -> AudioLabelUpdate:
        file_path = RecordingManager.normalize_audio_path_for_db(wav_path)
        try:
            # With a staged job, never wait on the archive while holding the outbox writer lock.
            timeout = 0 if outbox_entry else self._timeout
            with closing(sqlite3.connect(self._database_path, timeout=timeout)) as database, database:
                if outbox_entry is not None:
                    outbox_path, task_id = outbox_entry
                    database.execute("ATTACH DATABASE ? AS label_outbox", (str(outbox_path),))
                    removed = database.execute("DELETE FROM label_outbox.pending WHERE task_id=?", (task_id,))
                    if removed.rowcount != 1:
                        raise AudioLabelPersistenceError(f"Label job no longer pending: {task_id}")
                updated = database.execute(
                    "UPDATE audio_data_table SET labels = ? WHERE file_path = ?",
                    (label, file_path),
                )
                if updated.rowcount == 0:
                    raise AudioRecordNotFound(f"Audio record not found: {file_path}")
                row = database.execute(
                    "SELECT audio_data_id, file_path, labels FROM audio_data_table WHERE file_path = ?",
                    (file_path,),
                ).fetchone()
        except sqlite3.Error as error:
            raise AudioLabelPersistenceError(f"Audio label update failed for {file_path}: {error}") from error
        return AudioLabelUpdate(*row)
