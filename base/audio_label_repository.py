"""Persist labels of existing archived WAVs without changing their metadata."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from base.recording_management import RecordingManager
from base.workbench_audio_paths import UNLABELED, VERDICTS, classified_audio_root


@dataclass(frozen=True)
class AudioLabelUpdate:
    audio_data_id: str
    file_path: str
    label: str


@dataclass(frozen=True)
class PendingClassification(AudioLabelUpdate):
    """Desired verdict for a registered WAV, still unlabelled in SQLite."""


class AudioLabelPersistenceError(RuntimeError):
    """An existing WAV record's label could not be committed."""


class AudioRecordNotFound(AudioLabelPersistenceError):
    """No registered recording exists at the path of this verdict."""


class AudioLabelRepository:
    def __init__(self, database_path, *, timeout=0):
        self._database_path = database_path
        self._timeout = timeout

    def update(self, wav_path, label) -> AudioLabelUpdate:
        file_path = RecordingManager.normalize_audio_path_for_db(wav_path)
        try:
            with closing(sqlite3.connect(self._database_path, timeout=self._timeout)) as database, database:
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


class WorkbenchAudioLabelRepository(AudioLabelRepository):
    """Defer classification until relocation commits its path and verdict together."""

    def __init__(self, database_path, *, writer):
        super().__init__(database_path)
        self._writer = writer

    def update(self, wav_path, label):
        path = Path(wav_path)
        if classified_audio_root(path) is None or path.parent.name != UNLABELED or label not in VERDICTS:
            return self._writer.submit(super().update, wav_path, label).result()
        file_path = RecordingManager.normalize_audio_path_for_db(path)
        return self._writer.submit(self._prepare_classification, file_path, label).result()

    def _prepare_classification(self, file_path, label):
        try:
            with closing(sqlite3.connect(self._database_path, timeout=self._timeout)) as db:
                row = db.execute("SELECT audio_data_id, labels FROM audio_data_table WHERE file_path=?",
                                 (file_path,)).fetchone()
        except sqlite3.Error as exc:
            raise AudioLabelPersistenceError(str(exc)) from exc
        if row is None:
            raise AudioRecordNotFound(f"Audio record not found: {file_path}")
        if row[1] != UNLABELED:
            raise AudioLabelPersistenceError(f"录音标签已变化：{file_path}")
        return PendingClassification(row[0], file_path, label)
