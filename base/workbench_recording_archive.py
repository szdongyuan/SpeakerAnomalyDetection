"""Register published workbench station WAVs in the existing audio archive."""

import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date
from uuid import uuid1

from base.recording_management import RecordingManager
from base.workbench_recording_protocol import WorkbenchRecordingCompletion


class WorkbenchRecordingArchiveError(RuntimeError):
    """The published WAV group could not be registered in the audio table."""


@dataclass(frozen=True)
class RecordingRegistration:
    task_id: str
    wav_paths: tuple[str, ...]
    product_name: str
    sample_rate: int
    record_date: str
    barcodes_by_path: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_completion(cls, completion, product_name, recorded_on):
        station_barcodes = dict(completion.station_barcodes)
        return cls(
            f"register:{completion.request_id}", tuple(s.path for s in completion.stations),
            product_name, completion.sample_rate, recorded_on.isoformat(),
            {s.path: station_barcodes[s.station_id] for s in completion.stations
             if station_barcodes.get(s.station_id)},
        )


class WorkbenchRecordingArchive:
    def __init__(self, database_path, *, timeout=5.0, writer=None):
        self._writer = writer
        self._database_path = database_path
        self._timeout = timeout

    def save(
        self, completion: WorkbenchRecordingCompletion, product_name: str, recorded_on: date,
    ) -> None:
        self.register(RecordingRegistration.from_completion(completion, product_name, recorded_on))

    def register(self, job):
        if self._writer is not None:
            return self._writer.submit(self._register, job).result()
        return self._register(job)

    def _register(self, job):
        metadata = (job.product_name, job.sample_rate, job.record_date)
        try:
            with closing(sqlite3.connect(self._database_path, timeout=self._timeout)) as database, database:
                database.execute("PRAGMA foreign_keys = ON")
                for path in job.wav_paths:
                    file_path = RecordingManager.normalize_audio_path_for_db(path)
                    insert = database.execute(
                        "INSERT INTO audio_data_table "
                        "(audio_data_id, file_path, product_model, sample_rate, record_date, "
                        "labels, barcode, stimulus_id) VALUES (?, ?, ?, ?, ?, ?, ?, NULL) "
                        "ON CONFLICT(file_path) DO NOTHING",
                        (str(uuid1()), file_path, *metadata, "not_labeled", job.barcodes_by_path.get(path)),
                    )
                    if insert.rowcount == 0:
                        existing = database.execute(
                            "SELECT product_model, sample_rate, record_date "
                            "FROM audio_data_table WHERE file_path = ?",
                            (file_path,),
                        ).fetchone()
                        if existing != metadata:
                            raise WorkbenchRecordingArchiveError(f"已归档路径的录制信息冲突：{file_path}")
        except sqlite3.Error as error:
            raise WorkbenchRecordingArchiveError(str(error)) from error
