"""Classify a published WAV and its analysis directory, then commit the WAV path."""
import hashlib
import json
import logging
import os
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

from base.audio_label_repository import AudioLabelUpdate, PendingClassification
from base.db_manager import sqlite_is_busy
from base.recording_management import RecordingManager
from base.workbench_audio_paths import (
    UNLABELED, VERDICTS, analysis_csv_directory, classified_audio_root, companion_names_taken,
    saved_csv_directory,
)
from consts import running_consts


class RelocationError(RuntimeError):
    pass


class ClassificationRolledBack(RelocationError):
    """The unlabelled recording and its companion files are back at source."""


class UnverifiedRelocation(RelocationError):
    """Conflicting database or file evidence requires keeping this recording protected."""


class CommitCheckBusy(UnverifiedRelocation):
    """The write failed and the database cannot yet confirm which path it kept."""


def relocation_journal(audio_root, record_id):
    key = hashlib.sha256(str(record_id).encode()).hexdigest()
    return audio_root / f".relocate-{key}.json"


@dataclass(frozen=True)
class WavRelocation:
    record: AudioLabelUpdate
    source: Path
    target: Path
    new_db_path: str
    record_key: tuple[str, str] | None = None

    @property
    def source_label(self):
        return UNLABELED if isinstance(self.record, PendingClassification) else self.record.label

    @classmethod
    def from_label(cls, update, record_key=None):
        source = Path(os.path.abspath(Path(running_consts.DEFAULT_DIR) / update.file_path))
        audio = classified_audio_root(source)
        if (audio is None or source.parent.name != UNLABELED or update.label not in VERDICTS
                or source.suffix.lower() != ".wav"):
            return None
        target = audio / update.label / source.name
        return cls(update, source, target, RecordingManager.normalize_audio_path_for_db(target), record_key)


def _identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def _read_manifest(journal):
    if journal.is_symlink():
        raise RelocationError("无效的迁移恢复文件")
    manifest = json.loads(journal.read_text(encoding="utf-8"))
    if isinstance(manifest, list):  # Legacy WAV-only journal.
        return {"wav": manifest, "csv": None}
    if not isinstance(manifest, dict) or not {"wav", "csv"} <= manifest.keys():
        raise RelocationError(f"无效的归档恢复记录：{journal}")
    return manifest


def _files_match_at(source, target, manifest):
    root = source.parents[2]
    csv = analysis_csv_directory(source, root)
    if (not source.is_file() or _identity(source) != manifest["wav"] or target.exists()
            or analysis_csv_directory(target, root).exists()):
        return False
    if manifest["csv"] is None:
        # Legacy WAV-only journals carry no information about companion directories.
        return "verdict" not in manifest or not csv.exists()
    return csv.is_dir() and _identity(csv)[:2] == manifest["csv"]


def _journal_paths_confirmed(journal, wav, label):
    """Verify the registered files and the empty side of a move or rollback."""
    try:
        manifest = _read_manifest(journal)
        if wav.parent.name == UNLABELED:
            # A completed rollback keeps the DB label unclassified.
            verdict = manifest.get("verdict") if label == UNLABELED else label
            if verdict not in VERDICTS:
                return False
            other_folder = verdict
        else:
            # Older journals omit the verdict. Never take a path from JSON.
            if (label not in VERDICTS or wav.parent.name != label
                    or manifest.get("verdict", label) != label):
                return False
            # Deletion also looks for CSVs in the historical, unclassified directory.
            if ("verdict" in manifest and manifest["csv"] is None
                    and saved_csv_directory(wav, wav.parents[2]).exists()):
                return False
            other_folder = UNLABELED
        return _files_match_at(wav, wav.parents[1] / other_folder / wav.name, manifest)
    except (OSError, ValueError, RelocationError):
        return False


def checked_recording_path(record_id, file_path, database_path, *, allow_database_only=False):
    """Resolve the registered WAV or reject an incomplete relocation before file operations."""
    wav = Path(os.path.abspath(Path(running_consts.DEFAULT_DIR) / file_path))
    audio = classified_audio_root(wav)
    if audio is None:
        return file_path
    journal = relocation_journal(audio, record_id)
    if wav.parent.name != UNLABELED and not journal.exists():
        return file_path
    try:
        uri = Path(database_path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=0)) as db:
            row = db.execute("SELECT file_path, labels FROM audio_data_table WHERE audio_data_id=?",
                             (record_id,)).fetchone()
    except sqlite3.Error as error:
        if sqlite_is_busy(error):
            if journal.exists():
                raise ValueError("录音正在归档，请稍后重试。") from error
            raise ValueError("数据库暂忙，请稍后重试。") from error
        raise ValueError(f"无法核对录音路径：{error}") from error
    if row is None:
        raise ValueError("录音记录已移除，请刷新列表。")
    if not journal.exists():
        return row[0]
    current = Path(os.path.abspath(Path(running_consts.DEFAULT_DIR) / row[0]))
    if current != wav:
        raise ValueError("录音路径已更新，请刷新列表。")
    if _journal_paths_confirmed(journal, wav, row[1]):
        return row[0]
    # A database-only retry must not leave a WAV on either side of the move.
    original = audio / UNLABELED / wav.name
    if allow_database_only and not original.exists() and not companion_names_taken(wav):
        return row[0]
    if wav.parent.name != UNLABELED:
        raise ValueError("无法核实文件与归档记录是否一致，请核对后再删除。")
    raise ValueError("录音路径尚未同步，请稍后重试。")


def _clear_journal(journal, wav):
    try:
        journal.unlink(missing_ok=True)
    except OSError as exc:
        logging.getLogger("core").warning("录音位于 %s，清理归档记录 %s 失败：%s", wav, journal, exc)


def _move(source, target):
    if os.name == "nt":
        source.rename(target)  # Windows fails if target exists.
    else:
        os.link(source, target)
        source.unlink()


def _move_csv_directory(source, target, identity):
    """Rename the identified directory, allowing replay after an interrupted move."""
    if identity is None:
        return
    if source.exists():
        if not source.is_dir() or _identity(source)[:2] != identity:
            raise RelocationError(f"分析 CSV 源目录与迁移记录不一致：{source}")
        if target.exists():
            raise RelocationError(f"分析 CSV 目标已被占用：{target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)
    elif not target.is_dir() or _identity(target)[:2] != identity:
        raise RelocationError(f"找不到迁移记录中的分析 CSV 目录：{source}")


class WorkbenchRecordingRelocation:
    def __init__(self, database_path, *, writer=None):
        self._writer = writer
        self.database_path = database_path

    def _connection(self):
        # Never create an empty archive in recovery.
        return sqlite3.connect(Path(self.database_path).resolve().as_uri() + "?mode=rw", uri=True, timeout=0)

    def discover(self, restored_paths=()):
        if not Path(self.database_path).is_file():
            return [], []
        pending, restored = [], []
        journals_by_root = {}
        with closing(self._connection()) as db:
            records = db.execute(
                "SELECT audio_data_id,file_path,labels FROM audio_data_table "
                "WHERE (labels IN ('OK','NG','not_labeled') AND file_path LIKE '%/audio/not_labeled/%') "
                "OR (labels IN ('OK','NG') AND (file_path LIKE '%/audio/OK/%' OR file_path LIKE '%/audio/NG/%'))"
            ).fetchall()  # Release the read transaction before inspecting archive directories.
            for record_id, path, label in records:
                wav = Path(running_consts.DEFAULT_DIR) / path
                root = classified_audio_root(wav)
                if root is None:
                    continue
                if wav.parent.name == UNLABELED and label in VERDICTS:
                    job = WavRelocation.from_label(AudioLabelUpdate(record_id, path, label))
                else:
                    if root not in journals_by_root:
                        journals_by_root[root] = set(root.glob(".relocate-*.json"))
                    if not journals_by_root[root]:
                        continue
                    journal = relocation_journal(root, record_id)
                    if journal not in journals_by_root[root]:
                        continue
                    try:
                        verdict = _read_manifest(journal).get("verdict")
                    except (ValueError, OSError, RelocationError) as error:
                        logging.getLogger("core").error("无法核对归档记录 %s：%s", journal, error)
                        continue
                    if verdict not in VERDICTS:
                        continue
                    source = wav if label == UNLABELED else root / UNLABELED / wav.name
                    old_path = RecordingManager.normalize_audio_path_for_db(source)
                    job = WavRelocation.from_label(PendingClassification(record_id, old_path, verdict))
                if job is not None:
                    pending.append(job)
            for old in restored_paths:
                for label in VERDICTS:
                    job = WavRelocation.from_label(AudioLabelUpdate("", old, label))
                    if not job:
                        continue
                    row = db.execute("SELECT audio_data_id FROM audio_data_table WHERE file_path=?",
                                     (job.new_db_path,)).fetchone()
                    if row:
                        restored.append(WavRelocation.from_label(AudioLabelUpdate(row[0], old, label)))
                        break
        return pending, restored

    def _row(self, job):
        if self._writer is not None:
            return self._writer.submit(self._read_row, job.record.audio_data_id).result()
        return self._read_row(job.record.audio_data_id)

    def _read_row(self, record_id):
        with closing(self._connection()) as db:
            return db.execute("SELECT file_path, labels FROM audio_data_table WHERE audio_data_id=?",
                              (record_id,)).fetchone()

    def _commit(self, job):
        if self._writer is not None:
            return self._writer.submit(self._update_path_and_label, job).result()
        return self._update_path_and_label(job)

    def _update_path_and_label(self, job):
        with closing(self._connection()) as db, db:
            cursor = db.execute(
                "UPDATE audio_data_table SET file_path=?, labels=? WHERE audio_data_id=? AND file_path=? AND labels=?",
                (job.new_db_path, job.record.label, job.record.audio_data_id, job.record.file_path, job.source_label),
            )
            if cursor.rowcount != 1:
                raise RelocationError("录音记录已变化，无法提交分类路径")

    def relocate(self, job: WavRelocation) -> WavRelocation | None:
        """Return the confirmed move, or None if the recording was already deleted."""
        source, target = job.source, job.target
        audio = source.parent.parent
        if (source.resolve() != source or target.resolve() != target
                or source.parent.parent != target.parent.parent):
            raise RelocationError("分类音频路径包含链接或超出 audio 目录")
        csv_source = analysis_csv_directory(source, audio.parent)
        csv_target = analysis_csv_directory(target, audio.parent)
        if csv_source.resolve() != csv_source or csv_target.resolve() != csv_target:
            raise RelocationError("分析 CSV 路径包含链接或超出产品目录")
        journal = relocation_journal(audio, job.record.audio_data_id)
        row = self._row(job)
        if row is None and not any(path.exists() for path in (source, target, csv_source, csv_target, journal)):
            return None
        if row == (job.new_db_path, job.record.label) and target.is_file() and not source.exists():
            if journal.exists():
                if not _files_match_at(target, source, _read_manifest(journal)):
                    raise RelocationError("归档后的文件与记录不一致，请核对")
                _clear_journal(journal, target)
            return job
        if row != (job.record.file_path, job.source_label):
            raise RelocationError("录音数据库记录与迁移请求不一致")
        target.parent.mkdir(exist_ok=True)
        # The manifest only supplies identity, never a filesystem destination.
        # Key by the stable archive ID; deriving paths from the DB avoids trusting JSON paths.
        if journal.exists():
            manifest = _read_manifest(journal)
            if isinstance(job.record, PendingClassification):
                if manifest.get("verdict") != job.record.label:
                    raise RelocationError("归档记录与本次判定不一致，请核对")
                if _files_match_at(source, target, manifest):
                    # A previous rollback finished, but journal cleanup failed.
                    _clear_journal(journal, source)
                    return None
                self._restore_after_failure(job, manifest, journal, "上次归档中断")
        else:
            if target.exists():
                raise RelocationError(f"分类目标已存在：{target.name}")
            if csv_target.exists() or (csv_source.exists() and not csv_source.is_dir()):
                raise RelocationError(f"分析 CSV 目录冲突：{csv_source} → {csv_target}")
            manifest = {"wav": _identity(source),
                        "csv": _identity(csv_source)[:2] if csv_source.is_dir() else None}
            if isinstance(job.record, PendingClassification):
                manifest["verdict"] = job.record.label
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=audio, delete=False) as stream:
                json.dump(manifest, stream)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.replace(stream.name, journal)
            finally:
                Path(stream.name).unlink(missing_ok=True)
        fingerprint = manifest["wav"]
        if source.exists():
            if _identity(source) != fingerprint:
                raise RelocationError("原录音与迁移记录不一致")
            if target.exists():
                if not source.samefile(target):
                    raise RelocationError("分类目标已被其他文件占用")
                source.unlink()
            else:
                try:
                    _move(source, target)
                except OSError as exc:
                    self._restore_after_failure(job, manifest, journal, exc)
        if _identity(target) != fingerprint:
            raise RelocationError("分类目标与迁移记录不一致")
        try:
            _move_csv_directory(csv_source, csv_target, manifest["csv"])
        except (OSError, RelocationError) as exc:
            self._restore_after_failure(job, manifest, journal, exc)
        try:
            self._commit(job)
        except (sqlite3.Error, RelocationError) as exc:
            return self.verify_commit(job, str(exc))
        _clear_journal(journal, target)
        return job

    def verify_commit(self, job, reason):
        journal = relocation_journal(job.source.parents[1], job.record.audio_data_id)
        try:
            row = self._row(job)
        except sqlite3.Error as error:
            if sqlite_is_busy(error):
                raise CommitCheckBusy(reason) from error
            raise UnverifiedRelocation(
                f"{reason}。无法核对数据库路径：{error}。WAV 移动目标：{job.target}"
            ) from error
        manifest = _read_manifest(journal)
        if isinstance(job.record, PendingClassification) and manifest.get("verdict") != job.record.label:
            raise UnverifiedRelocation("归档记录与本次判定不一致，请核对")
        if row == (job.new_db_path, job.record.label) and _files_match_at(job.target, job.source, manifest):
            _clear_journal(journal, job.target)
            return job
        if row == (job.record.file_path, job.source_label):
            self._restore_after_failure(job, manifest, journal, reason)
        raise UnverifiedRelocation(f"{reason}。录音路径尚未同步，无法确认归档结果。")

    @staticmethod
    def _restore_after_failure(job, manifest, journal, cause):
        source, target = job.source, job.target
        root = source.parents[2]
        try:
            if not source.exists() and _identity(target) == manifest["wav"]:
                _move(target, source)
            if _identity(source) != manifest["wav"]:
                raise RelocationError(f"原位置已有其他录音：{source}")
            csv = analysis_csv_directory(source, root)
            if manifest["csv"] is not None and not csv.exists():
                _move_csv_directory(analysis_csv_directory(target, root), csv, manifest["csv"])
            if not _files_match_at(source, target, manifest):
                raise RelocationError("原路径已有其他文件或配套文件位置不一致")
        except (OSError, RelocationError) as rollback_error:
            location = "无法确认"
            for path in (target, source):
                try:
                    if _identity(path) == manifest["wav"]:
                        location = str(path)
                        break
                except OSError:
                    continue
            raise UnverifiedRelocation(
                f"{cause}。恢复原位置失败：{rollback_error}\n录音路径尚未同步。WAV 当前位置：{location}"
            ) from rollback_error
        _clear_journal(journal, source)
        if isinstance(job.record, PendingClassification):
            raise ClassificationRolledBack(f"{cause}。录音已按未标记保留在原路径：{source}")
        raise RelocationError(f"{cause}。录音已保留在原路径：{source}")
