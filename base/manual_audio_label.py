"""Move manually classified WAVs and keep a recovery record in the archive DB."""
import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

from base.recording_management import RecordingManager
from base.workbench_audio_paths import UNLABELED, VERDICTS, classified_audio_root, saved_csv_directory


def _identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns]


def _schema(db):
    db.execute("CREATE TABLE IF NOT EXISTS manual_label_pending "
               "(record_id TEXT PRIMARY KEY, old_path TEXT, old_label TEXT, new_path TEXT, "
               "new_label TEXT, csv_old TEXT, wav_identity TEXT, csv_identity TEXT)")


def _paths(old_path, new_label, root, csv_old=None):
    source = Path(os.path.abspath(Path(root) / old_path))
    audio = classified_audio_root(source)
    if audio is None and source.parent.name.casefold() == "audio":
        audio = source.parent
    if audio is None or source.suffix.lower() != ".wav" or new_label not in (UNLABELED, *VERDICTS):
        raise ValueError("录音路径或目标标签无效")
    target = audio / new_label / source.name
    default_csv = (saved_csv_directory(source, audio.parent) if classified_audio_root(source)
                   else audio.parent / "csv" / source.stem)
    csv_source = Path(csv_old) if csv_old else default_csv
    allowed_csv = {audio.parent / "csv" / source.stem,
                   *(audio.parent / "csv" / label / source.stem for label in (UNLABELED, *VERDICTS))}
    csv_target = audio.parent / "csv" / new_label / source.stem
    if csv_source not in allowed_csv or any(p.resolve() != p for p in (source, target, csv_source, csv_target)):
        raise ValueError("录音或分析目录不安全")
    return source, target, csv_source, csv_target


def _restore_file(source, target, identity, *, directory=False):
    if identity is None or source == target:
        return
    if source.exists():
        if _identity(source)[:2 if directory else None] != identity[:2 if directory else None] or target.exists():
            raise ValueError(f"无法安全恢复文件：{source}")
        return
    if not target.exists() or _identity(target)[:2 if directory else None] != identity[:2 if directory else None]:
        raise ValueError(f"找不到待恢复的文件：{source}")
    source.parent.mkdir(parents=True, exist_ok=True)
    target.rename(source)


def recover_manual_audio_labels(database_path, *, application_root):
    try:
        Path(database_path).stat()
    except FileNotFoundError:
        return
    with closing(sqlite3.connect(database_path, timeout=0)) as db:
        _schema(db)
        db.commit()
        entries = db.execute("SELECT record_id, old_path, old_label, new_path, new_label, csv_old, wav_identity, csv_identity FROM manual_label_pending").fetchall()
        for record_id, old_path, old_label, new_path, label, csv_old, wav_id, csv_id in entries:
            db.execute("BEGIN IMMEDIATE")
            try:
                source, target, csv_source, csv_target = _paths(old_path, label, application_root, csv_old)
                row = db.execute("SELECT file_path, labels FROM audio_data_table WHERE audio_data_id=?", (record_id,)).fetchone()
                if new_path != RecordingManager.normalize_audio_path_for_db(str(target)):
                    raise ValueError("标签迁移记录中的目标路径不一致")
                if row == (old_path, old_label):
                    _restore_file(source, target, json.loads(wav_id))
                    _restore_file(csv_source, csv_target, json.loads(csv_id), directory=True)
                elif row != (new_path, label) or not target.is_file():
                    raise ValueError(f"录音标签迁移状态异常：{old_path}")
                db.execute("DELETE FROM manual_label_pending WHERE record_id=?", (record_id,))
                db.commit()
            except Exception:
                db.rollback()
                raise


def change_audio_label(database_path, record_id, old_path, old_label, label, *, application_root):
    source, target, csv_source, csv_target = _paths(old_path, label, application_root)
    if not source.is_file():
        raise ValueError("录音文件不存在，请刷新列表")
    if source != target and target.exists():
        raise ValueError("目标目录已有同名录音，无法移动")
    if csv_source != csv_target and csv_source.exists() and csv_target.exists():
        raise ValueError("目标目录已有同名分析数据，无法移动")
    new_path = RecordingManager.normalize_audio_path_for_db(str(target))
    with closing(sqlite3.connect(database_path, timeout=0)) as db:
        _schema(db)
        db.commit()
        db.execute("BEGIN IMMEDIATE")
        try:
            row = db.execute("SELECT file_path, labels FROM audio_data_table WHERE audio_data_id=?", (record_id,)).fetchone()
            if row != (old_path, old_label):
                raise ValueError("录音记录已变化，请刷新列表")
            db.execute("INSERT INTO manual_label_pending VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                       (record_id, old_path, old_label, new_path, label, str(csv_source),
                        json.dumps(_identity(source)), json.dumps(_identity(csv_source) if csv_source.is_dir() else None)))
            db.commit()
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT file_path, labels FROM audio_data_table WHERE audio_data_id=?", (record_id,)).fetchone() != (old_path, old_label):
                raise ValueError("录音记录已变化，请刷新列表")
            if source != target:
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
            if csv_source != csv_target and csv_source.exists():
                csv_target.parent.mkdir(parents=True, exist_ok=True)
                csv_source.rename(csv_target)
            db.execute("UPDATE audio_data_table SET file_path=?, labels=? WHERE audio_data_id=?", (new_path, label, record_id))
            db.commit()
        except Exception:
            db.rollback()
            recover_manual_audio_labels(database_path, application_root=application_root)
            raise
    recover_manual_audio_labels(database_path, application_root=application_root)
    return new_path
