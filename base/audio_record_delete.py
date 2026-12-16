"""Plan and delete only the confirmed files of selected audio records."""

from dataclasses import dataclass
import errno
import os
from pathlib import Path

from base.audio_record_filter import parse_audio_filter_metadata
from base.workbench_audio_paths import classified_audio_root, saved_csv_directory
from base.workbench_recording_relocation import checked_recording_path
from base.audio_record_package import PACKAGE_KINDS, collect_audio_package_files
from consts import error_code
from consts.running_consts import DEFAULT_DIR


@dataclass(frozen=True)
class AudioRecordDeletion:
    record_id: str | int
    wav_path: str
    files: dict[str, tuple[str, ...]]
    sample_directory: str | None


def _validate_companion_path(filename, sample_directory):
    if not Path(filename).parent.resolve().is_relative_to(Path(sample_directory).resolve()):
        raise ValueError(f"配套文件路径超出录音样本目录：{filename}")


def deletion_wav_path(record_id, file_path, database_path):
    return checked_recording_path(record_id, file_path, database_path, allow_database_only=True)


def plan_audio_record_deletion(rows, *, application_root=DEFAULT_DIR):
    plans = []
    for row in rows:
        wav_path = os.path.abspath(os.path.join(application_root, row[1]))
        grouped = collect_audio_package_files([wav_path], application_root=application_root)
        files = {kind: tuple(entry.source for entry in entries) for kind, entries in grouped.items()}
        metadata = parse_audio_filter_metadata(wav_path)
        audio = classified_audio_root(Path(wav_path))
        sample_directory = str(audio.parent) if audio else None
        if metadata.project_key is not None:
            project = Path(metadata.project_key)
            parts = Path(wav_path).relative_to(project).parts
            sample_directory = str(project / parts[0] / parts[1])
            for kind in ("raw_csv", "images", "analysis_csv"):
                for filename in files[kind]:
                    _validate_companion_path(filename, sample_directory)
        plans.append(AudioRecordDeletion(row[0], wav_path, files, sample_directory))
    return tuple(plans)


def count_audio_deletion_files(plans):
    return {
        kind: len({os.path.normcase(path) for plan in plans for path in plan.files[kind]})
        for kind in PACKAGE_KINDS
    }


def _remove_empty_result_directories(plan):
    if plan.sample_directory is None:
        return
    sample_directory = Path(plan.sample_directory)
    wav = Path(plan.wav_path)
    directories = [saved_csv_directory(wav, sample_directory)]
    if not classified_audio_root(wav):
        directories.append(sample_directory / "images" / wav.stem)
    for directory in directories:
        if not directory.resolve().is_relative_to(sample_directory.resolve()):
            raise ValueError(f"结果目录超出录音样本目录：{directory}")
        try:
            # Only remove this recording's empty directory, never its contents
            # or shared parent directories. This also works on deletion retries.
            directory.rmdir()
        except FileNotFoundError:
            continue
        except OSError as error:
            if error.errno != errno.ENOTEMPTY:
                raise


def delete_audio_recordings(plans, recording_manager):
    """Keep a record for retry when any file or its database deletion fails."""
    deleted_ids = []
    errors = []
    for plan in plans:
        try:
            current = checked_recording_path(
                plan.record_id, plan.wav_path, recording_manager.db_path,
                allow_database_only=not any(plan.files.values()),
            )
            if Path(os.path.abspath(Path(DEFAULT_DIR) / current)) != Path(plan.wav_path):
                raise ValueError("录音路径已更新，请重新确认删除。")
            for kind in ("raw_csv", "images", "analysis_csv", "wav"):
                for filename in plan.files[kind]:
                    if kind != "wav":
                        _validate_companion_path(filename, plan.sample_directory)
                    Path(filename).unlink(missing_ok=True)
            _remove_empty_result_directories(plan)
        except (OSError, ValueError) as error:
            errors.append(f"{Path(plan.wav_path).name}：{error}")
            continue
        code, message = recording_manager.delete_audio_at_id_list([plan.record_id])
        if code == error_code.OK:
            deleted_ids.append(plan.record_id)
        else:
            status = "录音文件已删除" if plan.files["wav"] else "所选文件已处理"
            errors.append(f"{Path(plan.wav_path).name}：{status}，数据库记录删除失败，可重试。{message}")
    return deleted_ids, errors
