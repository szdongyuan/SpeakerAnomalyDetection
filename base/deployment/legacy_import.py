"""Explicit, validated copy of legacy business data; never delete the source."""

from contextlib import closing
import json
import ntpath
from pathlib import Path
import shutil
import sqlite3

from base.deployment.backup import digest
from base.deployment.bootstrap import check_versions, prepare, validate_root, write_state
from base.deployment.database import DATABASES, inspect_database, readonly
from base.deployment.state import DeploymentError, atomic_json


BUSINESS_DIRECTORIES = ("database", "ui/ui_config", "configs", "models", "audio_data", "log")


class ImportTargetNotEmpty(DeploymentError):
    """An occupied target must be preserved and replaced by an empty selection."""


def ensure_empty_import_target(target):
    """Check without creating or changing the selected target directory."""
    target = Path(target)
    if target.exists() and (not target.is_dir() or any(path.name != ".deployment.lock" for path in target.iterdir())):
        message = f"导入目标目录必须为空：\n{target}\n\n该位置已有文件，可能是现有数据或此前导入留下的内容。请保留这些文件，选择另一个专用空目录。"
        report = target / "import-report.json"
        if report.is_file():
            message += f"\n\n此前导入的报告：\n{report}"
        raise ImportTargetNotEmpty(message)


def remap_reference(value, source):
    if not isinstance(value, str) or not value:
        return value
    if not (ntpath.isabs(value) or Path(value).is_absolute()):
        return value
    # Windows-style comparisons preserve case-insensitive drive semantics.
    normalized = ntpath.normpath(value).replace("\\", "/")
    prefix = ntpath.normpath(str(source)).replace("\\", "/").rstrip("/")
    if normalized.casefold().startswith(prefix.casefold() + "/"):
        return normalized[len(prefix) + 1:]
    return value


def remap_payload(payload, source, registry=False, json_base=None):
    if isinstance(payload, dict):
        updated = {}
        for key, value in payload.items():
            if isinstance(value, str) and (registry or key.endswith("_path") or key in ("file_path", "path")):
                mapped = remap_reference(value, source)
                if key in ("wav_path", "recorded_wav_path") and mapped != value and json_base is not None:
                    mapped = ntpath.relpath(mapped, json_base).replace("\\", "/")
                updated[key] = mapped
            else:
                updated[key] = remap_payload(value, source, json_base=json_base)
        return updated
    if isinstance(payload, list):
        return [remap_payload(value, source, json_base=json_base) for value in payload]
    return payload


def paired_references(payload):
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in ("wav_path", "recorded_wav_path") and isinstance(value, str) and value:
                yield value
            else:
                yield from paired_references(value)
    elif isinstance(payload, list):
        for value in payload:
            yield from paired_references(value)


def copy_referenced_file(resolved, source, target, report):
    """Collect an existing internal reference outside the standard directories."""
    resolved = resolved.resolve()
    if not resolved.is_relative_to(target):
        return
    relative = resolved.relative_to(target)
    original = source / relative
    if original.is_symlink() or not original.resolve().is_relative_to(source):
        raise DeploymentError(f"Linked legacy file requires explicit handling: {original}")
    if not original.is_file():
        return
    resolved.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(original, resolved)
    checksum = digest(resolved)
    if checksum != digest(original):
        raise DeploymentError(f"Imported file checksum mismatch: {relative}")
    report["files"][relative.as_posix()] = checksum


def import_legacy(paths, source, business_only=False, allow_missing=False, replace_existing=False, activate=True):
    """Caller must hold target deployment locks and stop the source application."""
    source = Path(source).resolve()
    target = paths.data_root
    validate_root(paths)
    if source == target or source.is_relative_to(target) or target.is_relative_to(source):
        raise DeploymentError("Source and target data roots must not overlap")
    if (source / ".upgrade.json").exists():
        raise DeploymentError("Complete or recover the source upgrade before importing it")
    for name, tables in DATABASES.items():
        inspect_database(source / "database" / name, tables)
    existing_state = paths.state_file.exists()
    if existing_state:
        from base.deployment.state import read_json
        state = read_json(paths.state_file)
        if (state.get("data_root") != str(source) and not replace_existing) or state.get("status") not in ("ready", "needs_account"):
            raise DeploymentError("Restore existing deployment state before importing data")
    target.mkdir(parents=True, exist_ok=True)
    ensure_empty_import_target(target)
    report = {"version": 1, "source": str(source), "target": str(target), "status": "copying", "files": {}, "business_only": business_only, "allow_missing": allow_missing}
    report_file = target / "import-report.json"
    atomic_json(report_file, report)
    try:
        sources = []
        for relative in BUSINESS_DIRECTORIES:
            sources.extend(path for path in (source / relative).rglob("*") if path.is_file())
        sources.extend(source.glob("config*.yml"))
        if shutil.disk_usage(target).free < sum(path.stat().st_size for path in sources) + 64 * 1024 * 1024:
            raise DeploymentError("Insufficient disk space for legacy import and recovery snapshots")
        for original in sources:
            if original.name.endswith(("-wal", "-shm", "-journal")):
                continue
            relative = original.relative_to(source)
            if original.is_symlink() or not original.resolve().is_relative_to(source):
                raise DeploymentError(f"Linked legacy file requires explicit handling: {original}")
            destination = target / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if original.suffix == ".db":
                with closing(readonly(original)) as old, closing(sqlite3.connect(destination)) as new:
                    old.backup(new)
            else:
                shutil.copy2(original, destination)
                if digest(original) != digest(destination):
                    raise DeploymentError(f"Imported file checksum mismatch: {relative}")
            report["files"][relative.as_posix()] = digest(destination)
        missing = []
        for directory in (target / "ui/ui_config", target / "configs", target / "audio_data"):
            for path in directory.rglob("*.json"):
                payload = json.loads(path.read_text(encoding="utf-8"))
                updated = remap_payload(payload, source, path.name == "sequence_config_registry.json", path.parent.relative_to(target).as_posix())
                atomic_json(path, updated)
                for value in paired_references(updated):
                    reference = Path(value) if Path(value).is_absolute() else path.parent / value
                    if not reference.is_file():
                        copy_referenced_file(reference, source, target, report)
                    if not reference.is_file():
                        missing.append({"json": path.relative_to(target).as_posix(), "path": value})
        for path in (target / "ui/ui_config").glob("*_path.txt"):
            path.write_text(remap_reference(path.read_text(encoding="utf-8").strip(), source), encoding="utf-8")
        import yaml
        for path in list((target / "configs").rglob("*.yml")) + list(target.glob("config*.yml")):
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
            updated = remap_payload(payload, source)
            if updated != payload:
                path.write_text(yaml.safe_dump(updated, allow_unicode=True, sort_keys=False), encoding="utf-8")
        with closing(sqlite3.connect(target / "database/audio_data.db")) as connection:
            for table, columns in (("audio_data_table", ("file_path",)), ("training_model_table", ("model_path", "config_path"))):
                for column in columns:
                    rows = connection.execute(f"SELECT rowid, {column} FROM {table}").fetchall()
                    for rowid, value in rows:
                        mapped = remap_reference(value, source)
                        if mapped != value:
                            connection.execute(f"UPDATE {table} SET {column}=? WHERE rowid=?", (mapped, rowid))
                        if mapped:
                            resolved = Path(mapped) if Path(mapped).is_absolute() else target / mapped
                            if not resolved.is_file():
                                copy_referenced_file(resolved, source, target, report)
                            if not resolved.is_file():
                                missing.append({"table": table, "column": column, "path": mapped})
            connection.commit()
        report["missing_references"] = missing
        if missing and not allow_missing:
            raise DeploymentError(f"Legacy import has {len(missing)} missing audio/model references; see import-report.json")
        report["warnings"] = [f"{len(missing)} referenced files are unavailable; database records were retained"] if missing else []
        if business_only:
            with closing(sqlite3.connect(target / "database/system_data.db")) as connection:
                connection.execute("DELETE FROM users_table")
                connection.commit()
        check_versions(target)
        report["status"] = "copied"
        atomic_json(report_file, report)
        # Validate and upgrade the copy before switching the established pointer.
        status = prepare(paths, activate=False, adopt=True)
        report["status"] = "complete"
        atomic_json(report_file, report)
        if activate:
            write_state(paths, status)
        return report
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        atomic_json(report_file, report)
        raise
