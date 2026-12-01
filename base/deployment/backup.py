"""Consistent SQLite snapshots and an explicit multi-component recovery journal."""

from contextlib import closing
import hashlib
import os
from pathlib import Path
import shutil
import sqlite3
import uuid

from base.deployment.database import DATABASES, guard_version, inspect_database, readonly
from base.deployment.state import DeploymentError, atomic_json, read_json


def contained(root, relative):
    target = (root / relative).resolve()
    if not target.is_relative_to(root.resolve()) or target == root.resolve():
        raise DeploymentError(f"Path escapes the business data root: {relative}")
    return target


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def snapshot(root, planned=(), user_state=None):
    root = Path(root).resolve()
    destination = root / "backups" / uuid.uuid4().hex
    destination.mkdir(parents=True)
    candidates = []
    for directory in ("database", "ui/ui_config", "configs"):
        candidates.extend(path for path in (root / directory).rglob("*") if path.is_file())
    candidates.extend(root.glob("config*.yml"))
    candidates.extend((root / "audio_data").rglob("*.json"))
    candidates.extend(path for path in (root / ".deployment.json",) if path.exists())
    files = {}
    absent = [relative for relative in planned if not contained(root, relative).exists()]
    size = sum(path.stat().st_size for path in candidates)
    if shutil.disk_usage(root).free < size + 32 * 1024 * 1024:
        raise DeploymentError("Insufficient disk space for a verified upgrade backup")
    for source in candidates:
        relative = source.relative_to(root).as_posix()
        if source.is_symlink() or contained(root, relative) != source.absolute():
            raise DeploymentError(f"Linked business files require explicit handling: {source}")
        if source.name.endswith(("-wal", "-shm", "-journal")):
            continue
        target = contained(destination, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".db":
            with closing(readonly(source)) as original, closing(sqlite3.connect(target)) as backup:
                original.backup(backup)
        else:
            shutil.copy2(source, target)
        files[relative] = digest(target)
    atomic_json(destination / "manifest.json", {"version": 1, "data_root": str(root), "files": files, "absent": absent, "user_state": user_state})
    return destination


def restore(root, backup):
    root, backup = Path(root).resolve(), Path(backup).resolve()
    if not backup.is_relative_to(root / "backups"):
        raise DeploymentError("Recovery backup is outside the configured backup directory")
    manifest = read_json(backup / "manifest.json")
    if manifest.get("version") != 1 or manifest.get("data_root") != str(root):
        raise DeploymentError("Recovery manifest does not match this data root")
    for relative, checksum in manifest["files"].items():
        if digest(contained(backup, relative)) != checksum:
            raise DeploymentError(f"Recovery backup checksum mismatch: {relative}")
    for name, required in DATABASES.items():
        inspect_database(backup / "database" / name, required)
        try:
            guard_version(root / "database" / name)
        except sqlite3.DatabaseError:
            # A verified backup may repair an interrupted/corrupt destination.
            pass
    marker = backup / ".deployment.json"
    if marker.exists() and read_json(marker).get("version") != 1:
        raise DeploymentError("Recovery backup has an unsupported configuration version")
    for relative in manifest["files"]:
        target = contained(root, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix == ".db":
            for suffix in ("-wal", "-shm", "-journal"):
                Path(str(target) + suffix).unlink(missing_ok=True)
        temporary = target.with_name(target.name + ".restore-" + uuid.uuid4().hex)
        try:
            shutil.copy2(contained(backup, relative), temporary)
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
    for relative in manifest["absent"]:
        contained(root, relative).unlink(missing_ok=True)


def recover_pending(root):
    journal = root / ".upgrade.json"
    if not journal.exists():
        return
    state = read_json(journal)
    if state.get("version") != 1:
        raise DeploymentError("Unsupported upgrade recovery journal")
    if state.get("status") != "complete":
        restore(root, contained(root, state["backup"]))
    journal.unlink()
