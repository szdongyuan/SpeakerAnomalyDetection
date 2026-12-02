"""Initialize and upgrade business data before the application imports it."""

from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3

from base.deployment.backup import recover_pending, snapshot
from base.deployment.database import DATABASES, SCHEMA_VERSION, create_database, guard_version, inspect_database, migrate_database, readonly
from base.deployment.state import DeploymentError, atomic_json, read_json
from consts.app_paths import resource_path


SUBDIRECTORIES = ("database", "ui/ui_config", "configs/ai_model_config", "models", "log",
                  "audio_data/train/OK", "audio_data/train/NG", "audio_data/test/OK", "audio_data/test/NG",
                  "audio_data/stored_sample", "audio_data/stored_data/OK", "audio_data/stored_data/NG",
                  "audio_data/stored_data/not_labeled", "audio_data/stimulus", "audio_data/pattern")


def validate_root(paths):
    root = paths.data_root
    import sys
    from consts.app_paths import SOURCE_ROOT
    isolated_source_test = not getattr(sys, "frozen", False) and os.environ.get("SPEAKER_TEST_MODE") == "1" and paths.install_root == SOURCE_ROOT
    if not root.is_absolute() or root == Path(root.anchor) or (root.is_relative_to(paths.install_root) and not isolated_source_test):
        raise DeploymentError("Choose a dedicated business data directory outside the installation")
    if str(root).startswith(("\\\\", "//")):
        raise DeploymentError("Network data directories are not supported")
    if root == paths.user_root or paths.user_root.is_relative_to(root):
        raise DeploymentError("The data directory must not contain deployment state")
    if root.exists() and root.is_symlink():
        raise DeploymentError("Linked business data directories require explicit handling")


def templates():
    root = Path(resource_path("deployment/defaults"))
    return {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}


def materialize_defaults(root):
    for relative, source in templates().items():
        target = root / relative
        if target.exists():
            if target.suffix == ".json":
                read_json(target)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix == ".json":
            atomic_json(target, read_json(source))
        else:
            temporary = target.with_name(target.name + ".deploy-tmp")
            shutil.copy2(source, temporary)
            os.replace(temporary, target)


def check_versions(root):
    marker = root / ".deployment.json"
    if marker.exists() and read_json(marker).get("version") != 1:
        raise DeploymentError("Unsupported business configuration version")
    return {name: inspect_database(root / "database" / name, tables) for name, tables in DATABASES.items()}


def write_state(paths, status):
    atomic_json(paths.state_file, {"version": 1, "data_root": str(paths.data_root), "status": status})


def prepare(paths, activate=True, adopt=False, allow_upgrade=True):
    """Call while holding both deployment locks; never reset established data."""
    validate_root(paths)
    root = paths.data_root
    state = read_json(paths.state_file) if paths.state_file.exists() and not adopt else None
    if state and (state.get("version") != 1 or state.get("data_root") != str(root)):
        raise DeploymentError("Deployment state and selected data directory disagree")
    import_report = root / "import-report.json"
    if import_report.exists() and not adopt and read_json(import_report).get("status") != "complete":
        raise DeploymentError("Incomplete legacy import cannot be activated; preserve its report and retry into an empty directory")
    if (root / ".upgrade.json").exists():
        if not allow_upgrade:
            raise DeploymentError("业务数据有未完成的升级，请重新运行安装包完成恢复和升级。")
        # Verified pending recovery may repair missing/corrupt files, but never downgrade readable newer data.
        for name in DATABASES:
            try:
                guard_version(root / "database" / name)
            except sqlite3.DatabaseError:
                pass
        marker = root / ".deployment.json"
        if marker.exists():
            try:
                marker_version = read_json(marker).get("version")
            except DeploymentError:
                marker_version = None
            if marker_version is not None and marker_version != 1:
                raise DeploymentError("Unsupported business configuration version")
        recover_pending(root)
    if state and state.get("status") in ("ready", "needs_account"):
        for name in DATABASES:
            if not (root / "database" / name).is_file():
                raise DeploymentError(f"Missing established database: {name}; restore the original data")
    for name in DATABASES:
        guard_version(root / "database" / name)
    if (root / ".deployment.json").exists() and read_json(root / ".deployment.json").get("version") != 1:
        raise DeploymentError("Unsupported business configuration version")
    root.mkdir(parents=True, exist_ok=True)
    import tempfile
    with tempfile.TemporaryFile(dir=root):
        pass
    if shutil.disk_usage(root).free < 32 * 1024 * 1024:
        raise DeploymentError("Insufficient free space for deployment")
    recover_pending(root)
    databases = [root / "database" / name for name in DATABASES]
    if not any(path.exists() for path in databases):
        entries = [path.name for path in root.iterdir() if path.name != ".deployment.lock"]
        if entries and not (state and state.get("status") == "initializing"):
            raise DeploymentError("Data directory is not empty; use explicit legacy import or recovery")
        write_state(paths, "initializing")
        for name in SUBDIRECTORIES:
            (root / name).mkdir(parents=True, exist_ok=True)
        for name, kind in (("system_data.db", "system"), ("audio_data.db", "audio")):
            create_database(root / "database" / name, kind)
        materialize_defaults(root)
        atomic_json(root / ".deployment.json", {"version": 1, "defaults_version": 1})
    else:
        if state and state.get("status") == "initializing":
            for name, kind in (("system_data.db", "system"), ("audio_data.db", "audio")):
                create_database(root / "database" / name, kind)
        versions = check_versions(root)
        if not state and not adopt:
            raise DeploymentError("Existing business data requires explicit legacy import")
        missing_defaults = any(not (root / relative).exists() for relative in templates())
        if any(value < SCHEMA_VERSION for value in versions.values()) or missing_defaults or not (root / ".deployment.json").exists():
            if not allow_upgrade:
                raise DeploymentError("业务数据格式需要升级，请重新运行安装包完成升级，普通启动不会迁移数据。")
            planned = list(templates()) + [".deployment.json"]
            backup = snapshot(root, planned, state)
            atomic_json(root / ".upgrade.json", {"version": 1, "status": "running", "backup": backup.relative_to(root).as_posix()})
            try:
                for name, version in versions.items():
                    if version < SCHEMA_VERSION:
                        migrate_database(root / "database" / name, "system" if name.startswith("system") else "audio")
                materialize_defaults(root)
                atomic_json(root / ".deployment.json", {"version": 1, "defaults_version": 1})
                check_versions(root)
                atomic_json(root / ".upgrade.json", {"version": 1, "status": "complete", "backup": backup.relative_to(root).as_posix()})
            except BaseException:
                recover_pending(root)
                raise
            recover_pending(root)
    check_versions(root)
    for name in SUBDIRECTORIES:
        (root / name).mkdir(parents=True, exist_ok=True)
    registry_path = root / "ui/ui_config/sequence_config_registry.json"
    for directory in (root / "ui/ui_config", root / "configs"):
        for configuration in directory.rglob("*.json"):
            read_json(configuration)
        import yaml
        for configuration in directory.rglob("*.yml"):
            try:
                yaml.safe_load(configuration.read_text(encoding="utf-8"))
            except (ValueError, OSError, yaml.YAMLError) as exc:
                raise DeploymentError(f"Invalid configuration: {configuration}: {exc}") from exc
    for relative, template in templates().items():
        if relative.endswith(".json") and type(read_json(root / relative)) is not type(read_json(template)):
            raise DeploymentError(f"Invalid configuration structure: {relative}")
    registry = read_json(registry_path)
    if not isinstance(registry, dict):
        raise DeploymentError("Invalid sequence registry; restore its original configuration")
    with closing(readonly(root / "database/system_data.db")) as connection:
        existing_account = connection.execute("SELECT 1 FROM users_table LIMIT 1").fetchone()
    status = "ready" if existing_account else "needs_account"
    if activate:
        write_state(paths, status)
    return status


def install_account_database(paths, source, activate=True, adopt=False):
    """Import supplied accounts while retaining all existing business tables."""
    source = Path(source).resolve()
    inspect_database(source, DATABASES["system_data.db"])
    if prepare(paths, activate=False, adopt=adopt) != "needs_account":
        raise DeploymentError("Existing accounts must not be replaced by an installation database")
    destination = paths.data_root / "database/system_data.db"
    with closing(readonly(source)) as supplied:
        columns = "user_id,user_name,password,access_level,user_created_time,user_updated_time"
        accounts = supplied.execute(f"SELECT {columns} FROM users_table").fetchall()
        if not accounts:
            raise DeploymentError("交付的账号数据库没有账号，请联系交付方提供可用的 system_data.db。")
        with closing(sqlite3.connect(destination)) as copied, copied:
            copied.execute("BEGIN IMMEDIATE")
            if copied.execute("SELECT COUNT(*) FROM users_table").fetchone()[0]:
                raise DeploymentError("Existing accounts must not be replaced by an installation database")
            copied.executemany(f"INSERT INTO users_table({columns}) VALUES (?,?,?,?,?,?)", accounts)
    return prepare(paths, activate=activate, adopt=adopt)


def provision_administrator(paths, username, password, password_encoder=None):
    """Provision only an empty account database using the existing encoder."""
    if not username.strip() or not password:
        raise DeploymentError("Initial username and password must not be empty")
    if prepare(paths) != "needs_account":
        raise DeploymentError("Initial provisioning is closed for this installation")
    database = paths.data_root / "database/system_data.db"
    with closing(sqlite3.connect(database)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        if connection.execute("SELECT COUNT(*) FROM users_table").fetchone()[0]:
            raise DeploymentError("Existing accounts must be managed through the existing login workflow")
        if password_encoder is None:
            from ui.login_window import encrypt_password
            password_encoder = encrypt_password
        encoded = password_encoder(username, password)
        connection.execute("INSERT INTO users_table(user_name,password,access_level) VALUES (?,?, 'Admin')", (username, encoded))
        connection.commit()
    write_state(paths, "ready")
