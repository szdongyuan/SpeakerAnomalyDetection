"""Deployment integration tests use real temporary SQLite databases and files."""

from contextlib import closing
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from consts.app_paths import AppPaths, SOURCE_ROOT, resolve_data_path, stored_path
from base.deployment import bootstrap
from base.deployment.backup import recover_pending, snapshot, restore
from base.deployment.database import SCHEMA_VERSION, guard_version, readonly
from base.deployment.legacy_import import ImportTargetNotEmpty, import_legacy, remap_reference
from base.deployment.state import DeploymentError, FileLock, atomic_json, deployment_lock, read_json


@pytest.fixture
def paths(tmp_path):
    return AppPaths(tmp_path / "installed", SOURCE_ROOT, tmp_path / "user", tmp_path / "业务 数据")


def initialize(paths):
    with deployment_lock(paths):
        return bootstrap.prepare(paths)


def db_execute(paths, name, statement, args=()):
    with closing(sqlite3.connect(paths.data_root / "database" / name)) as connection:
        rows = connection.execute(statement, args).fetchall()
        connection.commit()
        return rows


def admin(paths):
    with deployment_lock(paths):
        bootstrap.provision_administrator(paths, "test-admin", "secret", lambda user, password: "original-mac-hash")


def test_fresh_init_and_repeated_start_preserve_account_and_configuration(paths):
    assert initialize(paths) == "needs_account"
    admin(paths)
    configuration = paths.data_root / "ui/ui_config/analysis_default_config.json"
    configuration.write_text('{"FFT":{"n_fft":8192,"user_value":true}}', encoding="utf-8")
    account = db_execute(paths, "system_data.db", "SELECT * FROM users_table")
    assert initialize(paths) == "ready"
    assert db_execute(paths, "system_data.db", "SELECT * FROM users_table") == account
    assert json.loads(configuration.read_text())["FFT"]["n_fft"] == 8192
    assert not paths.install_root.exists()
    with pytest.raises(DeploymentError, match="closed"):
        with deployment_lock(paths):
            bootstrap.provision_administrator(paths, "replacement", "x", lambda *_: "wrong")


def test_current_paths_reuse_saved_selection_without_cwd_dependency(paths, monkeypatch, tmp_path):
    initialize(paths)
    monkeypatch.setenv("SPEAKER_USER_ROOT", str(paths.user_root))
    monkeypatch.delenv("SPEAKER_DATA_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert AppPaths.current().data_root == paths.data_root
    assert resolve_data_path("models/a.keras", paths.data_root) == (paths.data_root / "models/a.keras").as_posix()


@pytest.mark.parametrize("value", ["D:/external/model.keras", "C:/other/a.wav", "//server/share/a.wav"])
def test_windows_external_paths_are_not_prefixed_or_stripped(paths, value):
    assert resolve_data_path(value, paths.data_root) == value


def test_relative_storage_keeps_external_and_internal_semantics(paths, tmp_path):
    inside = paths.data_root / "audio_data/a.wav"
    outside = tmp_path / "external/a.wav"
    assert stored_path(inside, paths.data_root) == "audio_data/a.wav"
    assert stored_path(outside, paths.data_root) == outside.as_posix()
    assert remap_reference("C:/legacy2/a.wav", Path("C:/legacy")) == "C:/legacy2/a.wav"


@pytest.mark.parametrize("damage", ["missing", "corrupt", "newer"])
def test_established_database_damage_does_not_create_empty_replacement(paths, damage):
    initialize(paths)
    database = paths.data_root / "database/system_data.db"
    if damage == "missing":
        database.unlink()
    elif damage == "corrupt":
        database.write_bytes(b"corrupt preserved evidence")
    else:
        db_execute(paths, "system_data.db", "PRAGMA user_version=999")
    before = database.read_bytes() if database.exists() else None
    with pytest.raises((DeploymentError, sqlite3.DatabaseError)):
        initialize(paths)
    assert (database.read_bytes() if database.exists() else None) == before


def test_newer_configuration_and_database_rejected_before_writes(paths):
    initialize(paths)
    db_execute(paths, "audio_data.db", "PRAGMA user_version=999")
    database = paths.data_root / "database/audio_data.db"
    checksum = hashlib.sha256(database.read_bytes()).hexdigest()
    with pytest.raises(DeploymentError, match="newer"):
        guard_version(database)
    assert hashlib.sha256(database.read_bytes()).hexdigest() == checksum
    db_execute(paths, "audio_data.db", "PRAGMA user_version=1")
    atomic_json(paths.data_root / ".deployment.json", {"version": 2})
    with pytest.raises(DeploymentError, match="configuration"):
        initialize(paths)


def test_partial_fresh_initialization_can_resume(paths, monkeypatch):
    original = bootstrap.create_database
    def fail_second(path, kind):
        if kind == "audio":
            raise OSError("simulated interruption")
        return original(path, kind)
    with monkeypatch.context() as patch:
        patch.setattr(bootstrap, "create_database", fail_second)
        with pytest.raises(OSError, match="interruption"):
            initialize(paths)
    assert read_json(paths.state_file)["status"] == "initializing"
    assert initialize(paths) == "needs_account"


def test_upgrade_failure_restores_both_databases_and_configuration(paths, monkeypatch):
    initialize(paths)
    admin(paths)
    for name in ("system_data.db", "audio_data.db"):
        db_execute(paths, name, "PRAGMA user_version=0")
    configuration = paths.data_root / "ui/ui_config/analysis_default_config.json"
    before = configuration.read_bytes()
    accounts = db_execute(paths, "system_data.db", "SELECT * FROM users_table")
    original = bootstrap.migrate_database
    def fail_second(path, kind):
        if kind == "audio":
            configuration.write_text("corrupted during migration", encoding="utf-8")
            raise OSError("simulated upgrade failure")
        return original(path, kind)
    with monkeypatch.context() as patch:
        patch.setattr(bootstrap, "migrate_database", fail_second)
        with pytest.raises(OSError, match="upgrade failure"):
            initialize(paths)
    assert configuration.read_bytes() == before
    for name in ("system_data.db", "audio_data.db"):
        assert db_execute(paths, name, "PRAGMA user_version") == [(0,)]
    assert db_execute(paths, "system_data.db", "SELECT * FROM users_table") == accounts
    assert initialize(paths) == "ready"


def test_interrupted_upgrade_restores_full_snapshot_before_resume(paths):
    initialize(paths)
    with deployment_lock(paths):
        backup = snapshot(paths.data_root)
        db_execute(paths, "system_data.db", "DELETE FROM system_info_table")
        atomic_json(paths.data_root / ".upgrade.json", {"version": 1, "status": "running", "backup": backup.relative_to(paths.data_root).as_posix()})
        recover_pending(paths.data_root)
    assert db_execute(paths, "system_data.db", "SELECT COUNT(*) FROM system_info_table") == [(1,)]


def test_backup_tamper_and_lock_contention_are_rejected(paths):
    initialize(paths)
    with deployment_lock(paths):
        with pytest.raises(DeploymentError, match="Another"):
            with deployment_lock(paths):
                pass
        backup = snapshot(paths.data_root)
        (backup / "database/system_data.db").write_bytes(b"tampered")
        with pytest.raises(DeploymentError, match="checksum"):
            restore(paths.data_root, backup)


def test_legacy_import_copies_data_preserves_source_and_account_hashes(paths, tmp_path):
    source_paths = replace(paths, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source_paths)
    admin(source_paths)
    wave = source_paths.data_root / "audio_data/stored_data/OK/example.wav"
    wave.write_bytes(b"audio bytes")
    db_execute(source_paths, "audio_data.db", "INSERT INTO audio_data_table(audio_data_id,file_path,product_model,sample_rate,record_date) VALUES ('audio',?,'model',48000,'2026-12-01')", (str(wave),))
    registry = source_paths.data_root / "ui/ui_config/sequence_config_registry.json"
    atomic_json(registry, {"using_config_path": str(source_paths.data_root / "ui/ui_config/sequence_config.json")})
    original = wave.read_bytes()
    with deployment_lock(paths):
        report = import_legacy(paths, source_paths.data_root)
    assert report["status"] == "complete"
    assert wave.read_bytes() == original
    assert (paths.data_root / wave.relative_to(source_paths.data_root)).read_bytes() == original
    assert db_execute(paths, "audio_data.db", "SELECT file_path FROM audio_data_table") == [("audio_data/stored_data/OK/example.wav",)]
    assert db_execute(paths, "system_data.db", "SELECT password FROM users_table") == [("original-mac-hash",)]
    assert read_json(paths.state_file)["data_root"] == str(paths.data_root)


def test_cross_pc_business_import_excludes_accounts_only_when_explicit(paths, tmp_path):
    source_paths = replace(paths, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source_paths)
    admin(source_paths)
    with deployment_lock(paths):
        import_legacy(paths, source_paths.data_root, business_only=True)
    assert db_execute(paths, "system_data.db", "SELECT COUNT(*) FROM users_table") == [(0,)]
    assert read_json(paths.state_file)["status"] == "needs_account"


@pytest.mark.parametrize("audio_count,paired_missing", [(1, True), (47, False)])
def test_allow_missing_import_retains_records_report_and_available_data(paths, tmp_path, audio_count, paired_missing):
    source = replace(paths, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source)
    admin(source)
    db_execute(source, "audio_data.db", "INSERT INTO audio_data_table(audio_data_id,file_path,product_model,sample_rate,record_date) VALUES ('missing','audio_data/missing.wav','model',48000,'2026-12-02')")
    for index in range(1, audio_count):
        db_execute(source, "audio_data.db", "INSERT INTO audio_data_table(audio_data_id,file_path,product_model,sample_rate,record_date) VALUES (?,?,'model',48000,'2026-12-02')", (f"missing-{index}", f"audio_data/missing-{index}.wav"))
    db_execute(source, "audio_data.db", "INSERT INTO training_model_table(model_id,model_name,model_path,config_path,input_dim,output_dim,update_date) VALUES ('model','missing model','test_model.keras','ui/ui_config/sequence_config.json','(1,)',1,'2026-12-02')")
    if paired_missing:
        atomic_json(source.data_root / "audio_data/stored_sample/missing.json", {"recorded_wav_path": "lost.wav"})
    with deployment_lock(paths):
        report = import_legacy(paths, source.data_root, allow_missing=True)
    assert report["status"] == "complete" and len(report["missing_references"]) == audio_count + 1 + int(paired_missing)
    assert report["warnings"] and report["allow_missing"]
    assert read_json(paths.data_root / "import-report.json") == report
    assert db_execute(paths, "audio_data.db", "SELECT file_path FROM audio_data_table WHERE audio_data_id='missing'") == [("audio_data/missing.wav",)]
    assert db_execute(paths, "audio_data.db", "SELECT COUNT(*) FROM audio_data_table") == [(audio_count,)]
    assert db_execute(paths, "audio_data.db", "SELECT model_path FROM training_model_table") == [("test_model.keras",)]
    assert db_execute(source, "audio_data.db", "SELECT COUNT(*) FROM audio_data_table") == [(audio_count,)]
    assert (paths.data_root / "ui/ui_config/sequence_config.json").is_file()
    assert initialize(paths) == "ready"


def test_allow_missing_does_not_accept_corrupt_configurations(paths, tmp_path):
    source = replace(paths, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source)
    (source.data_root / "ui/ui_config/analysis_default_config.json").write_text("{broken", encoding="utf-8")
    with deployment_lock(paths), pytest.raises(ValueError):
        import_legacy(paths, source.data_root, allow_missing=True)
    assert not paths.state_file.exists()
    assert read_json(paths.data_root / "import-report.json")["status"] == "failed"


def test_model_referenced_at_legacy_root_is_copied_before_reporting_it_missing(paths, tmp_path):
    source = replace(paths, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source)
    (source.data_root / "test_model.keras").write_bytes(b"existing model")
    db_execute(source, "audio_data.db", "INSERT INTO training_model_table(model_id,model_name,model_path,config_path,input_dim,output_dim,update_date) VALUES ('model','test model','test_model.keras','ui/ui_config/sequence_config.json','(1,)',1,'2026-12-02')")
    with deployment_lock(paths):
        report = import_legacy(paths, source.data_root)
    assert report["missing_references"] == []
    assert (paths.data_root / "test_model.keras").read_bytes() == b"existing model"
    assert "test_model.keras" in report["files"]


def test_supplied_account_database_is_adopted_without_creating_or_resetting_accounts(paths, tmp_path):
    provided = replace(paths, user_root=tmp_path / "provided-user", data_root=tmp_path / "provided-data")
    initialize(provided)
    admin(provided)
    initialize(paths)
    supplied = provided.data_root / "database/system_data.db"
    before = supplied.read_bytes()
    with deployment_lock(paths):
        assert bootstrap.install_account_database(paths, supplied) == "ready"
    assert db_execute(paths, "system_data.db", "SELECT user_name,password FROM users_table") == [("test-admin", "original-mac-hash")]
    assert supplied.read_bytes() == before
    with deployment_lock(paths), pytest.raises(DeploymentError, match="must not be replaced"):
        bootstrap.install_account_database(paths, supplied)


@pytest.mark.parametrize("damage", ["empty", "corrupt", "newer"])
def test_unusable_supplied_account_database_does_not_replace_target(paths, tmp_path, damage):
    provided = replace(paths, user_root=tmp_path / "provided-user", data_root=tmp_path / "provided-data")
    initialize(provided)
    initialize(paths)
    supplied = provided.data_root / "database/system_data.db"
    if damage == "corrupt":
        supplied.write_bytes(b"bad database")
    elif damage == "newer":
        db_execute(provided, "system_data.db", "PRAGMA user_version=999")
    destination = paths.data_root / "database/system_data.db"
    before = destination.read_bytes()
    with deployment_lock(paths), pytest.raises((DeploymentError, sqlite3.DatabaseError)):
        bootstrap.install_account_database(paths, supplied)
    assert destination.read_bytes() == before
    assert db_execute(paths, "system_data.db", "SELECT COUNT(*) FROM users_table") == [(0,)]


def test_supplied_accounts_preserve_existing_hardware_calibration_and_metadata(paths, tmp_path):
    initialize(paths)
    db_execute(paths, "system_data.db", "INSERT INTO hardware_assets(hardware_id,hardware_type,display_name,device_name,hostapi_name,samplerate,bit_depth,latency_ms,max_input_channels,max_output_channels) VALUES ('mic','microphone','User mic','USB Mic','WASAPI',48000,32,100,1,0)")
    db_execute(paths, "system_data.db", "INSERT INTO hardware_channel_calibrations(channel_id,hardware_id,direction,channel_index,channel_label,calibration_type,factor_value) VALUES ('channel','mic','input',0,'In1','mic_v2pa',1.25)")
    db_execute(paths, "system_data.db", "INSERT INTO system_info_table(name,value) VALUES ('user-metadata','keep')")
    before = {table: db_execute(paths, "system_data.db", f"SELECT * FROM {table}") for table in ("hardware_assets", "hardware_channel_calibrations", "system_info_table")}
    provided = replace(paths, user_root=tmp_path / "provided-user", data_root=tmp_path / "provided-data")
    initialize(provided)
    admin(provided)
    with deployment_lock(paths):
        bootstrap.install_account_database(paths, provided.data_root / "database/system_data.db")
    for table, rows in before.items():
        assert db_execute(paths, "system_data.db", f"SELECT * FROM {table}") == rows


def test_cli_failed_account_import_keeps_previous_deployment_selected(paths, tmp_path, monkeypatch):
    from tools.configure_deployment import main
    initialize(paths)
    admin(paths)
    before = paths.state_file.read_bytes()
    source = replace(paths, user_root=tmp_path / "source-user", data_root=tmp_path / "source-data")
    initialize(source)
    target = tmp_path / "new-import"
    monkeypatch.setenv("SPEAKER_USER_ROOT", str(paths.user_root))
    monkeypatch.delenv("SPEAKER_DATA_ROOT", raising=False)
    with pytest.raises(DeploymentError, match="没有账号"):
        main(["--data-root", str(target), "--import-from", str(source.data_root), "--replace-deployment", "--account-database", str(source.data_root / "database/system_data.db")])
    assert paths.state_file.read_bytes() == before


def test_failed_import_does_not_activate_or_delete_source(paths, tmp_path):
    source_paths = replace(paths, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source_paths)
    db_execute(source_paths, "audio_data.db", "INSERT INTO audio_data_table(audio_data_id,file_path,product_model,sample_rate,record_date) VALUES ('missing','audio_data/missing.wav','model',48000,'2026-12-01')")
    with deployment_lock(paths), pytest.raises(DeploymentError, match="missing"):
        import_legacy(paths, source_paths.data_root)
    assert not paths.state_file.exists()
    assert (source_paths.data_root / "database/audio_data.db").is_file()
    assert read_json(paths.data_root / "import-report.json")["status"] == "failed"


@pytest.mark.parametrize("existing", ["preserved.wav", "import-report.json"])
def test_import_still_rejects_occupied_target_under_lock_without_overwriting_evidence(paths, tmp_path, existing):
    source = replace(paths, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source)
    paths.data_root.mkdir()
    evidence = paths.data_root / existing
    evidence.write_bytes(b"original evidence")
    with deployment_lock(paths), pytest.raises(ImportTargetNotEmpty) as caught:
        import_legacy(paths, source.data_root)
    assert str(paths.data_root) in str(caught.value)
    assert evidence.read_bytes() == b"original evidence"
    assert not paths.state_file.exists()
    assert {path.name for path in paths.data_root.iterdir()} == {existing, ".deployment.lock"}


def test_data_root_cannot_be_install_directory_or_parent_of_user_state(paths):
    with pytest.raises(DeploymentError):
        bootstrap.validate_root(replace(paths, data_root=paths.install_root / "data"))
    with pytest.raises(DeploymentError):
        bootstrap.validate_root(replace(paths, data_root=paths.user_root.parent))


def test_existing_engineer_only_accounts_can_still_reach_original_login(paths):
    initialize(paths)
    db_execute(paths, "system_data.db", "INSERT INTO users_table(user_name,password,access_level) VALUES ('engineer','keep-me','Engineer')")
    assert initialize(paths) == "ready"
    assert db_execute(paths, "system_data.db", "SELECT password FROM users_table") == [("keep-me",)]


def test_provisioning_calls_unchanged_target_pc_password_encoder(paths, monkeypatch):
    initialize(paths)
    from ui import login_window
    monkeypatch.setattr(login_window, "get_mac_address", lambda: "11:22:33:44:55:66")
    with deployment_lock(paths):
        bootstrap.provision_administrator(paths, "operator-admin", "private-password")
    expected = hashlib.sha1(b"11:22:33:44:55:66operator-adminprivate-password").hexdigest()
    assert db_execute(paths, "system_data.db", "SELECT password FROM users_table") == [(expected,)]
    assert "private-password" not in paths.state_file.read_text(encoding="utf-8")


def test_corrupt_configuration_is_preserved_and_rejected_on_regular_startup(paths):
    initialize(paths)
    config = paths.data_root / "ui/ui_config/analysis_default_config.json"
    config.write_text("{corrupt evidence", encoding="utf-8")
    with pytest.raises(DeploymentError, match="Cannot read"):
        initialize(paths)
    assert config.read_text(encoding="utf-8") == "{corrupt evidence"


def test_golden_pair_keeps_json_relative_base_when_importing_absolute_internal_reference(paths, tmp_path):
    source_paths = replace(paths, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source_paths)
    folder = source_paths.data_root / "audio_data/stored_sample/golden"
    folder.mkdir(parents=True)
    (folder / "golden.wav").write_bytes(b"paired reference")
    atomic_json(folder / "golden.json", {"recorded_wav_path": str(folder / "golden.wav"), "polarity_reference": {"wav_path": str(folder / "golden.wav")}})
    with deployment_lock(paths):
        import_legacy(paths, source_paths.data_root)
    reference_json = paths.data_root / "audio_data/stored_sample/golden/golden.json"
    payload = read_json(reference_json)
    assert payload["recorded_wav_path"] == "golden.wav"
    assert payload["polarity_reference"]["wav_path"] == "golden.wav"
    assert (reference_json.parent / payload["polarity_reference"]["wav_path"]).read_bytes() == b"paired reference"


def test_interrupted_newer_initialization_is_not_downgraded_by_old_program(paths):
    initialize(paths)
    bootstrap.write_state(paths, "initializing")
    db_execute(paths, "system_data.db", "PRAGMA user_version=2")
    database = paths.data_root / "database/system_data.db"
    before = database.read_bytes()
    with pytest.raises(DeploymentError, match="newer"):
        initialize(paths)
    assert database.read_bytes() == before


@pytest.mark.parametrize("damage", ["missing", "corrupt"])
def test_pending_restore_repairs_missing_or_partial_database_before_normal_checks(paths, damage):
    initialize(paths)
    with deployment_lock(paths):
        backup = snapshot(paths.data_root)
        atomic_json(paths.data_root / ".upgrade.json", {"version": 1, "status": "running", "backup": backup.relative_to(paths.data_root).as_posix()})
    database = paths.data_root / "database/system_data.db"
    if damage == "missing":
        database.unlink()
    else:
        database.write_bytes(b"partial copy")
    assert initialize(paths) == "needs_account"
    assert db_execute(paths, "system_data.db", "SELECT COUNT(*) FROM system_info_table") == [(1,)]


def test_failed_import_cannot_be_activated_by_selecting_its_root(paths, monkeypatch):
    initialize(paths)
    paths.state_file.unlink()
    atomic_json(paths.data_root / "import-report.json", {"status": "failed"})
    monkeypatch.setenv("SPEAKER_DATA_ROOT", str(paths.data_root))
    with pytest.raises(DeploymentError, match="Incomplete legacy import"):
        initialize(paths)
    assert not paths.state_file.exists()


def test_selected_environment_root_does_not_authorize_adopting_existing_databases(paths, monkeypatch):
    initialize(paths)
    paths.state_file.unlink()
    monkeypatch.setenv("SPEAKER_DATA_ROOT", str(paths.data_root))
    with pytest.raises(DeploymentError, match="explicit legacy import"):
        initialize(paths)


def test_failed_mac_detection_keeps_account_database_empty(paths):
    initialize(paths)
    def unavailable(*_):
        raise RuntimeError("No MAC address found")
    with deployment_lock(paths), pytest.raises(RuntimeError, match="MAC"):
        bootstrap.provision_administrator(paths, "admin", "private", unavailable)
    assert db_execute(paths, "system_data.db", "SELECT COUNT(*) FROM users_table") == [(0,)]
    assert read_json(paths.state_file)["status"] == "needs_account"


def test_insufficient_space_does_not_modify_existing_business_data(paths, monkeypatch):
    initialize(paths)
    database = paths.data_root / "database/system_data.db"
    before = database.read_bytes()
    from collections import namedtuple
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(bootstrap.shutil, "disk_usage", lambda *_: usage(100, 99, 1))
    with pytest.raises(DeploymentError, match="Insufficient"):
        initialize(paths)
    assert database.read_bytes() == before


def test_explicit_restore_interruption_leaves_journal_and_can_resume(paths, monkeypatch):
    initialize(paths)
    with deployment_lock(paths):
        backup = snapshot(paths.data_root)
    from base.deployment import backup as backup_module
    from tools.configure_deployment import main
    def interrupted(root, original):
        (root / "database/system_data.db").write_bytes(b"interrupted")
        raise OSError("restore interrupted")
    with monkeypatch.context() as patch:
        patch.setenv("SPEAKER_DATA_ROOT", str(paths.data_root))
        patch.setenv("SPEAKER_USER_ROOT", str(paths.user_root))
        patch.setattr(backup_module, "restore", interrupted)
        with pytest.raises(OSError, match="interrupted"):
            main(["--restore-backup", str(backup), "--confirm-restore"])
    assert (paths.data_root / ".upgrade.json").is_file()
    assert initialize(paths) == "needs_account"


def test_pending_restore_never_downgrades_newer_readable_database(paths):
    initialize(paths)
    with deployment_lock(paths):
        backup = snapshot(paths.data_root)
        atomic_json(paths.data_root / ".upgrade.json", {"version": 1, "status": "running", "backup": backup.relative_to(paths.data_root).as_posix()})
    db_execute(paths, "audio_data.db", "PRAGMA user_version=2")
    database = paths.data_root / "database/audio_data.db"
    before = database.read_bytes()
    with pytest.raises(DeploymentError, match="newer"):
        initialize(paths)
    assert database.read_bytes() == before


def test_sequence_registry_roundtrip_persists_internal_paths_relatively(paths, monkeypatch):
    initialize(paths)
    from base import load_config
    monkeypatch.setattr(load_config, "DEFAULT_DIR", paths.data_root.as_posix() + "/")
    registry_file = paths.data_root / "ui/ui_config/sequence_config_registry.json"
    internal = paths.data_root / "ui/ui_config/sequence_config.json"
    external = paths.user_root / "external.json"
    assert load_config.LoadUiConfig._save_sequence_config_registry({"inside": str(internal), "outside": str(external)}, str(registry_file))
    assert read_json(registry_file) == {"inside": "ui/ui_config/sequence_config.json", "outside": external.as_posix()}
    loaded = load_config.LoadUiConfig._load_sequence_config_registry(str(registry_file))
    assert loaded["inside"] == internal.as_posix()


def test_explicit_relocation_validates_moved_data_before_switching_pointer(paths, monkeypatch):
    initialize(paths)
    moved = paths.data_root.with_name("moved data")
    paths.data_root.rename(moved)
    from tools.configure_deployment import main
    monkeypatch.setenv("SPEAKER_USER_ROOT", str(paths.user_root))
    monkeypatch.setenv("SPEAKER_DATA_ROOT", str(paths.data_root))
    assert main(["--data-root", str(moved), "--relocate"]) == 0
    assert read_json(paths.state_file)["data_root"] == str(moved)
