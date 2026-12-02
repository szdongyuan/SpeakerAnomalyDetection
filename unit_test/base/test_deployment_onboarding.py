"""Exercise the post-install entry flow against isolated business data."""

from contextlib import closing
from dataclasses import replace
import os
import sqlite3

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtWidgets import QApplication, QFileDialog, QInputDialog, QMessageBox

from base.deployment import bootstrap, ui
from base.deployment.state import DeploymentError, deployment_lock, read_json
from consts.app_paths import AppPaths, SOURCE_ROOT


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    paths = AppPaths(tmp_path / "installed", SOURCE_ROOT, tmp_path / "user", tmp_path / "data")
    monkeypatch.delenv("SPEAKER_DATA_ROOT", raising=False)
    monkeypatch.setattr(AppPaths, "current", classmethod(lambda cls: paths))
    yield paths
    app.processEvents()


def initialize(paths):
    with deployment_lock(paths):
        bootstrap.prepare(paths)
        bootstrap.provision_administrator(paths, "existing-user", "secret", lambda *_: "original-mac-hash")


def accounts(paths):
    with closing(sqlite3.connect(paths.data_root / "database/system_data.db")) as connection:
        return connection.execute("SELECT user_name,password,access_level FROM users_table").fetchall()


@pytest.mark.parametrize("custom_root", [False, True])
def test_new_user_installs_supplied_account_database_without_credential_prompts(deployment, tmp_path, monkeypatch, custom_root):
    monkeypatch.setattr(QMessageBox, "exec_", lambda *_: pytest.fail("Normal startup must not offer migration"))
    monkeypatch.setattr(ui, "import_legacy", lambda *_a, **_k: pytest.fail("Normal startup must not import data"))
    selected = deployment.data_root.with_name("selected data") if custom_root else deployment.data_root
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes if custom_root else QMessageBox.No)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(selected))
    provided = replace(deployment, user_root=tmp_path / "provided-user", data_root=tmp_path / "provided-data")
    initialize(provided)
    supplied = provided.data_root / "database/system_data.db"
    supplied_bytes = supplied.read_bytes()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: (str(supplied), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *_: None)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: pytest.fail("Deployment must not request usernames or passwords"))

    lock, paths = ui.open_deployment(configure=True)
    lock.close()

    assert paths.data_root == selected
    assert read_json(paths.state_file) == {"version": 1, "data_root": str(selected), "status": "ready"}
    assert accounts(paths) == accounts(provided)
    assert supplied.read_bytes() == supplied_bytes
    assert (selected / "ui/ui_config/sequence_config.json").is_file()


def test_old_user_imports_before_login_and_preserves_account_and_configuration(deployment, tmp_path, monkeypatch):
    source = replace(deployment, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source)
    config = source.data_root / "ui/ui_config/analysis_default_config.json"
    config.write_text('{"FFT":{"n_fft":8192}}', encoding="utf-8")
    before = config.read_bytes()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(source.data_root))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: pytest.fail("An imported account must not be replaced"))

    lock, paths = ui.open_deployment(configure=True, migrate=True)
    lock.close()

    assert accounts(paths) == accounts(source) == [("existing-user", "original-mac-hash", "Admin")]
    assert read_json(paths.data_root / config.relative_to(source.data_root)) == {"FFT": {"n_fft": 8192}}
    assert config.read_bytes() == before
    assert read_json(paths.data_root / "import-report.json")["status"] == "complete"


def test_upgrade_reuses_saved_custom_root_without_first_run_dialogs(deployment, monkeypatch):
    initialize(deployment)
    config = deployment.data_root / "ui/ui_config/analysis_default_config.json"
    config.write_text('{"FFT":{"n_fft":8192}}', encoding="utf-8")
    before = {path: path.read_bytes() for path in [config, deployment.state_file, deployment.data_root / "database/system_data.db"]}
    def unexpected(*_):
        pytest.fail("An established deployment must bypass first-run dialogs")
    monkeypatch.setattr(QMessageBox, "exec_", unexpected)
    monkeypatch.setattr(QMessageBox, "question", unexpected)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", unexpected)
    monkeypatch.setattr(QInputDialog, "getText", unexpected)

    lock, paths = ui.open_deployment()
    lock.close()

    assert paths.data_root == deployment.data_root
    assert all(path.read_bytes() == content for path, content in before.items())


@pytest.mark.parametrize("initialized", [False, True])
def test_normal_startup_never_creates_initial_account_or_asks_for_setup(deployment, monkeypatch, initialized):
    if initialized:
        with deployment_lock(deployment):
            bootstrap.prepare(deployment)
    def unexpected(*_):
        pytest.fail("Ordinary startup must not show installation or account-creation dialogs")
    monkeypatch.setattr(QMessageBox, "exec_", unexpected)
    monkeypatch.setattr(QMessageBox, "question", unexpected)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", unexpected)
    monkeypatch.setattr(QInputDialog, "getText", unexpected)
    with pytest.raises(DeploymentError, match="安装|初始账号"):
        ui.open_deployment()
    if initialized:
        assert accounts(deployment) == []
    else:
        assert not deployment.state_file.exists() and not deployment.data_root.exists()


def test_normal_startup_defers_data_format_migration_to_install_configuration(deployment):
    initialize(deployment)
    database = deployment.data_root / "database/audio_data.db"
    with closing(sqlite3.connect(database)) as db:
        db.execute("PRAGMA user_version=0")
    before = database.read_bytes()
    with pytest.raises(DeploymentError, match="格式需要升级"):
        ui.open_deployment()
    assert database.read_bytes() == before
    assert not (deployment.data_root / "backups").exists()
    lock, selected = ui.open_deployment(configure=True)
    lock.close()
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)


def test_normal_startup_recognizes_a_supplied_database_already_placed_in_configured_root(deployment, tmp_path, monkeypatch):
    import shutil
    with deployment_lock(deployment):
        bootstrap.prepare(deployment)
    provided = replace(deployment, user_root=tmp_path / "provided-user", data_root=tmp_path / "provided-data")
    initialize(provided)
    shutil.copy2(provided.data_root / "database/system_data.db", deployment.data_root / "database/system_data.db")
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: pytest.fail("No credential setup is allowed"))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: pytest.fail("The database is already provided"))
    lock, selected = ui.open_deployment()
    lock.close()
    assert accounts(selected) == accounts(provided)
    assert read_json(selected.state_file)["status"] == "ready"


@pytest.mark.parametrize("fail", [False, True])
def test_install_update_can_import_another_source_without_changing_old_data(deployment, tmp_path, monkeypatch, fail):
    initialize(deployment)
    original_database = deployment.data_root / "database/system_data.db"
    original_bytes = original_database.read_bytes()
    original_state = deployment.state_file.read_bytes()
    source = replace(deployment, user_root=tmp_path / "legacy-user", data_root=tmp_path / "legacy-data")
    initialize(source)
    if fail:
        (source.data_root / "ui/ui_config/analysis_default_config.json").write_text("{broken", encoding="utf-8")
    replacement = tmp_path / "new import"
    selection = iter([str(source.data_root), str(replacement)])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: next(selection))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: pytest.fail("An update import must use a new target"))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: pytest.fail("Existing accounts must be reused"))
    if fail:
        with pytest.raises(ValueError):
            ui.open_deployment(configure=True, migrate=True)
        assert deployment.state_file.read_bytes() == original_state
    else:
        lock, selected = ui.open_deployment(configure=True, migrate=True)
        lock.close()
        assert selected.data_root == replacement
        assert read_json(deployment.state_file)["data_root"] == str(replacement)
    assert original_database.read_bytes() == original_bytes


@pytest.mark.parametrize("stage", ["source", "target"])
def test_cancelled_first_run_does_not_initialize_empty_replacement(deployment, monkeypatch, stage):
    selection = iter([""] if stage == "source" else ["old-data", ""])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: next(selection))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)

    assert ui.open_deployment(configure=True, migrate=True) is None
    assert not deployment.state_file.exists()
    assert not deployment.data_root.exists()


def test_missing_existing_database_is_rejected_without_first_run_or_empty_replacement(deployment, monkeypatch):
    initialize(deployment)
    database = deployment.data_root / "database/audio_data.db"
    database.unlink()
    before = deployment.state_file.read_bytes()
    monkeypatch.setattr(QMessageBox, "exec_", lambda *_: pytest.fail("Missing data must not start a new deployment"))

    with pytest.raises(DeploymentError, match="Missing established database"):
        ui.open_deployment()

    assert not database.exists()
    assert deployment.state_file.read_bytes() == before
    with deployment_lock(deployment):
        pass


@pytest.mark.parametrize("existing", ["user-data", "failed-import"])
@pytest.mark.parametrize("cancel", [False, True])
def test_nonempty_import_target_can_be_reselected_without_touching_existing_files(deployment, tmp_path, monkeypatch, existing, cancel):
    source = replace(deployment, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source)
    deployment.data_root.mkdir()
    evidence = deployment.data_root / ("import-report.json" if existing == "failed-import" else "user-recording.wav")
    evidence.write_bytes(b'{"status":"failed","error":"original failure"}' if existing == "failed-import" else b"existing recording")
    before = evidence.read_bytes()
    replacement = tmp_path / "new empty target"
    selection = iter([str(source.data_root), ""] if cancel else [str(source.data_root), str(deployment.data_root), str(replacement)])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: next(selection))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: pytest.fail("Imported accounts must be retained"))

    result = ui.open_deployment(configure=True, migrate=True)

    assert len(warnings) == (1 if cancel else 2)
    assert all(str(deployment.data_root) in warning for warning in warnings)
    if existing == "failed-import":
        assert all(str(evidence) in warning for warning in warnings)
    assert evidence.read_bytes() == before
    assert set(deployment.data_root.iterdir()) == {evidence}
    if cancel:
        assert result is None
        assert not deployment.state_file.exists()
        assert not replacement.exists()
        assert "SPEAKER_DATA_ROOT" not in os.environ
    else:
        lock, selected = result
        lock.close()
        assert selected.data_root == replacement
        assert accounts(selected) == accounts(source)
        assert read_json(deployment.state_file)["data_root"] == str(replacement)


def test_install_import_continues_and_explains_missing_files(deployment, tmp_path, monkeypatch):
    source = replace(deployment, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source)
    with closing(sqlite3.connect(source.data_root / "database/audio_data.db")) as db:
        db.execute("INSERT INTO audio_data_table(audio_data_id,file_path,product_model,sample_rate,record_date) VALUES ('missing','audio_data/missing.wav','model',48000,'2026-12-02')")
        db.commit()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(source.data_root))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    lock, selected = ui.open_deployment(configure=True, migrate=True)
    lock.close()
    assert read_json(selected.data_root / "import-report.json")["status"] == "complete"
    assert len(warnings) == 1 and "1" in warnings[0] and "import-report.json" in warnings[0]
    assert accounts(selected) == accounts(source)


@pytest.mark.parametrize("arguments,configure,migrate,launch", [
    ([], False, False, True),
    (["--migrate-data"], False, False, True),
    (["--install-setup"], True, False, False),
    (["--install-setup", "--migrate-data"], True, True, False),
])
def test_launcher_routes_installation_separately_from_normal_startup(deployment, monkeypatch, arguments, configure, migrate, launch):
    from types import SimpleNamespace
    import main_window_Launcher as launcher
    calls, closed, launched = [], [], []
    monkeypatch.setattr(launcher.sys, "argv", ["SpeakerAnomalyDetection.exe", *arguments])
    monkeypatch.delenv("SPEAKER_TRIAL_MODE", raising=False)
    def opened(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(close=lambda: closed.append(True)), deployment
    monkeypatch.setattr(ui, "open_deployment", opened)
    monkeypatch.setattr(launcher, "MainWindowLauncher", lambda: SimpleNamespace(run=lambda: launched.append(True)))
    assert launcher.main() == 0
    assert calls == [{"configure": configure, "migrate": migrate}]
    assert bool(launched) == launch and closed == [True]


def test_cancelled_install_configuration_returns_nonzero_without_starting_application(deployment, monkeypatch):
    import main_window_Launcher as launcher
    monkeypatch.setattr(launcher.sys, "argv", ["SpeakerAnomalyDetection.exe", "--install-setup"])
    monkeypatch.delenv("SPEAKER_TRIAL_MODE", raising=False)
    monkeypatch.setattr(ui, "open_deployment", lambda **_: None)
    monkeypatch.setattr(launcher, "MainWindowLauncher", lambda: pytest.fail("Cancelled installation must not start the main window"))
    assert launcher.main() == 2


@pytest.mark.parametrize("supplied_status", ["cancel", "empty", "valid"])
def test_update_import_commits_pointer_only_after_supplied_accounts_are_ready(deployment, tmp_path, monkeypatch, supplied_status):
    initialize(deployment)
    before = deployment.state_file.read_bytes()
    source = replace(deployment, user_root=tmp_path / "source-user", data_root=tmp_path / "source-data")
    with deployment_lock(source):
        bootstrap.prepare(source)
    provided = replace(deployment, user_root=tmp_path / "provided-user", data_root=tmp_path / "provided-data")
    initialize(provided)
    supplied = (provided if supplied_status == "valid" else source).data_root / "database/system_data.db"
    target = tmp_path / "new-target"
    selection = iter([str(source.data_root), str(target)])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: next(selection))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_: ("" if supplied_status == "cancel" else str(supplied), ""))
    monkeypatch.setattr(QMessageBox, "information", lambda *_: None)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: pytest.fail("No username/password setup is allowed"))
    if supplied_status == "empty":
        with pytest.raises(DeploymentError, match="没有账号"):
            ui.open_deployment(configure=True, migrate=True)
    else:
        result = ui.open_deployment(configure=True, migrate=True)
        if supplied_status == "cancel":
            assert result is None
        else:
            lock, selected = result
            lock.close()
            assert accounts(selected) == accounts(provided)
    if supplied_status != "valid":
        assert deployment.state_file.read_bytes() == before
    else:
        assert read_json(deployment.state_file)["data_root"] == str(target)
