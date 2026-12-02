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


def choose(monkeypatch, role):
    def execute(box):
        button = next(button for button in box.buttons() if box.buttonRole(button) == role)
        button.click()
        return 0
    monkeypatch.setattr(QMessageBox, "exec_", execute)


def initialize(paths):
    with deployment_lock(paths):
        bootstrap.prepare(paths)
        bootstrap.provision_administrator(paths, "existing-user", "secret", lambda *_: "original-mac-hash")


def accounts(paths):
    with closing(sqlite3.connect(paths.data_root / "database/system_data.db")) as connection:
        return connection.execute("SELECT user_name,password,access_level FROM users_table").fetchall()


@pytest.mark.parametrize("custom_root", [False, True])
def test_new_user_selects_data_root_and_provisions_before_login(deployment, monkeypatch, custom_root):
    choose(monkeypatch, QMessageBox.AcceptRole)
    selected = deployment.data_root.with_name("selected data") if custom_root else deployment.data_root
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes if custom_root else QMessageBox.No)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(selected))
    responses = iter([("new-admin", True), ("private", True), ("private", True)])
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: next(responses))
    original = ui.provision_administrator
    monkeypatch.setattr(ui, "provision_administrator", lambda paths, user, password: original(paths, user, password, lambda *_: "target-pc-hash"))

    lock, paths = ui.open_deployment()
    lock.close()

    assert paths.data_root == selected
    assert read_json(paths.state_file) == {"version": 1, "data_root": str(selected), "status": "ready"}
    assert accounts(paths) == [("new-admin", "target-pc-hash", "Admin")]
    assert (selected / "ui/ui_config/sequence_config.json").is_file()


def test_old_user_imports_before_login_and_preserves_account_and_configuration(deployment, tmp_path, monkeypatch):
    source = replace(deployment, user_root=tmp_path / "old-user", data_root=tmp_path / "old-data")
    initialize(source)
    config = source.data_root / "ui/ui_config/analysis_default_config.json"
    config.write_text('{"FFT":{"n_fft":8192}}', encoding="utf-8")
    before = config.read_bytes()
    choose(monkeypatch, QMessageBox.ActionRole)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: str(source.data_root))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: pytest.fail("An imported account must not be replaced"))

    lock, paths = ui.open_deployment()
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


@pytest.mark.parametrize("stage", ["choice", "source", "target"])
def test_cancelled_first_run_does_not_initialize_empty_replacement(deployment, monkeypatch, stage):
    role = {"choice": QMessageBox.RejectRole, "source": QMessageBox.ActionRole, "target": QMessageBox.AcceptRole}[stage]
    choose(monkeypatch, role)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: "")
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.Yes)

    assert ui.open_deployment() is None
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
    choose(monkeypatch, QMessageBox.ActionRole)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_: next(selection))
    monkeypatch.setattr(QMessageBox, "question", lambda *_: QMessageBox.No)
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(QInputDialog, "getText", lambda *_: pytest.fail("Imported accounts must be retained"))

    result = ui.open_deployment()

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
