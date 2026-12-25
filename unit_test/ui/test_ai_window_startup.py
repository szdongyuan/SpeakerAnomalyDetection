"""Regression tests for AI training dialog startup and input selection."""

import logging
import os
import sys
from types import SimpleNamespace

import pytest
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QApplication, QRadioButton


@pytest.fixture(scope="module")
def app():
    existing = QApplication.instance()
    if existing is not None:
        return existing
    with pytest.MonkeyPatch.context() as environment:
        if "QT_QPA_PLATFORM" not in os.environ:
            environment.setenv("QT_QPA_PLATFORM", "offscreen")
        return QApplication([])


@pytest.fixture
def dialog(app, tmp_path, monkeypatch):
    from ui import ai_window

    data_root = tmp_path / "business"
    prefs = data_root / "ui" / "ui_config"
    prefs.mkdir(parents=True)
    monkeypatch.setattr(ai_window, "DEFAULT_DIR", data_root.as_posix() + "/")
    models = {}
    warnings = []
    started = []
    qt_errors = []
    monkeypatch.setattr(sys, "excepthook", lambda _, error, tb: qt_errors.append(error))

    class ModelRegistry:
        def get_all_model_info_from_db(self):
            return ai_window.error_code.OK, [
                (name, None, None, None, None, config, model)
                for name, (model, config) in models.items()
            ]

        def get_model_path_from_db(self, name):
            if name in models:
                return ai_window.error_code.OK, [models[name]]
            return ai_window.error_code.INVALID_QUERY, "missing model"

    class TestModel:
        model = SimpleNamespace(summary=lambda print_fn: print_fn("test model summary"))

        def load_model(self, path):
            pass

    class TestWorker(ai_window.QThread):
        signalForText = pyqtSignal(str)

        def __init__(self, **inputs):
            super().__init__()
            self.inputs = inputs

        def write(self, text):
            return len(text)

        def start(self):
            started.append(self.inputs)

    monkeypatch.setattr(ai_window, "TrainingModelManagement", ModelRegistry)
    monkeypatch.setattr(ai_window, "init_model_from_config", lambda **kwargs: TestModel())
    monkeypatch.setattr(ai_window, "TrainEvaluateThread", TestWorker)
    monkeypatch.setattr(
        ai_window,
        "Process_Widget",
        lambda parent: SimpleNamespace(show_widget=lambda: None, exec=lambda: True, deleteLater=lambda: None),
    )
    monkeypatch.setattr(ai_window, "MessageBox", SimpleNamespace(warning=lambda _, title, text: warnings.append(text)))
    monkeypatch.setattr(ai_window, "QEventLoop", lambda: SimpleNamespace(exec_=lambda: None, quit=lambda: None))

    def add_model(name, filename=None):
        filename = filename or name
        model = data_root / "models" / f"{filename}.keras"
        config = data_root / "models" / f"{filename}.yml"
        model.parent.mkdir(exist_ok=True)
        model.touch()
        config.touch()
        models[name] = (model.relative_to(data_root).as_posix(), config.relative_to(data_root).as_posix())
        return model, config

    def open_dialog():
        window = ai_window.AiWindow(logging.getLogger("test-ai-window"))
        assert not qt_errors, [str(error) for error in qt_errors]
        return window

    def combo(window):
        return window.findChild(ai_window.BaseModel).base_model_combobox

    def select_directory(window, kind, path):
        monkeypatch.setattr(ai_window.QFileDialog, "getExistingDirectory", lambda *args: path.as_posix())
        button = window.train_select_dir_btn if kind == "train" else window.test_select_dir_btn
        button.click()
        assert not qt_errors, [str(error) for error in qt_errors]

    return SimpleNamespace(
        prefs=prefs, root=data_root, add_model=add_model, models=models, open=open_dialog,
        combo=combo, warnings=warnings, started=started, select_directory=select_directory, module=ai_window,
    )


def sample_directory(root, name, populated=True):
    path = root / name
    (path / "OK").mkdir(parents=True)
    (path / "NG").mkdir()
    (path / "OK" / "nested").mkdir()
    if populated:
        (path / "OK" / "sample.wav").touch()
    return path


def test_onnx_selection_restores_inference_only_and_can_switch_back(dialog, monkeypatch):
    model, config = dialog.add_model("jingli")
    graph = model.rename(model.with_suffix(".onnx"))
    dialog.models["jingli"] = ("models/jingli.onnx", "models/jingli.yml")
    dialog.add_model("keras")
    monkeypatch.setattr(dialog.module, "OnnxAudioPredictor",
                        lambda *args: SimpleNamespace(summary=lambda: "ONNX Runtime"))
    window = dialog.open()
    dialog.combo(window).setCurrentText("jingli")
    assert window.base_model.current_model_paths() == (graph.as_posix(), config.as_posix())
    assert window.base_model.summary_text == "ONNX Runtime"
    assert not window.train_btn.isEnabled() and window.evaluate_btn.isEnabled()
    assert not window.base_model.predict_btn.isHidden()
    window.train_btn_clicked()
    assert not dialog.started and "ONNX" in dialog.warnings[-1]
    reopened = dialog.open()
    assert dialog.combo(reopened).currentText() == "jingli"
    assert not reopened.train_btn.isEnabled()
    dialog.combo(reopened).setCurrentText("keras")
    assert reopened.train_btn.isEnabled() and reopened.base_model.predict_btn.isHidden()


@pytest.mark.parametrize("model_pref", [None, b"", b" \t\r\n"])
def test_unconfigured_startup_keeps_model_unselected(dialog, model_pref):
    preference = dialog.prefs / "model_path.txt"
    dialog.add_model("only-model")
    if model_pref is not None:
        preference.write_bytes(model_pref)
    window = dialog.open()
    combo = dialog.combo(window)
    assert combo.currentIndex() == -1
    assert combo.placeholderText() == dialog.module.translate("请选择模型")
    assert not window.train_dir_lineedit.text()
    assert not window.evaluate_dir_lineedit.text()
    assert window.train_select_data_label.text()
    assert window.test_select_data_label.text()
    window.findChild(dialog.module.BaseModel).update_base_model_combobox()
    if model_pref is None:
        assert not preference.exists()
    else:
        assert preference.read_bytes() == model_pref
    combo.setCurrentIndex(0)
    assert combo.currentText() == "only-model"
    assert preference.read_text() == "models/only-model.keras"


@pytest.mark.parametrize("absolute_model", [False, True])
def test_restores_saved_paths_without_rewriting_preferences(dialog, absolute_model):
    model, _ = dialog.add_model("selected.v2")
    train = sample_directory(dialog.root, "historical-train")
    test = sample_directory(dialog.root.parent, "external-evaluation")
    model_preference = model.as_posix() if absolute_model else "models/selected.v2.keras"
    saved = {
        "model_path.txt": (model_preference + "\r\n").encode(),
        "train_data_path.txt": b"historical-train\r\n",
        "evaluate_data_path.txt": test.as_posix().encode(),
    }
    for filename, content in saved.items():
        (dialog.prefs / filename).write_bytes(content)

    window = dialog.open()
    assert dialog.combo(window).currentText() == "selected.v2"
    assert window.train_dir_lineedit.text() == train.as_posix()
    assert window.evaluate_dir_lineedit.text() == test.as_posix()
    selection_label = dialog.module.translate("当前选择：OK: %s, NG: %s， 总数：%s") % (1, 0, 1)
    assert window.train_select_data_label.text() == selection_label
    assert window.test_select_data_label.text() == selection_label
    window.findChild(dialog.module.BaseModel).update_base_model_combobox()
    for filename, content in saved.items():
        assert (dialog.prefs / filename).read_bytes() == content

    window.train_btn.click()
    assert dialog.started[0]["mode"] == "train"
    assert dialog.started[0]["model_path"] == model.as_posix()
    assert dialog.started[0]["train_data"] == train.as_posix()
    assert dialog.started[0]["test_data"] == test.as_posix()


def test_progress_window_failure_restores_output(dialog, monkeypatch):
    dialog.add_model("selected")
    (dialog.prefs / "model_path.txt").write_text("models/selected.keras")
    sample_directory(dialog.root, "evaluation")
    (dialog.prefs / "evaluate_data_path.txt").write_text("evaluation")
    window = dialog.open()
    original_stdout = sys.stdout

    def create_progress_window(parent):
        assert parent is window

        def run_progress_window():
            assert sys.stdout is not original_stdout
            raise RuntimeError("Could not open the progress window")

        return SimpleNamespace(show_widget=lambda: None, exec=run_progress_window)

    monkeypatch.setattr(dialog.module, "Process_Widget", create_progress_window)
    with pytest.raises(RuntimeError, match="Could not open the progress window"):
        window.evaluate_btn_clicked()
    assert sys.stdout is original_stdout
    assert window.train_btn.isEnabled()
    assert window.evaluate_btn.isEnabled()


@pytest.mark.parametrize("removed", ["model", "config", "registration"])
def test_can_replace_a_missing_historical_model(dialog, removed):
    dialog.add_model("replacement")
    model, config = dialog.add_model("removed")
    if removed == "registration":
        del dialog.models["removed"]
    else:
        {"model": model, "config": config}[removed].unlink()
    preference = dialog.prefs / "model_path.txt"
    original = b"models/removed.keras\r\n"
    preference.write_bytes(original)

    window = dialog.open()
    combo = dialog.combo(window)
    assert combo.currentIndex() == -1
    window.findChild(dialog.module.BaseModel).update_base_model_combobox()
    assert preference.read_bytes() == original
    combo.setCurrentIndex(0)
    assert combo.currentText() == "replacement"
    assert preference.read_text() == "models/replacement.keras"


@pytest.mark.parametrize("path_state", ["blank", "gone", "missing-OK", "missing-NG", "empty"])
def test_invalid_saved_directory_keeps_window_usable_and_blocks_evaluation(dialog, path_state):
    dialog.add_model("selected")
    (dialog.prefs / "model_path.txt").write_text("models/selected.keras")
    selected = dialog.root / "invalid"
    if path_state.startswith("missing"):
        label = "NG" if path_state == "missing-OK" else "OK"
        (selected / label).mkdir(parents=True)
    elif path_state == "empty":
        sample_directory(dialog.root, "invalid", populated=False)
    saved = "  \n" if path_state == "blank" else "invalid"
    (dialog.prefs / "evaluate_data_path.txt").write_text(saved)
    window = dialog.open()
    assert window.test_select_data_label.text()
    assert window.test_select_dir_btn.isEnabled()

    window.evaluate_btn.click()
    assert dialog.warnings
    assert not dialog.started


def test_invalid_reselection_preserves_directory_preference(dialog):
    valid = sample_directory(dialog.root, "valid")
    invalid = dialog.root / "missing-label"
    (invalid / "OK").mkdir(parents=True)
    preference = dialog.prefs / "train_data_path.txt"
    preference.write_bytes(b"valid\r\n")
    (dialog.prefs / "model_path.txt").touch()
    window = dialog.open()
    original_label = window.train_select_data_label.text()

    dialog.select_directory(window, "train", invalid)
    assert dialog.warnings
    assert window.train_dir_lineedit.text() == valid.as_posix()
    assert window.train_select_data_label.text() == original_label
    assert preference.read_bytes() == b"valid\r\n"

    replacement = sample_directory(dialog.root, "replacement")
    dialog.select_directory(window, "train", replacement)
    assert window.train_dir_lineedit.text() == replacement.as_posix()
    assert preference.read_text() == replacement.as_posix()


@pytest.mark.parametrize("deleted", ["config", "evaluation", "empty-training"])
def test_train_rechecks_inputs_after_dialog_opens(dialog, deleted):
    _, config = dialog.add_model("selected")
    train = sample_directory(dialog.root, "train")
    evaluation = sample_directory(dialog.root, "test")
    (dialog.prefs / "model_path.txt").write_text("models/selected.keras")
    (dialog.prefs / "train_data_path.txt").write_text(train.as_posix())
    (dialog.prefs / "evaluate_data_path.txt").write_text(evaluation.as_posix())
    window = dialog.open()
    {
        "config": config,
        "evaluation": evaluation / "OK" / "sample.wav",
        "empty-training": train / "OK" / "sample.wav",
    }[deleted].unlink()
    window.train_btn.click()
    assert dialog.warnings
    assert not dialog.started


def test_database_selection_requires_one_referenced_file(dialog, monkeypatch):
    dialog.add_model("selected")
    (dialog.prefs / "model_path.txt").write_text("models/selected.keras")
    window = dialog.open()
    for button in window.findChildren(QRadioButton):
        if button.text() == dialog.module.translate("根据音频评估"):
            button.click()
            break
    assert window.select_evaluate_audio_data_btn.isEnabled()
    window.evaluate_btn.click()
    assert not dialog.started
    assert len(dialog.warnings) == 1

    selection = {"gone.wav": [44100, "OK"], "is-a-directory": [44100, "NG"]}
    (dialog.root / "is-a-directory").mkdir()
    monkeypatch.setattr(
        dialog.module, "SelectAudioDataView",
        lambda *args: SimpleNamespace(exec=lambda: (selection, (1, 1))),
    )
    window.select_evaluate_audio_data_btn.click()
    window.evaluate_btn.click()
    assert not dialog.started
    assert len(dialog.warnings) == 2

    (dialog.root / "gone.wav").touch()
    window.evaluate_btn.click()
    assert len(dialog.started) == 1
    assert dialog.started[0]["test_data"] == selection
    assert not dialog.started[0]["test_with_dir"]


def test_malformed_path_setting_can_be_replaced(dialog, caplog):
    preference = dialog.prefs / "evaluate_data_path.txt"
    preference.write_bytes(b"two\r\npaths")
    window = dialog.open()

    assert dialog.warnings == [dialog.module.translate("无法读取路径设置，请重新选择。")]
    assert "evaluate_data_path.txt" in caplog.text
    assert not window.evaluate_dir_lineedit.text()
    assert preference.read_bytes() == b"two\r\npaths"

    replacement = sample_directory(dialog.root, "replacement")
    dialog.select_directory(window, "evaluate", replacement)
    assert window.evaluate_dir_lineedit.text() == replacement.as_posix()
    assert preference.read_text() == replacement.as_posix()


def test_directory_read_failure_shows_status_when_switching_modes(dialog, monkeypatch, caplog):
    sample_directory(dialog.root, "evaluation")
    (dialog.prefs / "evaluate_data_path.txt").write_text("evaluation")
    window = dialog.open()
    modes = {button.text(): button for button in window.findChildren(QRadioButton)}

    scandir = os.scandir

    def deny_samples(path):
        if path == dialog.root / "evaluation" / "OK":
            raise PermissionError("sample access denied")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", deny_samples)
    modes[dialog.module.translate("根据音频评估")].click()
    assert window.select_evaluate_audio_data_btn.isEnabled()
    modes[dialog.module.translate("根据路径评估")].click()
    assert window.test_select_dir_btn.isEnabled()
    assert not window.select_evaluate_audio_data_btn.isEnabled()
    assert window.test_select_data_label.text() == dialog.module.translate("无法读取数据目录，请检查权限或重新选择。")
    assert "sample access denied" in caplog.text


def test_failed_directory_commit_keeps_previous_selection(dialog, monkeypatch):
    valid = sample_directory(dialog.root, "valid")
    replacement = sample_directory(dialog.root, "replacement")
    preference = dialog.prefs / "train_data_path.txt"
    preference.write_bytes(b"valid\r\n")
    window = dialog.open()

    class CannotCommit(dialog.module.QSaveFile):
        def commit(self):
            self.cancelWriting()
            return super().commit()

    monkeypatch.setattr(dialog.module, "QSaveFile", CannotCommit)
    dialog.select_directory(window, "train", replacement)
    assert dialog.warnings == [dialog.module.translate("无法保存路径设置，请检查权限后重试。")]
    assert window.train_dir_lineedit.text() == valid.as_posix()
    assert window.train_dir == valid.as_posix()
    assert preference.read_bytes() == b"valid\r\n"


def test_model_deleted_during_load_leaves_model_unselected(dialog, monkeypatch, caplog):
    dialog.add_model("selected")
    preference = dialog.prefs / "model_path.txt"
    preference.write_bytes(b"models/selected.keras\r\n")

    def failed_load(**kwargs):
        raise FileNotFoundError("model removed during load")

    monkeypatch.setattr(dialog.module, "init_model_from_config", failed_load)
    window = dialog.open()

    assert dialog.combo(window).currentIndex() == -1
    assert not window.model_path
    assert dialog.warnings == [dialog.module.translate("无法加载模型，请重新选择。")]
    assert "selected.yml" in caplog.text
    assert preference.read_bytes() == b"models/selected.keras\r\n"


def test_restores_registered_model_name_and_reverts_failed_selection(dialog):
    dialog.models["Unrelated stale row"] = ("missing.keras", "missing.yml")
    model, _ = dialog.add_model("Display name", filename="checkpoint")
    preference = dialog.prefs / "model_path.txt"
    original = b"models/checkpoint.keras\r\n"
    preference.write_bytes(original)
    evaluation = sample_directory(dialog.root, "evaluation")
    (dialog.prefs / "evaluate_data_path.txt").write_text(evaluation.as_posix())

    window = dialog.open()
    combo = dialog.combo(window)
    assert combo.currentText() == "Display name"
    assert window.model_path == model.as_posix()
    window.findChild(dialog.module.BaseModel).update_base_model_combobox()
    assert combo.currentText() == "Display name"
    combo.setCurrentText("Unrelated stale row")
    assert combo.currentText() == "Display name"
    assert preference.read_bytes() == original

    window.evaluate_btn.click()
    assert [worker["model_path"] for worker in dialog.started] == [model.as_posix()]

    other, config = dialog.add_model("other")
    dialog.models["Display name"] = (other.as_posix(), config.as_posix())
    window.evaluate_btn.click()
    assert len(dialog.started) == 1
    assert combo.currentIndex() == -1
    assert preference.read_bytes() == original


@pytest.mark.parametrize("link_type", ["hard", "linked-directory"])
def test_restores_same_model_file_through_alias(dialog, link_type):
    model, config = dialog.add_model("selected")
    alias = dialog.root / "alias.keras"
    try:
        if link_type == "hard":
            os.link(model, alias)
        else:
            linked_dir = dialog.root / "linked-models"
            if os.name == "nt":
                from _winapi import CreateJunction

                CreateJunction(str(model.parent), str(linked_dir))
            else:
                linked_dir.symlink_to(model.parent, target_is_directory=True)
            alias = linked_dir / model.name
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"{link_type} links are unavailable: {exc}")

    dialog.models["selected"] = (alias.as_posix(), config.as_posix())
    preference = dialog.prefs / "model_path.txt"
    original = b"models/selected.keras\r\n"
    preference.write_bytes(original)
    evaluation = sample_directory(dialog.root, "evaluation")
    (dialog.prefs / "evaluate_data_path.txt").write_text(evaluation.as_posix())

    window = dialog.open()
    assert dialog.combo(window).currentText() == "selected"
    window.evaluate_btn.click()
    assert [worker["model_path"] for worker in dialog.started] == [model.as_posix()]
    assert preference.read_bytes() == original


def test_prefers_exact_saved_registration_over_hard_link(dialog):
    first_model, _ = dialog.add_model("First registration", filename="first")
    selected_model, selected_config = dialog.add_model("Selected registration", filename="selected")
    selected_model.unlink()
    try:
        os.link(first_model, selected_model)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Hard links are unavailable: {exc}")

    evaluation = sample_directory(dialog.root, "evaluation")
    (dialog.prefs / "evaluate_data_path.txt").write_text(evaluation.as_posix())
    window = dialog.open()
    dialog.combo(window).setCurrentText("Selected registration")
    assert (dialog.prefs / "model_path.txt").read_bytes() == b"models/selected.keras"

    reopened = dialog.open()
    assert dialog.combo(reopened).currentText() == "Selected registration"
    reopened.evaluate_btn.click()
    assert [worker["config_path"] for worker in dialog.started] == [selected_config.as_posix()]

    selected_config.unlink()
    reopened_without_config = dialog.open()
    assert dialog.combo(reopened_without_config).currentIndex() == -1
    assert (dialog.prefs / "model_path.txt").read_bytes() == b"models/selected.keras"


def test_explicit_linked_registration_survives_reopen(dialog):
    target_model, _ = dialog.add_model("Direct registration", filename="shared")
    _, linked_config = dialog.add_model("Linked registration", filename="linked-config")
    linked_dir = dialog.root / "linked-models"
    try:
        if os.name == "nt":
            from _winapi import CreateJunction

            CreateJunction(str(target_model.parent), str(linked_dir))
        else:
            linked_dir.symlink_to(target_model.parent, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Directory links are unavailable: {exc}")

    linked_model = linked_dir / target_model.name
    dialog.models["Linked registration"] = (linked_model.as_posix(), linked_config.as_posix())
    evaluation = sample_directory(dialog.root, "evaluation")
    (dialog.prefs / "evaluate_data_path.txt").write_text(evaluation.as_posix())
    window = dialog.open()
    dialog.combo(window).setCurrentText("Linked registration")
    assert (dialog.prefs / "model_path.txt").read_bytes() == b"linked-models/shared.keras"

    reopened = dialog.open()
    assert dialog.combo(reopened).currentText() == "Linked registration"
    reopened.evaluate_btn.click()
    assert [worker["config_path"] for worker in dialog.started] == [linked_config.as_posix()]


@pytest.mark.parametrize("damage", ["empty-stack", "truncated", "zlib", "xz"])
def test_corrupt_svc_model_leaves_model_unselected(dialog, monkeypatch, caplog, damage):
    from machine_learning.svc import SimpleSVC

    model, _ = dialog.add_model("corrupt")
    if damage == "empty-stack":
        # The pickle STOP opcode without an operand fails inside joblib's unpickler.
        model.write_bytes(b".")
    else:
        from joblib import dump
        from sklearn.svm import LinearSVC

        if damage == "truncated":
            dump(LinearSVC(), model)
            model.write_bytes(model.read_bytes()[:3])
        else:
            dump(LinearSVC(), model, compress=(damage, 3))
            damaged = bytearray(model.read_bytes())
            damaged[-1] ^= 0xff
            model.write_bytes(damaged)
    preference = dialog.prefs / "model_path.txt"
    original = b"models/corrupt.keras\r\n"
    preference.write_bytes(original)
    monkeypatch.setattr(
        dialog.module, "init_model_from_config", lambda **kwargs: SimpleSVC(SimpleSVC.DEFAULT_CONFIG),
    )

    window = dialog.open()
    assert dialog.combo(window).currentIndex() == -1
    assert dialog.warnings == [dialog.module.translate("无法加载模型，请重新选择。")]
    assert "corrupt.keras" in caplog.text
    assert preference.read_bytes() == original
