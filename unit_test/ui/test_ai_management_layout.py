import logging
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QScrollArea, QTextEdit


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_onnx_registration_locks_dimensions_and_uses_matching_yaml(app, tmp_path, monkeypatch):
    from ui.model_manager_widget import SetModelConfig

    monkeypatch.setattr(SetModelConfig, "get_yaml_files", lambda self: pytest.fail("Keras config requested"))
    form = SetModelConfig([], model_name="JL", onnx_config_path=str(tmp_path / "JL.yaml"))
    assert all(field.isReadOnly() for field in form.dimension_fields)
    assert [field.text() for field in form.dimension_fields] == ["176400", "1", "2"]
    form.on_close()
    assert form.clicked_ok_close


def test_onnx_batch_export_preserves_errors_and_probabilities(app, tmp_path, monkeypatch):
    import csv
    from ui import onnx_results as results

    files = [str(tmp_path / name) for name in ("OK,样本.wav", "NG.wav", "broken.wav")]
    target = tmp_path / "scores.csv"
    monkeypatch.setattr(results.QFileDialog, "getSaveFileName", lambda *args: (str(target), ""))
    window = results.OnnxResultsDialog("JL", ("model.onnx", "model.yaml"), files)
    window.add_result(files[0], "OK", 0.91, "")
    window.add_result(files[1], "NG", 0.25, "")
    window.add_result(files[2], "", None, "invalid audio")
    window.finished_inference()
    assert not window.table.isColumnHidden(4)
    assert window.results.rowCount() == 3
    window.export_btn.click()
    with target.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[1] == ["JL", files[0], "OK", "91.00%", "9.00%", ""]
    assert rows[2] == ["JL", files[1], "NG", "25.00%", "75.00%", ""]
    assert rows[3][3:] == ["", "", "invalid audio"]
    window.close()


@pytest.mark.parametrize("new", [True, False])
def test_model_form_keeps_actions_visible_and_validates_config(app, tmp_path, monkeypatch, new):
    from ui import model_manager_widget as models
    from ui.industrial_theme import DialogTitleBar

    config_path = str(tmp_path / "demo.yml")
    monkeypatch.setattr(models, "DEFAULT_DIR", str(tmp_path))
    monkeypatch.setattr(models.SetModelConfig, "get_yaml_files", lambda self: [("demo", config_path)])
    window = models.SetModelConfig([], model_name="demo", is_new_model=new)
    try:
        window.resize(620, 338)
        window.show()
        app.processEvents()
        assert isinstance(window.layout().menuBar(), DialogTitleBar)
        scroll = window.findChild(QScrollArea)
        assert scroll.verticalScrollBar().maximum() > 0
        confirm = next(b for b in window.findChildren(models.PushButton) if b.property("primary"))
        assert confirm.isVisibleTo(window) and not scroll.isAncestorOf(confirm)
        assert window.rect().contains(confirm.mapTo(window, confirm.rect().bottomRight()))
        left, right, output = window.dimension_fields
        for field, value in zip((left, right, output), ("48000", "2", "3")):
            field.setText(value)
            field.editingFinished.emit()
        if new:
            window.yml_path_edit.setText(config_path)
            window.model_name_edit.editingFinished.emit()
            assert window.yml_path_edit.isReadOnly()
            assert window.save_path_edit.text().endswith("demo.keras")
        confirm.click()
        assert window.clicked_ok_close
        assert (window.input_dim_left, window.input_dim_right, window.config["output_dim"]) == ("48000", "2", "3")
        assert window.config["yml_config_path" if new else "config_path_full"] == config_path
    finally:
        window.close()


def test_model_table_selection_and_audio_picker_use_editor_frame(app, monkeypatch):
    from ui.ai_select_audio_data import SelectAudioDataView
    from ui.custom_ui_widget.audio_data_manage_dialog import FilterAudioDialog
    from ui.industrial_theme import DialogTitleBar
    from ui.model_manager_widget import ModelInfoList

    monkeypatch.setattr(ModelInfoList, "load_model_info_from_db", lambda self: None)
    monkeypatch.setattr(SelectAudioDataView, "load_all_audio_data", lambda self: None)
    logger = logging.getLogger(__name__)
    models = ModelInfoList(logger)
    picker = SelectAudioDataView(logger, {})
    filters = FilterAudioDialog(set(), set(), {})
    try:
        for window in (models, picker, filters):
            assert isinstance(window.layout().menuBar(), DialogTitleBar)
        for window in (models, picker):
            assert window.data_view.alternatingRowColors()
            assert window.horizontalHeader().stretchLastSection()
        for name in ("first", "second"):
            models.add_row_data([None, name, "48000 x 1", 1, 0.95, ""])
        models.model().item(0, 0).setCheckState(Qt.Checked)
        models.model().item(1, 0).setCheckState(Qt.Checked)
        assert models.select_model_row == 1
        assert models.model().item(0, 0).checkState() == Qt.Unchecked
        filters.hide_select_not_label_check_box(True)
        assert not filters.select_not_label_check_box.isChecked()
    finally:
        for window in (models, picker, filters):
            window.close()


def test_model_structure_and_training_output_remain_read_only(app):
    from ui.ai_window import AiBrainModelStructure, Process_Widget
    from ui.industrial_theme import DialogTitleBar

    for window in (AiBrainModelStructure(model_structure="demo"), Process_Widget()):
        try:
            assert isinstance(window.layout().menuBar(), DialogTitleBar)
            editor = window.findChild(QTextEdit)
            assert editor.isReadOnly()
            assert editor.lineWrapMode() == QTextEdit.NoWrap
        finally:
            window.close()
