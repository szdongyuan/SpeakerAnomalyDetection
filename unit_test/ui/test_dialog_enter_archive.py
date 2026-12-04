"""Real Enter-key integration for archive and result dialogs."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QDialog, QPushButton

from base.audio_record_filter import parse_archive_audio_filter_metadata
from consts import error_code
from ui.archive_audio_analysis_dialog import ArchiveAudioAnalysisDialog
from ui.archive_audio_data_dialog import ArchiveAudioDataDialog
from ui.archive_audio_filter_dialog import ArchiveAudioFilterDialog
from ui.archive_audio_package_dialog import ArchiveAudioPackageDialog
from ui.custom_ui_widget.audio_data_manage_dialog import AudioDataManageDialog
from unit_test.base.test_audio_record_filter import audio_row
from unit_test.base.test_current_audio_record_filter import current_recording_path


@pytest.fixture(params=[(Qt.Key_Return, Qt.NoModifier), (Qt.Key_Enter, Qt.KeypadModifier)],
                ids=["return", "keypad"])
def enter(request):
    return request.param


@pytest.fixture
def dialogs(ui_qapp):
    opened = []

    def show(dialog):
        if dialog not in opened:
            opened.append(dialog)
        dialog.show()
        dialog.activateWindow()
        ui_qapp.processEvents()
        return dialog

    yield show
    for dialog in reversed(opened):
        dialog.close()
        dialog.deleteLater()
    ui_qapp.processEvents()


def press(widget, enter, app):
    widget.setFocus()
    app.processEvents()
    focused = widget.window().focusWidget()
    assert focused is widget or (widget.focusProxy() is not None and focused is widget.focusProxy())
    QTest.keyClick(widget, *enter)
    app.processEvents()


def clicks(dialog):
    recorded = []
    for button in dialog.findChildren(QPushButton):
        button.clicked.connect(lambda checked=False, button=button: recorded.append(button))
    return recorded


def test_archive_filter_protects_inputs_then_applies_without_reset(dialogs, enter, ui_qapp):
    rows = [audio_row("one", current_recording_path())]
    metadata = {r[0]: parse_archive_audio_filter_metadata(r[1]) for r in rows}
    dialog = dialogs(ArchiveAudioFilterDialog(rows, metadata))
    recorded = clicks(dialog)
    dialog.date_filter_combobox.setEditText("2026-09-13")
    for widget in (dialog.combos["select_station"], dialog.date_filter_combobox.lineEdit()):
        press(widget, enter, ui_qapp)
        assert recorded == []
    press(dialog.reset_button, enter, ui_qapp)
    assert recorded == [dialog.apply_button]
    assert dialog.filter_config["select_record_date"] == "2026-09-13"
    assert dialog.result() == QDialog.Accepted


@pytest.mark.parametrize("selected", [False, True])
def test_package_enter_continues_only_with_selected_content(dialogs, enter, ui_qapp, selected):
    dialog = dialogs(ArchiveAudioPackageDialog(dict.fromkeys(("wav", "raw_csv", "images", "analysis_csv"), 1), 1))
    dialog.checkboxes["wav"].setChecked(selected)
    recorded = clicks(dialog)
    press(dialog.cancel_button, enter, ui_qapp)
    assert recorded == ([dialog.continue_button] if selected else [])
    assert dialog.result() == (QDialog.Accepted if selected else QDialog.Rejected)
    assert dialog.isVisible() is not selected


@pytest.fixture
def audio_services(monkeypatch, tmp_path):
    database = SimpleNamespace(db_path=tmp_path / "recordings.db",
                               get_record_audio_data=lambda: (error_code.OK, []),
                               query_stimulus_name_and_id=lambda: (error_code.OK, {}))
    monkeypatch.setattr("ui.custom_ui_widget.audio_data_manage_dialog.RecordingManager", lambda: database)
    playback = SimpleNamespace(is_audio_playing=lambda: False, stop_audio_playback=Mock())
    monkeypatch.setattr("ui.archive_audio_data_dialog.PlaybackController", lambda: playback)


def test_archive_management_enter_never_clicks_buttons(dialogs, audio_services, monkeypatch, enter, ui_qapp):
    actions = []
    for method in ("on_click_filter_btn", "show_all_wave", "on_clicked_order_btn", "on_clicked_package_btn", "on_clicked_delete_btn"):
        monkeypatch.setattr(ArchiveAudioDataDialog, method,
                            lambda self, checked=False, method=method: actions.append(method))
    dialog = dialogs(ArchiveAudioDataDialog(Mock()))
    recorded = clicks(dialog)
    buttons = dialog.findChildren(QPushButton)
    assert len(buttons) == 5
    for button in buttons:
        press(button, enter, ui_qapp)
    press(dialog.data_view, enter, ui_qapp)
    assert recorded == []
    assert actions == []
    QTest.mouseClick(dialog.order_btn, Qt.LeftButton)
    assert actions == ["on_clicked_order_btn"]


def test_audio_base_keeps_native_enter(dialogs, audio_services, monkeypatch, enter, ui_qapp):
    actions = []
    monkeypatch.setattr(AudioDataManageDialog, "on_click_filter_btn", lambda self: actions.append("filter"))
    archive = dialogs(ArchiveAudioDataDialog(Mock()))
    dialog = dialogs(AudioDataManageDialog(Mock()))
    assert not hasattr(dialog, "_enter_policy")
    button = dialog.top_layout.itemAt(dialog.top_layout.count() - 1).widget()
    press(button, enter, ui_qapp)
    assert actions == ["filter"]
    assert archive.isVisible()


def test_archive_result_enter_never_clicks_viewer_buttons(dialogs, monkeypatch, tmp_path, enter, ui_qapp):
    # No disk discovery or OS folder opening; retain real controls and key dispatch.
    monkeypatch.setattr(ArchiveAudioAnalysisDialog, "_discover", lambda self: None)
    monkeypatch.setattr(ArchiveAudioAnalysisDialog, "_open_folder", lambda self: None)
    dialog = dialogs(ArchiveAudioAnalysisDialog(tmp_path / "unused.wav"))
    recorded = clicks(dialog)
    for button in dialog.findChildren(QPushButton):
        button.show()
        button.setEnabled(True)
        press(button, enter, ui_qapp)
    assert recorded == []
    assert dialog.isVisible()
