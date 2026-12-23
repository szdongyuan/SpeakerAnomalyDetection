import json
import os
import sqlite3
from contextlib import closing
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMessageBox

from base.recording_management import RecordingManager
from base.raw_audio_csv_tasks import CsvTaskLedger
from base.workbench_recording_relocation import relocation_journal
from consts import error_code
from ui.archive_audio_data_dialog import ArchiveAudioDataDialog
from unit_test.base.test_audio_analysis_result_source import recording
from unit_test.ui.archive_audio_filter_fakes import use_legacy_filter_metadata
from unit_test.ui.test_archive_audio_analysis_dialog import wait_until, close_view


@pytest.mark.parametrize("recovery_error", [False, True])
def test_audio_manager_loads_once_after_recovery(ui_qapp, monkeypatch, tmp_path, recovery_error):
    use_legacy_filter_metadata(monkeypatch)
    calls = []
    row = ("id", str(tmp_path / "A.wav"), "m", 44100, "2026-11-30", "NG", None, None)

    def recover(*args, **kwargs):
        calls.append("recover")
        if recovery_error:
            raise OSError("unavailable")

    def trace(cls, name, method):
        def tracked(*args, **kwargs):
            calls.append(name)
            return method(*args, **kwargs)
        monkeypatch.setattr(cls, name, tracked)

    warning = Mock()
    monkeypatch.setattr(QMessageBox, "warning", warning)
    monkeypatch.setattr("ui.archive_audio_data_dialog.recover_manual_audio_labels", recover)
    trace(RecordingManager, "get_record_audio_data", lambda self: (error_code.OK, [row]))
    trace(RecordingManager, "query_stimulus_name_and_id", lambda self: (error_code.OK, {}))
    for name in ("load_audio_data_to_model", "_rebuild_play_buttons"):
        trace(ArchiveAudioDataDialog, name, getattr(ArchiveAudioDataDialog, name))
    dialog = ArchiveAudioDataDialog(Mock())
    try:
        assert calls == ["recover", "get_record_audio_data", "query_stimulus_name_and_id",
                         "load_audio_data_to_model", "_rebuild_play_buttons"]
        assert warning.call_count == int(recovery_error)
        assert dialog.model().item(0, 7).text() == "播放"
        assert dialog.model().item(0, 8).text() == "查看"
    finally:
        dialog.close()


@pytest.mark.parametrize("queued", [False, True])
def test_open_csv_view_holds_wav_until_loader_closes(ui_qapp, tmp_path, monkeypatch, queued):
    use_legacy_filter_metadata(monkeypatch)
    wav = tmp_path / "product" / "audio" / "not_labeled" / "A.wav"
    wav.parent.mkdir(parents=True)
    database = tmp_path / "audio.db"
    journal = relocation_journal(wav.parents[1], "id" if queued else "other-id")
    journal.touch()
    if queued:
        wav.touch()
        with closing(sqlite3.connect(database)) as conn, conn:
            conn.execute("CREATE TABLE audio_data_table(audio_data_id TEXT, file_path TEXT, labels TEXT)")
            conn.execute("INSERT INTO audio_data_table VALUES('id', ?, 'not_labeled')", (str(wav),))
    rows = [("id", str(wav), "m", 44100, "2026-11-30", "not_labeled", None, None)]
    monkeypatch.setattr(RecordingManager, "get_record_audio_data", lambda self: (error_code.OK, rows))
    monkeypatch.setattr(RecordingManager, "query_stimulus_name_and_id", lambda self: (error_code.OK, {}))
    ledger = CsvTaskLedger()
    notice = Mock()
    monkeypatch.setattr(QMessageBox, "information", notice)
    window = ArchiveAudioDataDialog(Mock(), raw_audio_csv_service=ledger, is_relocating=lambda record_id: queued,
                                    waveform_colors={2: '#224488'})
    window.recording_manager.db_path = str(database)
    try:
        if queued:
            # A corrupt journal must block access. A verified residual after rollback may be opened.
            window._show_saved_analysis(window.model().index(0, window._analysis_btn_col))
            assert window._analysis_dialog is None
            notice.assert_called_once()
            notice.reset_mock()
            stat = wav.stat()
            journal.write_text(json.dumps({
                "wav": [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns],
                "verdict": "OK", "csv": None,
            }), encoding="utf-8")
        window._show_saved_analysis(window.model().index(0, window._analysis_btn_col))
        dialog = window._analysis_dialog
        assert dialog is not None
        assert dialog.plot_view._waveform_colors == {2: '#224488'}
        notice.assert_not_called()
        assert ledger.try_acquire_mutation((str(wav),)) is None
        close_view(dialog)
        permit = ledger.try_acquire_mutation((str(wav),))
        assert permit is not None
        ledger.release_mutation(permit)
    finally:
        window.close()


@pytest.mark.parametrize("restarted", [False, True])
def test_moved_wav_blocks_reads_before_file_permit(ui_qapp, tmp_path, monkeypatch, restarted):
    use_legacy_filter_metadata(monkeypatch)
    old = tmp_path / "product" / "audio" / "not_labeled" / "A.wav"
    pending = {"B"} if restarted else {"A"}
    if restarted:
        old.parent.mkdir(parents=True)
        relocation_journal(old.parents[1], "A").touch()
    other = old.with_name("B.wav")
    rows = [(key, str(path), "m", 44100, "2026-12-01", "NG", None, None)
            for key, path in (("B", other), ("A", old))]
    monkeypatch.setattr(RecordingManager, "get_record_audio_data", lambda self: (error_code.OK, rows))
    monkeypatch.setattr(RecordingManager, "query_stimulus_name_and_id", lambda self: (error_code.OK, {}))
    notice = Mock()
    monkeypatch.setattr(QMessageBox, "information", notice)
    ownership = Mock(wraps=CsvTaskLedger())
    window = ArchiveAudioDataDialog(Mock(), raw_audio_csv_service=ownership, is_relocating=pending.__contains__)
    try:
        window.is_filter_flag = True
        window.filter_audio_data = [rows[1]]
        window.load_audio_data_to_view()
        notice.assert_not_called()
        start = Mock()
        monkeypatch.setattr(window.playback_controller, "start_audio_playback", start)
        window._on_play_button_clicked(0)
        window._show_saved_analysis(window.model().index(0, window._analysis_btn_col))
        assert [call.args[-1] for call in notice.call_args_list] == ["这条录音的文件位置尚未更新，请稍后重试。"] * 2
        start.assert_not_called()
        assert window._analysis_dialog is None
        ownership.try_acquire_mutation.assert_not_called()
    finally:
        window.close()


def test_current_row_after_filter_order_and_all_display(tmp_path, monkeypatch):
    use_legacy_filter_metadata(monkeypatch)
    app = QApplication.instance() or QApplication([])
    first, _, _ = recording(tmp_path)
    second, _, _ = recording(tmp_path, project="项目乙")
    rows = [(i, str(wav), "型号一", 44100, "2026-09-15", "OK", f"ABC/{i}/XY", None)
            for i, wav in enumerate((first, second))]
    monkeypatch.setattr(RecordingManager, "get_record_audio_data", lambda self: (error_code.OK, rows))
    monkeypatch.setattr(RecordingManager, "query_stimulus_name_and_id", lambda self: (error_code.OK, {}))
    window = ArchiveAudioDataDialog(Mock())
    window.show()
    try:
        window.is_filter_flag = True
        window.filter_audio_data = [rows[1]]
        window.load_audio_data_to_view()
        window.set_all_checkboxes_checked([0], True)
        before = dict(window.select_wave_data)
        index = window.model().index(0, window._analysis_btn_col)
        assert index.data(Qt.UserRole) == (1, str(second))
        assert window.model().index(0, 3).data() == "ABC/1/XY"
        window.data_view.scrollTo(index)
        app.processEvents()
        QTest.mouseClick(window.data_view.viewport(), Qt.LeftButton,
                         pos=window.data_view.visualRect(index).center())
        dialog = window._analysis_dialog
        assert dialog.wav_path == str(second)
        assert window.select_wave_data == before
        wait_until(lambda: dialog.results is not None and dialog.loader._thread is None)
        close_view(dialog)
        assert window._analysis_dialog is None
        window.show_all_wave()
        window.on_clicked_order_btn()
        displayed = [window.model().index(row, window._analysis_btn_col).data(Qt.UserRole)[1]
                     for row in range(window.model().rowCount())]
        assert displayed == [str(second), str(first)]
        assert window.model().index(0, window._play_btn_col).data() == "播放"
        assert window.model().index(0, 3).data() == "ABC/1/XY"

        playback = Mock()
        playback.is_audio_playing.return_value = False

        def start_playback(path):
            playback.is_audio_playing.return_value = True
            playback.get_current_playing_file.return_value = path
            return error_code.OK, "playing"

        def stop_playback():
            playback.is_audio_playing.return_value = False

        playback.start_audio_playback.side_effect = start_playback
        playback.stop_audio_playback.side_effect = stop_playback
        window.playback_controller = playback
        window._play_col_debounce_ms = 0
        monkeypatch.setattr(window, "_get_audio_total_seconds", lambda _path: 1.0)
        play_index = window.model().index(0, window._play_btn_col)
        window.data_view.scrollTo(play_index)
        app.processEvents()
        QTest.mouseClick(window.data_view.viewport(), Qt.LeftButton,
                         pos=window.data_view.visualRect(play_index).center())
        playback.start_audio_playback.assert_called_once_with(str(second))
        assert play_index.data() == "停止"
        QTest.mouseClick(window.data_view.viewport(), Qt.LeftButton,
                         pos=window.data_view.visualRect(play_index).center())
        playback.stop_audio_playback.assert_called_once()
        assert play_index.data() == "播放"
    finally:
        window.close()
        app.processEvents()
