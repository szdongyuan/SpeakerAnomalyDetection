import os
import threading
import time
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf
from PyQt5.QtCore import QPoint, QPointF, QTimer, Qt
from PyQt5.QtGui import QColor, QImage, QWheelEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QLabel, QWidget

from ui.archive_audio_analysis_dialog import ArchiveAudioAnalysisDialog
from base.audio_analysis_result_source import SavedScalar
from base.wav_calibration_metadata import append_owned_recording_calibration_metadata_result
from unit_test.base.vkinging_fakes import wav_metadata
from ui import audio_analysis_result_loader as loading
from unit_test.base.test_audio_analysis_result_source import recording, write_csv
from unit_test.ui.test_language_switching import language


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def wait_until(predicate):
    deadline = time.monotonic() + 5
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert predicate(), "viewer did not reach the expected state"


def save_image(path, color, width=800, height=400):
    image = QImage(width, height, QImage.Format_RGB32)
    image.fill(QColor(color))
    assert image.save(str(path))


def close_view(dialog):
    released = []
    dialog.loader.released.connect(lambda: released.append(True))
    dialog.close()
    wait_until(lambda: bool(released))


def table_text(dialog):
    table = dialog.scalar_table
    return "\n".join(table.item(row, column).text()
                     for row in range(table.rowCount())
                     for column in range(table.columnCount()))


@pytest.fixture
def view(qapp, tmp_path):
    wav, images, data = recording(tmp_path)
    save_image(images / "声压级_CH1.png", "red")
    save_image(images / "声压级_CH1.jpg", "blue")
    save_image(images / "声压级_CH2.png", "green")
    write_csv(data / "声压级_总体声压级.csv", [
        ["通道", "总体声压级dB(Z)", "result"],
        ["时间0~1s_CH1", "64.200", "OK"],
        ["时间1~2s_CH1", "66.0", "NG"],
        ["CH3", "70.1", "NG"],
    ])
    (images / "频谱_CH1.png").write_bytes(b"invalid image")
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    dialog.show()
    wait_until(lambda: dialog.loader._thread is None and dialog.results is not None)
    yield dialog, images
    close_view(dialog)


@pytest.mark.parametrize("verdict,score,condition,display,limit", [
    ("NG", "0.4123456789", "OK 概率 ≥ 0.5", "41.23%", "OK 概率 ≥ 50.00%"),
    ("OK", "0.507541239", "OK 概率 ≥ 0.5", "50.75%", "OK 概率 ≥ 50.00%"),
    ("NG", "0.4999997615814209", "OK 概率 ≥ 0.5", "<50.00%", "OK 概率 ≥ 50.00%"),
    ("NG", "0.5000002384185791", "决策分数 ≤ 0.5", ">0.50", "决策分数 ≤ 0.5"),
    ("OK", "0.5", "OK 概率 ≥ 0.5", "50.00%", "OK 概率 ≥ 50.00%"),
    ("OK", "0.699999988079071", "OK 概率 ≥ 0.7", "70.00%", "OK 概率 ≥ 70.00%"),
    ("NG", "0.800000011920929", "OK 概率 > 0.8", "80.00%", "OK 概率 > 80.00%"),
    ("OK", "0.8", "OK 得票率 ≥ 0.75001", "80.00%", "OK 得票率 ≥ 75.001%"),
    ("NG", "1000001.0", "OK 票数 ≥ 1000002（共 2000000 票）", "1000001", "OK 票数 ≥ 1000002（共 2000000 票）"),
    ("未判定：缺少标定信息", "", "", "—", "—"),
])
def test_ai_summary_shows_one_row_and_no_diagnostic_list(qapp, tmp_path, verdict, score, condition, display, limit):
    wav, _, data = recording(tmp_path)
    header = ["通道", "判定结果", "模型名称", "分数", "通过条件"]
    write_csv(data / "AI_分析_1_AI判定汇总.csv", [header, ["CH1", verdict, "电机模型", score, condition]])
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        wait_until(lambda: dialog.ai_table.isVisible())
        table = dialog.ai_table
        assert table.rowCount() == 2 and table.columnCount() == 5
        assert [table.item(0, i).text() for i in range(5)] == header
        assert [table.item(1, i).text() for i in range(5)] == [
            "CH1", verdict if score else "未判定", "电机模型", display, limit,
        ]
        assert not dialog.scalar_area.isVisible()
        assert dialog.ai_error.text() == ("" if score else "缺少标定信息")
    finally:
        close_view(dialog)


def test_mixed_wav_loads_once_on_demand_and_keeps_saved_rms(qapp, tmp_path, monkeypatch):
    wav, _, data = recording(tmp_path)
    wav.parent.mkdir(parents=True)
    metadata = wav_metadata(("calibrated", "none", "none"), physical_channels=(5, 0, 2))
    metadata["recorded_channels"][1].update(
        signal_type="acceleration", sensitivity=dict(value=100., source="nominal", unit="mV/(m/s²)"))
    samples = np.tile([[.125, .25, .5], [-.125, -.25, -.5]], (512, 1))
    sf.write(wav, samples, 44100, subtype="PCM_24")
    assert append_owned_recording_calibration_metadata_result(wav, metadata).appended
    for i in (1, 2):
        write_csv(data / f"RMS_{i}_振动RMS汇总.csv", [
            ["通道", "分析起始时间(s)", "分析结束时间(s)", "振动 RMS m/s²", "下限m/s²", "上限m/s²", "判定结果"],
            ["CH2", 0, .01 * i, .125 * i, "", .2, "NG" if i == 2 else "OK"],
        ])
    entered, release = threading.Event(), threading.Event()
    original = sf.read

    def delayed_read(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(*args, **kwargs)

    read = Mock(side_effect=delayed_read)
    monkeypatch.setattr(sf, "read", read)
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        wait_until(lambda: dialog.results is not None)
        assert [dialog.item_combo.itemText(i) for i in range(2)] == ["麦克风时域波形", "振动时域波形"]
        assert dialog.item_combo.count() == 2 and dialog.item_combo.currentIndex() == -1
        read.assert_not_called()
        dialog.item_combo.setCurrentIndex(0)
        wait_until(entered.is_set)
        dialog.item_combo.setCurrentIndex(1)
        dialog.item_combo.setCurrentIndex(0)
        release.set()
        wait_until(lambda: dialog.plot_view.isVisible())
        assert read.call_count == 1
        assert [dialog.channel_combo.itemText(i) for i in range(2)] == ["CH1", "CH3"]
        mic, = dialog.plot_view.result.curves
        assert mic.y_unit == "Pa"
        assert not dialog.limits_check.isVisible()
        np.testing.assert_allclose(mic.y, samples[:, 0] * 100)
        dialog.channel_combo.setCurrentIndex(1)
        wait_until(lambda: dialog.loader._thread is None)
        assert dialog.plot_view.result.curves[0].y_unit == "FS"
        dialog.item_combo.setCurrentIndex(1)
        wait_until(lambda: dialog.scalar_table.isVisible())
        curve, = dialog.plot_view.result.curves
        assert curve.y_unit == "m/s²" and dialog.channel_combo.currentText() == "CH2"
        np.testing.assert_allclose(curve.y, samples[:, 1] * 100)
        text = table_text(dialog)
        assert all(v in text for v in ("RMS_1", "RMS_2", "0.125", "0.25", "0.2", "NG", "OK"))
        assert not dialog.plot_view.limit_items
        assert not dialog.limits_check.isVisible()
        assert read.call_count == 1
        dialog.item_combo.setCurrentIndex(0)
        wait_until(lambda: dialog.loader._thread is None)
        assert not dialog.scalar_table.isVisible() and not dialog.scalars
        assert read.call_count == 1
        wav.unlink()
        dialog.item_combo.setCurrentIndex(1)
        wait_until(lambda: dialog.loader._thread is None)
        assert "0.125" in table_text(dialog) and not dialog.plot_view.isVisible()
    finally:
        release.set()
        close_view(dialog)


def test_saved_vibration_rms_pairs_summary_window_with_full_waveform(qapp, tmp_path):
    wav, _, data = recording(tmp_path)
    write_csv(data / "RMS_振动RMS汇总.csv", [
        ["通道", "分析起始时间(s)", "分析结束时间(s)", "振动 RMS m/s²", "下限m/s²", "上限m/s²", "判定结果"],
        ["CH2", 0.1, 0.8, 0.0000123456, "", "", "未启用"],
        ["CH3", 0.1, 0.8, 2.1, "", 2, "NG"],
    ])
    write_csv(data / "振动_振动波形.csv", [
        ["时间 (s)", "CH2_振动加速度 m/s²", "CH3_振动加速度 m/s²"], [0, 1, 2], [1, 2, -2],
    ])
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        wait_until(lambda: dialog.item_combo.count() == 2)
        dialog.item_combo.setCurrentIndex(dialog.item_combo.findText("RMS"))
        wait_until(lambda: dialog.scalar_table.isVisible() and dialog.plot_view.isVisible())
        assert dialog.source_label.text() == "振动时域波形 · 整条录音"
        assert dialog.source_label.isVisible()
        text = table_text(dialog)
        assert "RMS 分析时段" in text and "0.1–0.8 s" in text
        assert "振动 RMS" in text and "1.235e-05" in text and "m/s²" in text
        assert "未启用" in text and "上限" not in text
        dialog.channel_combo.setCurrentIndex(1)
        wait_until(lambda: dialog.scalar_table.isVisible() and "NG" in table_text(dialog))
        assert "上限" in table_text(dialog) and "未启用" not in table_text(dialog)
        assert dialog.plot_view.result.curves[0].channel_id == "CH3"
    finally:
        close_view(dialog)


def test_default_channels_segments_scalars_only_and_zoom(view):
    dialog, _ = view
    assert dialog.item_combo.currentText() == "声压级"
    assert dialog.channel_combo.count() == 3
    assert "时间范围" in table_text(dialog)
    assert "0~1s" in table_text(dialog)
    assert "64.20" in table_text(dialog)
    assert "66.00" in table_text(dialog)
    assert table_text(dialog).count("dB(Z)") == 1
    assert dialog.next_button.isVisible()
    dialog.next_button.click()
    wait_until(lambda: dialog.loader._thread is None)
    assert dialog.image_counter.text() == "2/2"
    assert dialog.stack.currentWidget() is dialog.image_view
    dialog.original_button.click()
    assert dialog.image_view.transform().m11() == 1
    dialog.fit_button.click()
    assert dialog.image_view.fitting
    before = dialog.image_view.transform().m11()
    center = dialog.image_view.viewport().rect().center()
    event = QWheelEvent(QPointF(center), QPointF(center), QPoint(), QPoint(0, 120),
                        Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(dialog.image_view.viewport(), event)
    assert dialog.image_view.transform().m11() > before
    assert not dialog.image_view.fitting
    dialog.channel_combo.setCurrentIndex(2)
    wait_until(lambda: dialog.loader._thread is None)
    assert "70.10" in table_text(dialog)
    assert dialog.status_label.text() == "未保存曲线"
    assert not dialog.image_view.scene().items()
    assert not dialog.fit_button.isEnabled()


def test_broken_image_and_channel_fallback_preserve_readable_results(view):
    dialog, _ = view
    dialog.channel_combo.setCurrentIndex(2)
    dialog.item_combo.setCurrentIndex(1)
    wait_until(lambda: dialog.loader._thread is None)
    assert dialog.channel_combo.currentData() == "CH1"
    assert "图片读取失败" in dialog.status_label.text()
    assert dialog.folder_button.isEnabled()
    dialog.item_combo.setCurrentIndex(0)
    wait_until(lambda: dialog.loader._thread is None)
    assert dialog.stack.currentWidget() is dialog.image_view
    assert "64.20" in table_text(dialog)


def test_late_image_does_not_replace_new_channel_and_gui_keeps_running(view, monkeypatch):
    dialog, _ = view
    original = loading.load_result
    entered, release = threading.Event(), threading.Event()
    thread_ids, delivered = [], []
    def delayed(kind, payload, cancel_requested):
        thread_ids.append(threading.get_ident())
        if kind == "image" and "CH2" in payload:
            entered.set()
            assert release.wait(5)
        return original(kind, payload, cancel_requested)
    monkeypatch.setattr(loading, "load_result", delayed)
    dialog.loader.completed.connect(lambda seq, kind, result, error: delivered.append((kind, threading.get_ident())))
    ticks = []
    timer = QTimer()
    timer.setInterval(10)
    timer.timeout.connect(lambda: ticks.append(True))
    timer.start()
    try:
        dialog.channel_combo.setCurrentIndex(1)
        wait_until(entered.is_set)
        wait_until(lambda: len(ticks) >= 3)
        dialog.channel_combo.setCurrentIndex(0)
        dialog.channel_combo.setCurrentIndex(2)
        assert dialog.status_label.text() == "正在加载…"
        assert not dialog.scalar_table.isVisible()  # Never show the previous channel under a new name.
    finally:
        release.set()
        wait_until(lambda: dialog.loader._thread is None)
        timer.stop()
    assert thread_ids and all(i != threading.get_ident() for i in thread_ids)
    assert delivered and all(kind == "selection" for kind, _ in delivered)
    assert all(thread == threading.get_ident() for _, thread in delivered)
    assert dialog.status_label.text() == "未保存曲线"
    assert "70.10" in table_text(dialog)


def test_close_during_discovery_is_nonblocking_and_releases_worker(qapp, tmp_path, monkeypatch):
    wav, _, _ = recording(tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = loading.load_result
    def delayed(kind, payload, cancel_requested):
        entered.set()
        assert release.wait(5)
        return original(kind, payload, cancel_requested)
    monkeypatch.setattr(loading, "load_result", delayed)
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    loader = dialog.loader
    released, deliveries = [], []
    loader.released.connect(lambda: released.append(True))
    loader.completed.connect(lambda *args: deliveries.append(args))
    dialog.setAttribute(Qt.WA_DeleteOnClose)
    dialog.show()
    wait_until(entered.is_set)
    try:
        started = time.monotonic()
        dialog.close()
        assert time.monotonic() - started < 0.2
        QTest.qWait(20)
        assert loader._thread.isRunning()
    finally:
        release.set()
        wait_until(lambda: bool(released))
    assert not deliveries


def test_empty_and_unknown_path_states(qapp, tmp_path):
    wav, _, _ = recording(tmp_path)
    for path, expected in ((wav, "暂无已保存"), (tmp_path / "unknown.wav", "无法定位")):
        dialog = ArchiveAudioAnalysisDialog(str(path))
        dialog.show()
        try:
            wait_until(lambda: dialog.loader._thread is None and dialog.results is not None)
            assert expected in dialog.status_label.text()
            assert not dialog.issue_label.isVisible()
            assert not dialog.item_combo.isEnabled()
            assert not dialog.channel_combo.isEnabled()
        finally:
            close_view(dialog)


def test_folder_open_uses_local_url(view, monkeypatch):
    dialog, images = view
    opened = Mock(return_value=True)
    monkeypatch.setattr("ui.archive_audio_analysis_dialog.QDesktopServices.openUrl", opened)
    dialog.folder_button.click()
    assert opened.call_count == 1
    assert opened.call_args.args[0].toLocalFile() == str(images).replace("\\", "/")
    dialog.channel_combo.setCurrentIndex(2)
    dialog.folder_button.click()
    assert opened.call_count == 2
    expected = dict(dialog.results.directories)["分析数据"]
    assert opened.call_args.args[0].toLocalFile() == expected.replace("\\", "/")


def test_segment_summary_preserves_values_judgements_and_single_table(view):
    dialog, _ = view
    values = tuple(SavedScalar("CH1", "", label, "总体声压级", number, "dB(Z)", result)
                   for label, number, result in (
                       ("输出负载0A", "48.844", "OK"),
                       ("输出负载0.15A", "48.461", "NG"),
                       ("输出负载0.3A", "49.140", ""),
                   ))
    dialog._show_scalars(values)
    text = table_text(dialog)
    assert text.count("总体声压级") == 1
    assert text.count("输出负载") == 1
    assert text.count("dB(Z)") == 1
    for expected in ("0 A", "0.15 A", "0.3 A", "48.84", "48.46", "49.14", "OK", "NG", "—"):
        assert expected in text
    table = dialog.scalar_table
    assert table.rowCount() == 3
    assert table.columnCount() == 4
    assert table.isVisible() and not dialog.scalar_area.isVisible()
    QApplication.processEvents()
    widths = [table.columnWidth(column) for column in range(1, 4)]
    assert max(widths) - min(widths) <= 1
    assert sum(table.columnWidth(column) for column in range(4)) == table.viewport().width()
    assert not table.horizontalScrollBar().maximum()
    assert table.item(2, 1).foreground().color() != table.item(2, 2).foreground().color()
    assert table.item(0, 1).background().color() == QColor("#e8eff8")
    assert table.editTriggers() == table.NoEditTriggers
    dialog.resize(700, 680)
    QApplication.processEvents()
    assert sum(table.columnWidth(column) for column in range(4)) == table.viewport().width()
    dialog._show_scalars(values * 5)
    QApplication.processEvents()
    assert table.height() <= 100
    assert table.horizontalScrollBar().maximum() > 0
    assert table.verticalScrollBar().maximum() == 0
    table.horizontalScrollBar().setValue(table.horizontalScrollBar().maximum())
    assert table.visualItemRect(table.item(2, 15)).right() <= table.viewport().width()
    dialog._show_scalars(values)
    QApplication.processEvents()
    assert table.horizontalScrollBar().maximum() == 0
    dialog._show_scalars((SavedScalar("CH1", "", "", "总体声压级", "39.64028471", "dB(A)", "OK"),))
    assert table.isVisible() and not dialog.scalar_area.isVisible()
    assert table.rowCount() == 2 and table.columnCount() == 2
    assert table_text(dialog) == "总体声压级（dB(A)）\n判定\n39.64\nOK"
    assert table.item(1, 1).foreground().color() == QColor("#27804b")
    QApplication.processEvents()
    assert table.height() == 52
    assert table.width() == dialog.stack.width()
    assert table.x() == dialog.stack.x()
    dialog.resize(960, 680)
    QApplication.processEvents()
    assert table.width() == dialog.stack.width()
    assert table.x() == dialog.stack.x()
    assert table.horizontalScrollBar().maximum() == 0
    assert table.verticalScrollBar().maximum() == 0
    dialog._show_scalars(values)
    QApplication.processEvents()
    assert table.rowCount() == 3 and table.columnCount() == 4
    assert table.item(2, 2).text() == "NG"
    assert table.height() == 78
    assert table.width() == dialog.stack.width()


@pytest.mark.parametrize("judgement", ["NG", ""])
def test_single_summary_preserves_missing_value_and_saved_judgement(view, judgement):
    dialog, _ = view
    dialog._show_scalars((SavedScalar("CH1", "", "", "总体声压级", "数值不可用", "dB(Z)", judgement),))
    table = dialog.scalar_table
    assert table.item(1, 0).text() == "数值不可用"
    assert table.item(1, 1).text() == (judgement or "—")
    if judgement == "NG":
        assert table.item(1, 1).foreground().color() == QColor("#bc3535")
    dialog._show_scalars(())
    assert not table.isVisible()


def test_segment_names_are_text_not_html(view):
    dialog, _ = view
    values = tuple(SavedScalar("CH1", "", label, "总体声压级", "50", "dB(Z)", "OK")
                   for label in ("时间<b>一</b>", "时间<二>"))
    dialog._show_scalars(values)
    assert "<b>一</b>" in table_text(dialog)
    assert "<二>" in table_text(dialog)
    dialog._show_scalars(())
    assert not dialog.scalar_table.isVisible()
    assert not dialog.scalar_area.isVisible()


def test_loader_coalesces_pending_requests_and_delivers_on_gui(qapp, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    calls, deliveries, released = [], [], []
    gui_thread = threading.get_ident()
    def controlled(kind, payload, cancel_requested):
        calls.append((payload, threading.get_ident()))
        if payload == "first":
            entered.set()
            assert release.wait(5)
        return payload
    monkeypatch.setattr(loading, "load_result", controlled)
    loader = loading.AudioAnalysisResultLoader()
    loader.completed.connect(lambda seq, kind, value, error: deliveries.append((value, threading.get_ident())))
    loader.released.connect(lambda: released.append(True))
    loader.submit("image", "first")
    try:
        wait_until(entered.is_set)
        loader.submit("image", "second")
        loader.submit("image", "last")
    finally:
        release.set()
        wait_until(lambda: loader._thread is None)
        loader.cancel()
        wait_until(lambda: bool(released))
    assert [payload for payload, _ in calls] == ["first", "last"]
    assert all(ident != gui_thread for _, ident in calls)
    assert deliveries == [("last", gui_thread)]


def test_parent_destroyed_during_read_does_not_destroy_running_thread(qapp, tmp_path, monkeypatch):
    wav, _, _ = recording(tmp_path)
    entered, release = threading.Event(), threading.Event()
    original = loading.load_result
    def controlled(kind, payload, cancel_requested):
        entered.set()
        assert release.wait(5)
        return original(kind, payload, cancel_requested)
    monkeypatch.setattr(loading, "load_result", controlled)
    parent = QWidget()
    dialog = ArchiveAudioAnalysisDialog(str(wav), parent)
    loader = dialog.loader
    destroyed, released = [], []
    dialog.destroyed.connect(lambda: destroyed.append(True))
    loader.released.connect(lambda: released.append(True))
    parent.show()
    dialog.show()
    wait_until(entered.is_set)
    try:
        parent.deleteLater()
        wait_until(lambda: bool(destroyed))
        assert loader._thread.isRunning()
    finally:
        release.set()
        wait_until(lambda: bool(released))


@pytest.mark.parametrize("include_mean", [False, True])
def test_fluctuation_verdict_separate_from_selected_metrics(qapp, tmp_path, include_mean):
    wav, _, data = recording(tmp_path)
    header, values = (["平均波动度vacil"], ["0.1"]) if include_mean else ([], [])
    write_csv(data / "波动度_波动度汇总.csv", [
        ["通道", *header, "判定指标", "下限vacil", "上限vacil", "判定结果"],
        ["CH1", *values, "f_max_vacil_hms", "", "0.2", "NG"],
    ])
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        wait_until(lambda: dialog.scalar_area.isVisible() and "NG" in dialog.scalar_label.text())
        text = dialog.scalar_label.text()
        assert "最大波动度" in text and ("平均波动度" in text) == include_mean
        assert "数值不可用" not in text
    finally:
        close_view(dialog)


def test_saved_loudness_profile_reference_and_time_curve(qapp, tmp_path):
    wav, _, data = recording(tmp_path)
    write_csv(data / "响度_CH1_曲线.csv", [["时间(s)", "响度sone"], [0, 2], [1, 3]])
    write_csv(data / "响度_CH1_特征响度曲线.csv", [
        ["临界带率(Bark)", "特征响度(sone/Bark)", "参考限值(sone/Bark)", "超限贡献量(cSones)"],
        [.1, .3, .4, 0], [.2, .6, .4, 2],
    ])
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        wait_until(lambda: len(dialog.plot_view.plots) == 2)
        saved = dialog.plot_view.result
        assert not saved.issues and len(dialog.plot_view.limit_items) == 1
        profile, = [curve for curve in saved.curves if curve.x_unit == "Bark"]
        assert list(profile.contributions_csones) == [0, 2]
        assert list(profile.upper) == [.4, .4]
        assert not dialog.plot_view.findChildren(QLabel, "loudnessProfileSummary")
    finally:
        close_view(dialog)


@pytest.mark.parametrize("locale,expected", [
    ("zh_CN", ["稳态平均  |  参考曲线 Ref3  |  超限总量 182.56 cSones",
               "最大响度时刻  |  固定限值 0.025 sone/Bark  |  超限总量 0.00 cSones"]),
    ("en_US", ["Steady average  |  Reference curve Ref3  |  Total exceedance 182.56 cSones",
               "Peak loudness instant  |  Fixed limit 0.025 sone/Bark  |  Total exceedance 0.00 cSones"]),
])
def test_saved_profile_summary_follows_channel(language, tmp_path, locale, expected):
    language(locale)
    wav, _, data = recording(tmp_path)
    for channel in ("CH1", "CH2"):
        write_csv(data / f"响度_{channel}_曲线.csv", [["时间(s)", "响度sone"], [0, 1], [1, 2]])
        write_csv(data / f"响度_{channel}_特征响度曲线.csv", [
            ["临界带率(Bark)", "特征响度(sone/Bark)", "参考限值(sone/Bark)", "超限贡献量(cSones)"],
            [.1, .01, .025, 0], [.2, .02, .025, 0],
        ])
    write_csv(data / "响度_响度汇总.csv", [
        ["通道", "稳态平均响度sone", "最大瞬态响度sone", "特征响度超限总量(cSones)",
         "特征响度曲线口径", "参考限值类型", "参考曲线/固定限值"],
        ["CH2", 1, 2, 0, "最大响度时刻", "固定限值(sone/Bark)", .025],
        ["CH1", 1, 2, 182.55765, "稳态平均", "参考曲线", "ref3"],
    ])
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        view = dialog.plot_view
        wait_until(lambda: dialog.channel_combo.count() == 2)
        for channel, text in zip(("CH1", "CH2"), expected):
            dialog.channel_combo.setCurrentIndex(dialog.channel_combo.findData(channel))
            wait_until(lambda: view.result and view.result.channel_id == channel and len(view.plots) == 2)
            label, = [w for w in view.findChildren(QLabel, "loudnessProfileSummary") if w.isVisible()]
            assert label.text() == text
            assert label.toolTip() == text
            assert view.plots[0].geometry().bottom() < label.mapTo(view.widget(), QPoint()).y()
            assert label.mapTo(view.widget(), QPoint()).y() < view.plots[1].y()
    finally:
        close_view(dialog)


@pytest.mark.parametrize("locale,extra_header,values,expected", [
    ("zh_CN", [], [], "稳态平均  |  超限计算未启用"),
    ("en_US", [], [], "Steady average  |  Exceedance calculation disabled"),
    ("en_US", ["特征响度超限总量(cSones)", "参考限值类型", "参考曲线/固定限值"],
     ["", "参考曲线", "ref9"], "Steady average  |  Reference limit not recorded  |  Total exceedance not recorded"),
])
def test_saved_profile_only_summary(language, tmp_path, locale, extra_header, values, expected):
    language(locale)
    wav, _, data = recording(tmp_path)
    write_csv(data / "响度_CH1_特征响度曲线.csv", [
        ["临界带率(Bark)", "特征响度(sone/Bark)", "参考限值(sone/Bark)", "超限贡献量(cSones)"],
        [.1, .01, "", ""], [.2, .02, "", ""],
    ])
    write_csv(data / "响度_响度汇总.csv", [
        ["通道", "稳态平均响度sone", "最大瞬态响度sone", "特征响度曲线口径", *extra_header],
        ["CH1", 1, 2, "稳态平均", *values],
    ])
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        view = dialog.plot_view
        wait_until(lambda: len(view.plots) == 1)
        label = view.findChild(QLabel, "loudnessProfileSummary")
        assert label.isVisible() and label.text() == expected
        view.clear_result()
        assert not label.isVisible()
        assert view.limits_check.isVisible()
    finally:
        close_view(dialog)


@pytest.mark.parametrize("columns", [["平均波动度vacil"], ["平均波动度vacil", "最大波动度vacil"]])
def test_compact_fluctuation_summary_without_judgement(qapp, tmp_path, columns):
    wav, _, data = recording(tmp_path)
    write_csv(data / "波动度_波动度汇总.csv", [["通道", *columns], ["CH1", *(["0.2"] * len(columns))]])
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    try:
        dialog.show()
        wait_until(lambda: len(dialog.scalars) == len(columns))
        text = table_text(dialog) if len(columns) == 1 else dialog.scalar_label.text()
        assert "平均波动度" in text and "判定" not in text and "未记录" not in text
    finally:
        close_view(dialog)
