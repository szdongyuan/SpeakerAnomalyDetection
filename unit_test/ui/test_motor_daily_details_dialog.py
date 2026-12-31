"""Native daily-details interactions against the real Qt widgets."""

from datetime import date

import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QRect, Qt
from PyQt5 import sip
from PyQt5.QtTest import QTest
from PyQt5.QtGui import QColor, QFont, QMouseEvent, QPalette
from PyQt5.QtWidgets import QAbstractItemView, QApplication, QLabel, QStyle, QStyleOptionSlider, QWidget

from base.motor_daily_wav_records import DailyWavRecordStore
from ui.sequence.motor_daily_details_dialog import MotorDailyDetailsDialog
from unit_test.daily_record_cases import make_daily_wav_records


@pytest.fixture
def make_dialog(qt_app):
    hosts = []

    def create(count=0, host_style=""):
        store = DailyWavRecordStore()
        store.replace(make_daily_wav_records(count, date(2026, 11, 4)), date(2026, 11, 4))
        host = QWidget()
        hosts.append(host)
        host.setStyleSheet(host_style)
        host.show()
        dialog = MotorDailyDetailsDialog(store, host)
        dialog.show()
        qt_app.processEvents()
        return dialog, store, host

    yield create
    for host in hosts:
        if not sip.isdeleted(host):
            host.close()
            host.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    qt_app.processEvents()


def test_empty_dialog_is_native_application_modal_and_has_six_columns(make_dialog):
    dialog, _, host = make_dialog()
    assert dialog.isWindow()
    assert dialog.windowTitle() == "当日测试明细"
    assert dialog.windowFlags() & Qt.WindowCloseButtonHint
    assert not hasattr(dialog, "close_button")
    assert all(dialog.findChild(QWidget, name) is None
               for name in ("detailsHeading", "detailsTitle", "detailsClose"))
    assert not any(label.text() == "当日测试明细" for label in dialog.findChildren(QLabel))
    assert dialog.parentWidget() is host
    assert dialog.windowModality() == Qt.ApplicationModal
    assert QApplication.activeModalWidget() is dialog
    assert not dialog.testAttribute(Qt.WA_DeleteOnClose)
    assert dialog.table.columnCount() == 6
    assert [dialog.table.horizontalHeaderItem(i).text() for i in range(6)] == [
        "开始时间", "工位", "文件名称", "工况", "检测结果", "操作",
    ]
    assert dialog.table.rowCount() == 0
    assert dialog.empty_label.text() == "没有符合条件的记录"
    assert dialog.empty_label.isVisible()
    assert dialog.page_label.text() == "1 / 1"
    assert dialog.record_count_label.text() == "共 0 条 · 每页 20 条"
    assert not dialog.prev_button.isEnabled()
    assert not dialog.next_button.isEnabled()
    assert not any("示例数据" in label.text() for label in dialog.findChildren(QLabel))


def test_initial_date_statistics_and_options_follow_store(make_dialog):
    dialog, _, _ = make_dialog()
    assert dialog.date_label.text() == "2026-11-04"
    assert [dialog.total_label.text(), dialog.ok_label.text(), dialog.ng_label.text(),
            dialog.unmarked_label.text(), dialog.rate_label.text()] == ["0", "0", "0", "0", "--"]
    assert dialog.station_combo.count() == 1
    assert dialog.station_combo.currentText() == "全部工位"
    assert [dialog.result_combo.itemText(i) for i in range(dialog.result_combo.count())] == [
        "全部结果", "OK", "NG", "未标记",
    ]
    assert dialog.search_edit.placeholderText() == "搜索文件名称"
    assert dialog.rate_label.palette().color(QPalette.WindowText) == QColor("#617183")


def test_incomplete_rows_use_three_summary_categories_and_keep_detail_status(make_dialog, qt_app):
    dialog, store, _ = make_dialog()
    rows = make_daily_wav_records(2, store.record_date)
    rows[0]["result"] = "结果不完整"
    rows[1]["result"] = "NG（结果不完整）"
    store.replace(rows, store.record_date)
    dialog.refresh_records()
    qt_app.processEvents()
    assert [dialog.total_label.text(), dialog.ok_label.text(), dialog.ng_label.text(),
            dialog.unmarked_label.text(), dialog.rate_label.text()] == ["2", "0", "1", "1", "0.0%"]
    statistics = dialog.findChild(QWidget, "detailsStatistics")
    assert statistics.layout().count() == 5
    assert dialog.findChild(QLabel, "detailsIncomplete") is None
    assert {dialog.table.item(row, 4).text() for row in range(2)} == {
        "结果不完整", "NG（结果不完整）",
    }
    for category, detail in (("未标记", "结果不完整"), ("NG", "NG（结果不完整）")):
        dialog.result_combo.setCurrentIndex(dialog.result_combo.findData(category))
        assert dialog.table.rowCount() == 1
        assert dialog.table.item(0, 4).text() == detail


def test_search_has_reference_width_and_sits_at_right_of_filter_row(make_dialog):
    dialog, _, _ = make_dialog()
    for label, combo, text in ((dialog.station_label, dialog.station_combo, "工位"),
                               (dialog.result_label, dialog.result_combo, "检测结果")):
        assert label.text() == text
        assert label.isVisible()
        assert label.buddy() is combo
        assert label.geometry().right() < combo.x()
        assert label.geometry().center().y() == combo.geometry().center().y()
    assert dialog.station_combo.geometry().right() < dialog.result_label.x()
    assert 130 <= dialog.search_edit.width() <= 200
    assert dialog.search_edit.geometry().right() == dialog.table.geometry().right()
    assert dialog.search_edit.x() > dialog.result_combo.geometry().right() + 8


def displayed_file_names(dialog):
    return [dialog.table.item(row, 2).text() for row in range(dialog.table.rowCount())]


def test_filters_use_complete_station_options_and_wav_result(make_dialog):
    dialog, store, _ = make_dialog(9)
    assert [dialog.station_combo.itemData(i) for i in range(4)] == [None, 1, 2, 3]
    assert displayed_file_names(dialog) == [row.file_name for row in store.records]
    before = [label.text() for label in (dialog.total_label, dialog.ok_label,
              dialog.ng_label, dialog.unmarked_label, dialog.rate_label)]
    assert before == ["9", "3", "3", "3", "33.3%"]
    dialog.station_combo.setCurrentIndex(dialog.station_combo.findData(2))
    dialog.result_combo.setCurrentIndex(dialog.result_combo.findData("NG"))
    dialog.search_edit.setText("  case-005  ")
    assert displayed_file_names(dialog) == ["CASE-005.wav"]
    assert dialog.table.item(0, 3).text() == "正转"
    assert dialog.table.item(0, 4).text() == "NG"
    assert not dialog.empty_label.isVisible()
    assert dialog.station_combo.count() == 4
    assert [label.text() for label in (dialog.total_label, dialog.ok_label,
            dialog.ng_label, dialog.unmarked_label, dialog.rate_label)] == before
    dialog.search_edit.clear()
    assert displayed_file_names(dialog) == ["CASE-008.wav", "CASE-005.wav", "CASE-002.wav"]
    assert dialog.station_combo.currentData() == 2
    assert dialog.result_combo.currentData() == "NG"
    dialog.search_edit.setText("NO MATCH")
    assert dialog.table.rowCount() == 0
    assert dialog.empty_label.isVisible()
    assert dialog.page_label.text() == "1 / 1"
    assert dialog.record_count_label.text() == "共 0 条 · 每页 20 条"
    assert not dialog.next_button.isEnabled()
    assert not dialog.prev_button.isEnabled()


def test_table_is_read_only_stably_sorted_and_aligned(make_dialog):
    dialog, store, _ = make_dialog(3)
    assert dialog.table.editTriggers() == QAbstractItemView.NoEditTriggers
    assert dialog.table.selectionMode() == QAbstractItemView.NoSelection
    assert not dialog.table.isSortingEnabled()
    assert not dialog.table.horizontalHeader().sectionsMovable()
    assert not dialog.table.horizontalHeader().sectionsClickable()
    assert not dialog.table.verticalHeader().isVisible()
    for row_index, record in enumerate(store.records):
        assert [dialog.table.item(row_index, col).text() for col in range(6)] == [
            record.completed_at.strftime("%H:%M:%S"), str(record.station_id),
            record.file_name, record.condition, record.result, "查看",
        ]
        assert dialog.table.item(row_index, 2).toolTip() == record.file_name
        assert dialog.table.item(row_index, 4).foreground().color() == QColor(
            {"OK": "#00824e", "NG": "#c32b42"}.get(record.result, "#617183"))
        assert dialog.table.item(row_index, 5).foreground().color() == QColor("#617183")
        for col in range(6):
            item = dialog.table.item(row_index, col)
            assert not item.flags() & Qt.ItemIsEditable
            assert item.textAlignment() == int(Qt.AlignLeft | Qt.AlignVCenter if col == 2 else Qt.AlignCenter)


@pytest.mark.parametrize("count, rows_per_page", [
    (0, [0]), (1, [1]), (19, [19]), (20, [20]), (21, [20, 1]),
    (39, [20, 19]), (40, [20, 20]), (41, [20, 20, 1]),
])
def test_pagination_has_exact_rows_and_boundary_buttons(make_dialog, count, rows_per_page):
    dialog, store, _ = make_dialog(count)
    all_file_names = []
    for index, row_count in enumerate(rows_per_page):
        assert dialog.page_label.text() == f"{index + 1} / {len(rows_per_page)}"
        assert dialog.table.rowCount() == row_count
        assert dialog.record_count_label.text() == f"共 {count} 条 · 每页 20 条"
        assert dialog.prev_button.isEnabled() == (index > 0)
        assert dialog.next_button.isEnabled() == (index < len(rows_per_page) - 1)
        all_file_names.extend(displayed_file_names(dialog))
        dialog.next_button.click()
    assert all_file_names == [record.file_name for record in store.records]
    if len(rows_per_page) > 1:
        dialog.prev_button.click()
        assert dialog.page_label.text() == f"{len(rows_per_page) - 1} / {len(rows_per_page)}"


def test_paging_and_filters_reset_scroll_and_recalculate_pages(make_dialog, qt_app):
    dialog, _, _ = make_dialog(123)
    dialog.resize(500, 440)
    qt_app.processEvents()
    horizontal = dialog.table.horizontalScrollBar()
    vertical = dialog.table.verticalScrollBar()
    assert horizontal.maximum() > 0
    assert vertical.maximum() > 0
    for change in (
        lambda: dialog.next_button.click(),
        lambda: dialog.search_edit.setText("case"),
        lambda: dialog.station_combo.setCurrentIndex(1),
        lambda: dialog.result_combo.setCurrentIndex(1),
    ):
        horizontal.setValue(horizontal.maximum())
        vertical.setValue(vertical.maximum())
        change()
        assert horizontal.value() == 0
        assert vertical.value() == 0
    assert dialog.page_label.text() == "1 / 3"
    assert dialog.record_count_label.text() == "共 41 条 · 每页 20 条"
    dialog.next_button.click()
    dialog.next_button.click()
    assert dialog.table.rowCount() == 1
    dialog.search_edit.setText("CASE-001")
    assert dialog.page_label.text() == "1 / 1"
    assert dialog.table.rowCount() == 1


def test_refresh_replaces_summary_options_and_preserves_page_and_filters(make_dialog, qt_app):
    dialog, store, _ = make_dialog(123)
    dialog.station_combo.setCurrentIndex(dialog.station_combo.findData(1))
    dialog.result_combo.setCurrentIndex(dialog.result_combo.findData("OK"))
    dialog.search_edit.setText(" cAsE ")
    dialog.next_button.click()
    assert dialog._page == 2
    day = date(2026, 11, 3)
    records = make_daily_wav_records(66, day)
    records[1]["station_id"] = 8
    store.replace(records, day)
    dialog.refresh_records()
    qt_app.processEvents()
    assert dialog._page == 2
    assert dialog.station_combo.currentData() == 1
    assert dialog.result_combo.currentData() == "OK"
    assert dialog.search_edit.text() == " cAsE "
    assert dialog.page_label.text() == "2 / 2"
    assert dialog.date_label.text() == "2026-11-03"
    assert [dialog.total_label.text(), dialog.ok_label.text(), dialog.ng_label.text(),
            dialog.unmarked_label.text(), dialog.rate_label.text()] == ["66", "22", "22", "22", "33.3%"]
    assert [dialog.station_combo.itemData(i) for i in range(5)] == [None, 1, 2, 3, 8]
    assert dialog.table.verticalScrollBar().value() == 0
    assert dialog.table.horizontalScrollBar().value() == 0
    for record in records:
        record["station_id"] = 8
    store.replace(records, day)
    dialog.refresh_records()
    assert dialog.station_combo.currentData() is None
    assert dialog.result_combo.currentData() == "OK"
    assert dialog.search_edit.text() == " cAsE "
    assert dialog.record_count_label.text() == "共 22 条 · 每页 20 条"
    store.replace([], day)
    dialog.refresh_records()
    assert dialog.station_combo.count() == 1
    assert dialog.table.rowCount() == 0
    assert dialog.empty_label.isVisible()
    assert dialog.total_label.text() == "0"
    assert dialog.rate_label.text() == "--"


def test_refresh_clamps_removed_page_to_last_remaining_page(make_dialog):
    dialog, store, _ = make_dialog(45)
    dialog.next_button.click()
    dialog.next_button.click()
    assert dialog.page_label.text() == "3 / 3"
    day = store.record_date
    store.replace(make_daily_wav_records(25, day), day)
    dialog.refresh_records()
    assert dialog.page_label.text() == "2 / 2"
    assert dialog.table.rowCount() == 5


def test_refresh_search_is_literal_and_order_keeps_duplicate_records(make_dialog):
    dialog, store, _ = make_dialog()
    day = date(2026, 11, 4)
    records = make_daily_wav_records(4, day)
    for row, file_name, station in zip(
            records, ("A[.]+.wav", "A[.]+.wav", "Axxx.wav", "Other.wav"), (8, 2, 8, 2)):
        row["completed_at"] = records[0]["completed_at"]
        row["file_name"] = file_name
        row["station_id"] = station
    store.replace(records, day)
    dialog.refresh_records()
    assert [dialog.station_combo.itemData(i) for i in range(3)] == [None, 2, 8]
    assert displayed_file_names(dialog) == ["A[.]+.wav", "A[.]+.wav", "Axxx.wav", "Other.wav"]
    dialog.search_edit.setText(" a[.]+ ")
    assert displayed_file_names(dialog) == ["A[.]+.wav", "A[.]+.wav"]
    assert [dialog.table.item(i, 1).text() for i in range(2)] == ["8", "2"]


def test_invalid_replace_does_not_change_window_or_store(make_dialog):
    dialog, store, _ = make_dialog(123)
    dialog.station_combo.setCurrentIndex(1)
    dialog.result_combo.setCurrentIndex(1)
    dialog.search_edit.setText("CASE")
    dialog.next_button.click()
    before = (store.records, store.summary, dialog.date_label.text(), displayed_file_names(dialog),
              dialog.page_label.text(), dialog._station_id, dialog._result, dialog._query,
              dialog.total_label.text(), dialog.record_count_label.text())
    records = make_daily_wav_records(2, date(2026, 11, 4))
    records[1]["station_id"] = False
    with pytest.raises(TypeError, match="station_id"):
        store.replace(records, date(2026, 11, 4))
    assert (store.records, store.summary, dialog.date_label.text(), displayed_file_names(dialog),
            dialog.page_label.text(), dialog._station_id, dialog._result, dialog._query,
            dialog.total_label.text(), dialog.record_count_label.text()) == before


@pytest.mark.parametrize("close_method", ["system", "escape"])
def test_close_releases_modality_and_reopen_keeps_conditions_and_page(make_dialog, qt_app, close_method):
    dialog, _, _ = make_dialog(123)
    dialog.station_combo.setCurrentIndex(1)
    dialog.result_combo.setCurrentIndex(1)
    dialog.search_edit.setText(" CASE ")
    dialog.next_button.click()
    assert dialog._page == 2
    before = displayed_file_names(dialog)
    if close_method == "system":
        dialog.close()
    else:
        QTest.keyClick(dialog.search_edit, Qt.Key_Escape)
    qt_app.processEvents()
    assert not dialog.isVisible()
    assert QApplication.activeModalWidget() is None
    assert not sip.isdeleted(dialog)
    dialog.show()
    qt_app.processEvents()
    assert QApplication.activeModalWidget() is dialog
    assert dialog.station_combo.currentData() == 1
    assert dialog.result_combo.currentData() == "OK"
    assert dialog.search_edit.text() == " CASE "
    assert dialog._page == 2
    assert displayed_file_names(dialog) == before


def test_refresh_before_reopen_uses_latest_rows_on_filtered_page(make_dialog, qt_app):
    dialog, store, _ = make_dialog(123)
    dialog.station_combo.setCurrentIndex(dialog.station_combo.findData(1))
    dialog.search_edit.setText("CASE")
    dialog.next_button.click()
    old_names = displayed_file_names(dialog)
    dialog.close()
    store.replace(make_daily_wav_records(135, store.record_date), store.record_date)
    dialog.refresh_records()
    dialog.show()
    qt_app.processEvents()
    expected = store.select_page(station_id=1, query="CASE", page=2)
    assert dialog._page == 2 and dialog.total_label.text() == "135"
    assert displayed_file_names(dialog) != old_names
    assert tuple(displayed_file_names(dialog)) == tuple(row.file_name for row in expected.rows)


def test_dialog_conditions_and_stores_are_isolated(make_dialog):
    first, first_store, _ = make_dialog(123)
    second, second_store, _ = make_dialog(3)
    first.station_combo.setCurrentIndex(1)
    first.search_edit.setText("CASE")
    first.next_button.click()
    assert first._page == 2
    assert second._page == 1
    assert second._station_id is None
    assert second._query == ""
    second_store.replace([], date(2026, 11, 4))
    second.refresh_records()
    assert second.table.rowCount() == 0
    assert first.total_label.text() == "123"
    assert len(first_store.records) == 123


def test_view_text_has_no_mouse_or_keyboard_action(make_dialog, qt_app):
    dialog, store, _ = make_dialog(3)
    before_windows = set(QApplication.topLevelWidgets())
    before_records = store.records
    before_file_names = displayed_file_names(dialog)
    item = dialog.table.item(0, 5)
    assert dialog.table.cellWidget(0, 5) is None
    QTest.mouseClick(dialog.table.viewport(), Qt.LeftButton,
                     pos=dialog.table.visualItemRect(item).center())
    QTest.mouseDClick(dialog.table.viewport(), Qt.LeftButton,
                      pos=dialog.table.visualItemRect(item).center())
    dialog.table.setFocus()
    QTest.keyClick(dialog.table, Qt.Key_Return)
    QTest.keyClick(dialog.table, Qt.Key_Space)
    qt_app.processEvents()
    assert dialog.isVisible()
    assert set(QApplication.topLevelWidgets()) == before_windows
    assert displayed_file_names(dialog) == before_file_names
    assert store.records is before_records
    assert dialog._page == 1


def test_destroying_host_releases_owned_dialog(make_dialog, qt_app):
    dialog, _, host = make_dialog(3)
    host.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    qt_app.processEvents()
    assert sip.isdeleted(host)
    assert sip.isdeleted(dialog)
    assert QApplication.activeModalWidget() is None


@pytest.mark.parametrize("font_size,width", [(10, 480), (14, 560), (18, 560), (18, 480)])
def test_screen_frame_and_fixed_controls_fit_with_large_fonts(make_dialog, qt_app, font_size, width):
    old_font = QFont(qt_app.font())
    font = QFont(old_font)
    font.setPointSize(font_size)
    qt_app.setFont(font)
    try:
        dialog, _, _ = make_dialog(41)
        assert dialog.screen().availableGeometry().contains(dialog.frameGeometry())
        dialog.resize(width, min(560, dialog.height()))
        qt_app.processEvents()
        for widget in (dialog.station_label, dialog.result_label, dialog.date_label, dialog.total_label,
                       dialog.ok_label, dialog.ng_label, dialog.unmarked_label,
                       dialog.rate_label, dialog.station_combo, dialog.result_combo,
                       dialog.search_edit, dialog.record_count_label,
                       dialog.prev_button, dialog.page_label, dialog.next_button):
            assert widget.isVisible()
            assert widget.visibleRegion().boundingRect().contains(widget.rect()), widget.objectName()
            if isinstance(widget, QLabel):
                assert widget.width() >= widget.fontMetrics().horizontalAdvance(widget.text())
            assert widget.height() >= widget.fontMetrics().height()
        for label, combo in ((dialog.station_label, dialog.station_combo),
                             (dialog.result_label, dialog.result_combo)):
            assert label.width() <= label.sizeHint().width()
            assert combo.x() - label.geometry().right() - 1 == 8
        assert dialog.table.verticalHeader().defaultSectionSize() >= dialog.table.fontMetrics().height() + 6
        assert dialog.table.horizontalScrollBar().maximum() > 0
    finally:
        qt_app.setFont(old_font)


def test_resizing_cannot_exceed_screen_frame_budget(make_dialog, qt_app):
    dialog, _, _ = make_dialog(41)
    available = dialog.screen().availableGeometry()
    dialog.resize(dialog.minimumSize())
    qt_app.processEvents()
    dialog.move(dialog.pos() + available.bottomRight() - dialog.frameGeometry().bottomRight())
    dialog.resize(10000, 10000)
    qt_app.processEvents()
    assert available.contains(dialog.frameGeometry())
    for button in (dialog.prev_button, dialog.next_button):
        assert available.contains(QRect(button.mapToGlobal(QPoint(0, 0)), button.size()))
    QTest.mouseClick(dialog.next_button, Qt.LeftButton)
    assert dialog.page_label.text() == "2 / 3"

    position = dialog.pos()
    dialog.resize(dialog.minimumSize())
    qt_app.processEvents()
    assert dialog.pos() == position
    assert dialog.page_label.text() == "2 / 3"


def test_refresh_reflows_footer_when_count_grows_with_large_font(make_dialog, qt_app):
    old_font = QFont(qt_app.font())
    font = QFont(old_font)
    font.setPointSize(18)
    qt_app.setFont(font)
    try:
        dialog, store, _ = make_dialog(1)
        dialog.resize(530, dialog.height())
        qt_app.processEvents()
        store.replace(make_daily_wav_records(123, date(2026, 11, 4)), date(2026, 11, 4))
        dialog.refresh_records()
        qt_app.processEvents()
        for label in (dialog.record_count_label, dialog.page_label):
            assert label.width() >= label.fontMetrics().horizontalAdvance(label.text())
    finally:
        qt_app.setFont(old_font)


def test_dark_host_styles_do_not_leak_into_light_dialog(make_dialog, qt_app):
    dialog, _, host = make_dialog(3)
    host.setStyleSheet("QWidget { background: #151515; color: #eeeeee; border: 3px solid red; } "
                      "QLabel { background: #222222; color: #ffff00; }")
    qt_app.processEvents()
    rendered = dialog.grab().toImage()
    assert rendered.pixelColor(4, dialog.date_label.geometry().center().y()) == QColor("#eef3f8")
    assert rendered.pixelColor(4, 4) == QColor("#eef3f8")
    assert dialog.date_label.palette().color(QPalette.WindowText) == QColor("#617183")
    assert dialog.total_label.palette().color(QPalette.WindowText) == QColor("#293b4d")
    assert dialog.ok_label.palette().color(QPalette.WindowText) == QColor("#00824e")
    assert dialog.ng_label.palette().color(QPalette.WindowText) == QColor("#c32b42")
    assert dialog.unmarked_label.palette().color(QPalette.WindowText) == QColor("#617183")
    assert dialog.table.item(0, 5).foreground().color() == QColor("#617183")


def test_host_font_rules_do_not_override_dialog_typography(make_dialog, qt_app):
    dialog, _, host = make_dialog(3, "QWidget { font: 48px 'Courier New'; } "
                                  "QLabel { font: 60px 'Courier New'; }")
    expected_size = max(9.75, qt_app.font().pointSizeF())
    assert dialog.date_label.font().pointSizeF() == pytest.approx(expected_size)
    assert dialog.total_label.font().pointSizeF() == pytest.approx(expected_size * 23 / 13, abs=.1)
    assert dialog.table.font().family() == "Microsoft YaHei UI"
    host.setStyleSheet("QWidget { font: 80px 'Courier New'; }")
    qt_app.processEvents()
    assert dialog.date_label.font().pointSizeF() == pytest.approx(expected_size)


def test_long_file_name_keeps_full_text_tooltip_and_readable_columns(make_dialog, qt_app):
    dialog, store, _ = make_dialog()
    day = date(2026, 11, 4)
    records = make_daily_wav_records(1, day)
    name = "真实 WAV 文件名_" * 20 + ".wav"
    records[0]["file_name"] = name
    records[0]["product_code"] = "UNRELATED-PRODUCT"
    store.replace(records, day)
    dialog.refresh_records()
    dialog.resize(820, dialog.height())
    qt_app.processEvents()
    item = dialog.table.item(0, 2)
    assert item.text() == item.toolTip() == name
    assert dialog.table.textElideMode() == Qt.ElideRight
    assert dialog.table.fontMetrics().elidedText(
        name, Qt.ElideRight, dialog.table.columnWidth(2) - 24) != name
    assert dialog.table.columnWidth(2) > max(dialog.table.columnWidth(i) for i in (0, 1, 3, 4, 5))
    assert dialog.table.horizontalScrollBar().maximum() == 0
    assert dialog.table.viewport().rect().contains(dialog.table.visualItemRect(dialog.table.item(0, 5)))
    for i in range(6):
        header = dialog.table.horizontalHeaderItem(i)
        assert dialog.table.columnWidth(i) >= dialog.fontMetrics().horizontalAdvance(header.text()) + 24
    dialog.search_edit.setText("UNRELATED-PRODUCT")
    assert dialog.table.rowCount() == 0
    dialog.search_edit.setText("  .WAV  ")
    assert displayed_file_names(dialog) == [name]


def test_refresh_sizes_result_and_configured_condition_without_resizing_window(make_dialog, qt_app):
    dialog, store, _ = make_dialog()
    day = date(2026, 11, 4)
    records = make_daily_wav_records(21, day)
    for record in records:
        record.update(condition="低速保持", result="未标记")
    dialog.resize(480, dialog.height())
    qt_app.processEvents()
    before_size = dialog.size()
    store.replace(records, day)
    dialog.refresh_records()
    qt_app.processEvents()
    assert dialog.size() == before_size
    for column, text in ((3, "低速保持"), (4, "未标记")):
        assert dialog.table.columnWidth(column) >= dialog.table.fontMetrics().horizontalAdvance(text) + 24
    dialog.search_edit.setText(".wav")
    assert dialog.size() == before_size
    dialog.next_button.click()
    assert dialog.size() == before_size
    assert dialog.table.item(0, 3).toolTip() == "低速保持"
    records[0]["condition"] = "低速保持工况"
    store.replace(records, day)
    dialog.refresh_records()
    qt_app.processEvents()
    assert dialog.size() == before_size
    assert dialog.table.columnWidth(3) >= dialog.table.fontMetrics().horizontalAdvance("低速保持工况") + 24


def test_very_long_condition_has_bounded_width_and_complete_tooltip(make_dialog, qt_app):
    dialog, store, _ = make_dialog()
    day = date(2026, 11, 4)
    records = make_daily_wav_records(1, day)
    condition = "已冻结的额外工况名称" * 20
    records[0]["condition"] = condition
    store.replace(records, day)
    dialog.refresh_records()
    dialog.resize(480, dialog.height())
    qt_app.processEvents()
    assert dialog.table.item(0, 3).text() == dialog.table.item(0, 3).toolTip() == condition
    assert dialog.table.columnWidth(3) <= 220
    assert dialog.table.columnWidth(2) >= 220
    scrollbar = dialog.table.horizontalScrollBar()
    assert dialog.table.viewport().rect().contains(dialog.table.visualItemRect(dialog.table.item(0, 5)))
    scrollbar.setValue(scrollbar.maximum())
    assert dialog.table.viewport().rect().contains(dialog.table.visualItemRect(dialog.table.item(0, 4)))


@pytest.mark.parametrize("point_size", [9.75, 14])
@pytest.mark.parametrize("content", ["reference", "short", "empty"])
def test_reference_filename_fits_at_actual_table_font(make_dialog, qt_app, point_size, content):
    dialog, store, _ = make_dialog()
    name = "2026-11-16_15-00-00-123_工位01_正转_型号ABC123_999_6901234567890.wav"
    day = date(2026, 11, 4)
    records = make_daily_wav_records(0 if content == "empty" else 1, day)
    if records:
        records[0]["file_name"] = name if content == "reference" else "short.wav"
    store.replace(records, day)
    dialog.table.setStyleSheet(f"QTableWidget {{ font: {point_size}pt 'Microsoft YaHei UI'; }}")
    dialog.refresh_records()
    dialog.resize(480, dialog.height())
    qt_app.processEvents()
    assert dialog.table.font().pointSizeF() == pytest.approx(point_size)
    metrics = dialog.table.fontMetrics()
    width = dialog.table.columnWidth(2)
    assert width >= metrics.horizontalAdvance(name) + 24
    assert metrics.elidedText(name, Qt.ElideRight, width - 24) == name
    if content == "reference":
        item = dialog.table.item(0, 2)
        assert item.text() == item.toolTip() == name


@pytest.mark.parametrize("screen_width, expected_width", [(1600, 1180), (640, 620)])
def test_initial_width_uses_available_screen(monkeypatch, qt_app, screen_width, expected_width):
    from types import SimpleNamespace
    monkeypatch.setattr(MotorDailyDetailsDialog, "screen", lambda self: SimpleNamespace(
        availableGeometry=lambda: QRect(0, 0, screen_width, 1000)))
    dialog = MotorDailyDetailsDialog(DailyWavRecordStore())
    try:
        assert dialog.width() == expected_width
    finally:
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_table_font_change_reflows_columns_without_resetting_window(make_dialog, qt_app):
    dialog, _, _ = make_dialog(1)
    dialog.resize(480, dialog.height())
    qt_app.processEvents()
    size = dialog.size()
    before = dialog.table.columnWidth(2)
    dialog.table.setStyleSheet("QTableWidget { font: 18pt 'Microsoft YaHei UI'; }")
    qt_app.processEvents()
    assert dialog.table.font().pointSizeF() == pytest.approx(18)
    name = "2026-11-16_15-00-00-123_工位01_正转_型号ABC123_999_6901234567890.wav"
    metrics = dialog.table.fontMetrics()
    assert dialog.table.columnWidth(2) > before
    assert dialog.table.columnWidth(2) >= metrics.horizontalAdvance(name) + 24
    assert metrics.elidedText(name, Qt.ElideRight, dialog.table.columnWidth(2) - 24) == name
    for column, text in ((0, "23:59:59"), (4, "未标记")):
        assert dialog.table.columnWidth(column) >= metrics.horizontalAdvance(text) + 24
    assert dialog.size() == size


@pytest.mark.parametrize("host_style", ["", "QWidget { background: #17212e; color: white; }"])
def test_horizontal_scrollbar_has_workbench_reference_pixels(make_dialog, qt_app, host_style):
    dialog, _, _ = make_dialog(41, host_style)
    dialog.resize(480, dialog.height())
    qt_app.processEvents()
    bar = dialog.table.horizontalScrollBar()
    assert dialog.minimumWidth() == dialog.width() == 480
    assert bar.isVisible() and bar.maximum() > 0
    assert bar.height() == 14
    bar.setValue(bar.maximum() // 2)
    image = bar.grab().toImage()
    dpr = image.devicePixelRatio()

    def color(x, y):
        return image.pixelColor(int(x * dpr), int(y * dpr))

    gray = [(x, y) for x in range(14, bar.width() - 14)
            for y in range(bar.height()) if color(x, y).name() == "#8b8b8b"]
    assert gray
    left, right = min(x for x, _ in gray), max(x for x, _ in gray)
    assert (min(y for _, y in gray), max(y for _, y in gray)) == (3, 10)
    assert right - left + 1 >= 20
    middle = (left + right) // 2
    assert all(color(middle, y).name() == "#8b8b8b" for y in range(3, 11))
    assert color(left, 3).name() != "#8b8b8b"
    assert color(middle, 0).name() == color(15, 7).name() == "#fafafa"
    for start, end, points_left in ((0, 14, True), (bar.width() - 14, bar.width(), False)):
        ink = []
        for x in range(start, end):
            for y in range(bar.height()):
                pixel = color(x, y)
                channels = (pixel.red(), pixel.green(), pixel.blue())
                assert max(channels) - min(channels) <= 3
                if pixel.red() < 128:
                    ink.append((x, y))
        assert ink
        first, last = min(x for x, _ in ink), max(x for x, _ in ink)
        first_count = sum(x == first for x, _ in ink)
        last_count = sum(x == last for x, _ in ink)
        assert (first_count < last_count) if points_left else (first_count > last_count)


def test_horizontal_scrollbar_native_controls_preserve_view_and_store(make_dialog, qt_app):
    dialog, store, _ = make_dialog(123)
    dialog.station_combo.setCurrentIndex(dialog.station_combo.findData(1))
    dialog.result_combo.setCurrentIndex(dialog.result_combo.findData("OK"))
    dialog.search_edit.setText(" cAsE ")
    dialog.next_button.click()
    dialog.resize(480, dialog.height())
    qt_app.processEvents()

    def state():
        return (store.records, store.summary, displayed_file_names(dialog),
                dialog.station_combo.currentData(), dialog.result_combo.currentData(),
                dialog.search_edit.text(), dialog._page, dialog.page_label.text(),
                dialog.total_label.text(), dialog.record_count_label.text(), dialog.size())

    before = state()
    bar = dialog.table.horizontalScrollBar()
    assert bar.isVisible() and bar.maximum() > 0
    bar.setValue(bar.maximum() // 2)
    initial = bar.value()
    QTest.mouseClick(bar, Qt.LeftButton, pos=QPoint(bar.width() - 7, bar.height() // 2))
    assert bar.value() == min(bar.maximum(), initial + bar.singleStep())
    QTest.mouseClick(bar, Qt.LeftButton, pos=QPoint(7, bar.height() // 2))
    assert bar.value() == initial
    option = QStyleOptionSlider()
    bar.initStyleOption(option)
    handle = bar.style().subControlRect(QStyle.CC_ScrollBar, option, QStyle.SC_ScrollBarSlider, bar)
    start = handle.center()
    end = start + QPoint(50, 0)
    QTest.mousePress(bar, Qt.LeftButton, pos=start)
    QCoreApplication.sendEvent(bar, QMouseEvent(
        QEvent.MouseMove, QPointF(end), Qt.NoButton, Qt.LeftButton, Qt.NoModifier,
    ))
    QTest.mouseRelease(bar, Qt.LeftButton, pos=end)
    assert bar.value() > initial
    bar.setFocus()
    assert bar.hasFocus()
    QTest.keyClick(bar, Qt.Key_Home)
    assert bar.value() == bar.minimum()
    increase_key = Qt.Key_Left if bar.invertedControls() else Qt.Key_Right
    decrease_key = Qt.Key_Right if bar.invertedControls() else Qt.Key_Left
    QTest.keyClick(bar, increase_key)
    assert bar.value() == min(bar.maximum(), bar.minimum() + bar.singleStep())
    QTest.keyClick(bar, decrease_key)
    assert bar.value() == bar.minimum()
    QTest.keyClick(bar, Qt.Key_End)
    assert bar.value() == bar.maximum()
    assert dialog.table.viewport().rect().contains(
        dialog.table.visualItemRect(dialog.table.item(0, 4)))
    QTest.keyClick(bar, Qt.Key_Home)
    assert dialog.table.viewport().rect().contains(
        dialog.table.visualItemRect(dialog.table.item(0, 5)))
    assert state() == before
    dialog.next_button.click()
    qt_app.processEvents()
    assert dialog.size() == before[-1]
    dialog.refresh_records()
    qt_app.processEvents()
    assert dialog.minimumWidth() == dialog.width() == 480
    assert dialog.size() == before[-1]


@pytest.mark.parametrize("screen_width", [1600, 640, 460])
def test_minimum_width_keeps_existing_small_screen_rule(monkeypatch, qt_app, screen_width):
    from types import SimpleNamespace
    monkeypatch.setattr(MotorDailyDetailsDialog, "screen", lambda self: SimpleNamespace(
        availableGeometry=lambda: QRect(0, 0, screen_width, 1000)))
    dialog = MotorDailyDetailsDialog(DailyWavRecordStore())
    try:
        expected = min(480, screen_width - 20)
        assert dialog.minimumWidth() == expected
        dialog.resize(1, dialog.height())
        assert dialog.width() == expected
    finally:
        dialog.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def test_view_intent_binds_current_page_record_only_on_operation_click(make_dialog, qt_app, tmp_path):
    from base.record_analysis_reference import RecordAnalysisReference
    from base.workbench_recording_protocol import StationWavChannel

    dialog, store, _ = make_dialog()
    records = make_daily_wav_records(23, date(2026, 11, 4))
    for index, row in enumerate(records):
        row["file_name"] = "same.wav"
        row["analysis_reference"] = RecordAnalysisReference(
            f"request-{index}", "source", "condition", str(tmp_path / str(index) / "same.wav"),
            (StationWavChannel("ch", "CH1", "sound_pressure", "device", 0, 0),))
    store.replace(records, date(2026, 11, 4))
    dialog.refresh_records()
    received = []
    dialog.record_analysis_requested.connect(lambda *args: received.append(args))
    for page in (1, 2):
        if page == 2:
            dialog.next_button.click()
        expected = store.select_page(page=page).rows[0]
        operation = dialog.table.item(0, 5)
        assert operation.data(Qt.UserRole) == expected
        assert operation.foreground().color() == QColor("#2463aa")
        dialog.table.scrollToItem(operation)
        qt_app.processEvents()
        QTest.mouseClick(dialog.table.viewport(), Qt.LeftButton,
                         pos=dialog.table.visualItemRect(operation).center())
        assert received[-1] == (expected, dialog)
        for column in range(5):
            item = dialog.table.item(0, column)
            dialog.table.scrollToItem(item)
            QTest.mouseClick(dialog.table.viewport(), Qt.LeftButton,
                             pos=dialog.table.visualItemRect(item).center())
        dialog.table.setCurrentCell(0, 5)
        QTest.keyClick(dialog.table, Qt.Key_Return)
        QTest.keyClick(dialog.table, Qt.Key_Space)
        assert len(received) == page
    assert received[0][0].analysis_reference.wav_path != received[1][0].analysis_reference.wav_path


def test_legacy_operation_is_unavailable_with_reason(make_dialog, qt_app):
    dialog, _, _ = make_dialog(3)
    received = []
    dialog.record_analysis_requested.connect(lambda *args: received.append(args))
    item = dialog.table.item(0, 5)
    assert item.toolTip() == "缺少音频定位信息"
    assert item.foreground().color() == QColor("#617183")
    dialog.table.scrollToItem(item)
    qt_app.processEvents()
    QTest.mouseClick(dialog.table.viewport(), Qt.LeftButton,
                     pos=dialog.table.visualItemRect(item).center())
    assert received == []
