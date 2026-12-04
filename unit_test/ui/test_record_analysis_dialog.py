"""Native record view intents and lifecycle, with no analysis service."""

from datetime import datetime

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QSignalSpy, QTest
from PyQt5.QtWidgets import QDialog, QLabel, QPushButton

from base.motor_daily_wav_records import DailyWavRecord
from base.record_analysis_request import RecordAnalysisItem
from ui.sequence.record_analysis_dialog import RecordAnalysisDialog
from ui.sequence.record_analysis_presenter import RecordAnalysisPresenter
from unit_test.ui.test_record_analysis_view_layout import text as label_text


def test_choose_current_condition_for_historical_record(qt_app):
    dialog = RecordAnalysisDialog()
    dialog.show()
    selected = QSignalSpy(dialog.condition_selected)
    assert dialog.condition_selector.isHidden()
    dialog.show_condition_choices((('slow', '低速', '队列A'), ('fast', '高速', '队列B')))
    assert dialog.condition_selector.isVisible() and not selected
    dialog.condition_selector.activated[int].emit(2)
    assert list(selected[0]) == ['fast'] and dialog.condition_selector.isHidden()
    dialog.close()


def test_native_parent_navigation_record_and_scroll(qt_app):
    parent = QDialog()
    dialog = RecordAnalysisDialog(parent)
    assert dialog.parent() is parent
    assert dialog.windowTitle() == '记录分析'
    assert dialog.windowModality() == Qt.WindowModal
    assert dialog.testAttribute(Qt.WA_DeleteOnClose)
    items = tuple(RecordAnalysisItem(key, 'FFT', (0,), {}) for key in ('first', 'second'))
    selected = QSignalSpy(dialog.item_selected)
    dialog.set_analysis_items(items)
    assert [dialog.navigation.item(i).data(Qt.UserRole) for i in range(2)] == ['first', 'second']
    assert dialog.navigation.currentRow() == 0 and list(selected[0]) == ['first']
    dialog.navigation.setCurrentRow(1)
    assert list(selected[-1]) == ['second']
    name = 'very-long-file-' * 30 + '.wav'
    dialog.show_record(DailyWavRecord(datetime(2026, 11, 16, 12, 13), 3, name, '正转', 'NG'))
    dialog.show()
    dialog.resize(480, 300)
    content = QLabel('full result')
    content.setMinimumHeight(900)
    dialog.set_content(content)
    qt_app.processEvents()
    assert dialog.file_name.toolTip() == name
    assert dialog.file_name.text() != name
    assert label_text(dialog.original_result) == '原测试结果：NG'
    assert '仅用于查看' in dialog.read_only_note.text()
    assert dialog.content_scroll.verticalScrollBar().maximum() > 0
    assert not hasattr(dialog, 'return_button')
    assert not any(button.text() == '返回明细' for button in dialog.findChildren(QPushButton))
    second = dialog.navigation.visualItemRect(dialog.navigation.item(1)).center()
    dialog.navigation.setCurrentRow(0)
    QTest.mouseClick(dialog.navigation.viewport(), Qt.LeftButton, pos=second)
    assert list(selected[-1]) == ['second']
    dialog.close()


def test_analysis_names_fit_navigation_at_desktop_width(qt_app, main_ui_font):
    from PyQt5.QtGui import QFont
    dialog = RecordAnalysisDialog()
    try:
        dialog.setFont(QFont('SimSun', 12))
        dialog.resize(960, 680)
        dialog.set_analysis_items((RecordAnalysisItem('快速傅里叶变换 (FFT) 1', 'FFT', (0,), {}),))
        dialog.show()
        qt_app.processEvents()
        assert dialog.navigation.horizontalScrollBar().maximum() == 0
        assert dialog.content_scroll.width() >= dialog.navigation.width() * 2
    finally:
        dialog.close()


def test_first_open_lays_out_the_longest_name_without_a_manual_resize(qt_app, main_ui_font):
    from PyQt5.QtGui import QFont
    parent = QDialog()
    parent.show()
    dialog = RecordAnalysisDialog(parent)
    presenter = RecordAnalysisPresenter(dialog)
    try:
        dialog.setFont(QFont('SimSun', 12))
        dialog.resize(1220, 920)
        dialog.show_record(DailyWavRecord(datetime(2026, 12, 1), 1, 'sample.wav', '反转', 'OK'))
        dialog.show()
        names = [('声压级', 'SPL'), ('快速傅里叶变换', 'FFT'), ('频谱分析', 'Spec'),
                 ('响度', 'LOUD'), ('尖锐度', 'SHRP'), ('波动度', 'FLUC')]
        presenter.set_items([RecordAnalysisItem(f'{name} ({kind}) 1', kind, (0,), {}) for name, kind in names])
        presenter.show_status('分析中')
        qt_app.processEvents()
        nav = dialog.navigation
        assert nav.viewport().width() >= nav.sizeHintForColumn(0)
        assert nav.horizontalScrollBar().maximum() == 0
    finally:
        dialog.close()
        parent.close()


@pytest.mark.parametrize('method', ['escape', 'system'])
def test_all_close_paths_emit_once(qt_app, method):
    parent = QDialog()
    dialog = RecordAnalysisDialog(parent)
    closed = QSignalSpy(dialog.view_closed)
    dialog.show()
    qt_app.processEvents()
    if method == 'escape':
        QTest.keyClick(dialog, Qt.Key_Escape)
    else:
        dialog.close()
    assert len(closed) == 1


def test_replacing_content_disposes_immediately(qt_app):
    class Content(QLabel):
        disposed = False

        def dispose(self):
            self.disposed = True

    dialog = RecordAnalysisDialog()
    old = Content('old')
    dialog.set_content(old)
    dialog.set_content(QLabel('new'))
    assert old.disposed and old.parent() is None
    dialog.show_status('分析失败', 'cannot read WAV')
    assert dialog.content is None
    assert 'cannot read WAV' in dialog.status_detail.text()
    dialog.close()
