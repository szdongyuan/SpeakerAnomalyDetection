"""Native, modeless-to-the-event-loop child view for one saved record."""

from enum import Enum
from html import escape

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QDialog, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from ui.i18n import tr
from ui.appearance.typography import stylesheet
from ui.i18n.display import analysis_item_name
from consts.ui_style_const import MOTOR_STATION_STATUS_COLORS, MOTOR_WORKBENCH_SCROLLBAR_STYLE
from ui.sequence.workbench_scrollbar import WorkbenchHorizontalScrollBar


def _result_token(value):
    color = MOTOR_STATION_STATUS_COLORS.get(value, MOTOR_STATION_STATUS_COLORS['--'])
    return f'<span style="color:{color}">{escape(tr(value))}</span>'


class WaveformGroup(Enum):
    MICROPHONE = 'sound_pressure'
    VIBRATION = 'acceleration'


class RecordAnalysisDialog(QDialog):
    item_selected = pyqtSignal(object)
    channel_selected = pyqtSignal(object)
    view_closed = pyqtSignal()
    retry_requested = pyqtSignal()
    waveform_retry_requested = pyqtSignal()
    condition_selected = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('recordAnalysisDialog')
        self.setWindowTitle(tr('记录分析'))
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.setWindowModality(Qt.WindowModal)
        self.setAttribute(Qt.WA_DeleteOnClose)
        self._closed = False
        self._full_file_name = ''
        self.content = None
        # QObject.destroyed runs before Qt deletes its children. Keep this
        # callback independent of the dying dialog's C++ wrapper.
        self._content_owner = {}
        owner = self._content_owner

        def release_content(*_):
            content = owner.pop('content', None)
            if content is not None and hasattr(content, 'dispose'):
                content.dispose()

        self.destroyed.connect(release_content)
        self.setStyleSheet(stylesheet('''
            QDialog#recordAnalysisDialog {background:#eef3f8; color:#293b4d;}
            QDialog#recordAnalysisDialog QLabel {color:#293b4d; background:transparent;}
            QDialog#recordAnalysisDialog QListWidget {background:#e6eef8; border:0; border-radius:6px;}
            QDialog#recordAnalysisDialog QListWidget::item {padding:12px 8px; color:#46617d;}
            QDialog#recordAnalysisDialog QListWidget::item:selected {background:#3478c6; color:white;}
            QDialog#recordAnalysisDialog QScrollArea {background:white; border:1px solid #dce5ee;}
            QDialog#recordAnalysisDialog QComboBox {background:white; padding:4px; color:#293b4d;}
        '''))
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 14, 18, 12)
        heading = QHBoxLayout()
        title = QLabel(tr('记录分析'))
        title.setStyleSheet(stylesheet('font-size:18px; font-weight:600; color:#2869af;'))
        self.file_name = QLabel()
        self.file_name.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.file_name.setMinimumWidth(0)
        identity = QVBoxLayout()
        identity.addWidget(title)
        identity.addWidget(self.file_name)
        heading.addLayout(identity, 1)
        self.original_result = QLabel()
        self.original_result.setTextFormat(Qt.RichText)
        self.original_result.setText(tr('原测试结果：') + _result_token('--'))
        heading.addWidget(self.original_result, 0, Qt.AlignRight | Qt.AlignTop)
        layout.addLayout(heading)
        body = QHBoxLayout()
        self.navigation = QListWidget()
        self.navigation.setHorizontalScrollBar(WorkbenchHorizontalScrollBar(
            self.navigation, object_name='workbenchPlotHorizontalScrollBar'))
        self.navigation.currentItemChanged.connect(self._item_changed)
        body.addWidget(self.navigation)
        right = QVBoxLayout()
        self.channel_selector = QComboBox()
        self.channel_selector.setMinimumContentsLength(8)
        self.channel_selector.currentIndexChanged.connect(self._channel_changed)
        self.channel_selector.hide()
        self.channel_selector.setAccessibleName(tr('图形通道'))
        self.channel_selector.setToolTip(tr('选择图形显示的通道'))
        self.channel_label = QLabel(tr('图形通道：'))
        self.channel_label.setBuddy(self.channel_selector)
        self.channel_label.hide()
        self.current_result = QLabel()
        self.current_result.setTextFormat(Qt.RichText)
        self.current_result.setWordWrap(True)
        self.current_result.hide()
        self.status = QLabel(tr('待分析'))
        self.status_detail = QLabel()
        self.status_detail.setWordWrap(True)
        self.status_detail.setTextInteractionFlags(Qt.TextSelectableByMouse)
        status_row = QHBoxLayout()
        status_row.addWidget(self.status)
        status_row.addWidget(self.current_result, 1)
        status_row.addStretch()
        status_row.addWidget(self.channel_label)
        status_row.addWidget(self.channel_selector)
        right.addLayout(status_row)
        right.addWidget(self.status_detail)
        self.condition_selector = QComboBox()
        self.condition_selector.hide()
        self.condition_selector.activated[int].connect(self._choose_condition)
        right.addWidget(self.condition_selector, 0, Qt.AlignLeft)
        self.retry_button = QPushButton(tr('重试'))
        self._analysis_retry = False
        self._waveform_retry = False
        self.retry_button.setAutoDefault(False)
        self.retry_button.clicked.connect(self._request_retry)
        self.retry_button.hide()
        right.addWidget(self.retry_button, 0, Qt.AlignLeft)
        self.content_scroll = QScrollArea()
        self.content_scroll.setWidgetResizable(True)
        self.content_scroll.setMinimumWidth(0)
        scrollbar = self.content_scroll.verticalScrollBar()
        scrollbar.setObjectName('workbenchStationVerticalScrollBar')
        scrollbar.setStyleSheet(stylesheet(MOTOR_WORKBENCH_SCROLLBAR_STYLE))
        right.addWidget(self.content_scroll, 1)
        body.addLayout(right, 1)
        layout.addLayout(body, 1)
        self.read_only_note = QLabel(tr('按打开时当前配置分析，仅用于查看'))
        self.read_only_note.setStyleSheet(stylesheet('color:#617183;'))
        layout.addWidget(self.read_only_note)
        screen = parent.screen() if parent is not None else QApplication.primaryScreen()
        available = screen.availableGeometry()
        self.resize(min(1220, available.width() - 20), min(740, available.height() - 50))

    def show_record(self, record):
        self._full_file_name = record.file_name
        self.file_name.setToolTip(record.file_name)
        self._elide_filename()
        self.original_result.setText(tr('原测试结果：') + _result_token(record.result))

    def _showing_waveform(self):
        row = self.navigation.currentItem()
        return row is not None and isinstance(row.data(Qt.UserRole), WaveformGroup)

    def _request_retry(self):
        if self._showing_waveform() and self._waveform_retry:
            self.waveform_retry_requested.emit()
        else:
            self.retry_requested.emit()

    def set_retry_available(self, available, *, waveform=False, include_analysis=False):
        if waveform:
            self._waveform_retry = available
            available = available or (include_analysis and self._analysis_retry)
        else:
            self._analysis_retry = available
        if waveform == self._showing_waveform():
            self.retry_button.setVisible(available)

    def show_condition_choices(self, choices):
        self.condition_selector.clear()
        self.condition_selector.addItem(tr('选择当前配置中的工况'))
        for condition_id, name, queue in choices:
            self.condition_selector.addItem(f'{name} · {queue}', condition_id)
        self.condition_selector.show()

    def _choose_condition(self, index):
        condition_id = self.condition_selector.itemData(index)
        if condition_id:
            self.condition_selector.hide()
            self.condition_selected.emit(condition_id)

    def show_judgements(self, judgements):
        """Display each returned judgement without deriving an aggregate."""
        multi = len(judgements) > 1
        values = [(f'CH{channel} ' if multi else '') + _result_token(value)
                  for channel, value in judgements]
        self.current_result.setText(tr('判定结果：') + '  ·  '.join(values) if values else '')
        self.current_result.setVisible(bool(values))

    def _elide_filename(self):
        self.file_name.setText(self.file_name.fontMetrics().elidedText(
            self._full_file_name, Qt.ElideMiddle, max(0, self.file_name.width())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._elide_filename()
        self._fit_navigation()

    def _fit_navigation(self):
        # Include the native item padding and leave room for a vertical scrollbar.
        nav = self.navigation
        preferred = nav.sizeHintForColumn(0) + 2 * nav.frameWidth() + nav.verticalScrollBar().sizeHint().width()
        # Populating the list invalidates the layout geometry until the next Qt event.
        layout = self.layout()
        margins = layout.contentsMargins()
        body_width = self.contentsRect().width() - margins.left() - margins.right() - layout.spacing()
        nav.setFixedWidth(min(max(250, preferred), max(120, body_width // 3)))

    def add_waveform_item(self, group):
        # Keep preview keys distinct from user-defined analysis names.
        title = tr('麦克风时域波形') if group is WaveformGroup.MICROPHONE else tr('振动时域波形')
        row = QListWidgetItem(title)
        row.setData(Qt.UserRole, group)
        self.navigation.addItem(row)
        self._fit_navigation()

    def set_analysis_items(self, items):
        self.navigation.clear()
        for item in items:
            row = QListWidgetItem(f'{analysis_item_name(item.config_key)}  ·  {item.analysis_type}')
            row.setData(Qt.UserRole, item.config_key)
            row.setToolTip(row.text())
            self.navigation.addItem(row)
        if self.navigation.count():
            self.navigation.setCurrentRow(0)
        self._fit_navigation()

    def _item_changed(self, current, previous):
        if not self._showing_waveform():
            self.retry_button.setVisible(self._analysis_retry)
        if current is not None:
            self.item_selected.emit(current.data(Qt.UserRole))

    def set_channels(self, channels, selected_index=None, *, allow_all=False):
        """Populate the graph selector without changing the presentation state."""
        self.channel_selector.blockSignals(True)
        self.channel_selector.clear()
        if allow_all:
            self.channel_selector.addItem(tr('全部通道'), None)
        for channel in channels:
            label = f'CH{channel.wav_channel}'
            if channel.name and channel.name != label:
                label += f' · {channel.name}'
            self.channel_selector.addItem(label, channel.channel_index)
        index = self.channel_selector.findData(selected_index)
        self.channel_selector.setCurrentIndex(max(0, index) if channels else -1)
        self.channel_selector.blockSignals(False)
        self.channel_selector.setVisible(len(channels) > 1)
        self.channel_label.setVisible(len(channels) > 1)

    def _channel_changed(self, index):
        if index >= 0:
            self.channel_selected.emit(self.channel_selector.itemData(index))

    def show_status(self, text, detail=''):
        self.show_judgements(())
        self.set_content(None)
        self.set_channels(())
        self.status.setText(tr(text))
        self.status_detail.setText(tr(detail))
        self.status_detail.setVisible(bool(detail))

    def set_content(self, widget):
        old = self.content_scroll.takeWidget()
        self.content = widget
        self._content_owner['content'] = widget
        if old is not None:
            if hasattr(old, 'dispose'):
                old.dispose()
            old.hide()
            old.setParent(None)
            old.deleteLater()
        if widget is not None:
            self.content_scroll.setWidget(widget)

    def _notify_closed(self):
        if not self._closed:
            self._closed = True
            self.set_content(None)
            self.view_closed.emit()

    def done(self, result):
        self._notify_closed()
        super().done(result)

    def closeEvent(self, event):
        self._notify_closed()
        super().closeEvent(event)
