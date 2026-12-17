"""Select the visible WAV channels from a station chart's legend."""

from PyQt5.QtCore import QPoint, QSettings, QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainter, QPolygon
from PyQt5.QtWidgets import QCheckBox, QMenu, QToolButton, QVBoxLayout, QWidget, QWidgetAction

from ui.i18n import tr
from ui.sequence.station_plot_legend import legend_pen_icon


def channel_preferences():
    return QSettings(QSettings.IniFormat, QSettings.UserScope, 'HSDK', 'WorkbenchPlotChannels')


class PlotChannelSelector(QToolButton):
    selection_changed = pyqtSignal()

    def __init__(self, channel_pens, template, key, parent):
        super().__init__(parent)
        self.channel_pens = channel_pens
        self.channels = tuple(sorted(channel_pens))
        self.key = key
        self.setAccessibleName(tr('显示通道'))
        self.setToolTip(tr('选择显示通道'))
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAutoRaise(True)
        self.popup = QMenu(self)
        self.popup.setStyleSheet('QMenu { background: white; border: 1px solid #C5D3E1; padding: 1px; }')
        panel = QWidget(self.popup)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(1)
        if len(self.channels) > 2:
            select_all = QToolButton(panel)
            select_all.setText(tr('全选'))
            select_all.setAutoRaise(True)
            select_all.clicked.connect(lambda: self._save_selection(self.channels))
            layout.addWidget(select_all, alignment=Qt.AlignLeft)
        self.channel_buttons = {}
        for ch in self.channels:
            checkbox = QCheckBox(f'CH{ch}', panel)
            checkbox.setIcon(legend_pen_icon(channel_pens[ch]))
            checkbox.setIconSize(QSize(28, 14))
            checkbox.setStyleSheet(
                'QCheckBox { font-size: 13px; color: #34516C; padding: 3px; spacing: 6px; }'
                'QCheckBox:hover { background: #EDF3F9; }')
            checkbox.clicked.connect(self._choose_checked)
            layout.addWidget(checkbox)
            self.channel_buttons[ch] = checkbox
        content = QWidgetAction(self.popup)
        content.setDefaultWidget(panel)
        self.popup.addAction(content)
        self.clicked.connect(self._open_popup)
        self.popup.aboutToHide.connect(self.update)
        default = ('all' if template['show_all_analyzed_channels'] else
                   ','.join(map(str, template['display_wav_channels'])))
        saved = channel_preferences().value(key, default, type=str)
        self.set_selection(self.channels if saved == 'all' else
                           [ch for ch in self.channels if str(ch) in saved.split(',')])

    def paintEvent(self, event):
        if self.text():
            super().paintEvent(event)
            return
        # The legend paints the swatches and labels beneath this click target.
        painter = QPainter(self)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor('#456580' if self.hasFocus() else '#70869B'))
        x, y = self.width() - 7, self.height() // 2
        direction = -1 if self.popup.isVisible() else 1
        painter.drawPolygon(QPolygon([QPoint(x - 4, y - 2 * direction),
                                      QPoint(x + 4, y - 2 * direction), QPoint(x, y + 2 * direction)]))
        painter.end()

    def _open_popup(self):
        x = self.width() - self.popup.sizeHint().width()
        self.popup.popup(self.mapToGlobal(QPoint(x, self.height())))
        next(box for box in self.channel_buttons.values() if box.isEnabled()).setFocus()
        self.update()

    def _choose_checked(self):
        self._save_selection([ch for ch, box in self.channel_buttons.items() if box.isChecked()])

    def _save_selection(self, channels):
        self.set_selection(channels)
        value = 'all' if self.selected == self.channels else ','.join(map(str, self.selected))
        channel_preferences().setValue(self.key, value)
        self.selection_changed.emit()

    def set_selection(self, channels):
        self.selected = tuple(ch for ch in self.channels if ch in channels) or self.channels
        for ch, box in self.channel_buttons.items():
            box.setChecked(ch in self.selected)
            box.setEnabled(self.selected != (ch,))
            box.setToolTip(tr('至少保留一路通道') if self.selected == (ch,) else '')
