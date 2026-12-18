"""Reusable preset curve-color controls and schematic preview."""

from ui.i18n import tr
from ui.appearance.typography import stylesheet
from functools import partial

from PyQt5.QtCore import QSize, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from base.analysis_curve_style import ChannelCurveStyle, resolve_channel_styles, show_threshold_lines
from consts import ui_style_const
from consts.acoustic_analysis.curve_style_consts import (
    CURVE_COLOR_FIELDS,
    LOWER_LIMIT_COLOR,
    MAIN_CURVE_COLOR,
    PRESET_CURVE_COLORS,
    UPPER_LIMIT_COLOR,
)
from ui.config_dialog_base import ConfigDialogBase
from ui.dialog_enter_policy import install_dialog_enter_policy
from ui.curve_style import (
    build_curve_color_config,
    normalize_curve_color,
    resolve_curve_colors,
)
from ui.custom_ui_widget.widgets import CheckBox, ComboBox, Label, PushButton
from ui.plotting.renderers import PEN_STYLES


_LINE_NAMES = {'solid': '实线', 'dashed': '虚线', 'dotted': '点线', 'dash_dot': '点划线'}


def _line_icon(color, style):
    sample = QPixmap(34, 14)
    sample.fill(Qt.transparent)
    painter = QPainter(sample)
    painter.setPen(QPen(QColor(color), 2, PEN_STYLES[style]))
    painter.drawLine(0, 7, 33, 7)
    painter.end()
    return QIcon(sample)


class PresetColorDialog(ConfigDialogBase):
    """Small preset-only palette dialog."""

    def __init__(self, current_color, parent=None):
        super().__init__(parent)
        self.selected_color = current_color
        self._current_color = current_color
        self._color_buttons = {}
        self._color_names = {color: name for name, color in PRESET_CURVE_COLORS}
        self.setWindowTitle(tr('选择预设颜色'))
        self.setModal(True)
        self._init_ui()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        self.palette_layout = self._create_palette_layout()
        layout.addLayout(self.palette_layout)
        self.cancel_button = PushButton(tr('取消'), self)
        self.confirm_button = PushButton(tr('确认'), self)
        self.confirm_button.setDefault(True)
        self.cancel_button.clicked.connect(self.reject)
        self.confirm_button.clicked.connect(self.accept)
        self.footer_layout = QHBoxLayout()
        self.footer_layout.setSpacing(16)
        self.footer_layout.addStretch()
        self.footer_layout.addWidget(self.cancel_button)
        self.footer_layout.addWidget(self.confirm_button)
        layout.addLayout(self.footer_layout)
        install_dialog_enter_policy(self, self.confirm_button)

    def _create_palette_layout(self):
        grid = QGridLayout()
        grid.setSpacing(5)
        for index, (name, color) in enumerate(PRESET_CURVE_COLORS):
            button = self._create_color_button(name, color)
            grid.addWidget(button, index // 8, index % 8)
        return grid

    def _create_color_button(self, name, color):
        button = QPushButton(self)
        button.setFixedSize(40, 28)
        is_selected = color == self._current_color
        button.setAccessibleName(tr(name))
        self._apply_button_state(button, name, color, is_selected)
        button.clicked.connect(partial(self._select_color, color))
        self._color_buttons[color] = button
        return button

    def _apply_button_state(self, button, name, color, is_selected):
        button.setText("✓" if is_selected else "")
        button.setToolTip(f"{tr(name)} {color}" + (tr('（当前选择）') if is_selected else ""))
        button.setProperty("selectedColor", is_selected)
        button.setStyleSheet(stylesheet(self._color_button_stylesheet(color, is_selected)))

    @staticmethod
    def _color_button_stylesheet(color, is_selected):
        border = (
            "4px solid #FFD400"
            if is_selected
            else f"1px solid {ui_style_const.COLOR_TEXT_MUTED}"
        )
        text_color = PresetColorDialog._checkmark_color(color)
        return (
            f"background-color: {color}; border: {border}; border-radius: 6px; "
            f"color: {text_color}; font-size: 17px; font-weight: 700;"
        )

    @staticmethod
    def _checkmark_color(color):
        red = int(color[1:3], 16)
        green = int(color[3:5], 16)
        blue = int(color[5:7], 16)
        luminance = red * 0.299 + green * 0.587 + blue * 0.114
        return (
            ui_style_const.COLOR_TEXT
            if luminance > 150
            else ui_style_const.COLOR_CARD_BG
        )

    def _select_color(self, color):
        previous_color = self.selected_color
        self.selected_color = color
        if previous_color in self._color_buttons:
            previous_button = self._color_buttons[previous_color]
            previous_name = self._color_names[previous_color]
            self._apply_button_state(previous_button, previous_name, previous_color, False)
        current_button = self._color_buttons[color]
        self._apply_button_state(current_button, self._color_names[color], color, True)


class CurveColorPreviewWidget(QWidget):
    """Fixed schematic preview for the three configurable curves."""

    def __init__(self, colors, parent=None):
        super().__init__(parent)
        self._colors = dict(colors)
        self.channel_styles = ()
        self.show_limits = True
        self.setMinimumSize(260, 130)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_colors(self, colors):
        self._colors = dict(colors)
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        canvas = self.rect().adjusted(1, 1, -1, -1)
        painter.fillRect(canvas, QColor(ui_style_const.COLOR_CARD_BG))
        painter.setPen(QPen(QColor(ui_style_const.COLOR_BORDER), 1))
        painter.drawRoundedRect(canvas, 6, 6)
        if self.show_limits:
            self._draw_limit_lines(painter, canvas)
        styles = self.channel_styles or (ChannelCurveStyle(self._colors[MAIN_CURVE_COLOR], 'solid'),)
        for i, style in enumerate(styles):
            offset = 0 if len(styles) == 1 else (i / (len(styles) - 1) - .5) * 24
            self._draw_main_curve(painter, canvas, style, offset)
        painter.end()

    def _draw_limit_lines(self, painter, canvas):
        left = canvas.left() + 14
        right = canvas.right() - 14
        upper_y = canvas.top() + 30
        lower_y = canvas.bottom() - 30
        upper_pen = QPen(QColor(self._colors[UPPER_LIMIT_COLOR]), 2, Qt.DashLine)
        lower_pen = QPen(QColor(self._colors[LOWER_LIMIT_COLOR]), 2, Qt.DashLine)
        painter.setPen(upper_pen)
        painter.drawLine(left, upper_y, right, upper_y)
        painter.setPen(lower_pen)
        painter.drawLine(left, lower_y, right, lower_y)

    def _draw_main_curve(self, painter, canvas, style, offset):
        left = canvas.left() + 14
        right = canvas.right() - 14
        middle = canvas.center().y()
        width = right - left
        path = QPainterPath()
        path.moveTo(left, middle + 7 + offset)
        path.cubicTo(left + width * .18, middle - 25 + offset, left + width * .32, middle + 23, left + width * .5, middle - offset)
        path.cubicTo(left + width * .68, middle - 23 - offset, left + width * .82, middle + 25, right, middle - 7 + offset)
        painter.setPen(QPen(QColor(style.color), 3, PEN_STYLES[style.line_style]))
        painter.drawPath(path)


class CurveColorConfigWidget(QWidget):
    """Color controls shared by analysis configuration dialogs."""

    colors_changed = pyqtSignal(dict)
    expanded_changed = pyqtSignal(bool)

    def __init__(self, load_config=None, parent=None, *, wav_channels=None):
        super().__init__(parent)
        self.load_config = load_config or {}
        self._colors = resolve_curve_colors(self.load_config)
        self._color_buttons = {}
        self._channel_combos = {}
        self._styles = {}
        self._channels = tuple(wav_channels or ())
        self._init_ui()
        if self._channels:
            self.set_channels(self._channels)
        self.show_threshold_lines_box.toggled.connect(self._refresh_preview)
        self._refresh_preview()

    def _init_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.expand_button = self._create_expand_button()
        layout.addWidget(self.expand_button)
        self.content_widget = self._create_content_widget()
        layout.addWidget(self.content_widget)
        self.set_expanded(False)

    def _create_expand_button(self):
        button = QToolButton(self)
        button.setText(tr('曲线显示设置'))
        button.setCheckable(True)
        button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        button.setCursor(Qt.PointingHandCursor)
        button.setStyleSheet(
            stylesheet(f"color: {ui_style_const.COLOR_TEXT}; "
            "font-size: 16px; font-weight: 600; border: none;")
        )
        button.toggled.connect(self.set_expanded)
        return button

    def _create_content_widget(self):
        content_widget = QWidget(self)
        layout = QVBoxLayout(content_widget)
        layout.setContentsMargins(16, 2, 0, 0)
        layout.setSpacing(10)
        if self._channels:
            self._channel_table = QWidget(content_widget)
            self._grid = QGridLayout(self._channel_table)
            self._grid.setContentsMargins(0, 0, 0, 0)
            self._grid.setColumnStretch(0, 1)
            self._grid.setHorizontalSpacing(16)
            self._grid.setVerticalSpacing(6)
            layout.addWidget(self._channel_table)
        self.show_threshold_lines_box = CheckBox(tr("显示阈值线"), content_widget)
        self.show_threshold_lines_box.setStyleSheet(
            stylesheet(f"color: {ui_style_const.COLOR_TEXT}; "
            "font-size: 15px; font-weight: 400;")
        )
        self.show_threshold_lines_box.setChecked(show_threshold_lines(self.load_config))
        self.show_threshold_lines_box.setToolTip(tr('控制各分析图的阈值线显示，不影响判定及超限高亮。'))
        layout.addWidget(self.show_threshold_lines_box)
        for key, label in CURVE_COLOR_FIELDS:
            if self._channels and key == MAIN_CURVE_COLOR:
                continue
            layout.addLayout(self._create_color_row(key, label))
        layout.addWidget(self._create_label(tr("示意预览"), True))
        self.preview_widget = CurveColorPreviewWidget(self._colors, content_widget)
        layout.addWidget(self.preview_widget)
        return content_widget

    def set_expanded(self, expanded):
        expanded = bool(expanded)
        if self.expand_button.isChecked() != expanded:
            self.expand_button.setChecked(expanded)
            return
        self._apply_expanded(expanded)

    def _apply_expanded(self, expanded):
        self.expand_button.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.content_widget.setVisible(expanded)
        self.updateGeometry()
        self.expanded_changed.emit(expanded)

    def is_expanded(self):
        return not self.content_widget.isHidden()

    def _create_label(self, text, preview=False):
        label = Label(tr(text), self)
        if preview:
            label.setObjectName("curveColorPreviewLabel")
            label.setStyleSheet(
                stylesheet(f"color: {ui_style_const.COLOR_TEXT}; "
                "font-size: 15px; font-weight: 500;")
            )
        else:
            label.setObjectName("curveColorFieldLabel")
            label.setStyleSheet(
                stylesheet(f"color: {ui_style_const.COLOR_TEXT}; "
                "font-size: 15px; font-weight: 400;")
            )
        return label

    def _create_color_row(self, key, label):
        row = QHBoxLayout()
        row.addWidget(self._create_label(label))
        row.addStretch()
        row.addWidget(self._create_color_button(key))
        return row

    def _create_color_button(self, key):
        button = QPushButton(self)
        if key == MAIN_CURVE_COLOR:
            button.setFixedSize(72, 30)
        else:
            button.setFixedSize(54, 24)
        button.setCursor(Qt.PointingHandCursor)
        button.setToolTip(tr('点击选择预设颜色'))
        button.clicked.connect(partial(self._choose_color, key))
        self._color_buttons[key] = button
        self._update_button(key)
        return button

    def set_channels(self, wav_channels):
        self._channels = tuple(sorted(wav_channels))
        saved = dict(self.get_config()['display'])
        self._styles.update(resolve_channel_styles({'display': saved}, self._channels))
        while self._grid.count():
            widget = self._grid.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self._channel_combos.clear()
        for key in list(self._color_buttons):
            if isinstance(key, int):
                del self._color_buttons[key]
        for column, label in enumerate((tr('通道'), tr('颜色'), tr('线型'))):
            self._grid.addWidget(self._create_label(label), 0, column)
        for row, channel in enumerate(self._channels, 1):
            self._grid.addWidget(self._create_label(f'CH{channel}'), row, 0)
            self._grid.addWidget(self._create_color_button(channel), row, 1)
            combo = ComboBox(self)
            combo.setAccessibleName(tr('CH{channel} 线型').format(channel=channel))
            combo.setStyleSheet('QComboBox { font-size: 15px; min-height: 22px; '
                                'max-height: 22px; padding: 0px 8px; }')
            combo.setIconSize(QSize(24, 12))
            combo.setSizeAdjustPolicy(ComboBox.AdjustToContents)
            combo.setMinimumWidth(126)
            for style, name in _LINE_NAMES.items():
                combo.addItem(_line_icon(self._styles[channel].color, style), tr(name), style)
            combo.setCurrentIndex(combo.findData(self._styles[channel].line_style))
            combo.currentIndexChanged.connect(partial(self._set_channel_line, channel, combo))
            self._grid.addWidget(combo, row, 2)
            self._channel_combos[channel] = combo
        self._refresh_preview()
        self.expanded_changed.emit(self.is_expanded())

    def _set_channel_line(self, channel, combo, index):
        self._styles[channel] = self._styles[channel]._replace(line_style=combo.itemData(index))
        self._refresh_preview()

    def _refresh_preview(self):
        self.preview_widget.channel_styles = tuple(self._styles[ch] for ch in self._channels)
        self.preview_widget.show_limits = self.show_threshold_lines_box.isChecked()
        self.preview_widget.set_colors(self.colors())

    def _choose_color(self, key):
        color = self._styles[key].color if isinstance(key, int) else self.colors()[key]
        dialog = PresetColorDialog(color, self)
        if dialog.exec_() == QDialog.Accepted and dialog.selected_color:
            self.set_color(key, dialog.selected_color)

    def set_color(self, key, color):
        if self._channels and key == MAIN_CURVE_COLOR:
            key = self._channels[0]
        if isinstance(key, int):
            color = normalize_curve_color(color, self._styles[key].color)
            self._styles[key] = self._styles[key]._replace(color=color)
            combo = self._channel_combos[key]
            for index in range(combo.count()):
                combo.setItemIcon(index, _line_icon(color, combo.itemData(index)))
            self._update_button(key)
            self._refresh_preview()
            self.colors_changed.emit(self.colors())
            return
        if key not in self._colors:
            raise KeyError(f"Unknown curve color key: {key}")
        normalized = normalize_curve_color(color, self._colors[key])
        if normalized == self._colors[key]:
            return
        self._colors[key] = normalized
        self._update_button(key)
        self._refresh_preview()
        self.colors_changed.emit(self.colors())

    def _update_button(self, key):
        channel = isinstance(key, int)
        color = self._styles[key].color if channel else self._colors[key]
        button = self._color_buttons[key]
        label = tr("CH{key} 颜色").format(key=key) if channel else tr(dict(CURVE_COLOR_FIELDS)[key])
        button.setAccessibleName(f"{label} {color}")
        if channel:
            names = {value: name for name, value in PRESET_CURVE_COLORS}
            button.setToolTip(tr("{name} · 点击更改").format(name=tr(names.get(color, color))))
        button.setStyleSheet(
            stylesheet(f"""
            QPushButton {{
                background-color: {color};
                border: 1px solid {ui_style_const.COLOR_TEXT_MUTED};
                border-radius: 5px;
            }}
            QPushButton:hover {{
                border: 2px solid {ui_style_const.COLOR_PRIMARY};
            }}
            QPushButton:pressed {{
                border: 2px solid {ui_style_const.COLOR_PRIMARY_HOVER};
            }}
            """)
        )

    def colors(self):
        colors = dict(self._colors)
        if self._channels and self._channels[0] in self._styles:
            colors[MAIN_CURVE_COLOR] = self._styles[self._channels[0]].color
        return colors

    def get_config(self):
        config = build_curve_color_config(self.load_config, self.colors())
        if self._styles:
            existing = config['display'].get('channel_curve_styles')
            saved = dict(existing) if isinstance(existing, dict) else {}
            saved.update({str(ch): style._asdict() for ch, style in self._styles.items()})
            config['display']['channel_curve_styles'] = saved
        config["display"]["show_threshold_lines"] = self.show_threshold_lines_box.isChecked()
        return config
