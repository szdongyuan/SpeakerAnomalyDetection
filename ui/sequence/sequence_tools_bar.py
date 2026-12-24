from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QIcon, QPainter
from PyQt5.QtWidgets import QHBoxLayout, QFrame, QWidget

from base.language_manager import english_active, translate
from consts import ui_style_const
from ui.industrial_theme import TOOLBAR
from ui.custom_ui_widget.widgets import CheckBox, ComboBox, LineEdit, Label, PushButton
from ui.ui_src import ui_resources


class SequenceToolsBar(QWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)

        self.icon_size = ui_style_const.scale_size_px(20)
        self.icon_button_width = ui_style_const.scale_size_px(40)
        self.button_width = ui_style_const.scale_size_px(100)
        self.label_height = ui_style_const.scale_size_px(40)
        self.lineedit_height = ui_style_const.scale_size_px(35)
        self.lineedit_width = ui_style_const.scale_size_px(110)
        self.lineedit_margin = ui_style_const.scale_size_px(10)
        self.lineedit_spacing = ui_style_const.scale_size_px(10)

        self.player_btn = PushButton()
        self.replayer_btn = PushButton()
        self.tcp_btn = PushButton()
        self.data_btn = PushButton()
        self.using_file_combobox = ComboBox()
        self.lineedit_type = LineEdit()
        self.lineedit_count = LineEdit()
        self.lineedit_s_or_n = LineEdit()
        self.barcode_scanner_box = CheckBox("S/N：")
        self.sn_regex_manage_btn = PushButton(translate("校验规则"))

        self.init_ui()

    def init_ui(self):
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setObjectName("SequenceToolsBar")
        self.set_play_btn()
        self.set_replay_btn()
        self.set_data_btn()
        self.set_tcp_btn()
        self.set_sn_regex_manage_btn()
        self.setStyleSheet(TOOLBAR)
        self.player_btn.setProperty("primary", True)
        self._buttons = (self.player_btn, self.replayer_btn, self.data_btn, self.tcp_btn)
        layout = QHBoxLayout(self)
        layout.setSpacing(6)
        for button in self._buttons:
            layout.addWidget(button)
        divider = QFrame()
        divider.setFrameShape(QFrame.VLine)
        layout.addWidget(divider)
        layout.addLayout(self.create_using_file_combobox(), 3)
        layout.addLayout(self.create_mode_type_layout(), 2)
        layout.addLayout(self.create_mode_count_layout(), 1)
        layout.addLayout(self.create_barcode_scanner_layout(), 3)
        layout.setContentsMargins(14, 10, 14, 10)
        self._sync_captions()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if english_active():
            compact = self.width() < 1180
            self.config_label.setText(translate("配置") if compact else translate("使用配置："))
            self.model_label.setText(translate("型号") if compact else translate(" 型 号："))
        self._sync_captions()

    def _sync_captions(self):
        wide = self.width() >= (1410 if english_active() else 1220)
        for button in self._buttons:
            button.setAccessibleName(button.toolTip())
            text = "TCP" if button is self.tcp_btn else button.toolTip()
            button.setText(text if wide else "")

    def update_capture_caption(self, mode, recording=False):
        if recording:
            caption = translate("测试中")
        elif mode in ("IMPORT_AUDIO", "IMPORT_STIMULUS_AUDIO"):
            caption = translate("导入音频")
        else:
            caption = translate("开始测试")
        self.player_btn.setIcon(self._busy_icon if recording else self._start_icon)
        self.player_btn.setToolTip(caption)
        self._sync_captions()

    def set_play_btn(self):
        self.player_btn.setFixedHeight(self.label_height)
        self.player_btn.setMinimumWidth(self.icon_button_width)
        self.player_btn.setToolTip(translate("开始测试"))
        icon = QIcon(":/ui/icon/play.png")
        pixmap = icon.pixmap(self.icon_size, self.icon_size)
        if not pixmap.isNull():
            painter = QPainter(pixmap)
            painter.setCompositionMode(QPainter.CompositionMode_SourceIn)
            painter.fillRect(pixmap.rect(), Qt.white)
            painter.end()
            icon.addPixmap(pixmap, QIcon.Normal)
        self._start_icon = icon
        self._busy_icon = QIcon(":/ui/icon/pause.png")
        self.player_btn.setIcon(self._start_icon)
        self.player_btn.setIconSize(QSize(self.icon_size, self.icon_size))

    def set_replay_btn(self):
        self.replayer_btn.setFixedHeight(self.label_height)
        self.replayer_btn.setMinimumWidth(self.icon_button_width)
        self.replayer_btn.setToolTip(translate("重新测试"))
        self.replayer_btn.setDisabled(True)
        self.replayer_btn.setIcon(QIcon(":/ui/icon/replay.png"))
        size = self.icon_size
        self.replayer_btn.setIconSize(QSize(size, size))

    def set_data_btn(self):
        self.data_btn.setFixedHeight(self.label_height)
        self.data_btn.setMinimumWidth(self.icon_button_width)
        self.data_btn.setToolTip(translate("分析"))
        self.data_btn.setEnabled(False)
        self.data_btn.setIcon(QIcon(":/ui/icon/data.png"))
        self.data_btn.setIconSize(QSize(self.icon_size, self.icon_size))

    def set_tcp_btn(self):
        self.tcp_btn.setFixedHeight(self.label_height)
        self.tcp_btn.setMinimumWidth(self.icon_button_width)
        self.tcp_btn.setToolTip(translate("tcp配置"))
        self.tcp_btn.setIcon(QIcon(":/ui/icon/network.png"))
        self.tcp_btn.setIconSize(QSize(self.icon_size, self.icon_size))

    def set_sn_regex_manage_btn(self):
        self.sn_regex_manage_btn.setFixedHeight(self.lineedit_height)
        self.sn_regex_manage_btn.setMinimumWidth(self.button_width)
        self.sn_regex_manage_btn.setToolTip(translate("SN 正则规则管理"))

    def _field_label(self, text):
        label = Label(text.replace(" ", "") if not text.isascii() else text)
        label.setFixedHeight(self.label_height)
        if english_active():
            label.setContentsMargins(0, 0, ui_style_const.scale_size_px(5), 0)
        return label

    def create_using_file_combobox(self):
        self.config_label = self._field_label(translate("使用配置："))
        self.using_file_combobox.setFixedHeight(self.lineedit_height)
        self.using_file_combobox.setMinimumWidth(self.lineedit_width)
        vertical_line = QFrame()
        vertical_line.setFrameShape(QFrame.VLine)

        using_file_combobox_layout = self.create_part_layout()
        using_file_combobox_layout.addWidget(self.config_label)
        using_file_combobox_layout.addWidget(self.using_file_combobox, 1)
        using_file_combobox_layout.addSpacing(10)
        using_file_combobox_layout.addWidget(vertical_line)

        return using_file_combobox_layout

    def create_mode_type_layout(self):
        self.model_label = self._field_label(translate(" 型 号："))
        self.lineedit_type.setFixedHeight(self.lineedit_height)
        if english_active():
            self.lineedit_type.setMinimumWidth(self.lineedit_width)
        self.lineedit_type.setAlignment(Qt.AlignCenter)
        vertical_line = QFrame()
        vertical_line.setFrameShape(QFrame.VLine)

        mode_type_layout = self.create_part_layout()
        mode_type_layout.addWidget(self.model_label)
        mode_type_layout.addWidget(self.lineedit_type)
        mode_type_layout.addSpacing(10)
        mode_type_layout.addWidget(vertical_line)

        return mode_type_layout

    def create_barcode_scanner_layout(self):
        self.barcode_scanner_box.setChecked(False)
        self.lineedit_s_or_n.setDisabled(True)
        self.lineedit_s_or_n.setFixedHeight(self.lineedit_height)
        self.lineedit_s_or_n.setAlignment(Qt.AlignCenter)

        barcode_scanner_layout = self.create_part_layout()
        barcode_scanner_layout.addWidget(self.barcode_scanner_box)
        barcode_scanner_layout.addWidget(self.lineedit_s_or_n)
        barcode_scanner_layout.addSpacing(10)
        barcode_scanner_layout.addWidget(self.sn_regex_manage_btn)

        return barcode_scanner_layout

    def create_mode_count_layout(self):
        label_count = self._field_label(translate(" 计 数："))
        self.lineedit_count.setFixedHeight(self.lineedit_height)
        self.lineedit_count.setMaximumWidth(88)
        self.lineedit_count.setAlignment(Qt.AlignCenter)
        vertical_line = QFrame()
        vertical_line.setFrameShape(QFrame.VLine)

        mode_count_layout = self.create_part_layout()
        mode_count_layout.addWidget(label_count)
        mode_count_layout.addWidget(self.lineedit_count)
        mode_count_layout.addSpacing(10)
        mode_count_layout.addWidget(vertical_line)

        return mode_count_layout

    def create_part_layout(self):
        layout = QHBoxLayout()
        layout.setSpacing(5)
        layout.setContentsMargins(3, 0, 3, 0)

        return layout

    def mouseMoveEvent(self, a0):
        self.setCursor(Qt.ArrowCursor)


if __name__ == "__main__":
    from PyQt5.QtWidgets import QApplication

    app = QApplication([])
    window = SequenceToolsBar()
    window.show()
    app.exec_()
