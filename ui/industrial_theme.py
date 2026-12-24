"""Shared Qt styling and layout helpers for the inspection workspace and editors."""

from PyQt5.QtCore import QEvent, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QIcon, QPainter, QPen
from PyQt5.QtWidgets import QHBoxLayout, QLayout, QScrollArea, QSizeGrip, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from base.language_manager import translate

from ui.custom_ui_widget.widgets import Label


CONTROLS = """
Label, CheckBox, RadioButton, PushButton, ComboBox, SpinBox, DoubleSpinBox, LineEdit,
GroupBox, TreeView, ListView, QToolButton {
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 16px;
    color: #1b304e;
}
PushButton {
    background: white; border: 1px solid #c8d5e6; border-radius: 6px;
    padding: 0 12px; min-height: 34px;
}
PushButton:hover { background: #edf4ff; border-color: #91b5ec; }
PushButton:pressed { background: #dceaff; }
PushButton[primary="true"], PushButton#semanticPrimaryButton {
    background: #175fdd; border-color: #175fdd; color: white; font-weight: 600;
}
PushButton[primary="true"]:hover, PushButton#semanticPrimaryButton:hover { background: #104db9; }
PushButton[danger="true"] { color: #bf3042; border-color: transparent; }
PushButton[danger="true"]:hover { background: #fff0f1; border-color: #efb4bb; }
PushButton:disabled, PushButton[primary="true"]:disabled, PushButton[danger="true"]:disabled,
ComboBox:disabled, LineEdit:disabled, SpinBox:disabled, DoubleSpinBox:disabled {
    background: #f3f6fa; color: #8494a9; border-color: #dce4ef;
}
Label:disabled, CheckBox:disabled, RadioButton:disabled { color: #8394aa; }
ComboBox, LineEdit, SpinBox, DoubleSpinBox {
    background: white; border: 1px solid #c9d5e5; border-radius: 5px;
    min-height: 32px; padding: 0 6px; selection-background-color: #175fdd;
}
ComboBox QLineEdit, SpinBox QLineEdit, DoubleSpinBox QLineEdit {
    background: transparent; border: none; padding: 0; min-height: 0;
}
ComboBox:focus, LineEdit:focus, SpinBox:focus, DoubleSpinBox:focus, PushButton:focus {
    border-color: #2570eb;
}
CheckBox, RadioButton { spacing: 7px; }
CheckBox::indicator, RadioButton::indicator { width: 16px; height: 16px; }
Label[heading="true"] { font-size: 18px; font-weight: 600; color: #18283f; }
QWidget[panel="true"] { background: white; border: 1px solid #d8e1ed; border-radius: 8px; }
QWidget[bar="true"] { background: white; border: none; }
"""

EDITOR = CONTROLS + """
QDialog { background: #f0f4fa; }
QDialog[customFrame="true"] { border: 1px solid #aebed4; border-radius: 0; }
QWidget#DialogTitleBar { background: white; border-bottom: 1px solid #d8e1ed; }
TableView {
    font: 16px "Microsoft YaHei UI"; background: white; color: #1b304e;
    border: 1px solid #d8e1ed; border-radius: 6px; gridline-color: #e2e9f2;
    alternate-background-color: #f7faff; selection-background-color: #e6efff;
    selection-color: #1457bd;
}
TableView::item { padding: 3px 6px; border: none; }
TableView::item:hover { background: #eef5ff; }
QHeaderView::section {
    font: 600 15px "Microsoft YaHei UI"; color: #425a76;
    background: #edf3fc; border: none; border-bottom: 1px solid #d8e1ed; padding: 8px 6px;
}
QTableCornerButton::section { background: #edf3fc; border: none; }
GroupBox {
    background: white; border: 1px solid #d9e2ee; border-radius: 8px;
    margin-top: 0; padding: 30px 8px 6px 8px; font-weight: 600;
}
GroupBox[untitled="true"] { padding-top: 6px; }
GroupBox::title { subcontrol-origin: padding; subcontrol-position: top left; left: 14px; top: 8px; }
QScrollArea { border: none; background: transparent; }
QWidget#ScrollableEditorForm { background: #f0f4fa; }
"""


MESSAGE = EDITOR + """
QMessageBox { background: white; }
QMessageBox QLabel#qt_msgbox_label, QMessageBox QLabel#qt_msgbox_informativelabel {
    font: 16px "Microsoft YaHei UI"; color: #1b304e;
}
QMessageBox QDialogButtonBox { min-width: 370px; }
QMessageBox QPushButton {
    font-family: "Microsoft YaHei UI"; background: white; border: 1px solid #c8d5e6;
    border-radius: 6px; min-height: 34px; min-width: 64px; padding: 0 12px; color: #1b304e;
}
QMessageBox QPushButton:hover { background: #edf4ff; }
QMessageBox QPushButton#okbtn, QMessageBox QPushButton#cancelbtn { font-size: 16px; }
QMessageBox QPushButton#okbtn { background: #175fdd; border-color: #175fdd; color: white; }
QMessageBox QPushButton#okbtn:hover { background: #104db9; }
QMessageBox QPushButton:focus { border-color: #2570eb; }
"""


def panel(layout, *, bar=False):
    widget = QWidget()
    widget.setAttribute(Qt.WA_StyledBackground)
    widget.setProperty("bar" if bar else "panel", True)
    widget.setLayout(layout)
    return widget


class WindowControl(QToolButton):
    """Use the same centered vector strokes for all window controls."""

    def __init__(self, role, parent=None):
        super().__init__(parent)
        self.role = role
        self.setObjectName("Dialog" + role.capitalize())
        self.setFixedSize(36, 34)
        self.setStyleSheet("""
            QToolButton { background: transparent; padding: 0; border: none; border-radius: 5px; }
            QToolButton:hover { background: #eaf1fc; }
            QToolButton:pressed { background: #d9e7fa; }
            QToolButton#DialogClose:hover { background: #c63245; }
            QToolButton#DialogClose:pressed { background: #ac2839; }
            QToolButton:focus { border: 1px solid #8aace2; }
        """)
        self.set_maximized(False)

    def set_maximized(self, maximized):
        self._restore = maximized
        if self.role == "minimize":
            text = translate("最小化")
        elif self.role == "close":
            text = translate("关闭")
        else:
            text = translate("还原") if maximized else translate("最大化")
        self.setToolTip(text)
        self.setAccessibleName(text)
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.translate(self.width() / 2, self.height() / 2)
        color = "#445b78"
        if self.underMouse():
            color = "#ffffff" if self.role == "close" else "#175fdd"
        painter.setPen(QPen(QColor(color), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if self.role == "minimize":
            painter.drawLine(-6, 0, 6, 0)
        elif self.role == "close":
            painter.drawLine(-5, -5, 5, 5)
            painter.drawLine(-5, 5, 5, -5)
        elif self._restore:
            painter.drawLine(-3, -6, 6, -6)
            painter.drawLine(6, -6, 6, 3)
            painter.drawRoundedRect(QRectF(-6, -3, 9, 9), 1, 1)
        else:
            painter.drawRoundedRect(QRectF(-5.5, -5.5, 11, 11), 1, 1)


class DialogTitleBar(QWidget):
    """Single draggable title row shared by frameless dialogs."""

    pressed = pyqtSignal()

    def __init__(self, dialog, *actions, brand=None, minimize=False, maximize=False, resizable=True, on_close=None):
        super().__init__(dialog)
        self.setObjectName("DialogTitleBar")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setFixedHeight(56)
        self._drag_offset = None
        dialog.setProperty("customFrame", True)
        dialog.setContentsMargins(1, 1, 1, 1)
        dialog.setWindowFlag(Qt.FramelessWindowHint)
        row = QHBoxLayout(self)
        row.setContentsMargins(18, 8, 10, 8)
        row.setSpacing(10)
        if brand:
            icon = Label()
            icon.setPixmap(QIcon(":/ui/icon/ting.ico").pixmap(28, 28))
            row.addWidget(icon)
        self.title = Label()
        self.title.setProperty("heading", True)
        self.title.setTextFormat(Qt.PlainText)
        self.title.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.title.setMinimumWidth(85)
        self._set_title(brand or dialog.windowTitle())
        if not brand:
            dialog.windowTitleChanged.connect(self._set_title)
        row.addWidget(self.title, 1)
        for action in actions:
            row.addWidget(action)
        if minimize:
            self._button(row, "minimize", dialog.showMinimized)
        self._maximize_button = None
        if maximize:
            self._maximize_button = self._button(row, "maximize", self._toggle_size)
            self._sync_maximize_button()
        self._button(row, "close", on_close or dialog.close)
        if resizable:
            self.grip = QSizeGrip(dialog)
            self.grip.setFixedSize(14, 14)
            dialog.installEventFilter(self)

    def _set_title(self, text):
        self.title.setText(text or translate("分析配置"))
        self.title.setToolTip(self.title.text())

    def _button(self, layout, role, callback):
        button = WindowControl(role, self)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def _sync_maximize_button(self):
        self._maximize_button.set_maximized(self.window().isMaximized())

    def _toggle_size(self):
        window = self.window()
        if window.isMaximized():
            window.showNormal()
        else:
            window.showMaximized()

    def mouseDoubleClickEvent(self, event):
        if self._maximize_button is not None and event.button() == Qt.LeftButton:
            self._toggle_size()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.WindowStateChange and self._maximize_button is not None:
            self._sync_maximize_button()
        if event.type() in (QEvent.Resize, QEvent.Show):
            self.grip.move(obj.width() - self.grip.width() - 1, obj.height() - self.grip.height() - 1)
            self.grip.raise_()
        return super().eventFilter(obj, event)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self.pressed.emit()
            handle = self.window().windowHandle()
            if not handle or not handle.startSystemMove():
                self._drag_offset = event.globalPos() - self.window().frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None and event.buttons() & Qt.LeftButton:
            self.window().move(event.globalPos() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_offset = None
        super().mouseReleaseEvent(event)


def title_bar(dialog, *actions, **options):
    header = DialogTitleBar(dialog, *actions, **options)
    dialog.layout().setMenuBar(header)
    return header


RESULT = EDITOR + """
QWidget[analysisResult="true"] {
    background: #f0f4fa; border: 1px solid #aebed4;
}
QSplitter::handle { background: #d8e1ed; }
PlotWidget, TableWidget, TextEdit {
    background: white; border: 1px solid #d8e1ed; border-radius: 7px;
}
TableWidget, TextEdit {
    font: 16px "Microsoft YaHei UI"; color: #1b304e;
    gridline-color: #e3eaf4; selection-background-color: #e6efff; selection-color: #1457bd;
}
TableWidget::item { border: none; padding: 0 8px; }
TableWidget::item:selected { background: #e6efff; color: #1457bd; }
Label#overallResultLabel { font-size: 22px; font-weight: bold; padding: 8px; border-radius: 7px; }
Label#overallResultLabel[resultState="ok"] { color: #00815c; background: #e2f7ef; }
Label#overallResultLabel[resultState="ng"] { color: #c83142; background: #ffe9ed; }
"""


def style_result_window(window):
    """Keep result widgets modeless with the same title bar and controls as the workspace."""
    window.setAttribute(Qt.WA_StyledBackground)
    window.setProperty("analysisResult", True)
    window.setStyleSheet(RESULT)
    window.layout().setContentsMargins(12, 12, 12, 12)
    window.layout().setSpacing(10)
    header = title_bar(window, minimize=True, maximize=True)
    header.setFixedHeight(48)
    header.layout().setContentsMargins(18, 6, 10, 6)
    header.layout().setSpacing(4)


def style_result_axes(plot, font_size=14):
    font = QFont("Segoe UI")
    font.setPixelSize(font_size)
    for side in ("bottom", "left"):
        axis = plot.getAxis(side)
        axis.setTickFont(font)
        axis.setPen("#a7b8d1")
        axis.setTextPen("#536780")
        axis.setLabel(axis.labelText, units=axis.labelUnits, unitPrefix=axis.labelUnitPrefix, color="#405573", **{
            "font-family": "Microsoft YaHei UI", "font-size": f"{font_size}px",
        })


def scrollable_editor(dialog, content, footer=None):
    """Keep long forms reachable on smaller screens without scrolling away actions."""
    dialog.setStyleSheet(EDITOR)
    root = QVBoxLayout(dialog)
    root.setContentsMargins(0, 0, 0, 0)
    root.setSpacing(0)
    title_bar(dialog)
    form = QWidget()
    form.setObjectName("ScrollableEditorForm")
    content.setSizeConstraint(QLayout.SetMinimumSize)
    form.setLayout(content)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(form)
    root.addWidget(scroll, 1)
    if footer is not None:
        footer.setContentsMargins(16, 10, 20, 10)
        root.addWidget(panel(footer, bar=True))


def size_editor(dialog, width, height=698):
    """Keep the action bar accessible, including on short laptop displays."""
    available = dialog.screen().availableGeometry()
    dialog.resize(min(width, available.width() - 24), min(height, available.height() - 54))


SHELL = """
QWidget#MainWindow { background: #eff3f8; }
QWidget#TitleWidget, QStatusBar#StatusBar, QMenuBar {
    background: white; border: none; color: #1b304e;
    font: 16px "Microsoft YaHei UI";
}
QWidget#TitleWidget { border-bottom: 1px solid #dae3ee; }
QMenuBar::item:selected { background: #edf4ff; }
Label#AppTitle { font: bold 19px "Microsoft YaHei UI"; color: #172b47; }
Label#SessionUser, QStatusBar#StatusBar Label, QToolButton#TrayPopupButton {
    font: 14px "Microsoft YaHei UI"; color: #465c78;
}
QMenuBar::item { padding: 7px 12px; background: transparent; }
QMenu { background: white; color: #1b304e; font: 16px "Microsoft YaHei UI"; }
QMenu::item { padding: 8px 26px; }
QMenu::item:selected { background: #e4efff; color: #175fdd; }
QMenu::item:disabled { color: #8998ac; }
QStatusBar#StatusBar { border-top: 1px solid #d8e1ed; min-height: 32px; padding: 0 12px; }
QStatusBar::item { border: none; }
"""

TOOLBAR = CONTROLS + """
QWidget#SequenceToolsBar { background: white; border-bottom: 1px solid #dae3ee; }
PushButton { border: none; padding: 0 8px; }
PushButton:disabled { background: transparent; }
PushButton[primary="true"]:disabled { background: #e9eef6; color: #7286a0; }
QFrame[frameShape="5"] { color: #d8e1ed; }
LineEdit[readOnly="true"] { background: #f5f8fb; }
"""

BOARD = """
QWidget#SequenceCountBoard { background: white; border: 1px solid #d8e1ed; border-radius: 9px; }
Label, PushButton, LineEdit {
    font: 16px "Microsoft YaHei UI"; color: #405573;
}
LineEdit { background: transparent; border: none; font: bold 20px "Segoe UI"; color: #1c3050; }
LineEdit[kind="ok"] { color: #00815c; }
LineEdit[kind="ng"] { color: #c83142; }
LineEdit[kind="date"] { font: 15px "Segoe UI"; }
PushButton#TestBtn, PushButton#MarkBtn {
    background: #edf2f8; border: none; color: #455a77;
}
PushButton#TestBtn:disabled, PushButton#MarkBtn:disabled {
    background: #e1edff; color: #155bce; font-weight: 600;
}
PushButton#TestBtn[available="false"]:disabled { background: #f3f6fa; color: #8898ac; }
PushButton#ResrtBtn { min-height: 36px; padding: 0 18px; background: white; border: 1px solid #c8d5e6; border-radius: 6px; }
PushButton#ResrtBtn:hover { background: #edf4ff; }
MarkPushButton#OkBtn, MarkPushButton#NgBtn {
    font: bold 46px "Segoe UI"; border-radius: 8px;
    border: 1px solid #68caa7; background: #ecfaf4; color: #007c56;
}
MarkPushButton#NgBtn { border-color: #f29a9f; background: #fff2f2; color: #c83142; }
MarkPushButton#OkBtn:hover { background: #cff5e5; }
MarkPushButton#NgBtn:hover { background: #ffe3e5; }
MarkPushButton#OkBtn:pressed, MarkPushButton#NgBtn:pressed { border-width: 3px; }
MarkPushButton:disabled { color: #8291a5; background: #f3f6fa; }
Label#CurrentVerdict { background: #f2f6fc; color: #516783; font: bold 19px "Microsoft YaHei UI"; border-radius: 8px; }
Label#CurrentVerdict[state="OK"] { color: #007c56; background: #eaf9f3; font: bold 54px "Segoe UI"; }
Label#CurrentVerdict[state="NG"] { color: #c83142; background: #fff1f2; font: bold 54px "Segoe UI"; }
QProgressBar { border: none; border-radius: 3px; background: #e55c66; }
QProgressBar[empty="true"] { background: #e5ebf4; }
QProgressBar::chunk { background: #0da478; border-radius: 3px; }
"""

