import time
import importlib

from PyQt5.QtCore import Qt, QObject, pyqtSignal, QRect
from PyQt5.QtWidgets import QWidget, QProgressBar, QLabel
from base.font_manager import ui_font
from base.language_manager import english_active, translate
from consts.running_consts import APP_DISPLAY_NAME, MODULES_LOAD
from PyQt5.QtGui import QPixmap
from ui.ui_src import ui_resources


class Splash(QWidget):
    splashClose = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setupUi()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)

    def setupUi(self):
        self.setObjectName("Form")
        self.resize(633, 426)
        self.prg = QProgressBar(self)
        self.prg.setGeometry(QRect(20, 360, 591, 8))
        self.prg.setProperty("value", 0)
        self.prg.setAlignment(Qt.AlignBottom | Qt.AlignHCenter)
        self.prg.setTextVisible(False)
        self.prg.setObjectName("prg")

        self.label = QLabel(self)
        self.label.setGeometry(QRect(20, 0, 591, 411))
        img_path = ":/ui/icon/splash_screen.png"
        pixmap = QPixmap(img_path)
        self.label.setPixmap(pixmap)
        self.label.setScaledContents(True)
        self.label.setObjectName("label")

        self.product_name_label = QLabel(self)
        self.product_name_label.setGeometry(QRect(20, 285, 591, 50))
        self.product_name_label.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        self.product_name_label.setFont(ui_font(22, heading=True))
        self.product_name_label.setStyleSheet("background-color: #ffffff; color: #111111;")
        self.product_name_label.setText(translate("欢迎使用{0}系统").format(translate(APP_DISPLAY_NAME)))
        self.product_name_label.setObjectName("productNameLabel")

        self.lab = QLabel(self)
        if english_active():
            self.lab.setGeometry(QRect(30, 330, 570, 28))
        else:
            self.lab.setGeometry(QRect(30, 340, 200, 16))
        self.lab.setObjectName("lab")
        self.lab.setText(translate("正在初始化...0%"))

        self.label.raise_()
        self.product_name_label.raise_()
        self.prg.raise_()
        self.lab.raise_()

    def update_progress(self, message: str, step: int):
        self.prg.setValue(step)
        self.lab.setText(f"{message}... {step}%")

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            # Move the window
            self.move(event.globalPos() - self.drag_position)
        event.accept()

    def mousePressEvent(self, event):
        # If the mouse is pressed, record mouse move data, start the window resizing
        if event.button() == Qt.LeftButton:
            self.drag_position = event.globalPos() - self.frameGeometry().topLeft()
            event.accept()


class LoaderThread(QObject):
    progress = pyqtSignal(str, int)
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.modules_to_load = MODULES_LOAD

    def run(self):
        try:
            total = len(self.modules_to_load)
            percent = 0
            for idx, (desc, module_path) in enumerate(self.modules_to_load):
                self.progress.emit(translate(desc), percent)
                if module_path:
                    try:
                        importlib.import_module(module_path)
                    except Exception as mod_err:
                        raise ImportError(translate("模块{0}加载失败：{1}").format(module_path, mod_err))
                percent = int((idx + 1) / total * 100)
                time.sleep(0.01)
            self.finished.emit()
        except Exception as e:
            self.error.emit(f"{str(e)}")
