import sys

from PyQt5.QtCore import QThread, QFile, QTextStream
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication
from consts.running_consts import APP_DISPLAY_NAME
from ui.splash_screen_window import Splash, LoaderThread

from ui.custom_ui_widget.widgets import MessageBox
from ui.ui_src import ui_resources


class MainWindowLauncher(object):
    def __init__(self):
        self.app = QApplication(sys.argv)
        self.app.setApplicationName(APP_DISPLAY_NAME)
        self.app.setApplicationDisplayName(APP_DISPLAY_NAME)
        self.app.setWindowIcon(QIcon(":/ui/icon/ting.ico"))
        qss = self.load_qss()
        self.app.setStyleSheet(qss)
        self.splash = Splash()
        self.splash.show()
        self.app.processEvents()

        self.loader = LoaderThread()
        self.loader_thread = QThread()
        self.loader.moveToThread(self.loader_thread)

        self.loader.progress.connect(self.splash.update_progress)
        self.loader.error.connect(self.on_error)
        self.loader.finished.connect(self.on_loader_finished)

        self.loader_thread.started.connect(self.loader.run)
        self.loader.finished.connect(self.loader_thread.quit)
        self.loader.finished.connect(self.loader.deleteLater)
        self.loader.finished.connect(self.loader_thread.deleteLater)

    def load_qss(self):
        path = ":/ui/style/dongyuan_style.qss"
        # path = ":/ui/style/jingcheng_style.qss"
        file = QFile(path)
        if not file.open(QFile.ReadOnly | QFile.Text):
            raise RuntimeError(f"Failed to open QSS: {path}")
        stream = QTextStream(file)
        qss = stream.readAll()
        file.close()
        return qss

    def run(self):
        self.loader_thread.start()
        sys.exit(self.app.exec())

    def on_loader_finished(self):
        try:
            self.splash.close()
            from main_window import MainWindow

            self.window = MainWindow()
            self.window.show()
        except Exception as e:
            msg = f"主界面启动失败：{str(e)}"
            MessageBox.critical(None, "错误", msg)
            sys.exit(1)

    def on_error(self, msg):
        self.splash.lab.setText(f"启动失败")
        MessageBox.critical(self.splash, "错误", msg)
        sys.exit(1)


if __name__ == "__main__":
    if getattr(sys, "frozen", False):
        import os
        os.chdir(os.path.dirname(sys.executable))
    from multiprocessing import freeze_support
    freeze_support()
    if "--smoke-test" in sys.argv:
        from tools.frozen_smoke import run
        sys.exit(run())
    mwl = MainWindowLauncher()
    mwl.run()
