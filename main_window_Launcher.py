import sys

from PyQt5.QtCore import QThread, QFile, QTextStream
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication
class MainWindowLauncher(object):
    def __init__(self):
        from consts.running_consts import APP_DISPLAY_NAME
        from ui.splash_screen_window import Splash, LoaderThread
        from ui.ui_src import ui_resources
        self.app = QApplication.instance() or QApplication(sys.argv)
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
        from ui.custom_ui_widget.widgets import MessageBox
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
        from ui.custom_ui_widget.widgets import MessageBox
        self.splash.lab.setText(f"启动失败")
        MessageBox.critical(self.splash, "错误", msg)
        sys.exit(1)


def main():
    from multiprocessing import freeze_support
    freeze_support()
    import os
    from pathlib import Path
    if Path(sys.executable).stem == "SpeakerDeployment" or "--deployment-cli" in sys.argv:
        from tools.configure_deployment import main as configure
        arguments = [argument for argument in sys.argv[1:] if argument != "--deployment-cli"]
        return configure(arguments)
    if "--deployment-smoke-test" in sys.argv:
        from tools.deployment_smoke import run
        return run()
    if os.environ.get("SPEAKER_TRIAL_MODE") == "1":
        os.chdir(os.path.dirname(sys.executable))
        if "--smoke-test" in sys.argv:
            from tools.frozen_smoke import run
            return run()
        MainWindowLauncher().run()
        return 0
    if "--smoke-test" in sys.argv:
        from tools.deployment_smoke import run
        return run()
    from PyQt5.QtWidgets import QMessageBox
    app = QApplication.instance() or QApplication(sys.argv)
    lock = None
    try:
        from base.deployment.ui import open_deployment
        deployment = open_deployment()
        if deployment is None:
            return 0
        lock, paths = deployment
        if "--configure-deployment" in sys.argv:
            QMessageBox.information(None, "部署配置", "业务数据和初始账号已就绪，可以正常启动程序。")
            return 0
        MainWindowLauncher().run()
    except Exception as exc:
        QMessageBox.critical(None, "部署检查失败", f"{exc}\n\n请恢复备份或重新定位原业务数据目录。详细操作见部署说明。")
        try:
            from consts.app_paths import AppPaths
            from base.deployment.state import atomic_json
            atomic_json(AppPaths.current().user_root / "startup-error.json", {"error": str(exc)})
        except Exception:
            pass
        return 1
    finally:
        if lock is not None:
            lock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
