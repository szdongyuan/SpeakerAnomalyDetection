import sys

from base.qt_runtime import preload_system_msvcp

preload_system_msvcp()

from PyQt5.QtCore import QProcess, QThread, QFile, QTextStream
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication

from base.language_manager import RESTART_EXIT_CODE, install_language, translate


class MainWindowLauncher(object):
    def __init__(self):
        from consts.running_consts import APP_DISPLAY_NAME
        from ui.splash_screen_window import Splash, LoaderThread
        from ui.ui_src import ui_resources
        self.app = QApplication.instance() or QApplication(sys.argv)
        self.app.setApplicationName(APP_DISPLAY_NAME)
        self.app.setApplicationDisplayName(translate(APP_DISPLAY_NAME))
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
        return self.app.exec()

    def on_loader_finished(self):
        from ui.custom_ui_widget.widgets import MessageBox
        try:
            self.splash.hide()
            from main_window import MainWindow

            self.window = MainWindow()
            if not self.window.isVisible():
                # Closing the initial login must not open an unauthenticated workspace.
                self.app.quit()
        except Exception as e:
            msg = translate("主界面启动失败：{0}").format(str(e))
            MessageBox.critical(None, translate("错误"), msg)
            sys.exit(1)

    def on_error(self, msg):
        from ui.custom_ui_widget.widgets import MessageBox
        self.splash.lab.setText(translate("启动失败"))
        MessageBox.critical(self.splash, translate("错误"), msg)
        sys.exit(1)


def _finish_session(result):
    """Restart only after the event loop has ended and deployment locks are released."""
    if result != RESTART_EXIT_CODE:
        return result or 0
    from pathlib import Path
    from ui.custom_ui_widget.widgets import MessageBox

    arguments = [] if getattr(sys, "frozen", False) else [str(Path(__file__).resolve())]
    if QProcess.startDetached(sys.executable, arguments):
        return 0
    MessageBox.warning(None, translate("重启失败"), translate("语言设置已保存，请手动重新打开软件。"))
    return 1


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
        app = QApplication.instance() or QApplication(sys.argv)
        install_language(app)
        return _finish_session(MainWindowLauncher().run())
    if "--smoke-test" in sys.argv:
        from tools.deployment_smoke import run
        return run()
    from PyQt5.QtWidgets import QMessageBox
    app = QApplication.instance() or QApplication(sys.argv)
    install_language(app)
    lock = None
    try:
        from base.deployment.ui import open_deployment
        install_setup = "--install-setup" in sys.argv
        configure_only = install_setup or "--configure-deployment" in sys.argv
        deployment = open_deployment(configure=configure_only, migrate=install_setup and "--migrate-data" in sys.argv)
        if deployment is None:
            return 2 if install_setup else 0
        lock, paths = deployment
        if install_setup:
            return 0
        if "--configure-deployment" in sys.argv:
            QMessageBox.information(None, translate("部署配置"), translate("业务数据和账号数据库已就绪，可以正常启动程序。"))
            return 0
        result = MainWindowLauncher().run()
    except Exception as exc:
        QMessageBox.critical(None, translate("部署检查失败"), translate("{0}\n\n请保留原数据，按部署说明检查或重新运行安装包完成配置。").format(exc))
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
    return _finish_session(result)


if __name__ == "__main__":
    sys.exit(main())
