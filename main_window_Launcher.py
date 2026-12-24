
import sys

class MainWindowLauncher(object):
    def __init__(self):
        from base.qt_runtime import preload_system_msvcp
        preload_system_msvcp()

        from PyQt5.QtCore import QThread
        from PyQt5.QtGui import QFont
        from PyQt5.QtWidgets import QApplication
        from consts import ui_style_const
        from ui.splash_screen_window import Splash, LoaderThread
        from base.recording_service import RecordingService
        from base.vkinging_prewarm_lifetime import VePrewarmLifetime
        from ui.recording_service_bridge import RecordingServiceBridge
        from base.raw_audio_csv_service import RawAudioCsvService
        from ui.raw_audio_csv_service_bridge import RawAudioCsvServiceBridge

        self.app = QApplication(sys.argv)
        from ui.i18n import initialize_language, show_startup_warnings
        self.language_manager = initialize_language(self.app)
        show_startup_warnings(self.language_manager)
        if self.language_manager.active_language != "en_US":
            self.app.setFont(QFont(ui_style_const.UI_FONT_FAMILY_NAME))
        self.ve_prewarm_lifetime = VePrewarmLifetime()
        self.recording_service = RecordingService()
        self.recording_bridge = RecordingServiceBridge(self.recording_service, self.app)
        self.app._recording_bridge = self.recording_bridge
        self.app.aboutToQuit.connect(self.recording_bridge.shutdown)
        self.recording_bridge.ensure_resident()
        self.raw_audio_csv_service = RawAudioCsvService()
        self.raw_audio_csv_bridge = RawAudioCsvServiceBridge(self.raw_audio_csv_service, self.app)
        self.app.aboutToQuit.connect(self.raw_audio_csv_bridge.begin_shutdown)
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

    def run(self):
        from ui.appearance.restart import run_application
        self.loader_thread.start()
        sys.exit(run_application(self.app))

    def on_loader_finished(self):
        from PyQt5.QtWidgets import QMessageBox
        try:
            self.splash.close()
            from main_window import MainWindow
            self.window = MainWindow(
                ve_prewarm_lifetime=self.ve_prewarm_lifetime,
                recording_bridge=self.recording_bridge,
                raw_audio_csv_bridge=self.raw_audio_csv_bridge,
            )
            self.window.show()
        except Exception as e:
            from ui.i18n import tr
            msg = tr('主界面启动失败：{value0}').format(value0=str(e))
            QMessageBox.critical(None, tr('错误'), msg)
            self.recording_bridge.shutdown(lambda: self.app.exit(1))

    def on_error(self, msg):
        from PyQt5.QtWidgets import QMessageBox
        from ui.i18n import tr
        self.splash.lab.setText(tr('启动失败'))
        QMessageBox.critical(self.splash, tr('错误'), msg)
        self.recording_bridge.shutdown(lambda: self.app.exit(1))


if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()
    mwl = MainWindowLauncher()
    mwl.run()
