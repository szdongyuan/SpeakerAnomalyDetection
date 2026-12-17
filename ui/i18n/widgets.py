"""Language selection and bilingual notices, separate from translation state."""

from PyQt5.QtWidgets import QActionGroup, QApplication, QMessageBox

from base.application_preferences import PreferencesError
from .runtime import initialize_language, tr


def show_language_notice(parent, message, warning=False):
    box = QMessageBox(parent)
    box.setWindowTitle("语言 / Language")
    box.setIcon(QMessageBox.Warning if warning else QMessageBox.Information)
    box.setText(message)
    box.setStandardButtons(QMessageBox.Ok)
    box.button(QMessageBox.Ok).setText("确定 / OK")
    box.exec_()


def show_startup_warnings(manager, parent=None):
    for message in manager.startup_warnings:
        show_language_notice(parent, message, warning=True)
    manager.startup_warnings.clear()


def ask_restart(parent):
    box = QMessageBox(parent)
    box.setWindowTitle(tr("语言设置"))
    box.setIcon(QMessageBox.Question)
    box.setText(tr("语言设置已保存，重启软件后生效。是否立即重启？"))
    now = box.addButton(tr("立即重启"), QMessageBox.AcceptRole)
    later = box.addButton(tr("稍后重启"), QMessageBox.RejectRole)
    box.setDefaultButton(later)
    box.setEscapeButton(later)
    box.exec_()
    return box.clickedButton() is now


class LanguageMenu:
    """Owns only preference actions; it has no access to acquisition or shutdown."""

    def __init__(self, menu_bar, parent, restart_callback=None):
        self.manager = initialize_language(QApplication.instance())
        self.parent = parent
        self.restart_callback = restart_callback
        self.appearance_menu = menu_bar.addMenu(tr("外观"))
        self.menu = self.appearance_menu.addMenu("语言 / Language")
        self.group = QActionGroup(self.menu)
        self.actions = {}
        for language, label in (("zh_CN", "简体中文"), ("en_US", "English")):
            action = self.menu.addAction(label)
            action.setCheckable(True)
            action.setData(language)
            self.group.addAction(action)
            self.actions[language] = action
        self.pending = self.menu.addAction("")
        self.pending.setEnabled(False)
        self.group.triggered.connect(self._selected)
        self.refresh()

    def refresh(self):
        self.actions[self.manager.preferred_language].setChecked(True)
        pending = self.manager.preferred_language != self.manager.active_language
        self.pending.setText("下次启动生效 / Applies next launch")
        self.pending.setVisible(pending)

    def _selected(self, action):
        try:
            changed = self.manager.save_preference(action.data())
        except PreferencesError as exc:
            self.refresh()
            show_language_notice(
                self.parent,
                "语言设置未保存，请检查配置目录的写入权限。\n"
                "Language preference was not saved. Check write access to the configuration folder."
                f"\n\n{exc}", warning=True,
            )
            return
        self.refresh()
        if not changed:
            if (self.restart_callback is not None
                    and self.manager.preferred_language != self.manager.active_language
                    and ask_restart(self.parent)):
                self.restart_callback()
            return
        if self.manager.preferred_language == self.manager.active_language:
            message = (
                "已恢复为当前语言，无需重启。\n"
                "The current language has been selected. No restart is needed."
            )
        else:
            if self.restart_callback is not None:
                if ask_restart(self.parent):
                    self.restart_callback()
                return
            message = (
                "语言设置已保存，下次启动软件时生效。\n"
                "请在当前工作完成后关闭并重新打开软件。\n\n"
                "Language preference saved. The change will take effect the next time you open "
                "the application. Close and reopen it after finishing your current work."
            )
        show_language_notice(self.parent, message)
