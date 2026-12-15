"""The main menu shows the preference for the next launch."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QActionGroup, QDialogButtonBox

from base.language_manager import LANGUAGES, preferred_language, save_language, translate
from consts.ui_style_const import scale_size_px
from ui.custom_ui_widget.widgets import Action, Menu, MessageBox


def _choose(parent, code, restart):
    previous = preferred_language()
    if code == previous:
        return
    try:
        save_language(code)
    except (OSError, ValueError, RuntimeError) as exc:
        MessageBox.warning(parent, translate("语言设置失败"), str(exc))
        return
    prompt = MessageBox(parent)
    prompt.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
    prompt.setWindowTitle(translate("语言设置"))
    prompt.setIcon(MessageBox.Information)
    prompt.setText(translate("已选择 {0}，重启软件后生效。\n是否立即重启？").format(LANGUAGES[code]))
    now = prompt.addButton(translate("立即重启"), MessageBox.AcceptRole)
    later = prompt.addButton(translate("稍后重启"), MessageBox.RejectRole)
    # Move Later before Now without changing Qt's button roles or leading stretch.
    row = prompt.findChild(QDialogButtonBox).layout()
    row.removeWidget(later)
    row.insertWidget(row.indexOf(now), later)
    prompt.setDefaultButton(later)
    prompt.setEscapeButton(later)
    prompt.exec_()
    restart_now = prompt.clickedButton() is now
    prompt.deleteLater()
    if restart_now:
        restart()


def add_language_menu(bar, restart):
    appearance = Menu(translate("外观"), bar)
    appearance.setObjectName("AppearanceMenu")
    # Reserve space for the submenu arrow alongside the larger application font.
    appearance.setStyleSheet(
        f"QMenu#AppearanceMenu::item {{ padding-right: {scale_size_px(30)}px; }}"
    )
    bar.addMenu(appearance)
    menu = Menu(translate("语言设置"), appearance)
    appearance.addMenu(menu).setFont(menu.font)
    group = QActionGroup(menu)
    for code, label in LANGUAGES.items():
        action = Action(label, menu)
        action.setCheckable(True)
        action.setData(code)
        group.addAction(action)
        menu.addAction(action)

    def refresh():
        selected = preferred_language()
        for item in group.actions():
            item.setChecked(item.data() == selected)

    def choose(item):
        _choose(bar.window(), item.data(), restart)
        refresh()

    menu.aboutToShow.connect(refresh)
    group.triggered.connect(choose)
    refresh()
    return menu
