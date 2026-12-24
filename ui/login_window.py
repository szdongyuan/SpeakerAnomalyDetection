import hashlib
import sys
from math import exp, pi, sin

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PyQt5.QtWidgets import QApplication, QDialog, QGridLayout, QHBoxLayout, QLayout, QVBoxLayout

from base.db_manager import DataSave, ensure_system_database_ready
from base.system_intervction.hardware_intervction import get_mac_address
from base.log_manager import LogManager
from consts import error_code, model_consts
from consts.running_consts import APP_DISPLAY_NAME
from ui.industrial_theme import DialogTitleBar, EDITOR, title_bar
from ui.custom_ui_widget.widgets import PushButton, ComboBox, LineEdit, Label, MessageBox
from base.language_manager import english_active, translate


ACCESS_LVL_DICT = {"管理员": "Admin", "工程师": "Engineer", "操作员": "Operator"}


class LoginHeader(DialogTitleBar):
    """Draw a resolution-independent audio wave below the application name."""

    def __init__(self, dialog):
        super().__init__(dialog, brand=translate(APP_DISPLAY_NAME), resizable=False)
        self.setFixedHeight(136)
        self.layout().setContentsMargins(26, 14, 12, 80)
        self.title.setStyleSheet('font: bold 22px "Microsoft YaHei UI"; color: #142f58;')

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        width = self.width()
        sky = QLinearGradient(0, 0, width, self.height())
        sky.setColorAt(0, QColor("#f6faff"))
        sky.setColorAt(1, QColor("#dfedff"))
        painter.fillRect(self.rect(), sky)
        ink = QLinearGradient(0, 0, width, 0)
        ink.setColorAt(0, QColor(52, 140, 255, 50))
        ink.setColorAt(0.6, QColor(22, 97, 228, 170))
        ink.setColorAt(1, QColor(0, 178, 181, 100))
        painter.setPen(QPen(ink, 1.15))
        for line in range(15):
            path = QPainterPath()
            phase = (line - 7) / 7
            for step in range(241):
                x = step / 240
                amplitude = 5 + 33 * exp(-((x - 0.7) / 0.2) ** 2)
                y = 86 + phase * 6 + amplitude * sin(7 * pi * x + phase * 0.95) * (1 - 0.3 * phase)
                if step:
                    path.lineTo(width * x, y)
                else:
                    path.moveTo(0, y)
            painter.drawPath(path)


def _account_form(dialog, *, login=False):
    dialog.setStyleSheet(EDITOR + """
        QDialog[customFrame="true"] { background: white; }
        LineEdit, ComboBox { min-height: 38px; padding: 0 10px; }
        PushButton[link="true"] {
            color: #175fdd; padding: 0 5px; background: transparent; border-color: transparent;
        }
        PushButton[link="true"]:hover, PushButton[link="true"]:focus { background: #edf4ff; }
        PushButton[link="true"]:disabled { color: #8798ad; }
        PushButton[primary="true"] { min-height: 40px; }
    """)
    root = QVBoxLayout(dialog)
    root.setSizeConstraint(QLayout.SetFixedSize)
    root.setContentsMargins(32, 26, 32, 20)
    root.setSpacing(14)
    if login:
        root.setMenuBar(LoginHeader(dialog))
    else:
        title_bar(dialog, resizable=False)
    form = QGridLayout()
    form.setColumnStretch(1, 1)
    form.setColumnMinimumWidth(1, 330 if login else 304)
    form.setHorizontalSpacing(16)
    form.setVerticalSpacing(16)
    root.addLayout(form)
    return form


class LoginWindow(QDialog):

    def __init__(self, access_lvl=None):
        super().__init__()

        self.pwd_checked = False
        self.access_lvl = access_lvl
        self.logger = LogManager.set_log_handler("core")
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(translate("登录"))
        self.login_layout = _account_form(self, login=True)
        self.label_access = Label(translate("权限"))
        self.access_selection = ComboBox()
        for label, role in ACCESS_LVL_DICT.items():
            self.access_selection.addItem(translate(label), role)
        self.access_selection.currentTextChanged.connect(self.access_add_account)

        self.label_user = Label(translate("账号"))
        self.username_input = LineEdit()
        self.username_input.setPlaceholderText(translate("请输入你的账号"))
        self.add_account_botton = PushButton(translate("添加账号"))
        self.add_account_botton.clicked.connect(self.add_account_click)

        self.label_pwd = Label(translate("密码"))
        self.password_input = LineEdit()
        self.password_input.setPlaceholderText(translate("请输入账号密码"))
        self.password_input.setEchoMode(LineEdit.Password)
        if english_active():
            for field in (self.username_input, self.password_input):
                field.setMinimumWidth(field.fontMetrics().horizontalAdvance(field.placeholderText()) + 36)
        self.change_pwd_botton = PushButton(translate("修改密码"))
        self.change_pwd_botton.clicked.connect(self.change_pwd_click)

        self.login_button = PushButton(translate("登录"))
        self.login_button.setProperty("primary", True)
        self.login_button.clicked.connect(self.login_click)
        self.login_button.setDefault(True)

        for row, (label, field) in enumerate((
            (self.label_access, self.access_selection),
            (self.label_user, self.username_input),
            (self.label_pwd, self.password_input),
        )):
            label.setBuddy(field)
            self.login_layout.addWidget(label, row, 0)
            self.login_layout.addWidget(field, row, 1)
        self.layout().addSpacing(6)
        self.layout().addWidget(self.login_button)
        links = QHBoxLayout()
        for button in (self.add_account_botton, self.change_pwd_botton):
            button.setProperty("link", True)
            button.setAutoDefault(False)
        links.addWidget(self.add_account_botton)
        links.addStretch()
        links.addWidget(self.change_pwd_botton)
        self.layout().addLayout(links)
        self.access_add_account()
        self.setTabOrder(self.username_input, self.password_input)
        self.setTabOrder(self.password_input, self.login_button)

    def access_add_account(self):
        self.add_account_botton.setEnabled(self.access_selection.currentData() == "Admin")

    def add_account_click(self):
        if self.check_credentials():
            dlg = AddAccountWindow(self.logger)
            dlg.exec()
        else:
            MessageBox.warning(self, translate("提示"), translate("请检查权限、账号和密码。"))

    def change_pwd_click(self):
        if self.check_credentials():
            dlg = ChangePwdWindow(self.username_input.text(), self.logger)
            dlg.exec()
        else:
            MessageBox.warning(self, translate("提示"), translate("请检查权限、账号和密码。"))

    def login_click(self):
        if self.check_credentials():
            self.pwd_checked = True
            self.close()
        else:
            MessageBox.warning(self, translate("提示"), translate("请检查权限、账号和密码。"))

    def check_credentials(self):
        username = self.username_input.text()
        password = self.password_input.text()
        self.access_lvl = self.access_selection.currentData()

        enc_pwd = encrypt_password(username, password)
        user_info = self.get_user_info_from_db(username)

        if user_info.get("access_level") == self.access_lvl and user_info.get("password") == enc_pwd:
            return True
        else:
            self.logger.error("The password or access_level is incorrect")
            return False

    @staticmethod
    def get_user_info_from_db(user_name):
        ensure_system_database_ready()
        with DataSave(model_consts.SYSTEM_DATABASE_PATH) as database:
            query_code, query_data = database.query(
                "users_table", ["user_name", "access_level", "password"], {"user_name": user_name}
            )
        if query_code == error_code.OK and query_data:
            user_data = query_data[0]
            return {"user_name": user_data[0], "access_level": user_data[1], "password": user_data[2]}
        else:
            return {}

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            pass
        else:
            super().keyPressEvent(event)

    def on_exec(self):
        self.exec()
        return (self.access_lvl, self.username_input.text()) if self.pwd_checked else (None, None)

    def showEvent(self, event):
        super().showEvent(event)
        self.username_input.setFocus()


class AddAccountWindow(QDialog):

    def __init__(self, logger):
        super().__init__()
        self.logger = logger
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(translate("添加账号"))
        form = _account_form(self)
        self.access_selection = ComboBox()
        for label, role in ACCESS_LVL_DICT.items():
            if role != "Admin":
                self.access_selection.addItem(translate(label), role)
        self.username_input = LineEdit()
        self.username_input.setPlaceholderText(translate("请输入用户账号"))
        self.password_input = LineEdit()
        self.password_input.setEchoMode(LineEdit.Password)
        self.password_input.setPlaceholderText(translate("请输入用户密码"))
        form.addWidget(Label(translate("权限")), 0, 0)
        form.addWidget(self.access_selection, 0, 1)
        form.addWidget(Label(translate("新建账号：")), 1, 0)
        form.addWidget(self.username_input, 1, 1)
        form.addWidget(Label(translate("输入密码：")), 2, 0)
        form.addWidget(self.password_input, 2, 1)
        self.info = Label("")
        self.info.setObjectName("infoLabel")
        add_user_button = PushButton(translate("添加账号"))
        add_user_button.setProperty("primary", True)
        add_user_button.setDefault(True)
        add_user_button.clicked.connect(self.add_user_click)
        exit_button = PushButton(translate("关闭"))
        exit_button.clicked.connect(self.exit_click)
        actions = QHBoxLayout()
        actions.addWidget(self.info, 1)
        actions.addWidget(exit_button)
        actions.addWidget(add_user_button)
        self.layout().addLayout(actions)

    def add_user_click(self):
        username = self.username_input.text()
        password = self.password_input.text()
        access_lvl = self.access_selection.currentData()
        if not password:
            self.info.setText(translate("添加账号失败"))
        else:
            enc_pwd = encrypt_password(username, password)
            if self.add_user_info_to_db(username, enc_pwd, access_lvl):
                self.info.setText(translate("添加账号成功"))
                self.username_input.clear()
                self.password_input.clear()
            else:
                self.info.setText(translate("添加账号失败"))

    def add_user_info_to_db(self, username, password, access_lvl):
        if not username or not password or not access_lvl:
            self.logger.error("Username, password, and access level cannot be empty.")
            return False
        try:
            ensure_system_database_ready()
            with DataSave(model_consts.SYSTEM_DATABASE_PATH) as database:
                result = database.query_matching_data([(username,)], "users_table", ["user_name"], ["user_id"])
                if not result:
                    insert_code, msg = database.insert_data_into_db(
                        "users_table", model_consts.USERS_COLUMNS, [(username, password, access_lvl)]
                    )

                    if insert_code == error_code.OK:
                        self.logger.info(f"Successful to create user {username}.")
                        return True
                    else:
                        self.logger.error(f"Failed to create user. {msg}")
                        return False
                self.logger.warning(f"This user {username} already exists.")
                return False
        except Exception as e:
            self.logger.error("Failed to create user. %s" % (str(e)[:40]))
            return False

    def exit_click(self):
        self.close()


class ChangePwdWindow(QDialog):

    def __init__(self, user_name, logger):
        super().__init__()
        self.logger = logger
        self.user_name = user_name
        self.init_ui()

    def init_ui(self):
        self.setWindowTitle(translate("修改密码"))
        form = _account_form(self)
        self.info = Label(self.user_name)
        self.info.setTextFormat(Qt.PlainText)
        form.addWidget(Label(translate("账号")), 0, 0)
        form.addWidget(self.info, 0, 1)
        self.password_input = LineEdit()
        self.password_input.setEchoMode(LineEdit.Password)
        self.password_input.setPlaceholderText(translate("请输入新的密码"))
        self.confirm_password_input = LineEdit()
        self.confirm_password_input.setEchoMode(LineEdit.Password)
        self.confirm_password_input.setPlaceholderText(translate("请再次输入密码"))
        form.addWidget(Label(translate("新建密码：")), 1, 0)
        form.addWidget(self.password_input, 1, 1)
        form.addWidget(Label(translate("确认密码：")), 2, 0)
        form.addWidget(self.confirm_password_input, 2, 1)
        change_pwd_button = PushButton(translate("修改密码"))
        change_pwd_button.setProperty("primary", True)
        change_pwd_button.setDefault(True)
        change_pwd_button.clicked.connect(self.change_pwd_click)
        cancel = PushButton(translate("取消"))
        cancel.clicked.connect(self.reject)
        actions = QHBoxLayout()
        actions.addStretch()
        actions.addWidget(cancel)
        actions.addWidget(change_pwd_button)
        self.layout().addLayout(actions)

    def change_pwd_click(self):
        if not self.password_input.text():
            MessageBox.warning(self, translate("错误"), translate("密码不能为空"))
        elif self.password_input.text() != self.confirm_password_input.text():
            MessageBox.warning(self, translate("错误"), translate("两次输入的密码不一致"))
        else:
            enc_pwd = encrypt_password(self.user_name, self.password_input.text())
            if self.change_pwd_in_db(self.user_name, enc_pwd):
                MessageBox.information(self, translate("成功"), translate("修改密码成功"))
                self.close()
            else:
                MessageBox.warning(self, translate("失败"), translate("修改密码失败"))

    def change_pwd_in_db(self, user_name, enc_pwd):
        try:
            ensure_system_database_ready()
            with DataSave(model_consts.SYSTEM_DATABASE_PATH) as database:
                result = database.query_matching_data([(user_name,)], "users_table", ["user_name"], ["password"])
                if result:
                    new_password_data = {"password": enc_pwd}
                    update_code, msg = database.update_table_data(
                        "users_table", new_password_data, {"user_name": user_name}, update_time=True
                    )
                    if update_code == error_code.OK:
                        self.logger.info("Password reset succeeded.")
                        return True
                    else:
                        self.logger.error(msg)
                        return False
                else:
                    self.logger.warning(f"The user {user_name} does not exist.")
                    return False
        except Exception as e:
            self.logger.error("Failed to reset password. %s" % (str(e)[:40]))
            return False


def encrypt_password(user_name, password):
    mac_pwd = get_mac_address() + user_name + password
    sh = hashlib.sha1()
    sh.update(mac_pwd.encode("utf-8"))
    enc_pwd = sh.hexdigest()
    return enc_pwd


if __name__ == "__main__":
    app = QApplication(sys.argv)
    # window = LoginWindow()
    window = ChangePwdWindow("admin", LogManager.set_log_handler("core"))
    # window = AddAccountWindow(LogManager.set_log_handler("core"))
    window.show()
    sys.exit(app.exec_())
