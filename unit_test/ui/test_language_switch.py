"""Exercise real Qt translations and restart prompts without touching a real deployment."""

import json
import os
from pathlib import Path
from string import Formatter
from types import SimpleNamespace
from xml.etree import ElementTree

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtGui import QDropEvent, QFont, QFontDatabase, QFontInfo, QIcon, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QComboBox, QDialogButtonBox, QLabel, QLineEdit,
    QMessageBox, QStyleOptionViewItem, QToolButton, QWidget,
)

from base import font_manager
from base import language_manager as language
from ui.custom_ui_widget.widgets import Action, Label, MarkPushButton, Menu, MenuBar, MessageBox, PushButton
from ui.language_selector import add_language_menu


@pytest.fixture(scope="module")
def qt_app():
    instance = QApplication.instance() or QApplication([])
    fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for name in ("simsun.ttc", "msyh.ttc", "msyhbd.ttc", "segoeui.ttf", "segoeuib.ttf"):
        if (fonts / name).exists():
            QFontDatabase.addApplicationFont(str(fonts / name))
    return instance


@pytest.fixture
def app(tmp_path, monkeypatch, qt_app):
    instance = qt_app
    monkeypatch.setenv("SPEAKER_USER_ROOT", str(tmp_path))
    monkeypatch.setenv("SPEAKER_DATA_ROOT", str(tmp_path / "data"))
    language.install_language(instance)
    yield instance
    monkeypatch.setattr(language, "preferred_language", lambda: "zh_CN")
    language.install_language(instance)


def _fields(text):
    return sorted(
        (key, spec, conv)
        for _, key, spec, conv in Formatter().parse(text)
        if key is not None
    )


def test_catalog_matches_runtime_and_preserves_parameters(app):
    language.save_language("en_US")
    assert language.install_language(app) == "en_US"
    catalog = ElementTree.parse(language.CATALOG.with_suffix(".ts"))
    for message in catalog.findall("./context/message"):
        source = message.findtext("source")
        translated = message.findtext("translation")
        assert translated and language.translate(source) == translated, source
        assert _fields(source) == _fields(translated), source
        assert source.count("%s") == translated.count("%s")


def test_test_actions_match_state_in_compact_and_wide_toolbars(app):
    from ui.sequence.sequence_tools_bar import SequenceToolsBar

    toolbar = SequenceToolsBar()
    try:
        toolbar.resize(1280, toolbar.sizeHint().height())
        toolbar.show()
        app.processEvents()
        assert toolbar.player_btn.text() == "开始测试"
        assert toolbar.replayer_btn.text() == "重新测试"
        toolbar.update_capture_caption("PLAY_AND_RECORD", recording=True)
        assert toolbar.player_btn.text() == "测试中"
        toolbar.resize(1050, toolbar.height())
        app.processEvents()
        toolbar.update_capture_caption("RECORD_ONLY")
        assert not toolbar.player_btn.text()
        assert toolbar.player_btn.accessibleName() == toolbar.player_btn.toolTip() == "开始测试"
        assert toolbar.replayer_btn.accessibleName() == "重新测试"
        for mode in ("IMPORT_AUDIO", "IMPORT_STIMULUS_AUDIO"):
            toolbar.update_capture_caption(mode)
            assert toolbar.player_btn.toolTip() == "导入音频"
    finally:
        toolbar.close()


def test_english_toolbar_fits_configuration_and_product_model(app):
    from ui.sequence.sequence_tools_bar import SequenceToolsBar

    language.save_language("en_US")
    language.install_language(app)
    toolbar = SequenceToolsBar()
    toolbar.using_file_combobox.addItem("223")
    toolbar.lineedit_type.setText("S2-RW-1")
    toolbar.resize(1278, toolbar.sizeHint().height())
    toolbar.layout().activate()
    labels = {label.text(): label for label in toolbar.findChildren(QLabel)}
    for text in ("Configuration:", "Product Model:"):
        label = labels[text]
        assert label.width() >= label.sizeHint().width()
    assert toolbar.minimumSizeHint().width() <= 1278
    assert toolbar.lineedit_type.width() >= toolbar.lineedit_width
    assert language.translate("分析模型:") == "Model:"
    toolbar.show()
    toolbar.resize(1030, toolbar.height())
    app.processEvents()
    assert toolbar.config_label.text() == "Config"
    assert toolbar.model_label.text() == "Model"
    toolbar.update_capture_caption("IMPORT_AUDIO")
    assert toolbar.player_btn.toolTip() == "Import Audio"
    assert not toolbar.player_btn.text()
    toolbar.resize(1440, toolbar.height())
    app.processEvents()
    assert toolbar.config_label.text() == "Configuration:"
    assert toolbar.model_label.text() == "Product Model:"
    assert toolbar.player_btn.text() == "Import Audio"
    toolbar.update_capture_caption("RECORD_ONLY", recording=True)
    assert toolbar.player_btn.text() == "Testing"
    toolbar.update_capture_caption("PLAY_AND_RECORD")
    assert toolbar.player_btn.text() == toolbar.player_btn.accessibleName() == "Start Test"
    assert toolbar.replayer_btn.text() == toolbar.replayer_btn.toolTip() == "Retest"
    toolbar.close()


def test_preference_preserves_other_keys_and_ignores_business_data(app, tmp_path):
    prefs = tmp_path / "preferences.json"
    prefs.write_text('{"other": 123}', encoding="utf-8")
    (tmp_path / "bootstrap.json").write_text("broken", encoding="utf-8")
    language.save_language("en_US")
    assert json.loads(prefs.read_text()) == {"other": 123, "language": "en_US"}
    assert language.translate("登录") == "登录"
    assert language.install_language(app) == "en_US"
    assert language.translate("登录") == "Login"
    language.save_language("zh_CN")
    assert language.translate("登录") == "Login"
    assert language.install_language(app) == "zh_CN"
    assert language.translate("登录") == "登录"


@pytest.mark.parametrize("contents", ["{", "[]", '{"language": 3}', '{"language":"invalid"}'])
def test_invalid_preference_does_not_block_startup(app, tmp_path, contents):
    (tmp_path / "preferences.json").write_text(contents, encoding="utf-8")
    assert language.install_language(app) == "zh_CN"


def test_missing_catalog_falls_back_without_losing_preference(app, tmp_path, monkeypatch):
    language.save_language("en_US")
    monkeypatch.setattr(language, "CATALOG", tmp_path / "missing.qm")
    assert language.install_language(app) == "zh_CN"
    assert language.preferred_language() == "en_US"
    assert language.translate("登录") == "登录"
    assert QWidget.font(Label()).family() == "SimSun"


@pytest.mark.parametrize("family", ["Microsoft YaHei UI", "Segoe UI"])
def test_english_font_hierarchy_and_chinese_restoration(app, monkeypatch, family):
    if family not in QFontDatabase().families():
        pytest.skip(f"{family} is not installed")
    if family == "Segoe UI":
        monkeypatch.setattr(font_manager, "_has_yahei_ui", lambda: False)
    original = app.font()
    language.save_language("en_US")
    assert language.install_language(app) == "en_US"
    bar = MenuBar()
    controls = [
        (QLabel(), 18, QFont.Normal),
        (PushButton("Log In"), 18, QFont.Normal),
        (bar, 18, QFont.Normal),
        (bar.addMenu("Functions"), 15, QFont.Normal),
        (Menu("Appearance", bar), 15, QFont.Normal),
        (Label("Test Sequence", heading=True), 20, QFont.DemiBold),
        (MarkPushButton(" OK "), 64, QFont.Bold),
    ]
    for control, size, weight in controls:
        info = QFontInfo(QWidget.font(control))
        assert (info.family(), info.pixelSize(), info.weight()) == (family, size, weight)

    language.save_language("zh_CN")
    assert app.font().family() == family
    assert language.install_language(app) == "zh_CN"
    assert app.font() == original
    assert QWidget.font(Label()).family() == "SimSun"
    assert QWidget.font(Label(heading=True)).pixelSize() == 20
    assert not QWidget.font(MarkPushButton()).bold()
    assert QWidget.font(MarkPushButton()).pixelSize() == 70


def test_mark_buttons_align_compact_letter_columns_independently_of_icons(app):
    language.save_language("en_US")
    language.install_language(app)
    marker = QPixmap(24, 24)
    marker.fill(Qt.red)
    icon_positions = []
    for text in (" OK ", " NG "):
        button = MarkPushButton(text)
        button.setFixedSize(180, 80)
        button.setStyleSheet("background: white; color: black; border: none")
        button.setIcon(QIcon(marker))
        button.setIconSize(marker.size())
        image = button.grab().toImage()
        row = [image.pixelColor(x, image.height() // 2) for x in range(image.width())]
        icon = [x for x, color in enumerate(row) if color == Qt.red]
        ink = [
            x for x in range(image.width())
            if any(image.pixelColor(x, y).value() < 128 for y in range(image.height()))
        ]
        assert max(icon) < min(ink)
        center = (image.width() - 1) / 2
        left = [x for x in ink if x < center]
        right = [x for x in ink if x > center]
        scale = image.devicePixelRatio()
        half_spacing = 25 if app.font().family() == "Microsoft YaHei UI" else 24
        assert (min(left) + max(left)) / 2 == pytest.approx(center - half_spacing * scale, abs=0.5)
        assert (min(right) + max(right)) / 2 == pytest.approx(center + half_spacing * scale, abs=0.5)
        assert 6 <= (min(right) - max(left) - 1) / scale <= 8
        icon_positions.append(min(icon))
    assert icon_positions[0] == icon_positions[1]


def test_missing_yahei_ui_does_not_block_english_startup(app, monkeypatch):
    monkeypatch.setattr(font_manager, "_has_yahei_ui", lambda: False)
    language.save_language("en_US")
    assert language.install_language(app) == "en_US"
    assert language.translate("登录") == "Login"
    assert QWidget.font(Label()).family() == "Segoe UI"


@pytest.mark.parametrize(
    "code, idx, appearance_title, menu_title, now, later",
    [
        ("zh_CN", 1, "外观", "语言设置", "立即重启", "稍后重启"),
        ("en_US", 0, "Appearance", "Language", "Restart Now", "Restart Later"),
    ],
)
@pytest.mark.parametrize("choice", ["now", "later", "close"])
def test_appearance_menu_and_restart_prompt(
    app, monkeypatch, code, idx, appearance_title, menu_title, now, later, choice
):
    language.save_language(code)
    language.install_language(app)
    requests = []
    bar = MenuBar()
    menu = add_language_menu(bar, lambda: requests.append(language.preferred_language()))
    appearance = bar.actions()[0].menu()
    assert isinstance(appearance, Menu) and appearance.title() == appearance_title
    assert appearance.actions()[0].menu() is menu
    assert isinstance(menu, Menu) and menu.title() == menu_title
    assert menu.font.pixelSize() == (15 if code == "en_US" else 20)
    assert menu.menuAction().font() == menu.font
    assert [a.text() for a in menu.actions()] == ["简体中文", "English"]
    assert all(isinstance(a, Action) and a.font == menu.font for a in menu.actions())

    # Qt 5's offscreen plugin can crash in native exec_. Keep the actual
    # MessageBox button setup, roles, click handling and default selection.
    prompts = []

    def respond(box):
        prompts.append(box)
        box.adjustSize()
        box.findChild(QDialogButtonBox).layout().activate()
        if choice != "close":
            role = box.AcceptRole if choice == "now" else box.RejectRole
            next(b for b in box.buttons() if box.buttonRole(b) == role).click()
        return 0

    monkeypatch.setattr(QMessageBox, "exec_", respond)
    menu.actions()[1 - idx].trigger()
    assert not prompts
    action = menu.actions()[idx]
    action.trigger()
    assert len(prompts) == 1
    box = prompts[0]
    assert isinstance(box, MessageBox)
    assert box.windowTitle() == menu_title
    assert box.icon() == MessageBox.Information
    assert not box.windowFlags() & Qt.WindowContextHelpButtonHint
    assert action.text() in box.text()
    buttons = sorted(box.buttons(), key=lambda button: button.x())
    assert [button.text() for button in buttons] == [later, now]
    assert buttons[0].geometry().right() < buttons[1].x()
    assert all(b.font().pixelSize() == bar.font.pixelSize() for b in box.buttons())
    assert box.defaultButton().text() == later
    assert box.escapeButton() is box.defaultButton()
    assert requests == ([action.data()] if choice == "now" else [])
    assert language.preferred_language() == action.data()
    assert language.english_active() == (code == "en_US")
    menu.aboutToShow.emit()
    assert action.isChecked()
    bar.close()


def test_restart_prompt_still_opens_without_button_layout(app, monkeypatch):
    language.save_language("zh_CN")
    bar = MenuBar()
    restarts = []
    prompts = []
    menu = add_language_menu(bar, lambda: restarts.append(True))
    monkeypatch.setattr(MessageBox, "findChild", lambda *_: None)
    monkeypatch.setattr(QMessageBox, "exec_", lambda box: prompts.append(box) or 0)
    menu.actions()[1].trigger()
    assert len(prompts) == 1
    assert prompts[0].defaultButton() is prompts[0].escapeButton()
    assert prompts[0].buttonRole(prompts[0].defaultButton()) == QMessageBox.RejectRole
    assert not restarts
    bar.close()


def test_restart_failure_preserves_language(app, monkeypatch):
    import main_window_Launcher as launcher

    warnings = []
    language.save_language("en_US")
    monkeypatch.setattr(launcher.QProcess, "startDetached", lambda *args: False)
    monkeypatch.setattr(MessageBox, "warning", lambda parent, title, text: warnings.append(text))
    assert launcher._finish_session(language.RESTART_EXIT_CODE) == 1
    assert warnings == ["语言设置已保存，请手动重新打开软件。"]
    assert language.preferred_language() == "en_US"


def test_write_failure_restores_selection(app, monkeypatch):
    from ui import language_selector

    def denied(code):
        raise PermissionError("denied")

    monkeypatch.setattr(language_selector, "save_language", denied)
    monkeypatch.setattr(MessageBox, "warning", lambda *args: None)
    bar = MenuBar()
    menu = add_language_menu(bar, lambda: pytest.fail("Unexpected restart"))
    menu.actions()[1].trigger()
    assert menu.actions()[0].isChecked()
    assert not menu.actions()[1].isChecked()


@pytest.mark.parametrize("code, title", [("zh_CN", "登录"), ("en_US", "Login")])
def test_login_follows_preference_without_language_selector(app, monkeypatch, code, title):
    from ui.login_window import LoginWindow, LogManager

    monkeypatch.setattr(LogManager, "set_log_handler", lambda *args: None)
    language.save_language(code)
    language.install_language(app)
    login = LoginWindow()
    assert login.windowTitle() == title
    assert login.findChildren(QComboBox) == [login.access_selection]
    if code == "en_US":
        for field in (login.username_input, login.password_input):
            assert field.minimumWidth() > field.fontMetrics().horizontalAdvance(field.placeholderText())
    login.show()
    app.processEvents()
    assert login.windowFlags() & Qt.FramelessWindowHint
    assert login.layout().menuBar().geometry().bottom() < login.access_selection.y()
    assert login.username_input.width() == login.password_input.width()
    assert login.password_input.echoMode() == QLineEdit.Password
    assert login.login_button.isDefault()
    login.findChild(QToolButton, "DialogClose").click()
    assert not login.isVisible() and not login.pwd_checked


def test_generated_analysis_names_only_translate_matching_numbered_defaults(app):
    from ui.sequence.item_labels import ANALYSIS_LABELS, analysis_display_name

    for kind, label in ANALYSIS_LABELS.items():
        assert analysis_display_name(label + "12", kind) == label + "12"
    language.save_language("en_US")
    language.install_language(app)
    for kind, label in ANALYSIS_LABELS.items():
        translated = language.translate(label)
        assert translated != label
        assert analysis_display_name(label + "12", kind) == translated.rstrip() + " 12"
        for custom in ["样本一", label + "12 左", label + "00", label + "A"]:
            assert analysis_display_name(custom, kind) == custom
    assert analysis_display_name("声压级 (SPL) 1", "HD") == "声压级 (SPL) 1"


def test_sequence_add_move_remove_and_confirm_clear(app, tmp_path, monkeypatch):
    from ui import operation_sequence as sequence
    from ui.sequence.item_labels import ANALYSIS_LABELS

    monkeypatch.setattr(sequence, "DEFAULT_DIR", str(Path.cwd()) + "/")
    monkeypatch.setattr(sequence.LogManager, "set_log_handler", lambda *args: None)
    monkeypatch.setattr(sequence.LoadUiConfig, "_load_sequence_config_registry", lambda: {})
    path = tmp_path / "queue.json"
    acq = {"name": "导入音频", "mode": "IMPORT_AUDIO", "detail": {"sample_rate": 44100}}
    original = json.dumps([{"seq1": {"acq": acq}}])
    path.write_text(original, encoding="utf-8")
    dialog = sequence.AnalysisModelSelect(str(path))
    view = dialog.select_list
    group = dialog.analysis_model.item(1)
    for key in ("FFT", "SPL"):
        row = list(ANALYSIS_LABELS).index(key)
        dialog.analysis_list.setCurrentIndex(group.child(row).index())
        assert dialog.add_button.isEnabled()
        dialog.add_button.click()
    assert view.model().rowCount() == 3
    view.setCurrentIndex(view.model().index(2, 0))
    dialog.move_buttons[1].click()
    assert view.currentIndex().row() == 1
    assert view.currentIndex().data(Qt.UserRole) == "SPL"
    dialog.remove_button.click()
    assert view.model().rowCount() == 2
    assert view.config[0].display_sequence == [ANALYSIS_LABELS["FFT"] + "1"]
    prompts = []

    def cancel(*args):
        prompts.append(args[-1])
        return sequence.MessageBox.No

    monkeypatch.setattr(sequence.MessageBox, "question", cancel)
    view.setCurrentIndex(view.model().index(0, 0))
    dialog.remove_button.click()
    dialog.clear_button.click()
    assert prompts == [sequence.MessageBox.No] * 2
    assert view.model().rowCount() == 2
    monkeypatch.setattr(sequence.MessageBox, "question", lambda *args: sequence.MessageBox.Yes)
    dialog.clear_button.click()
    assert not view.config and view.model().rowCount() == 0
    assert not dialog.clear_button.isEnabled()
    assert not dialog.remove_button.isEnabled()
    assert path.read_text(encoding="utf-8") == original
    dialog.reject()


def test_sequence_drag_reorder_rename_and_reload_keep_configuration_keys(app, tmp_path, monkeypatch):
    from ui import operation_sequence as sequence
    from ui.sequence.item_labels import ANALYSIS_LABELS

    language.save_language("en_US")
    language.install_language(app)
    monkeypatch.setattr(sequence, "DEFAULT_DIR", str(Path.cwd()) + "/")
    monkeypatch.setattr(sequence.LogManager, "set_log_handler", lambda *args: None)
    monkeypatch.setattr(sequence.LoadUiConfig, "_load_sequence_config_registry", lambda: {})
    path = tmp_path / "sequence.json"
    acq = {"name": "导入音频", "mode": "IMPORT_AUDIO", "detail": {"sample_rate": 44100}}
    path.write_text(json.dumps([{"seq1": {"acq": acq}}]), encoding="utf-8")
    dialog = sequence.AnalysisModelSelect(str(path))
    view = dialog.select_list
    group = dialog.analysis_model.item(1)
    sources = [group.child(row).data(Qt.UserRole) for row in range(group.rowCount())]
    assert sources == list(ANALYSIS_LABELS.values())
    assert sources.count("快速傅里叶变换 (FFT) ") == 1
    spl = group.child(sources.index(ANALYSIS_LABELS["SPL"])).index()
    mime = dialog.analysis_model.mimeData([spl])
    drop = QDropEvent(QPointF(), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    view.dragenterevent(drop)
    view.dropevent(drop)
    dialog.analysis_list.setCurrentIndex(spl)
    dialog.add_analysis_btn_clicked()

    def display(row):
        option = QStyleOptionViewItem()
        view.itemDelegate().initStyleOption(option, view.model().index(row, 0))
        return option.text

    assert display(0) == "Import Audio"
    assert display(1) == "Sound Pressure Level (SPL) 1"
    assert display(2) == "Sound Pressure Level (SPL) 2"
    titles = []
    fake_dialog = SimpleNamespace(setWindowTitle=titles.append, exec_=lambda: 0)
    monkeypatch.setattr(view, "create_config_dialog", lambda *args: fake_dialog)
    view.show_dialog("声压级 (SPL) 1")
    assert titles == [display(1)]

    view.index_num = 2
    view.itemmove("up")
    assert display(1) == "Sound Pressure Level (SPL) 2"
    index = view.model().index(1, 0)
    editor = QLineEdit()
    view.itemDelegate().setEditorData(editor, index)
    assert editor.text() == display(1)
    view.itemDelegate().setModelData(editor, view.model(), index)
    assert index.data() == "声压级 (SPL) 2"
    view.old_name = index.data()
    view.is_update_config = True
    editor.setText("左侧通道")
    view.itemDelegate().setModelData(editor, view.model(), index)
    payload = dialog.format_config_data(view.config)
    assert sequence.LoadUiConfig.save_sequence_config_to_json(payload, str(path))
    view.load_model_config(str(path))
    assert view.config[0].display_sequence == ["左侧通道", "声压级 (SPL) 1"]
    assert display(1) == "左侧通道"
    assert display(2) == "Sound Pressure Level (SPL) 1"
    dialog.close()


def test_curve_color_text_and_palette_keep_color_values(app):
    from consts.acoustic_analysis.curve_style_consts import MAIN_CURVE_COLOR, PRESET_CURVE_COLORS
    from ui.ui_analysis_config.curve_color_config_widget import CurveColorConfigWidget, PresetColorDialog

    language.save_language("en_US")
    language.install_language(app)
    widget = CurveColorConfigWidget()
    labels = widget.findChildren(QLabel, "curveColorFieldLabel")
    assert {label.text() for label in labels} == {"Main Curve Color", "Upper Limit Color", "Lower Limit Color"}
    palette = PresetColorDialog(widget.colors()[MAIN_CURVE_COLOR])
    for source, color in PRESET_CURVE_COLORS:
        button = palette._color_buttons[color]
        assert button.accessibleName() != source
        assert button.accessibleName() in button.toolTip()
    palette._color_buttons["#2563EB"].click()
    widget.set_color(MAIN_CURVE_COLOR, palette.selected_color)
    assert widget.colors()[MAIN_CURVE_COLOR] == "#2563EB"
    assert widget._color_buttons[MAIN_CURVE_COLOR].accessibleName() == "Main Curve Color #2563EB"
    palette.close()
    widget.close()


@pytest.mark.parametrize("frozen", [False, True])
def test_restart_releases_lock_and_uses_current_interpreter(app, monkeypatch, frozen):
    import main_window_Launcher as launcher
    from base.deployment import ui

    steps = []
    monkeypatch.delenv("SPEAKER_TRIAL_MODE", raising=False)
    monkeypatch.setattr(launcher.sys, "argv", ["app", "--migrate-data"])
    monkeypatch.setattr(launcher.sys, "frozen", frozen, raising=False)
    lock = SimpleNamespace(close=lambda: steps.append("unlock"))
    monkeypatch.setattr(ui, "open_deployment", lambda **kwargs: (lock, None))
    monkeypatch.setattr(launcher, "MainWindowLauncher", lambda: SimpleNamespace(run=lambda: language.RESTART_EXIT_CODE))

    def start(program, args):
        steps.append((program, args))
        return True

    monkeypatch.setattr(launcher.QProcess, "startDetached", start)
    assert launcher.main() == 0
    args = [] if frozen else [str(Path(launcher.__file__).resolve())]
    assert steps == ["unlock", (launcher.sys.executable, args)]


def test_english_role_values_and_fba_config_are_language_independent(app, monkeypatch):
    from ui.login_window import LoginWindow, LogManager
    from ui.ui_analysis_config.fba_config_dialog import FbaConfigWindow

    monkeypatch.setattr(LogManager, "set_log_handler", lambda *args: None)
    language.save_language("en_US")
    language.install_language(app)
    login = LoginWindow()
    for index, role in enumerate(("Admin", "Engineer", "Operator")):
        login.access_selection.setCurrentIndex(index)
        assert login.access_selection.currentData() == role
        assert login.add_account_botton.isEnabled() == (role == "Admin")
    manager = SimpleNamespace(load_config=lambda: {"FBA1": {"band_strategy": "自定义"}})
    window = FbaConfigWindow(manager, "FBA1")
    assert window.strategy_combo.currentText() == "Custom"
    assert window.get_default_config()["band_strategy"] == "自定义"
    window.strategy_combo.setCurrentText("Equal width")
    assert window.get_default_config()["band_strategy"] == "等宽"
    window.close()
    login.close()
