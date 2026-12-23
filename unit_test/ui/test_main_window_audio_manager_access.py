import logging
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PyQt5.QtCore import QCoreApplication, QEvent, QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QLabel, QPushButton

import main_window as main_window_module


@pytest.fixture
def window(ui_qapp, monkeypatch):
    monkeypatch.setattr(main_window_module.LogManager, "set_log_handler", logging.getLogger)
    monkeypatch.setattr(
        main_window_module, "restore_or_default", lambda **kwargs: (None, None, [], [])
    )
    monkeypatch.setattr(main_window_module.MainWindow, "init_ui", lambda self: None)
    monkeypatch.setattr(
        main_window_module.MainWindow, "_init_ve_hardware_runtime", lambda self: None
    )
    instance = main_window_module.MainWindow(
        recording_bridge=SimpleNamespace(shutdown=lambda: None, service=object())
    )
    instance.function_audio_manager.triggered.connect(instance.on_audio_manager_init)
    instance.on_access_lvl_changed()
    yield instance
    instance.deleteLater()
    QCoreApplication.sendPostedEvents(instance, QEvent.DeferredDelete)


@pytest.mark.parametrize("access_lvl", [None, "", "Unknown"])
def test_audio_manager_menu_is_disabled_without_valid_role(window, access_lvl):
    window.access_lvl = access_lvl
    window.on_access_lvl_changed()

    assert not window.function_audio_manager.isEnabled()


@pytest.mark.parametrize("access_lvl", ["Operator", "Engineer", "Admin"])
def test_audio_manager_opens_for_authenticated_roles(window, monkeypatch, access_lvl):
    window.workbench_controller = Mock(audio_tasks_pending=False, has_unfinished_round=False)
    window.workbench_controller.get_waveform_colors.return_value = {3: '#BC6412'}
    confirm = Mock(return_value=False)
    monkeypatch.setattr(main_window_module, "confirm_audio_manager_open", confirm)
    dialog = Mock()
    monkeypatch.setattr(main_window_module, "ArchiveAudioDataDialog", dialog)
    window.access_lvl = access_lvl
    window.on_access_lvl_changed()

    assert window.function_audio_manager.isEnabled()
    window.function_audio_manager.trigger()

    confirm.assert_not_called()
    dialog.assert_called_once()
    assert dialog.call_args.kwargs['waveform_colors'] == {3: '#BC6412'}
    dialog.return_value.show_test_interlock_notice.assert_called_once_with()
    dialog.return_value.exec.assert_called_once_with()


@pytest.mark.parametrize("incomplete", [False, True])
@pytest.mark.parametrize("action", ["继续打开", "取消", "close", Qt.Key_Escape, Qt.Key_Return])
def test_audio_manager_requires_explicit_confirmation(window, ui_qapp, monkeypatch, incomplete, action):
    window.access_lvl = "Operator"
    window.workbench_controller = Mock(audio_tasks_pending=False, has_unfinished_round=incomplete)
    window.sequence_window = Mock()
    window.sequence_window.toolsbar.tcp_dialog.has_connected_client = not incomplete
    window.on_access_lvl_changed()
    factory = Mock()
    monkeypatch.setattr(main_window_module, "ArchiveAudioDataDialog", factory)
    seen = []

    def decide():
        box = ui_qapp.activeModalWidget()
        buttons = {button.text(): button for button in box.findChildren(QPushButton)}
        seen.append((box.windowTitle(), box.findChild(QLabel).text(), list(buttons), factory.call_count))
        if action == "close":
            box.close()
        elif isinstance(action, str):
            buttons[action].click()
        else:
            QTest.keyClick(box, action)

    QTimer.singleShot(0, decide)
    window.on_audio_manager_init()
    prefix = "本轮测试尚未完成，" if incomplete else ""
    assert seen == [("音频数据管理", prefix + "打开期间无法启动测试，是否继续？", ["取消", "继续打开"], 0)]
    assert factory.call_count == int(action == "继续打开")
    assert window.function_audio_manager.isEnabled()


def test_cancelled_initial_login_keeps_audio_manager_disabled(window, monkeypatch):
    login = Mock()
    login.return_value.on_exec.return_value = (None, None)
    monkeypatch.setattr(main_window_module, "LoginWindow", login)

    window.on_login_window_init()

    assert window.access_lvl is None
    assert not window.function_audio_manager.isEnabled()


def test_audio_manager_is_disabled_when_access_is_cleared(window):
    window.access_lvl = "Admin"
    window.on_access_lvl_changed()
    assert window.function_audio_manager.isEnabled()

    window.access_lvl = None
    window.on_access_lvl_changed()

    assert not window.function_audio_manager.isEnabled()


@pytest.mark.parametrize("owner, flag", [
    ("analysis_service", "pending_task_count"),
    ("_workbench_archive_bridge", "pending"),
    ("audio_label_sync_bridge", "pending"),
    ("wav_relocation", "busy"),
])
def test_audio_manager_rechecks_work_on_entry_and_permissions_on_release(
        window, monkeypatch, owner, flag):
    window.access_lvl = "Operator"
    window.on_access_lvl_changed()
    dialog = Mock()
    monkeypatch.setattr(main_window_module, "ArchiveAudioDataDialog", dialog)
    tasks = SimpleNamespace(**{flag: 1})
    setattr(window, owner, tasks)
    window.on_audio_manager_init()  # The menu may still show the previous state.
    dialog.assert_not_called()
    assert not window.function_audio_manager.isEnabled()
    window.access_lvl = None
    window.on_access_lvl_changed()
    setattr(tasks, flag, 0)
    window._refresh_audio_manager_action()
    assert not window.function_audio_manager.isEnabled()
    window.access_lvl = "Operator"
    window.on_access_lvl_changed()
    assert window.function_audio_manager.isEnabled()


@pytest.mark.parametrize("raises", [False, True])
def test_audio_manager_subscribes_only_for_its_modal_lifetime(window, monkeypatch, raises):
    monkeypatch.setattr(main_window_module, "confirm_audio_manager_open", Mock(return_value=True))

    class Labels(QObject):
        changed = pyqtSignal(object)
        pending = 0

    bridge = Labels(window)
    window.audio_label_sync_bridge = bridge
    other_observer = Mock()
    bridge.changed.connect(other_observer)
    dialog = Mock()
    update = object()

    def execute():
        bridge.changed.emit(update)
        dialog.apply_audio_label_update.assert_called_once_with(update)
        if raises:
            raise RuntimeError("modal failure")

    dialog.exec.side_effect = execute
    monkeypatch.setattr(main_window_module, "ArchiveAudioDataDialog", lambda *args, **kwargs: dialog)
    window.access_lvl = "Engineer"
    if raises:
        with pytest.raises(RuntimeError, match="modal failure"):
            window.on_audio_manager_init()
    else:
        window.on_audio_manager_init()
    bridge.changed.emit(object())
    dialog.apply_audio_label_update.assert_called_once_with(update)
    assert other_observer.call_count == 2
