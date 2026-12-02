"""First-run deployment dialogs; the existing login workflow is unchanged."""

from dataclasses import replace
import os
from pathlib import Path

from base.deployment.bootstrap import prepare, provision_administrator, validate_root
from base.deployment.legacy_import import ImportTargetNotEmpty, ensure_empty_import_target, import_legacy
from base.deployment.state import DeploymentError, deployment_lock
from consts.app_paths import AppPaths


def open_deployment():
    """Return an acquired lifetime lock and configured paths, or None on cancel."""
    from PyQt5.QtWidgets import QFileDialog, QInputDialog, QLineEdit, QMessageBox
    paths = AppPaths.current()
    source = None
    if not paths.state_file.exists() and not os.environ.get("SPEAKER_DATA_ROOT"):
        box = QMessageBox()
        box.setWindowTitle("首次部署")
        box.setText("请选择新建业务数据，或导入旧版本数据。账号登录和机器绑定方式保持原样。")
        fresh = box.addButton("新建数据", QMessageBox.AcceptRole)
        legacy = box.addButton("导入旧数据", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Cancel)
        box.exec_()
        if box.clickedButton() not in (fresh, legacy):
            return None
        if box.clickedButton() == legacy:
            source = QFileDialog.getExistingDirectory(None, "请先关闭旧版本软件，再选择原程序或数据目录")
            if not source:
                return None
        if QMessageBox.question(None, "业务数据目录", f"默认位置：{paths.data_root}\n是否选择其他业务数据目录？") == QMessageBox.Yes:
            selected = QFileDialog.getExistingDirectory(None, "选择专用的空业务数据目录")
            if not selected:
                return None
            paths = replace(paths, data_root=Path(selected).resolve())
        if source:
            while True:
                try:
                    ensure_empty_import_target(paths.data_root)
                    break
                except ImportTargetNotEmpty as exc:
                    QMessageBox.warning(None, "请选择空的导入目标目录", str(exc))
                    selected = QFileDialog.getExistingDirectory(None, "选择另一个专用的空目录；取消将退出导入")
                    if not selected:
                        return None
                    paths = replace(paths, data_root=Path(selected).resolve())
    # Publish the selected root before any cached business constants are imported.
    os.environ["SPEAKER_DATA_ROOT"] = str(paths.data_root)
    validate_root(paths)
    lock = deployment_lock(paths)
    try:
        if source:
            from base.deployment.state import FileLock
            with FileLock(Path(source) / ".deployment.lock"):
                import_legacy(paths, source)
        status = prepare(paths)
        if status == "needs_account":
            username, accepted = QInputDialog.getText(None, "初始管理员配置", "管理员用户名：")
            if not accepted:
                lock.close()
                return None
            password, accepted = QInputDialog.getText(None, "初始管理员配置", "管理员密码：", QLineEdit.Password)
            if not accepted:
                lock.close()
                return None
            confirmation, accepted = QInputDialog.getText(None, "初始管理员配置", "再次输入密码：", QLineEdit.Password)
            if not accepted:
                lock.close()
                return None
            if password != confirmation:
                raise DeploymentError("两次密码输入不一致，请重新启动配置。")
            provision_administrator(paths, username, password)
        return lock, paths
    except BaseException:
        lock.close()
        raise
