"""First-run deployment dialogs; the existing login workflow is unchanged."""

from dataclasses import replace
import os
from pathlib import Path

from base.language_manager import translate
from base.deployment.bootstrap import install_account_database, prepare, validate_root, write_state
from base.deployment.legacy_import import ImportTargetNotEmpty, ensure_empty_import_target, import_legacy
from base.deployment.state import DeploymentError, deployment_lock, read_json
from consts.app_paths import AppPaths


def open_deployment(configure=False, migrate=False):
    """Return an acquired lifetime lock and configured paths, or None on cancel."""
    from PyQt5.QtWidgets import QFileDialog, QMessageBox
    paths = AppPaths.current()
    source = None
    if not configure and (migrate or not paths.state_file.exists()):
        raise DeploymentError(translate("尚未完成安装配置。请重新运行安装包，配置数据并导入交付方提供的账号数据库后再启动软件。"))
    if not configure and read_json(paths.state_file).get("status") not in ("ready", "needs_account"):
        raise DeploymentError(translate("尚未完成安装或账号数据库配置，请重新运行安装包导入交付方提供的数据库。"))
    if migrate:
        source = QFileDialog.getExistingDirectory(None, translate("请先关闭旧版本软件，再选择原程序或数据目录"))
        if not source:
            return None
    if configure and (migrate or (not paths.state_file.exists() and not os.environ.get("SPEAKER_DATA_ROOT"))):
        if (migrate and paths.state_file.exists()) or QMessageBox.question(None, translate("业务数据目录"), translate("默认位置：{0}\n是否选择其他业务数据目录？").format(paths.data_root)) == QMessageBox.Yes:
            selected = QFileDialog.getExistingDirectory(None, translate("选择专用的空业务数据目录"))
            if not selected:
                return None
            paths = replace(paths, data_root=Path(selected).resolve())
        if source:
            while True:
                try:
                    ensure_empty_import_target(paths.data_root)
                    break
                except ImportTargetNotEmpty as exc:
                    QMessageBox.warning(None, translate("请选择空的导入目标目录"), str(exc))
                    selected = QFileDialog.getExistingDirectory(None, translate("选择另一个专用的空目录；取消将退出导入"))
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
                report = import_legacy(paths, source, allow_missing=True, replace_existing=True, activate=False)
            if report["missing_references"]:
                QMessageBox.warning(None, translate("数据已复制，部分文件缺失"), translate("已复制现有数据和配置，保留全部历史记录。\n缺失文件数量：{0}\n这些文件暂时不可用，可稍后补齐。\n\n完整清单：{1}").format(len(report['missing_references']), paths.data_root / 'import-report.json'))
        status = prepare(paths, activate=not bool(source), adopt=bool(source), allow_upgrade=configure)
        if status == "needs_account":
            if not configure:
                raise DeploymentError(translate("尚未导入可用账号数据库，请重新运行安装包导入交付方提供的 system_data.db。"))
            QMessageBox.information(None, translate("导入账号数据库"), translate("当前数据中没有可用账号。请选择交付方提供的 system_data.db。\n软件不会创建管理员，也不要求设置用户名或密码。"))
            supplied, _ = QFileDialog.getOpenFileName(None, translate("选择交付方提供的账号数据库"), "", translate("账号数据库 (system_data.db);;数据库 (*.db)"))
            if not supplied:
                lock.close()
                return None
            install_account_database(paths, Path(supplied), activate=not bool(source), adopt=bool(source))
        if source:
            write_state(paths, "ready")
        return lock, paths
    except BaseException:
        lock.close()
        raise
