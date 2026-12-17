"""Managed model files and existing registry, with recoverable filesystem writes."""

from contextlib import closing
from datetime import datetime
from pathlib import Path
import re
import shutil
import sqlite3
from uuid import uuid4

from base.ai.model_catalog import AiModelCatalog
from base.ai.ai_model_contract import AiCancelled, AiModelError, load_package, read_json, read_model_config, write_json
from base.test_queue_catalog import resolve_queue_path


class AiModelService:
    def __init__(self, database_path, model_root, queue_registry_path=None):
        self.database_path = Path(database_path).resolve()
        self.model_root = Path(model_root).resolve()
        self.managed_root = self.model_root / "models" / "onnx"
        self.queue_registry_path = Path(queue_registry_path) if queue_registry_path else None
        self.catalog = AiModelCatalog(self.database_path, self.model_root)

    def get_record(self, model_id):
        for record in self.catalog.list_records():
            if record.model_id == model_id:
                return record
        raise AiModelError("registry_read", "模型登记不存在，请刷新列表")

    def package_for(self, model_id):
        record = self.get_record(model_id)
        path = (self.model_root / record.model_path).resolve()
        config = (self.model_root / record.config_path).resolve()
        if path.name != "model.onnx" or config.parent != path.parent or config.name not in ("config.yml", "config.yaml", "manifest.json"):
            raise AiModelError("package_validate", "该记录不是完整的 ONNX 模型包，请重新导入")
        package = load_package(path.parent)
        if package.filenames[0] != config.name:
            raise AiModelError("package_validate", "模型包配置路径与登记不一致，请重新导入")
        return package

    def initialize_registry(self):
        """Initialize/migrate on model-management entry or an explicit import."""
        from base.db_manager import DataSave
        from consts import error_code
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        database = DataSave(str(self.database_path))
        try:
            code, message = database.create_table()
            if code != error_code.OK:
                raise AiModelError("registry_write", message)
        finally:
            if database.connection is not None:
                database.close()
        # Cleanup follows the committed migration; never touch source packages.
        for record in self.catalog.list_records():
            if not re.fullmatch(r"[0-9a-f]{32}", record.model_id):
                continue
            directory = self.managed_root / record.model_id
            if (self.model_root / record.model_path).resolve() == directory / "model.onnx":
                directory = self.managed_directory(record.model_id)
                (directory / "validation.json").unlink(missing_ok=True)

    def managed_directory(self, model_id):
        """Resolve a managed ID without trusting paths from queue files."""
        if not re.fullmatch(r"[0-9a-f]{32}", model_id):
            raise AiModelError("registry_write", "受管模型 ID 格式无效")
        path = self.managed_root / model_id
        if path.resolve().parent != self.managed_root.resolve() or path.is_symlink():
            raise AiModelError("registry_write", "受管模型目录越界")
        return path

    def recover(self):
        if not self.managed_root.exists():
            return
        ids = {r.model_id for r in self.catalog.list_records()}
        for journal in self.managed_root.glob("*.operation.json"):
            operation = read_json(journal)
            model_id = operation["model_id"]
            target = self.managed_directory(model_id)
            temporary = self.managed_root / f".{model_id}.pending"
            trash = self.managed_root / f".{model_id}.deleted"
            for path in (temporary, trash):
                if path.resolve().parent != self.managed_root.resolve() or path.is_symlink():
                    raise AiModelError("registry_write", "恢复目录越界")
            if operation["kind"] == "import":
                if model_id not in ids and target.exists():
                    shutil.rmtree(target)
                if temporary.exists():
                    shutil.rmtree(temporary)
            elif operation["kind"] == "delete":
                if trash.exists():
                    if model_id in ids:
                        if target.exists():
                            raise AiModelError("registry_write", "删除恢复存在目录冲突")
                        trash.rename(target)
                    else:
                        shutil.rmtree(trash)
            elif operation["kind"] == "repair":
                # Finish recovery of repair journals left by older versions.
                if trash.exists():
                    if target.exists():
                        shutil.rmtree(trash)
                    else:
                        trash.rename(target)
                if temporary.exists():
                    shutil.rmtree(temporary)
            else:
                raise AiModelError("registry_write", "未知模型恢复操作")
            journal.unlink()

    def _matches_damaged_model(self, record, package):
        if record.model_name == package.name:
            return True
        # A renamed model can still be identified from its registered configuration.
        try:
            manifest, _ = read_model_config(self.model_root / record.config_path)
        except AiModelError:
            return False
        return isinstance(manifest, dict) and all(
            manifest.get(key) == package.manifest[key] for key in ("package_id", "version")
        )

    def import_package(self, source, cancel=None, progress=lambda value: None):
        from base.ai.onnx_inference import OnnxInference
        package = load_package(source)
        self.initialize_registry()
        self.managed_root.mkdir(parents=True, exist_ok=True)
        self.recover()
        if cancel and cancel.is_set():
            raise AiCancelled()
        for record in self.catalog.list_records():
            if Path(record.model_path).suffix.lower() != ".onnx":
                continue
            try:
                existing = self.package_for(record.model_id)
            except (AiModelError, OSError) as error:
                if self._matches_damaged_model(record, package):
                    references = self.usage(record.model_id)
                    if references:
                        raise AiModelError(
                            "package_validate",
                            f"模型文件或配置不可用。请先在队列「{'、'.join(references)}」中取消引用，再删除模型并重新导入。",
                        ) from error
                    raise AiModelError(
                        "package_validate", f"模型「{record.model_name}」的文件或配置不可用，请先删除该模型登记后重新导入"
                    ) from error
                continue
            same_identity = all(existing.manifest[key] == package.manifest[key] for key in ("package_id", "version"))
            if same_identity:
                if existing.digest != package.digest:
                    raise AiModelError("package_validate", "同一模型版本内容不同，请使用新的版本号")
                return {"model_id": record.model_id, "duplicate": True}
        model_id = uuid4().hex
        target = self.managed_directory(model_id)
        temporary = self.managed_root / f".{model_id}.pending"
        journal = self.managed_root / f"{model_id}.operation.json"
        write_json(journal, {"kind": "import", "model_id": model_id})
        runtime = None
        try:
            temporary.mkdir()
            for name in package.filenames:
                shutil.copy2(package.directory / name, temporary / name)
            copied = load_package(temporary)
            if copied.digest != package.digest:
                raise AiModelError("package_validate", "源模型包在复制期间发生变化")
            if cancel and cancel.is_set():
                raise AiCancelled()
            progress("正在校验 ONNX 模型和预处理…")
            runtime = OnnxInference(temporary, copied.digest)
            runtime.probe()
            runtime.close()
            runtime = None
            if cancel and cancel.is_set():
                raise AiCancelled()
            progress("正在保存模型登记…")
            temporary.rename(target)
            with closing(sqlite3.connect(self.database_path)) as db, db:
                inserted = db.execute(
                    "INSERT INTO training_model_table "
                    "(model_id,model_name,model_path,config_path,input_dim,output_dim,accuracy,update_date,model_description) "
                    "VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT(model_name) DO NOTHING",
                    (model_id, copied.name, str((target / "model.onnx").relative_to(self.model_root)),
                     str((target / copied.filenames[0]).relative_to(self.model_root)),
                     str(copied.manifest["input"]["shape"]), copied.manifest["output"]["shape"][-1],
                     None, datetime.now().isoformat(timespec="seconds"), ""),
                )
                if inserted.rowcount == 0:
                    raise AiModelError("registry_write", "已存在同名模型，请修改模型名称后重新导入。")
        finally:
            if runtime is not None:
                runtime.close()
            self.recover()
        return {"model_id": model_id, "duplicate": False}

    def usage(self, model_id):
        record = self.get_record(model_id)
        if self.queue_registry_path is None or not self.queue_registry_path.exists():
            return []
        registry = read_json(self.queue_registry_path)
        if not isinstance(registry, dict):
            raise AiModelError("usage", "队列注册表格式错误，无法确认模型引用")
        references = []

        def visit(value, source):
            if isinstance(value, dict):
                if value.get("type") == "AI" and (
                    value.get("model_id") == model_id or value.get("analyse_model_name") == record.model_name
                ):
                    references.append(source)
                for item in value.values():
                    visit(item, source)
            elif isinstance(value, list):
                for item in value:
                    visit(item, source)

        checked = set()
        for alias, stored in registry.items():
            if stored in (None, "") and alias == "using_config_path":
                continue
            if not isinstance(stored, str) or not stored:
                raise AiModelError("usage", f"队列路径无效：{alias}")
            path = resolve_queue_path(stored, str(self.queue_registry_path.parent))
            if path not in checked:
                queue = read_json(path)
                if not isinstance(queue, list) or not all(isinstance(group, dict) for group in queue):
                    raise AiModelError("usage", f"队列格式错误，无法确认模型引用：{alias}")
                visit(queue, alias)
                checked.add(path)
        return sorted(set(references))

    def is_managed_copy(self, record):
        model_id = record.model_id
        actual = (self.model_root / record.model_path).resolve()
        return bool(re.fullmatch(r"[0-9a-f]{32}", model_id)) and actual == self.managed_root / model_id / "model.onnx"

    def delete_model(self, model_id):
        self.recover()
        references = self.usage(model_id)
        if references:
            raise AiModelError("usage", "模型被队列引用：" + "、".join(references))
        record = self.get_record(model_id)
        managed = self.is_managed_copy(record)
        journal = None
        if managed:
            target = self.managed_directory(model_id)
            journal = self.managed_root / f"{model_id}.operation.json"
            write_json(journal, {"kind": "delete", "model_id": model_id})
            if target.exists():
                target.rename(self.managed_root / f".{model_id}.deleted")
        try:
            with closing(sqlite3.connect(self.database_path)) as db, db:
                db.execute("DELETE FROM training_model_table WHERE model_id=?", (model_id,))
        finally:
            if journal:
                self.recover()
        return {"removed_files": managed}

    def update_note(self, model_id, note):
        self.get_record(model_id)
        with closing(sqlite3.connect(self.database_path)) as db, db:
            db.execute("UPDATE training_model_table SET model_description=? WHERE model_id=?", (note, model_id))

    def rename_model(self, model_id, name):
        """Rename the local registry entry without changing the model package."""
        name = name.strip()
        if not name or len(name) > 120 or any(ord(char) < 32 for char in name):
            raise AiModelError('registry_write', '模型名称须为 1–120 个字符，不能包含换行或控制字符')
        record = self.get_record(model_id)
        if record.model_name == name:
            return
        references = self.usage(model_id)
        if references:
            raise AiModelError('usage', '模型被队列引用，请先解除引用再重命名：' + '、'.join(references))
        with closing(sqlite3.connect(self.database_path)) as db, db:
            db.execute('BEGIN IMMEDIATE')
            if db.execute('SELECT 1 FROM training_model_table WHERE model_name=? AND model_id<>?',
                          (name, model_id)).fetchone():
                raise AiModelError('registry_write', '已存在同名模型，请使用其他名称')
            changed = db.execute('UPDATE training_model_table SET model_name=? WHERE model_id=?', (name, model_id))
            if changed.rowcount != 1:
                raise AiModelError('registry_write', '模型登记不存在，请刷新列表')
