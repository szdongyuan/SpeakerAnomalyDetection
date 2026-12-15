"""Resolve resources and per-user business paths without importing the UI."""

from dataclasses import dataclass
import json
import ntpath
import os
from pathlib import Path
import sys


APP_ID = "SpeakerAnomalyDetection"
SOURCE_ROOT = Path(__file__).resolve().parents[1]


def local_app_data():
    if os.name == "nt":
        import ctypes
        buffer = ctypes.create_unicode_buffer(32768)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 28, None, 0, buffer) != 0:
            raise RuntimeError("Cannot resolve the Windows LocalAppData directory")
        return Path(buffer.value)
    return Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share"))


def user_root():
    """Resolve preferences even if the business deployment cannot be opened."""
    override = os.environ.get("SPEAKER_USER_ROOT")
    return (Path(override) if override is not None else local_app_data() / APP_ID).resolve()


@dataclass(frozen=True)
class AppPaths:
    install_root: Path
    resource_root: Path
    user_root: Path
    data_root: Path

    @classmethod
    def current(cls):
        install = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else SOURCE_ROOT
        resources = Path(getattr(sys, "_MEIPASS", SOURCE_ROOT))
        user = user_root()
        override = os.environ.get("SPEAKER_DATA_ROOT")
        data = Path(override) if override else user / "data"
        state_file = user / "bootstrap.json"
        if not override and state_file.exists():
            state = json.loads(state_file.read_text(encoding="utf-8"))
            if state.get("version") != 1 or not isinstance(state.get("data_root"), str):
                raise RuntimeError("Unsupported or invalid deployment state; restore bootstrap.json")
            data = Path(state["data_root"])
            if not data.is_absolute():
                raise RuntimeError("The configured data root must be absolute")
        return cls(install.resolve(), resources.resolve(), user.resolve(), data.resolve())

    @property
    def state_file(self):
        return self.user_root / "bootstrap.json"


def resource_path(relative):
    return str(AppPaths.current().resource_root / relative)


def resolve_data_path(value, root=None):
    """Preserve external absolute paths, including Windows cross-drive paths."""
    value = os.fspath(value)
    if os.path.isabs(value) or ntpath.isabs(value):
        return value.replace("\\", "/")
    return str(Path(root if root is not None else AppPaths.current().data_root) / value).replace("\\", "/")


def stored_path(value, root):
    """Store internal paths relatively and external paths without losing meaning."""
    value = os.fspath(value)
    if ntpath.isabs(value) and not os.path.isabs(value):
        return value.replace("\\", "/")
    path = Path(value).resolve()
    try:
        return path.relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()
