"""界面国际化：启动时应用语言，手动重启后生效。"""

from .runtime import LanguageManager, initialize_language, tr
from .widgets import LanguageMenu, show_language_notice, show_startup_warnings

__all__ = [
    "LanguageManager", "LanguageMenu", "initialize_language", "tr",
    "show_language_notice", "show_startup_warnings",
]
