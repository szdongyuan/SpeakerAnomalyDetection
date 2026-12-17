"""Startup-only Qt translation; changing preference never changes live UI state."""

import logging
from pathlib import Path

from PyQt5.QtCore import QCoreApplication, QLibraryInfo, QObject, QTranslator

from ui.appearance.typography import ENGLISH_FONT_FAMILY
from base.application_preferences import (
    ApplicationPreferences, DEFAULT_LANGUAGE, PreferencesError, SUPPORTED_LANGUAGES,
)


def tr(source):
    """Translate application-owned display text, never user data or config values."""
    return QCoreApplication.translate("App", source)


class LanguageManager(QObject):
    def __init__(self, app, preferences=None, resource_dir=None):
        super().__init__(app)
        self.app = app
        self.preferences = preferences if preferences is not None else ApplicationPreferences()
        self.resource_dir = Path(resource_dir) if resource_dir is not None else (
            Path(__file__).resolve().parent / "resources"
        )
        self.active_language = DEFAULT_LANGUAGE
        self.preferred_language = DEFAULT_LANGUAGE
        self.startup_warnings = []
        self.translators = []
        self.preference_valid = True
        try:
            self.preferred_language = self.preferences.load_language()
        except PreferencesError as exc:
            self.preference_valid = False
            logging.getLogger(__name__).warning("%s", exc)
            self.startup_warnings.append(
                "语言设置无法读取，本次使用中文。\n"
                "Cannot read the language preference. Chinese will be used for this session."
            )
        if self.preferred_language == "en_US":
            translator = QTranslator(self)
            if translator.load(str(self.resource_dir / "app_en_US.qm")):
                app.installTranslator(translator)
                self.translators.append(translator)
                self.active_language = "en_US"
            else:
                logging.getLogger(__name__).warning("English translation resource could not be loaded")
                self.startup_warnings.append(
                    "英文翻译资源无法加载，本次使用中文。\n"
                    "English translations could not be loaded. Chinese will be used for this session."
                )
        if self.active_language == "zh_CN":
            qt_translator = QTranslator(self)
            if qt_translator.load("qtbase_zh_CN", QLibraryInfo.location(QLibraryInfo.TranslationsPath)):
                app.installTranslator(qt_translator)
                self.translators.append(qt_translator)

    def save_preference(self, language):
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {language}")
        if language == self.preferred_language and self.preference_valid:
            return False
        self.preferences.save_language(language)
        self.preferred_language = language
        self.preference_valid = True
        return True


def initialize_language(app, preferences=None, resource_dir=None):
    manager = getattr(app, "_language_manager", None)
    if manager is None:
        manager = LanguageManager(app, preferences, resource_dir)
        app._language_manager = manager
        if manager.active_language == "en_US":
            from PyQt5.QtGui import QFont
            app.setFont(QFont(ENGLISH_FONT_FAMILY, 10))
    return manager
