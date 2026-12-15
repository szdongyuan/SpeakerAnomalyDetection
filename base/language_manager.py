"""Startup-only UI translations. Never translate stored identifiers or user data."""

import json
import logging
from pathlib import Path
import sys

from PyQt5.QtCore import QCoreApplication, QTranslator

from base.deployment.state import atomic_json
from base.font_manager import install_ui_fonts
from consts.app_paths import SOURCE_ROOT, user_root


LANGUAGES = {"zh_CN": "简体中文", "en_US": "English"}
DEFAULT_LANGUAGE = "zh_CN"
RESTART_EXIT_CODE = 83
CATALOG = Path(getattr(sys, "_MEIPASS", SOURCE_ROOT)) / "translations" / "app_en_US.qm"
logger = logging.getLogger(__name__)


def translate(text):
    return QCoreApplication.translate("Speaker", text)


def english_active():
    return getattr(QCoreApplication.instance(), "_speaker_translator", None) is not None


def _preferences():
    path = user_root() / "preferences.json"
    if not path.exists():
        return {}
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise ValueError("Expected a JSON object in preferences.json")
    return values


def preferred_language():
    try:
        code = _preferences().get("language", DEFAULT_LANGUAGE)
    except (OSError, ValueError, RuntimeError):
        logger.warning("Cannot read language preference", exc_info=True)
        return DEFAULT_LANGUAGE
    return code if isinstance(code, str) and code in LANGUAGES else DEFAULT_LANGUAGE


def save_language(code):
    if code not in LANGUAGES:
        raise ValueError("Unsupported UI language")
    values = _preferences()
    values["language"] = code
    atomic_json(user_root() / "preferences.json", values)


def install_language(app):
    """Install once before the first dialog. Keep the Python wrapper alive with the app."""
    code = _install_translator(app, preferred_language())
    install_ui_fonts(app, english=code == "en_US")
    return code


def _install_translator(app, code):
    previous = getattr(app, "_speaker_translator", None)
    if previous is not None:
        app.removeTranslator(previous)
        app._speaker_translator = None
    if code == DEFAULT_LANGUAGE:
        return code
    translator = QTranslator()
    if not translator.load(str(CATALOG)) or not app.installTranslator(translator):
        logger.warning("Cannot load %s. Using Chinese.", CATALOG)
        return DEFAULT_LANGUAGE
    app._speaker_translator = translator
    return code
