"""English UI typography; Chinese keeps the existing project font settings."""

import re

from PyQt5.QtWidgets import QApplication


ENGLISH_FONT_FAMILY = "Segoe UI"


def english_ui():
    app = QApplication.instance()
    manager = getattr(app, "_language_manager", None)
    return manager is not None and manager.active_language == "en_US"


def font_family(original):
    return ENGLISH_FONT_FAMILY if english_ui() else original


def font_pixels(original):
    if not english_ui() or original < 16:
        return int(round(original))
    return max(13, int(round(original * 0.85)))


def stylesheet(source):
    if not english_ui() or "/* english typography */" in source:
        return source
    source = re.sub(r"font-family\s*:[^;{}]+", f"font-family: '{ENGLISH_FONT_FAMILY}'", source)
    source = re.sub(r"font-size\s*:\s*(\d+(?:\.\d+)?)px",
                    lambda match: f"font-size: {font_pixels(float(match.group(1)))}px", source)
    return source + "\n/* english typography */"
