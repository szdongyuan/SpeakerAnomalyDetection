"""Gettext helper for translated feature text, with Chinese source fallback."""

import gettext
import os
from pathlib import Path
import sys


def _translation():
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    language = os.environ.get("SPEAKER_LANGUAGE", "zh_CN")
    return gettext.translation("messages", root / "src" / "locale", languages=[language], fallback=True)


tr_ = _translation().gettext
