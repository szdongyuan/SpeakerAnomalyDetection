"""Application language preference, independent of product configuration."""

import json
import logging
import os
import sys
import tempfile
from pathlib import Path

from consts.running_consts import DEFAULT_DIR


DEFAULT_LANGUAGE = "zh_CN"
SUPPORTED_LANGUAGES = ("zh_CN", "en_US")


class PreferencesError(Exception):
    """A language preference could not be read or committed."""


class ApplicationPreferences:
    def __init__(self, path=None):
        # A one-file executable unpacks __file__ into a temporary directory.
        # Keep the preference beside the executable so it survives relaunches.
        root = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(DEFAULT_DIR)
        self.path = Path(path) if path is not None else root / "ui/ui_config/application_preferences.json"

    def load_language(self):
        try:
            with self.path.open(encoding="utf-8") as stream:
                data = json.load(stream)
        except FileNotFoundError:
            return DEFAULT_LANGUAGE
        except (OSError, UnicodeError, ValueError) as exc:
            raise PreferencesError(f"Cannot read language preference: {exc}") from exc
        if not isinstance(data, dict) or data.get("language") not in SUPPORTED_LANGUAGES:
            raise PreferencesError("Unsupported language preference")
        return data["language"]

    def save_language(self, language):
        if language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {language}")
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=f".{self.path.name}.", suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
                json.dump({"language": language}, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            temporary = None
        except OSError as exc:
            raise PreferencesError(f"Cannot save language preference: {exc}") from exc
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    logging.getLogger(__name__).warning(
                        "Could not remove temporary preference file: %s", temporary, exc_info=True,
                    )
