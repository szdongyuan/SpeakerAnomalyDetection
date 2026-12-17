"""PyInstaller hook: use --additional-hooks-dir scripts/packaging.

Bundle read-only translations, never the operator's language preference.
"""

from pathlib import Path

from PyInstaller.utils.hooks import get_package_paths


_, package_path = get_package_paths("ui.i18n")
catalog = Path(package_path) / "resources/app_en_US.qm"
if not catalog.is_file():
    raise RuntimeError("Compile ui/i18n/resources/app_en_US.ts with scripts/manage_translations.py before packaging")
datas = [(str(catalog), "ui/i18n/resources")]
