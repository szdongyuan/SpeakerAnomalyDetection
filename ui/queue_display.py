"""Queue labels independent of persisted registry aliases."""

import os

from base.sequence_queue_references import queue_path_key
from consts.running_consts import DEFAULT_DIR
from ui.appearance.typography import english_ui
from ui.i18n import tr


def is_default_queue_path(path):
    default_path = os.path.join(DEFAULT_DIR, "ui", "ui_config", "sequence_config.json")
    return bool(path) and queue_path_key(path, DEFAULT_DIR) == queue_path_key(default_path, DEFAULT_DIR)


def queue_display_name(name, path):
    # A saved default alias can point to a user queue. Keep its original key.
    return tr("默认配置") if name == "默认配置" or is_default_queue_path(path) else name


def queue_display_options(catalog, names, current_queue):
    """Collapse default-file aliases while retaining an existing stored selection."""
    default_names = [
        name for name in names if is_default_queue_path(catalog[name].get("path"))
    ]
    selected_default = None
    if default_names:
        if current_queue in default_names:
            selected_default = current_queue
        elif "默认配置" in default_names:
            selected_default = "默认配置"
        else:
            selected_default = default_names[0]
    options = []
    for name in names:
        if name in default_names and name != selected_default:
            continue
        path = catalog[name].get("path")
        label = queue_display_name(name, path)
        if selected_default and name == "默认配置" and name not in default_names and english_ui():
            label = tr("默认配置（{file}）").format(file=os.path.basename(path or name))
        options.append((label, name))
    return sorted(options)
