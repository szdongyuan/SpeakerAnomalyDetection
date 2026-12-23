"""Bridge existing queue editors to station WAV positions without device coupling."""
import copy
import os

from base.load_config import LoadUiConfig
from base.product_test.config_validation import validate_structure, validate_references
from base.sequence_queue_references import queue_path_key
from base.test_queue_catalog import queue_info_from_data, resolve_queue_path
from consts import error_code


def wav_positions(drafts):
    counts = [len(station["channels"]) for draft in drafts
              for station in draft.data.get("stations", [])]
    return list(range(max(counts, default=1))) or [0]


def queue_signal_channels(path, scanner, drafts, signal_type):
    """Return compatible WAV positions, or None when no product maps this queue."""
    projects = [(draft.data, draft.editing_condition_id) for draft in drafts]
    if path:
        # Saving checks both current drafts and persisted products that share this queue.
        references = scanner.find_references(path).references
        for filename in {ref.product_path for ref in references if ref.product_path}:
            code, data = LoadUiConfig.load_data_from_json(filename)
            if code == error_code.OK and isinstance(data, dict) and not validate_structure(data):
                projects.append((data, None))
    if not projects:
        return None

    aliases = set()
    if path:
        directory = os.path.dirname(scanner.queue_registry_path)
        target = queue_path_key(path, directory)
        registry = LoadUiConfig._load_sequence_config_registry(scanner.queue_registry_path)
        aliases = {
            name for name, value in registry.items()
            if name != "using_config_path" and isinstance(value, str)
            and queue_path_key(resolve_queue_path(value, directory), directory) == target
        }
    matching = []
    for project, editing_condition_id in projects:
        conditions = project["conditions"]
        bound = [c for c in conditions if c["test_queue"] in aliases]
        if not bound and editing_condition_id:
            bound = [c for c in conditions if c["condition_id"] == editing_condition_id]
        elif not bound and drafts:
            # A newly created queue has no registered name yet.
            bound = [c for c in conditions if not c["test_queue"]]
        applicable = {key for c in bound for key in c["applicable_station_ids"]}
        for station in project["stations"]:
            if bound and station["station_id"] not in applicable:
                continue
            channels = station["channels"]
            if any(ch["signal_type"] for ch in channels):
                matching.append({i for i, ch in enumerate(channels) if ch["signal_type"] == signal_type})
    return sorted(set.intersection(*matching)) if matching else None


def validate_queue_save(payload, path, manager, drafts=(), *, missing_by_product=None):
    """Validate item channel positions in every referencing station's WAV."""
    key = os.path.normcase(os.path.abspath(path))
    catalog = manager.load_queue_catalog()
    names = {name for name, info in catalog.items() if os.path.normcase(os.path.abspath(info["path"])) == key}
    for name in names:
        catalog[name] = queue_info_from_data(path, payload)
    projects = [(d.data, True) for d in drafts]
    for entry in manager.load_registry()["configs"]:
        project_path = os.path.join(manager.program_dir, entry["file"])
        code, project = LoadUiConfig.load_data_from_json(project_path)
        if code == error_code.OK and isinstance(project, dict) and "conditions" in project:
            projects.append((project, False))
    errors = []
    for project, is_draft in projects:
        # The reference scanner reports unreadable conditions separately. They
        # must not prevent validation of other readable product references.
        rows = project.get("conditions", []) if isinstance(project, dict) else []
        if not isinstance(rows, list):
            continue
        conditions = [c for c in rows if isinstance(c, dict)
                      and isinstance(c.get("test_queue"), str) and c["test_queue"] in names]
        if not conditions:
            continue
        checked = copy.deepcopy(project)
        checked["conditions"] = copy.deepcopy(conditions)
        if is_draft:
            # Parent drafts can be incomplete while a queue is being edited.
            # Check established mappings, not unrelated product required fields.
            mapped = {s["station_id"] for s in checked["stations"]
                      if any(c["signal_type"] for c in s["channels"])}
            for condition in checked["conditions"]:
                condition["applicable_station_ids"] = [
                    key for key in condition["applicable_station_ids"] if key in mapped]
            problems = []
        else:
            problems = validate_structure(checked)
        name = project.get("project_name") or "未命名项目"
        if not problems:
            missing = missing_by_product.setdefault(name, {}) if missing_by_product is not None else None
            problems = validate_references(checked, catalog, allow_unassigned_channels=is_draft,
                                           missing_channels=missing)
        errors.extend(f"{name}：{error}" for error in problems)
    return errors
