"""Station/condition configuration drafts. WAV order is the channel list order."""

from copy import deepcopy
from uuid import uuid4

from base.recording_device_state import RecordingDeviceState, compatible_station_refs, legacy_soundcard_name


SIGNAL_TYPES = {"sound_pressure": "声学（麦克风）", "acceleration": "振动（加速度）"}
RUNTIME_UNAVAILABLE = "新产品配置的采集与分析执行流程尚未接通；当前可编辑、保存配置。"


def execution_settings(project):
    """Parse the optional execution section; only absence selects defaults."""
    if "execution" not in project:
        return {"mode": "per_condition", "condition_gap_seconds": 0.5}
    value = project["execution"]
    if not isinstance(value, dict) or set(value) != {"mode", "condition_gap_seconds"}:
        raise ValueError("启动与间隔配置必须包含 mode 和 condition_gap_seconds")
    if value["mode"] not in ("per_condition", "full_cycle"):
        raise ValueError("启动方式必须为逐工况触发或整轮触发")
    gap = value["condition_gap_seconds"]
    if type(gap) not in (int, float) or not 0 <= gap <= 86400 or round(gap, 3) != gap:
        raise ValueError("工况间隔必须为 0 至 86400 秒的有限数值，最多三位小数")
    return {"mode": value["mode"], "condition_gap_seconds": float(gap)}


def input_bindings(stations):
    for station in stations:
        for number, channel in enumerate(station["channels"], 1):
            hw = channel["hardware_channel"]
            if hw["device_ref"]:
                yield hw["device_ref"], hw["physical_channel_index"], station["station_name"], number


def input_conflict(stations):
    """A physical input belongs to one WAV channel in the entire product."""
    owners = {}
    for ref, index, name, number in input_bindings(stations):
        devices = owners.setdefault(index, {})
        legacy_name = legacy_soundcard_name(ref)
        for other, owner in devices.items():
            # Numeric soundcard references may change when devices are re-enumerated.
            if compatible_station_refs((ref, other)) or (
                legacy_name and legacy_name == legacy_soundcard_name(other)
            ):
                return f"In{index + 1} 已被{owner} 使用，请为「{name}」CH{number} 选择其他输入。"
        devices[ref] = f"「{name}」CH{number}"
    return None


def new_channel(number):
    return {"channel_id": str(uuid4()), "channel_name": f"CH{number}",
            "signal_type": "", "hardware_channel": {
                "device_ref": "", "physical_channel_index": 0}}


def new_station(number):
    return {"station_id": str(uuid4()), "station_name": f"工位{number}", "channels": [new_channel(1)]}


def new_condition(number, station_ids=()):
    return {"condition_id": str(uuid4()), "condition_name": f"工况{number}",
            "applicable_station_ids": list(station_ids), "trigger_state": "",
            "test_queue": ""}


def default_project():
    station = new_station(1)
    return {"project_id": str(uuid4()), "project_name": "", "result_root_directory": "",
            "stations": [station], "conditions": [new_condition(1, [station["station_id"]])],
            "execution": execution_settings({})}


def resize_stations(project, count):
    """Update an in-memory draft; removing stations never removes conditions."""
    if type(count) is not int or count < 1:
        raise ValueError("至少需要一个工位")
    stations = project["stations"]
    while len(stations) < count:
        stations.append(new_station(len(stations) + 1))
    del stations[count:]
    ids = {station["station_id"] for station in stations}
    for condition in project["conditions"]:
        condition["applicable_station_ids"] = [
            key for key in condition["applicable_station_ids"] if key in ids]


def copy_project(project, name):
    result = deepcopy(project)
    result["project_id"] = str(uuid4())
    result["project_name"] = name.strip()
    station_ids = {}
    for station in result["stations"]:
        old_id = station["station_id"]
        station["station_id"] = str(uuid4())
        station_ids[old_id] = station["station_id"]
        for channel in station["channels"]:
            channel["channel_id"] = str(uuid4())
    for condition in result["conditions"]:
        condition["condition_id"] = str(uuid4())
        condition["applicable_station_ids"] = [station_ids[key] for key in condition["applicable_station_ids"]]
    return result


def normalize_project(project):
    """Normalize a validated draft without generating IDs or reordering channels."""
    result = deepcopy(project)
    result["execution"] = execution_settings(project)
    for key in ("project_name", "result_root_directory"):
        result[key] = result[key].strip()
    for station in result["stations"]:
        station["station_name"] = station["station_name"].strip()
        for channel in station["channels"]:
            channel["channel_name"] = channel["channel_name"].strip()
            if "device_name" in channel["hardware_channel"]:
                channel["hardware_channel"]["device_name"] = channel["hardware_channel"]["device_name"].strip()
    for condition in result["conditions"]:
        for key in ("condition_name", "trigger_state", "test_queue"):
            condition[key] = condition[key].strip()
    return result


def hardware_channels(device):
    """Read the existing device snapshot only; never open or rescan hardware."""
    return RecordingDeviceState.from_device(device).hardware_channels()
