"""Validate product data at the file/UI boundary; no device protocol or Qt."""

import ntpath
from uuid import UUID

from base.analysis_config_validation import (
    VIBRATION_ANALYSIS_TYPES, acoustic_channel_mismatch, validate_vibration_spec, vibration_rms_limits,
)
from base.vkinging_input import validate_range_index
from consts.vkinging_consts import VE_RANGE_INDEX_CONFIG_KEY
from base.product_test.config_model import SIGNAL_TYPES, execution_settings, input_conflict
from consts.product_test_project_consts import PRODUCT_CONDITION_FIELDS


def validate_structure(project, *, allow_empty_name=False, allow_duplicate_inputs=False):
    errors = []
    ids = set()

    def fields(obj, required, location):
        if not isinstance(obj, dict):
            errors.append(f"{location}必须是对象")
            return False
        missing = set(required) - obj.keys()
        extra = obj.keys() - set(required)
        if missing or extra:
            errors.append(f"{location}字段错误：缺少 {sorted(missing)}；不支持 {sorted(extra)}")
            return False
        return True

    def identity(obj, key, location):
        value = obj.get(key)
        try:
            if not isinstance(value, str) or str(UUID(value)) != value:
                raise ValueError()
        except (ValueError, TypeError, AttributeError):
            errors.append(f"{location}的 {key} 必须是规范 UUID")
            return
        if value in ids:
            errors.append(f"{location}的 ID 重复")
        ids.add(value)

    def text(obj, key, location, optional=False):
        value = obj.get(key)
        if not isinstance(value, str) or (not optional and not value.strip()):
            errors.append(f"{location}的 {key} 必须是{'文字' if optional else '非空文字'}")

    if isinstance(project, dict) and ("test_groups" in project or "sub_configs" in project):
        return ["旧产品配置结构不再支持，请重新配置；原文件未修改。"]
    required = ("project_id", "project_name", "result_root_directory", "stations", "conditions")
    if isinstance(project, dict) and "execution" in project:
        required += ("execution",)
    if not fields(project, required, "项目"):
        return errors
    try:
        execution_settings(project)
    except ValueError as error:
        errors.append(str(error))
    identity(project, "project_id", "项目")
    text(project, "project_name", "项目", optional=allow_empty_name)
    root = project["result_root_directory"]
    if not isinstance(root, str) or not root.strip():
        errors.append("请选择保存目录。")
    elif not ntpath.isabs(root) or "\0" in root:
        errors.append("测试结果根目录必须是有效的绝对路径")
    stations = project["stations"]
    conditions = project["conditions"]
    if not isinstance(stations, list) or not stations:
        return errors + ["至少配置一个工位，stations 必须是列表"]
    if not isinstance(conditions, list) or not conditions:
        return errors + ["至少配置一个工况，conditions 必须是列表"]
    station_ids = set()
    for index, station in enumerate(stations, 1):
        loc = f"工位{index}"
        if not fields(station, ("station_id", "station_name", "channels"), loc):
            continue
        identity(station, "station_id", loc)
        if isinstance(station["station_id"], str):
            station_ids.add(station["station_id"])
        text(station, "station_name", loc)
        if not isinstance(station["channels"], list) or not station["channels"]:
            errors.append(f"{loc}至少配置一个通道")
            continue
        for col, channel in enumerate(station["channels"], 1):
            where = f"{loc} WAV第{col}通道"
            keys = ("channel_id", "channel_name", "signal_type", "hardware_channel")
            if isinstance(channel, dict) and VE_RANGE_INDEX_CONFIG_KEY in channel:
                keys += (VE_RANGE_INDEX_CONFIG_KEY,)
                try:
                    validate_range_index(channel[VE_RANGE_INDEX_CONFIG_KEY])
                except ValueError:
                    errors.append(f"{where}：输入量程无效")
            if not fields(channel, keys, where):
                continue
            identity(channel, "channel_id", where)
            text(channel, "channel_name", where)
            if channel["signal_type"] == "":
                errors.append(f"{where}：请选择信号类型")
            elif not isinstance(channel["signal_type"], str) or channel["signal_type"] not in SIGNAL_TYPES:
                errors.append(f"{where}信号类型无效")
            hw = channel["hardware_channel"]
            hardware_fields = ("device_ref", "physical_channel_index")
            if isinstance(hw, dict) and "device_name" in hw:
                hardware_fields += ("device_name",)
            if fields(hw, hardware_fields, where):
                if "device_name" in hw:
                    text(hw, "device_name", where)
                if isinstance(hw["device_ref"], str) and not hw["device_ref"].strip():
                    errors.append(f"{where}：请选择硬件通道")
                else:
                    text(hw, "device_ref", where)
                value = hw["physical_channel_index"]
                if type(value) is not int or value < 0:
                    errors.append(f"{where}物理通道下标必须是非负整数")
    for index, condition in enumerate(conditions, 1):
        loc = f"工况{index}"
        if not fields(condition, PRODUCT_CONDITION_FIELDS, loc):
            continue
        identity(condition, "condition_id", loc)
        for key in ("condition_name", "test_queue", "trigger_state"):
            text(condition, key, loc, optional=(key == "trigger_state"))
        targets = condition["applicable_station_ids"]
        if not isinstance(targets, list) or not targets or not all(isinstance(key, str) for key in targets):
            errors.append(f"{loc}必须选择适用工位")
        elif len(set(targets)) != len(targets) or not set(targets) <= station_ids:
            errors.append(f"{loc}的适用工位重复或不存在")
    if not errors and not allow_duplicate_inputs:
        conflict = input_conflict(stations)
        if conflict:
            errors.append(conflict)
    return errors


def ve_signal_conflicts(condition_name, bindings):
    """Check all stations sharing a physical input during one capture."""
    inputs = {}
    for device_ref, physical, station_id, station_name, signal_type in bindings:
        signals = inputs.setdefault((device_ref, physical), {})
        # VE WAV metadata treats legacy non-acceleration channels as microphones.
        kind = "acceleration" if signal_type == "acceleration" else "sound_pressure"
        signals.setdefault(kind, {})[station_id] = station_name
    for (_, physical), signals in inputs.items():
        mics = signals.get("sound_pressure")
        vibrations = signals.get("acceleration")
        if mics and vibrations and len(mics.keys() | vibrations.keys()) > 1:
            yield (f"工况「{condition_name}」：AIN{physical + 1} 的信号类型不一致，"
                   f"工位「{'、'.join(mics.values())}」设为麦克风，工位「{'、'.join(vibrations.values())}」设为振动。")


def selected_wav_channels(item):
    values = item.get("analysis_channels", [item.get("analysis_channel", 0)])
    if not isinstance(values, list) or not values or any(type(v) is not int or v < 0 for v in values):
        raise ValueError("分析通道必须是非空的非负整数列表")
    if len(set(values)) != len(values):
        raise ValueError("分析通道不能重复")
    return values


def validate_references(project, catalog, *, allow_unassigned_channels=False, missing_channels=None,
                        channel_issues=None):
    errors = []

    def channel_error(message, kind, column, station_name):
        # Preserve the full validation messages for callers and the details pane.
        errors.append(message)
        if channel_issues is not None:
            channel_issues.append((kind, column + 1, station_name))

    stations = {item["station_id"]: item for item in project["stations"]}
    for condition in project["conditions"]:
        loc = condition["condition_name"]
        info = catalog.get(condition["test_queue"])
        if not info or not info.get("available"):
            errors.append(f"{loc}：测试队列不存在或不可用：{condition['test_queue']}")
            continue
        data = info["data"]
        if len(data) != 1 or len(data[0]) != 1:
            errors.append(f"{loc}：产品工况需要一个录音序列")
            continue
        seq = next(iter(data[0].values()))
        analyses = seq.get("analysis_list", {})
        affected_items = {}
        for name in info["analysis_items"]:
            item = analyses[name]
            analysis_type = item.get("type")
            if analysis_type == "Excel":
                continue
            if analysis_type == "LOUDNESS":
                analysis_type = "LOUD"
            try:
                if analysis_type == "VIBRATION_RMS":
                    vibration_rms_limits(item)
                elif analysis_type == "VIBRATION_SPEC":
                    validate_vibration_spec(item)
                columns = selected_wav_channels(item)
            except ValueError as error:
                errors.append(f"{loc}/{name}：{error}")
                continue
            for column in columns:
                types = set()
                absent_stations = []
                for key in condition["applicable_station_ids"]:
                    station = stations[key]
                    label = f"{loc}/{name}/{station['station_name']} WAV第{column + 1}通道"
                    if column >= len(station["channels"]):
                        if missing_channels is None:
                            kind = "missing_vibration" if analysis_type in VIBRATION_ANALYSIS_TYPES else "missing"
                            channel_error(f"{label}不存在", kind, column, station["station_name"])
                        else:
                            absent_stations.append(station["station_name"])
                        continue
                    signal_type = station["channels"][column]["signal_type"]
                    if allow_unassigned_channels and signal_type == "":
                        continue
                    types.add(signal_type)
                    if analysis_type in VIBRATION_ANALYSIS_TYPES and signal_type != "acceleration":
                        title = "振动 RMS" if analysis_type == "VIBRATION_RMS" else "振动时频图"
                        channel_error(f"{label}：{title} 需要振动（加速度）通道",
                                      "needs_vibration", column, station["station_name"])
                    if acoustic_channel_mismatch(analysis_type, signal_type):
                        channel_note = " 是振动通道" if signal_type == "acceleration" else ""
                        fft_note = "当前 FFT 暂不支持振动频谱。" if analysis_type == "FFT" and channel_note else ""
                        channel_error(
                            f"{loc}/{name}/{station['station_name']}：CH{column + 1}{channel_note}。"
                            f"该分析项需要声学信号，请选择麦克风通道。{fft_note}",
                            "needs_mic", column, station["station_name"],
                        )
                if len(types) > 1:
                    channel_error(f"{loc}/{name} WAV第{column + 1}通道在适用工位的信号类型不一致",
                                  "mixed", column, None)
                if absent_stations:
                    missing_channels.setdefault(column + 1, set()).update(absent_stations)
                    affected_items.setdefault((column + 1, tuple(absent_stations)), []).append(name)
        for (channel, names), items in affected_items.items():
            errors.append(f"{loc} · 缺少 CH{channel}\n工位：{'、'.join(names)}\n分析项：{'、'.join(items)}")
    return errors
