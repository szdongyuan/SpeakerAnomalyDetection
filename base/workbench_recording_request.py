"""Build a station recording request from committed configuration and prepared hardware."""

import logging
import math
import os
import re
from collections.abc import Mapping
from datetime import datetime

from base.file_ops import FileOps
from base.workbench_audio_paths import UNLABELED, recording_project_folder_name as _safe_name
from base.play_and_record import resolve_startup_trim_samples
from base.product_model_validation import validate_product_model
from base.recording_calibration_snapshot import build_recording_wav_calibration_metadata
from base.recording_process_protocol import RecordingRequest
from base.recording_device_state import RecordingDeviceState, legacy_soundcard_name
from base.recording_settings import resolve_audio_validation_thresholds, resolve_startup_trim_ms
from base.soundcard_calibration_manager import MicCalibrationError, load_soundcard_vibration_channels
from base.vkinging_input import validate_sample_rate, voltage_limits_for_range
from base.workbench_recording_protocol import (
    StationRecordingGroup, StationRecordingPlan, StationWavChannel, StationWavName, validate_station_wav_length,
)
from consts.vkinging_consts import VE_BACKEND, VE_RANGE_INDEX_CONFIG_KEY
from consts.wav_format_consts import PCM24_SCALE, WAV_PCM24_SUBTYPE


class WorkbenchRecordingRequestError(ValueError):
    """A workbench condition cannot be recorded with the current settings."""

    def __init__(self, detail, *, user_message="录制配置检查未通过，请检查当前产品的录制设置。"):
        super().__init__(detail)
        self.user_message = user_message


def _plain_detail(parameters):
    # Legacy setting resolvers require dicts. The repository exposes frozen mappings.
    detail = dict(parameters)
    if isinstance(detail.get("audio_validation"), Mapping):
        detail["audio_validation"] = dict(detail["audio_validation"])
    return detail


def _recording_root(root):
    if not isinstance(root, str) or not root.strip() or "\0" in root:
        raise ValueError("产品结果根目录必须为非空的有效路径。")
    return os.path.abspath(root)


def _applicable_stations(condition, stations):
    return tuple(station for station in stations if station.station_id in condition.applicable_station_ids)


def _workbench_validation_thresholds(detail):
    thresholds = resolve_audio_validation_thresholds(detail)
    if not thresholds["enabled"]:
        return {"enabled": False}
    effective = {"enabled": True}
    for name, value in thresholds.items():
        if name == "enabled":
            continue
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError(f"audio_validation.{name} 的数字超出有限范围。")
        try:
            limit = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"audio_validation.{name} 必须能转换为数值。") from exc
        # The gate compares against a lower bound. Retain special string
        # values in serializable form, with NaN acting as no lower bound.
        if math.isnan(limit):
            limit = -math.inf
        effective[name] = limit if math.isfinite(limit) else str(limit)
    return effective


def _recording_options_key(detail):
    try:
        trim = resolve_startup_trim_ms(detail)
    except OverflowError:
        # Keep invalid input distinct so the request boundary can diagnose it.
        trim = detail["startup_trim_ms"]
    try:
        thresholds = _workbench_validation_thresholds(detail)
    except ValueError as exc:
        # The operator can still click to see which field needs correction.
        thresholds = str(exc)
    return detail["total_time"], detail.get("sample_rate"), trim, thresholds, detail.get(VE_RANGE_INDEX_CONFIG_KEY)


def recording_config_key(recording, *, source_identity):
    """Compare effective recording work, independent of analysis and UI settings."""
    context = recording.context
    return context.project_id, context.project_name, context.result_root_directory, os.path.normcase(source_identity), tuple(
        (condition.condition_id, condition.condition_name,
         _recording_options_key(_plain_detail(recording.parameters_for(condition.condition_id))),
         tuple((station.station_id, station.station_name, station.channels)
               for station in _applicable_stations(condition, context.stations)))
        for condition in context.conditions
    )


def _channel_mappings(stations, physical_to_column, device_state):
    for station in stations:
        if not station.channels:
            raise WorkbenchRecordingRequestError(
                f"工位「{station.station_name}」({station.station_id}) 没有录制通道。",
                user_message=("工位未配置录制通道。\n请在产品配置中添加通道并保存。"
                              f"\n工位：{station.station_name}"),
            )
        physical_channels = set()
        mapping = []
        for wav_index, channel in enumerate(station.channels):
            hardware = channel.hardware_channel
            physical_index = hardware.physical_channel_index
            source = (f"工位「{station.station_name}」({station.station_id}) "
                      f"通道「{channel.channel_name}」({channel.channel_id}, 物理索引 {physical_index})")
            location = f"位置：{station.station_name} / {channel.channel_name}"
            if not device_state.matches(hardware.device_ref):
                if device_state.device_name and legacy_soundcard_name(hardware.device_ref) == device_state.device_name:
                    raise WorkbenchRecordingRequestError(
                        f"{source} 的旧声卡绑定缺少接口名称：{hardware.device_ref!r}",
                        user_message=("旧配置缺少声卡接口。\n请在「硬件选择」中重选设备并保存。"
                                      f"\n{location}"),
                    )
                raise WorkbenchRecordingRequestError(
                    f"{source} 的设备 {hardware.device_ref!r} 与当前录制设备 {device_state.device_ref!r} 不匹配。",
                    user_message="产品测试配置中的通道映射与当前硬件选择不匹配。\n请重新选择通道并保存。",
                )
            if physical_index not in physical_to_column:
                raise WorkbenchRecordingRequestError(
                    f"{source} 不在当前录制设备的输入通道中。",
                    user_message=(f"硬件输入不可用（输入通道 {physical_index + 1}）。\n"
                                  "请在硬件选择中勾选该输入，或在产品配置中重选通道并保存。"
                                  f"\n{location}"),
                )
            if physical_index in physical_channels:
                raise WorkbenchRecordingRequestError(
                    f"{source} 在该工位内重复使用。",
                    user_message=(f"输入通道 {physical_index + 1} 在本工位重复使用。\n"
                                  "请在产品配置中为各通道选择不同的输入并保存。"
                                  f"\n{location}"),
                )
            physical_channels.add(physical_index)
            mapping.append(StationWavChannel(
                channel.channel_id, channel.channel_name, channel.signal_type,
                device_state.device_ref, physical_index, wav_index,
            ))
        yield station, tuple(mapping)


def _calibration_snapshot(device, channels, ve_calibration_store, condition_label):
    try:
        return build_recording_wav_calibration_metadata(
            channels, device, ve_calibration_store=ve_calibration_store,
        )
    except MicCalibrationError as exc:
        # Soundcard WAV metadata is optional. Keep the calibration error diagnosable.
        logging.getLogger("core").error("%s 声卡校准元数据读取失败：%s", condition_label, exc)
        return None


def _required_wav_component(value, label):
    if not isinstance(value, str):
        raise ValueError(f"{label}必须为文本。")
    component = FileOps.sanitize_file_name_component(value)
    if not component:
        raise ValueError(f"{label}为空或无法用于 WAV 文件名，请修正。")
    return component


def _station_wav_names(stations, timestamp, condition_name, *, product_model, sample_number, serial_number, station_barcodes=None):
    if not isinstance(product_model, str):
        raise ValueError("型号必须为文本。")
    model = _required_wav_component(validate_product_model(product_model), "型号")
    sample = _required_wav_component(sample_number, "样本编号")
    if not isinstance(serial_number, str):
        raise ValueError("S/N 必须为文本。")
    serial = FileOps.sanitize_file_name_component(serial_number)
    if serial_number.strip() and not serial:
        raise ValueError("S/N 无法用于 WAV 文件名，请修正或清空 S/N。")
    condition = _required_wav_component(condition_name, "工况名称")
    used_names = set()
    station_barcodes = dict(station_barcodes or ())
    for station in stations:
        label = f"工位「{station.station_name}」({station.station_id})"
        station_name = _required_wav_component(station.station_name, label + "的名称")
        barcode = station_barcodes.get(station.station_id) or ""
        if not isinstance(barcode, str):
            raise ValueError(f"{label}的 S/N 必须为文本。")
        station_serial = FileOps.sanitize_file_name_component(barcode) if barcode.strip() else serial
        if barcode.strip() and not station_serial:
            raise ValueError(f"{label}的 S/N 无法用于 WAV 文件名。")
        if station_serial:
            station_serial = f"SN-{station_serial}"
        candidate = StationWavName("_".join((timestamp, station_name, condition, model, sample)), station_serial)
        number = 1
        filename = candidate.filename_for(number)
        while filename.casefold() in used_names:
            number += 1
            filename = candidate.filename_for(number)
        try:
            validate_station_wav_length(filename)
        except ValueError as exc:
            raise ValueError(f"{label} {exc}") from exc
        used_names.add(filename.casefold())
        yield filename, candidate


def build_recording_request(recording, condition_id, device_snapshot, recording_id, *,
                            recorded_at, product_model, sample_number, serial_number="",
                            ve_calibration_store=None, preview_time_mode=None, station_barcodes=None,
                            report_capture_timing=False):
    """Build from recording-only parameters and the prepared device snapshot."""
    context = recording.context
    condition = context.get_condition(condition_id)
    if condition is None:
        raise WorkbenchRecordingRequestError(
            f"产品 {context.project_id} 未知录制工况 {condition_id!r}。"
        )
    return _build_recording_request(
        condition, context.stations, _plain_detail(recording.parameters_for(condition_id)),
        device_snapshot, recording_id, project_id=context.project_id,
        project_name=context.project_name, result_root_directory=context.result_root_directory,
        recorded_at=recorded_at, product_model=product_model, sample_number=sample_number,
        serial_number=serial_number, ve_calibration_store=ve_calibration_store,
        preview_time_mode=preview_time_mode,
        report_capture_timing=report_capture_timing or context.execution.mode == "full_cycle",
        station_barcodes=station_barcodes,
    )


def _build_recording_request(condition, stations, detail, device_snapshot, recording_id, *,
                             project_id, project_name, result_root_directory, recorded_at,
                             product_model, sample_number, serial_number,
                             ve_calibration_store, preview_time_mode=None, report_capture_timing=False,
                             station_barcodes=None):
    """Freeze the full capture and each station's ordered PCM24 WAV mapping."""
    label = f"产品 {project_id} 工况「{condition.condition_name}」({condition.condition_id})"
    recorded_at = datetime.now() if recorded_at is None else recorded_at
    try:
        if not isinstance(recording_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", recording_id):
            raise ValueError("录制 ID 必须为安全的文件名标识。")
        applicable = _applicable_stations(condition, stations)
        if not applicable:
            raise ValueError("没有关联录制工位，请检查产品测试配置。")
        device = device_snapshot.device.to_dict()
        sample_rate = detail.get("sample_rate", device_snapshot.sample_rate)
        if type(sample_rate) is not int or sample_rate <= 0:
            raise ValueError("录制音频的采样率必须为正整数。")
        if device.get("backend") == VE_BACKEND:
            device["input_config"]["sample_rate"] = validate_sample_rate(sample_rate)
        kept_frames = int(detail["total_time"] * sample_rate)
        if kept_frames < 1:
            raise ValueError(f"录制时长在录制采样率 {sample_rate} Hz 下不足一帧。")
        trim_samples = resolve_startup_trim_samples(detail, sample_rate)
        wav_directory = os.path.join(
            _recording_root(result_root_directory),
            _safe_name(project_name, "产品"),
            "audio", UNLABELED,
        )
        timestamp = recorded_at.strftime("%Y-%m-%d_%H-%M-%S-") + f"{recorded_at.microsecond // 1000:03d}"
        names = tuple(_station_wav_names(
            applicable, timestamp, condition.condition_name, product_model=product_model,
            sample_number=sample_number, serial_number=serial_number, station_barcodes=station_barcodes,
        ))
        thresholds = _workbench_validation_thresholds(detail)
        if device.get("backend") == VE_BACKEND and VE_RANGE_INDEX_CONFIG_KEY in detail:
            minimum, maximum = voltage_limits_for_range(detail[VE_RANGE_INDEX_CONFIG_KEY])
            device["input_config"].update(range_min=minimum, range_max=maximum)
        mappings = tuple(_channel_mappings(applicable, device_snapshot.physical_to_column, RecordingDeviceState.from_device(device)))
        metadata = _calibration_snapshot(device, device_snapshot.channels, ve_calibration_store, label)
        by_physical = {} if metadata is None else {
            entry["physical_input_channel"]: entry for entry in metadata["recorded_channels"]
        }
        sensitivities = {}
        if any(ch.signal_type == "acceleration" for _, channels in mappings for ch in channels):
            if device.get("backend") == VE_BACKEND:
                sensitivities = ve_calibration_store.vibration_sensitivities(device)
            else:
                if metadata is None:
                    raise ValueError("无法读取振动通道的录制参数")
                sensitivities = load_soundcard_vibration_channels(device)
        plans = []
        for (station, channels), (filename, candidate) in zip(mappings, names, strict=True):
            station_metadata = None if metadata is None else {
                **metadata,
                "recorded_channels": [
                    {**by_physical[channel.physical_channel_index], "wav_channel_index": channel.wav_channel_index}
                    for channel in channels
                ],
            }
            if device.get("backend") == VE_BACKEND and any(ch.signal_type == "acceleration" for ch in channels):
                station_metadata.update(schema_version=3, storage_type=WAV_PCM24_SUBTYPE)
                for column, ch in zip(station_metadata["recorded_channels"], channels, strict=True):
                    column.update(signal_type=ch.signal_type, sensitivity=None)
                    if ch.signal_type == "acceleration":
                        column["volts_per_count"] = station_metadata["acquisition"]["range_max"] / PCM24_SCALE
                        column.update(sensitivity=sensitivities.get(ch.physical_channel_index),
                                      factor_source="none", calibrated=False, v2pa_factor=None, calibration=None)
            elif station_metadata is not None:
                for column, ch in zip(station_metadata["recorded_channels"], channels, strict=True):
                    if ch.signal_type == "acceleration":
                        column.update(signal_type="acceleration", soundcard_vibration=sensitivities.get(ch.physical_channel_index),
                                      calibrated=False, v2pa_factor=None, standard_spl=None)
            plans.append(StationRecordingPlan(station.station_id, filename,
                                             channels, station_metadata, wav_name=candidate))
        group = StationRecordingGroup(
            project_id, condition.condition_id, wav_directory, tuple(plans),
            prepared_generation=device_snapshot.generation,
            publish_into_parent=True,
        )
        preview_options = {} if preview_time_mode is None else {"preview_time_mode": preview_time_mode}
        return RecordingRequest(
            recording_id, "main", sample_rate, kept_frames + trim_samples, device_snapshot.channels,
            device, os.path.join(wav_directory, f".{timestamp}-{recording_id}.staging"),
            True, trim_samples, {}, None,
            thresholds, station_group=group,
            report_capture_timing=report_capture_timing, **preview_options,
        )
    except (ValueError, OverflowError, OSError, MicCalibrationError) as exc:
        reason = exc.user_message if isinstance(exc, WorkbenchRecordingRequestError) else (
            f"{exc}\n请检查当前产品的录制设置后重试。"
        )
        raise WorkbenchRecordingRequestError(
            f"{label} 录制配置错误：{exc}",
            user_message=reason,
        ) from exc
