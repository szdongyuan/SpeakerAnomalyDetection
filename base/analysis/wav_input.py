"""WAV data and calibration boundaries; no device or active-config lookup."""

import math
from pathlib import Path
from stat import S_ISREG

import numpy as np
import soundfile as sf

from consts.vkinging_consts import VE_BACKEND, VE_CHANNEL_RANGE_WAV_VERSION
from consts.wav_format_consts import PCM24_SCALE
from base.wav_calibration_metadata import (
    WavCalibrationMetadataReadStatus,
    inspect_wav_calibration_metadata,
    resolve_wav_channel_v2pa_factor,
)


def _unavailable_wav_reason(wav_path):
    try:
        mode = Path(wav_path).stat().st_mode
    except (FileNotFoundError, NotADirectoryError):
        return "WAV 文件不存在"
    except OSError as error:
        return f"无法访问 WAV 文件（{error.strerror or error}）"
    return None if S_ISREG(mode) else "WAV 路径不是文件"


def load_task_wav(task):
    try:
        samples, sample_rate = sf.read(task.wav_path, dtype="float32", always_2d=True)
    except (OSError, sf.SoundFileRuntimeError) as error:
        if not task.persist_artifacts:
            # Diagnose an unavailable historical path in the worker after a read fails.
            reason = _unavailable_wav_reason(task.wav_path)
            if reason is not None:
                raise OSError(f"{reason}\n{task.wav_path}") from error
        raise
    if samples.shape[0] == 0:
        raise ValueError("WAV 没有音频帧")
    if samples.shape[1] != len(task.channels):
        raise ValueError("WAV 通道数与任务 channels 数量不一致")
    metadata = _read_wav_metadata(task.wav_path)
    if metadata.declared_backend == VE_BACKEND and metadata.status != WavCalibrationMetadataReadStatus.VALID:
        raise ValueError("VK 录音标定元数据损坏或版本不支持，请重新录制")
    return samples, sample_rate, metadata


def _read_wav_metadata(path):
    metadata = inspect_wav_calibration_metadata(path)
    if not metadata.handles_released:
        # The reader explicitly transfers uncertain handles to its caller.
        for _, handle in metadata.retained_handles:
            handle.close()
        raise OSError("WAV 标定元数据读取时文件句柄关闭异常")
    return metadata


def load_background_noise(path):
    """Load a reference in volts, preserving the first-column convention for ordinary files."""
    metadata = _read_wav_metadata(path)
    is_ve = metadata.declared_backend == VE_BACKEND
    index = 0
    if is_ve:
        if metadata.status is not WavCalibrationMetadataReadStatus.VALID:
            raise ValueError("背景噪声 WAV 的 VK 标定元数据损坏或版本不支持，请重新录制")
        index = min(
            (channel["wav_channel_index"] for channel in metadata.metadata["recorded_channels"]
             if channel["signal_type"] == "sound_pressure"),
            default=None,
        )
        if index is None:
            raise ValueError("背景噪声 WAV 没有麦克风通道，请选择声压录音")
    try:
        samples, rate = sf.read(path, dtype="float64", always_2d=True)
    except (OSError, sf.SoundFileRuntimeError) as error:
        if is_ve:
            raise ValueError("无法读取 VK 背景噪声 WAV") from error
        return None
    if is_ve and (not samples.size or index >= samples.shape[1]):
        raise ValueError("背景噪声 WAV 缺少麦克风数据")
    return acoustic_volts(samples[:, index], index, metadata), rate


def acoustic_volts(samples, index, metadata):
    """Keep raw WAV values for wav-unit models; restore V only for calibrated analysis."""
    if metadata.status == WavCalibrationMetadataReadStatus.VALID:
        payload = metadata.metadata
        if payload.get("backend") == VE_BACKEND and payload["schema_version"] == VE_CHANNEL_RANGE_WAV_VERSION:
            column = next(c for c in payload["recorded_channels"] if c["wav_channel_index"] == index)
            if column["signal_type"] != "sound_pressure":
                raise ValueError("声学分析需要麦克风通道")
            return samples * (column["volts_per_count"] * PCM24_SCALE)
    return samples


def resolve_calibration(channel, metadata):
    """Resolve exactly one multiplier from decoded WAV values to Pa."""
    if metadata.status is WavCalibrationMetadataReadStatus.INVALID:
        raise ValueError("WAV 标定元数据损坏，不能确定样本标定来源")
    file_factor = None
    if metadata.status is WavCalibrationMetadataReadStatus.VALID:
        resolution = resolve_wav_channel_v2pa_factor(
            metadata.metadata, channel.channel_index,
        )
        if resolution.used_file_metadata:
            file_factor = resolution.factor
    supplied = channel.v2pa_factor
    if supplied is not None and (not math.isfinite(supplied) or supplied <= 0):
        raise ValueError("任务标定系数必须为有限正数")
    if supplied is not None and file_factor is not None:
        if not math.isclose(supplied, file_factor, rel_tol=1e-9, abs_tol=0.0):
            raise ValueError("任务标定系数与 WAV 对应列的标定系数不一致")
        return supplied, "task_and_wav"
    if supplied is not None:
        return supplied, "task"
    if file_factor is not None:
        return file_factor, "wav"
    raise ValueError("任务和 WAV 均未提供该通道的有效声压标定系数")


def vibration_samples(channel, metadata, samples):
    from base.vibration_recording import acceleration_parameters

    if metadata.status != WavCalibrationMetadataReadStatus.VALID:
        raise ValueError("缺少振动通道记录")
    scale, sensitivity = acceleration_parameters(metadata.metadata, channel)
    return samples.astype(np.float64) * scale, sensitivity


def sample_window(config, frame_count, sample_rate):
    if not config.get("analysis_time_range_enabled", False):
        return 0, frame_count
    start = float(config.get("analysis_start_time_sec", 0.0))
    end = float(config.get("analysis_end_time_sec", 0.0))
    duration = frame_count / sample_rate
    if end == 0.0:
        end = duration
    if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
        raise ValueError("分析时间范围无效")
    if end > duration and not math.isclose(end, duration, abs_tol=1e-12, rel_tol=0):
        raise ValueError("分析结束时间超过 WAV 实际时长")
    first = int(np.floor(start * sample_rate))
    stop = min(frame_count, int(np.ceil(end * sample_rate)))
    if stop <= first:
        raise ValueError("分析时间范围内没有音频帧")
    return first, stop
