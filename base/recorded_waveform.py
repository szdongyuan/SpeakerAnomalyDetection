"""File-local channel types and display scales shared by both WAV viewers."""

from dataclasses import dataclass

import numpy as np
import soundfile as sf

from base.analysis.wav_input import acoustic_volts
from base.core_algorithm.vibration.acceleration import vibration_waveform
from base.vibration_recording import recorded_vibration_parameters
from base.wav_calibration_metadata import inspect_wav_calibration_metadata


@dataclass(frozen=True)
class WaveformColumn:
    signal_type: str
    unit: str = "FS"
    scale: float = 1.0


def waveform_columns(path, channels=()):
    """Read RIFF metadata only. Old detail records can supply their frozen channel roles."""
    info = inspect_wav_calibration_metadata(path)
    if not info.handles_released:
        for _, handle in info.retained_handles:
            handle.close()
        raise OSError("WAV 标定元数据读取时文件句柄关闭异常")
    if not info.metadata:
        return tuple(WaveformColumn(ch.signal_type) for ch in channels)

    saved = sorted(info.metadata["recorded_channels"], key=lambda c: c["wav_channel_index"])
    if channels and len(channels) != len(saved):
        raise ValueError("录音通道数与记录不一致")
    columns = []
    for index, column in enumerate(saved):
        # Older sound-card metadata only tags accelerometers explicitly.
        kind = column.get("signal_type", "sound_pressure")
        if column["wav_channel_index"] != index or (channels and channels[index].signal_type != kind):
            raise ValueError("录音通道与记录不一致")
        if (channels and kind == "acceleration" and
                column.get("physical_input_channel") != channels[index].physical_channel_index):
            raise ValueError("录音通道与记录不一致")
        display = WaveformColumn(kind)
        if kind == "acceleration":
            peak, sensitivity = recorded_vibration_parameters(column)
            if peak is not None:
                scale, unit, _ = vibration_waveform(peak, sensitivity, show_rms=False)
                display = WaveformColumn(kind, unit, float(scale))
        elif column.get("calibrated"):
            scale = acoustic_volts(1.0, index, info) * column["v2pa_factor"]
            display = WaveformColumn(kind, "Pa", scale)
        columns.append(display)
    return tuple(columns)


def read_waveform_samples(path, columns):
    """Decode once and scale in place without computing RMS or creating per-channel copies."""
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    if samples.shape[1] != len(columns):
        raise ValueError("录音通道数与记录不一致")
    for values, column in zip(samples.T, columns):
        if column.scale != 1.0:
            values *= column.scale
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("录音为空或包含无效采样值")
    return samples, rate
