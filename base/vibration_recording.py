"""Read vibration waveforms using the calibration saved with the station WAV."""
from contextlib import closing
from itertools import chain

import numpy as np
import soundfile as sf

from base.core_algorithm.vibration.acceleration import vibration_waveform
from base.csv_writer import write_csv_atomic
from base.wav_calibration_metadata import WavCalibrationMetadataReadStatus, inspect_wav_calibration_metadata
from base.workbench_audio_paths import analysis_csv_directory, analysis_root
from consts.wav_format_consts import PCM24_SCALE, WAV_PCM24_SUBTYPE


def vibration_parameters(columns, index, channel):
    """Resolve the frozen conversion for one WAV column, never the live device."""
    saved = columns.get(index)
    if (not saved or saved.get("signal_type") != "acceleration" or channel.signal_type != "acceleration"
            or (channel.physical_channel_index is not None
                and saved["physical_input_channel"] != channel.physical_channel_index)):
        raise ValueError(f"CH{index + 1} 与录制的振动通道不匹配")
    return recorded_vibration_parameters(saved)


def recorded_vibration_parameters(saved):
    if "soundcard_vibration" in saved:
        settings = saved["soundcard_vibration"] or {}
        return settings.get("full_scale_peak_volts"), settings.get("sensitivity")
    return PCM24_SCALE * saved["volts_per_count"], saved["sensitivity"]


def acceleration_parameters(metadata, channel):
    """Require both voltage and acceleration scales for a physical RMS measurement."""
    if not metadata:
        raise ValueError("缺少振动通道记录")
    columns = {col["wav_channel_index"]: col for col in metadata["recorded_channels"]}
    scale, sensitivity = vibration_parameters(columns, channel.channel_index, channel)
    if scale is None:
        raise ValueError("缺少振动通道满量程峰值电压")
    if sensitivity is None:
        raise ValueError("缺少加速度计标称灵敏度")
    return scale, sensitivity


def _waveform_blocks(path, channels, requested, block_size=None):
    metadata = inspect_wav_calibration_metadata(path)
    if not metadata.handles_released:
        for _, handle in metadata.retained_handles:
            handle.close()
        raise OSError("振动 WAV 元数据读取未完成")
    if metadata.status != WavCalibrationMetadataReadStatus.VALID:
        if metadata.declared_backend == "vkinging":
            raise ValueError("VK 录音标定元数据损坏或版本不支持，请重新录制")
        raise ValueError("缺少振动通道记录")
    columns = {item["wav_channel_index"]: item for item in metadata.metadata["recorded_channels"]}
    selected = []
    for number, show_rms in requested.items():
        index = number - 1
        channel = channels[index]
        scale, sensitivity = vibration_parameters(columns, index, channel)
        selected.append((number, channel.channel_name, scale, sensitivity, show_rms))

    with sf.SoundFile(path) as source:
        if source.subtype != metadata.metadata.get("storage_type", WAV_PCM24_SUBTYPE) or not source.frames or source.channels != len(channels):
            raise ValueError("振动 WAV 格式或通道数不匹配")
        start = 0
        for samples in source.blocks(blocksize=block_size or source.frames, dtype="float32", always_2d=True):
            time = np.arange(start, start + len(samples), dtype=np.float64) / source.samplerate
            start += len(samples)
            output = {}
            for number, name, scale, sensitivity, show_rms in selected:
                values = samples[:, number - 1]
                if not np.isfinite(values).all():
                    raise ValueError(f"CH{number} 包含无效样本")
                if scale is None:
                    y, unit, rms = values, "FS", None
                else:
                    volts = values.astype(np.float64) * scale
                    y, unit, rms = vibration_waveform(volts, sensitivity, show_rms=show_rms)
                output[number] = (dict(wav_channel=number, name=name, role="curve", x=time, y=y), unit, rms)
            yield output


def read_waveforms(path, channels, requested):
    # The display computes optional RMS over the complete recording.
    result, = _waveform_blocks(path, channels, requested)
    return result


def save_vibration_csv(station):
    requested = {i: False for i, channel in enumerate(station.channels, 1)
                 if channel.signal_type == "acceleration"}
    if not requested:
        return
    path = analysis_csv_directory(station.path, analysis_root(station.path)) / "振动_振动波形.csv"
    with closing(_waveform_blocks(station.path, station.channels, requested, 32768)) as blocks:
        first = next(blocks)
        header = ["时间 (s)"]
        for number, (_, unit, _) in first.items():
            quantity = {"FS": "数字幅值", "V": "振动电压", "m/s²": "振动加速度"}[unit]
            header.append(f"CH{number}_{quantity} {unit}")

        def rows():
            for block in chain((first,), blocks):
                time = next(iter(block.values()))[0]["x"]
                yield from zip(time, *(series["y"] for series, _, _ in block.values()))

        write_csv_atomic(path, header, rows())
    return path
