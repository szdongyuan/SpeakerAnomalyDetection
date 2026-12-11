"""Voltage waveforms and nominal single-axis accelerometer sensitivity."""
from collections.abc import Mapping
import math

import numpy as np


def validate_sensitivity(record):
    if not isinstance(record, Mapping) or set(record) != {"value", "unit", "source"}:
        raise ValueError("振动灵敏度记录无效")
    value = record["value"]
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("标称灵敏度必须是有限正数")
    if record["source"] != "nominal" or record["unit"] not in ("mV/g", "mV/(m/s²)"):
        raise ValueError("振动灵敏度单位或来源无效")
    return dict(record)


def vibration_waveform(volts, sensitivity, *, show_rms):
    """Return samples, physical unit and optional whole-record AC RMS."""
    if sensitivity is None:
        return volts, "V", None
    record = validate_sensitivity(sensitivity)
    scale = 1000.0 / record["value"]
    if record["unit"] == "mV/g":
        scale *= 9.80665
    acceleration = np.asarray(volts, dtype=np.float64) * scale
    return acceleration, "m/s²", float(np.std(acceleration)) if show_rms else None


def soundcard_vibration_parameters(record):
    """Settings for normalized PCM from a soundcard at the specified input gain."""
    if not isinstance(record, Mapping) or set(record) != {"sensitivity", "full_scale_peak_volts"}:
        raise ValueError("声卡振动参数格式无效")
    peak = record["full_scale_peak_volts"]
    if peak is not None and (type(peak) not in (float, int) or not math.isfinite(peak) or peak <= 0):
        raise ValueError("满量程峰值电压必须为有限正数")
    sensitivity = record["sensitivity"]
    if sensitivity is not None or peak is None:
        sensitivity = validate_sensitivity(sensitivity)
    return {"sensitivity": sensitivity, "full_scale_peak_volts": peak}
