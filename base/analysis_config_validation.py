"""Execution requirements shared by analysis configuration and submission."""

import math
import re

from consts.acoustic_analysis.common_consts import SHARPNESS_METHOD, SHARPNESS_OUTPUT_TIME_RESOLUTION_MS


ACOUSTIC_ANALYSIS_TYPES = frozenset({"SPL", "FFT", "FBA", "Spec", "LOUD", "SHRP", "ROUGH", "FLUC"})
VIBRATION_ANALYSIS_TYPES = frozenset({"VIBRATION_RMS", "VIBRATION_SPEC"})


def validate_vibration_spec(parameters):
    """Only calibrated linear STFT is supported. Colour levels never define a verdict."""
    if parameters.get("limit_checked", False) is not False:
        raise ValueError("振动时频图不支持阈值判定")
    if parameters.get("freq_scale_type", "linear") != "linear":
        raise ValueError("振动时频图仅支持线性 STFT")
    size = parameters.get("n_fft", 4096)
    hop = parameters.get("hop_length", 256)
    if type(size) is not int or size not in (128, 256, 512, 1024, 2048, 4096, 8192):
        raise ValueError("振动时频图 FFT 窗长无效")
    if type(hop) is not int or hop not in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096) or hop > size:
        raise ValueError("振动时频图时间步长无效")
    if parameters.get("window_func", "hann") not in ("hann", "hamming", "blackman"):
        raise ValueError("振动时频图窗函数无效")


def vibration_rms_limits(parameters):
    """Validate optional inclusive acceleration bounds in m/s²."""
    enabled = parameters.get("limit_checked", False)
    if type(enabled) is not bool:
        raise ValueError("振动 RMS 判定开关无效")
    if not enabled:
        return None, None
    lower, upper = parameters.get("lower_limit"), parameters.get("upper_limit")
    if lower is None and upper is None:
        raise ValueError("振动 RMS 至少需要一个判定限值")
    for value in (lower, upper):
        if value is not None and (type(value) not in (float, int) or value < 0 or not math.isfinite(value)):
            raise ValueError("振动 RMS 限值必须是非负有限数值")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("下限不能大于上限")
    return lower, upper


def acoustic_channel_mismatch(analysis_type, signal_type):
    return (analysis_type == "AI" or analysis_type in ACOUSTIC_ANALYSIS_TYPES) and signal_type != "sound_pressure"


def sharpness_execution_issue(config):
    """Do not silently reinterpret a saved segmented or differently sampled result."""
    advanced = config.get("advanced") or {}
    if (config.get("method", SHARPNESS_METHOD) != SHARPNESS_METHOD
            or advanced.get("output_time_resolution_ms", SHARPNESS_OUTPUT_TIME_RESOLUTION_MS)
            != SHARPNESS_OUTPUT_TIME_RESOLUTION_MS):
        return ("SharpnessConfigurationMigrationRequired",
                "尖锐度已固定为时变方式（2 ms）；请打开该分析项配置，复核阈值后重新保存。")
    return None


def ai_execution_issue(config):
    """Only a pinned managed model may participate in an automatic verdict."""
    if not str(config.get("analyse_model_name") or "").strip():
        return "MissingAiModel", "AI分析尚未选择模型；请先配置可用模型。"
    if not all(isinstance(config.get(key), str) and config[key].strip()
               for key in ("model_id", "model_digest", "model_version")):
        return "UnboundAiModel", "请打开 AI 分析项，确认模型版本和通道并保存。"
    if not (re.fullmatch(r"[0-9a-f]{32}", config["model_id"])
            and re.fullmatch(r"[0-9a-f]{64}", config["model_digest"])):
        return "InvalidAiModel", "模型标识或摘要无效，请重新选择模型。"
    return None


def validate_analysis_config(analysis_config, *, for_execution=False):
    for name, item in analysis_config.items():
        if isinstance(item, dict) and str(item.get("type", "")).strip().upper() == "AI":
            if item["type"] != "AI":
                raise ValueError(f"分析项“{name}”的 AI 类型必须写为 AI。")
            model_name = item.get("analyse_model_name", "")
            if not isinstance(model_name, str):
                raise ValueError(f"分析项“{name}”的模型名称必须为字符串。")
            if for_execution and (issue := ai_execution_issue(item)):
                _, message = issue
                raise ValueError(f"分析项“{name}”：{message}")


def validate_sequence_config(sequence_config):
    for group in sequence_config:
        for sequence in group.values():
            validate_analysis_config(sequence.get("analysis_list", {}))
