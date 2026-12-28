"""Store one summary per analysis item and one complete curve per channel."""

import hashlib
import logging
from functools import partial
from pathlib import Path

from base import csv_writer
from base.ai.result_summary import AI_HEADER, pass_condition
from base.analysis_artifact_names import (
    SPECIFIC_LOUDNESS_HEADER, VIBRATION_RMS_COLUMNS, VIBRATION_RMS_SUMMARY,
)
from base.analysis_artifact_paths import sanitize_path_component
from base.analysis_csv_exporter import (
    iter_curve_csv_table, loudness_summary_csv_row, sound_quality_summary_csv_row,
    vibration_rms_summary_csv_row,
)
from base.workbench_audio_paths import analysis_csv_directory
from consts.acoustic_analysis.common_consts import SOUND_QUALITY_ANALYSES

from .results import error_record


# Workbench tasks wait for atomic publication, but leave disk write-back to the OS.
write_csv_atomic = partial(csv_writer.write_csv_atomic, sync_to_disk=False)


SUMMARY_ARTIFACTS = {
    "VIBRATION_RMS": ("vibration_rms_summary_csv", VIBRATION_RMS_SUMMARY),
    "SPL": ("overall_spl_csv", "总体声压级"),
    "LOUD": ("loudness_summary_csv", "响度汇总"),
    **{kind: ("sound_quality_summary_csv", spec["label"] + "汇总")
       for kind, spec in SOUND_QUALITY_ANALYSES.items()},
}


def _save_artifact(kind, writer, task, instance, data):
    artifact = {"kind": kind, "status": "failed", "path": None, "error": None}
    try:
        artifact.update(path=writer(task, instance, data), status="saved")
    except Exception as error:
        logging.getLogger(__name__).exception("Cannot save %s for %s/%s", kind, task.task_id, instance.config_key)
        artifact["error"] = error_record("saving", error)
    return artifact


def save_instance_artifacts(task, instance, result):
    """Save only artifacts owned by this single channel."""
    if instance.analysis_type == "AI":
        return [_save_artifact("ai_summary_csv", _write_ai_summary, task, instance, result)]
    if instance.analysis_type == "VIBRATION_RMS":
        # RMS is saved in the shared summary. The waveform stays in the WAV.
        return []
    if instance.analysis_type in SUMMARY_ARTIFACTS or instance.analysis_type in {"FFT", "FBA"}:
        artifacts = [_save_artifact("curve_csv", save_curve, task, instance, result)]
        if instance.analysis_type == "LOUD":
            display = instance.parameters.get("display") or {}
            if "specific_loudness_profile" in (display.get("curves") or []):
                artifacts.append(_save_artifact("specific_loudness_csv", _write_profile, task, instance, result))
        return artifacts
    return []


def save_summary_artifacts(task, groups):
    artifacts = {}
    for key, group in groups.items():
        instance = group[0][0]
        kind, _ = SUMMARY_ARTIFACTS[instance.analysis_type]
        artifacts[key] = _save_artifact(kind, _write_summary, task, instance, group)
    return artifacts


def _item_file_label(config_key):
    """Keep display names intact while making empty sanitized names writable."""
    try:
        return sanitize_path_component(config_key, max_length=100)
    except ValueError:
        # Names consisting only of punctuation have no readable file label.
        digest = hashlib.sha256(config_key.encode("utf-8")).hexdigest()[:12]
        return f"分析项_{digest}"


def _csv_path(task, instance, suffix, *, shared=False):
    if not task.analysis_result_directory:
        raise ValueError("未提供 analysis_result_directory，无法保存分析 CSV")
    root = Path(task.analysis_result_directory)
    if not root.is_absolute():
        raise ValueError("分析结果目录必须是绝对路径")
    # The supplied directory is a result root, independent of the WAV parent.
    directory = analysis_csv_directory(task.wav_path, root)
    label = _item_file_label(instance.config_key)
    # Windows ignores case; distinct item names may also sanitize to one label.
    if any(
        other.config_key != instance.config_key
        and _item_file_label(other.config_key).casefold() == label.casefold()
        for other in task.instances
    ):
        digest = hashlib.sha256(instance.config_key.encode("utf-8")).hexdigest()[:12]
        label = f"{label}_{digest}"
    if shared:
        return directory / f"{label}_{suffix}.csv"
    if instance.analysis_type in SOUND_QUALITY_ANALYSES:
        return directory / f"{label}_{suffix}_CH{instance.channel_index + 1}.csv"
    return directory / f"{label}_CH{instance.channel_index + 1}_{suffix}.csv"


def _write_ai_summary(task, instance, result):
    path = _csv_path(task, instance, "AI判定汇总", shared=True)
    metrics = result["metrics"]
    channel = f"CH{instance.channel_index + 1}"
    model = metrics.get("model_name") or instance.parameters.get("analyse_model_name")
    if result["judgement"] in ("OK", "NG"):
        condition = pass_condition(metrics["score_kind"], metrics["comparison"],
                                   metrics["threshold"], metrics.get("n_models"))
        row = [channel, result["judgement"], model, metrics["score"], condition]
    else:
        reason = (result["error"] or {}).get("message") or "分析失败"
        row = [channel, f"未判定：{reason}", model, "", ""]
    write_csv_atomic(path, AI_HEADER, [row])
    return str(path)


def _csv_unit(unit):
    """Keep the calculated unit, spelling acoustic weighting as dB(A), etc."""
    return f"dB({unit[-1]})" if unit in ("dBA", "dBB", "dBC", "dBD") else unit


def _overall_spl_row(instance, result):
    metrics = result["metrics"]
    scalar = str(instance.parameters.get("limit_metric", "curve_y") or "curve_y").lower() == "overall_spl"
    scalar_enabled = scalar and bool(instance.parameters.get("limit_checked"))
    unit = _csv_unit(metrics["unit"])
    if unit == "dB":
        unit = "dB(Z)"  # Shared archives also contain old unqualified SPL columns interpreted as A.
    judgement = "未启用"
    if scalar_enabled:
        judgement = result["judgement"] if result["judgement_status"] == "completed" else "判定失败"
    header = [f"总体声压级{unit}", f"下限{unit}", f"上限{unit}", "判定结果"]
    row = [
        metrics["overall_spl"],
        metrics.get("overall_lower_limit") if scalar_enabled else None,
        metrics.get("overall_upper_limit") if scalar_enabled else None,
        judgement,
    ]
    return header, row


def save_curve(task, instance, result):
    """Persist every computed point, using the same curve as the returned result."""
    payload = result["display_payload"]
    x_name, y_name = {
        "SPL": ("时间(s)", "声压级"),
        "FFT": ("频率(Hz)", "幅值"),
        "FBA": ("中心频率(Hz)", "频段声压级"),
        "LOUD": ("时间(s)", "响度"),
        **{kind: ("时间(s)", spec["label"]) for kind, spec in SOUND_QUALITY_ANALYSES.items()},
    }[instance.analysis_type]
    unit = _csv_unit(payload["y_unit"])
    _, _, rows = iter_curve_csv_table(
        instance.config_key, x_name, f"{y_name}{unit}",
        [{"raw_channel": instance.channel_index, "csv_curve": payload}], {},
    )
    header = [x_name, f"{y_name}{unit}", f"下限{unit}", f"上限{unit}"]
    suffix = f"{y_name}时间曲线" if instance.analysis_type in SOUND_QUALITY_ANALYSES else "曲线"
    path = _csv_path(task, instance, suffix)
    write_csv_atomic(path, header, rows)
    return str(path)


def _write_profile(task, instance, result):
    curves = result["display_payload"]["loudness_display"]["curves"]
    profile = next((curve for curve in curves if curve["key"] == "specific_loudness_profile"), None)
    if profile is None or not len(profile["x"]):
        raise ValueError("未生成特征响度曲线")
    path = _csv_path(task, instance, "特征响度曲线")
    empty = [""] * len(profile["x"])
    rows = zip(profile["x"], profile["y"], profile.get("reference", empty),
               profile.get("contributions_csones", empty), strict=True)
    write_csv_atomic(path, SPECIFIC_LOUDNESS_HEADER, rows)
    return str(path)


def _write_summary(task, instance, group):
    kind = instance.analysis_type
    _, suffix = SUMMARY_ARTIFACTS[kind]
    path = _csv_path(task, instance, suffix, shared=True)
    # A failed loudness judgement has no limit unit or bounds of its own.
    # Its empty limit cells share the unit of the judged channels in this item.
    limit_unit = next((r["metrics"]["limit_unit"] for _, r in group if r["metrics"].get("limit_unit")), None)
    rows = []
    columns = None
    for channel, result in sorted(group, key=lambda pair: pair[0].channel_index):
        if kind == "SPL":
            header, row = _overall_spl_row(channel, result)
        elif kind == "VIBRATION_RMS":
            header = VIBRATION_RMS_COLUMNS
            row = vibration_rms_summary_csv_row(channel.parameters, result)
        elif kind == "LOUD":
            header, row = loudness_summary_csv_row(channel.parameters, result, default_limit_unit=limit_unit)
        else:
            header, row = sound_quality_summary_csv_row(kind, channel.parameters, result)
        if columns is not None and header != columns:
            raise ValueError("同一分析项的通道汇总列或单位不一致")
        columns = header
        rows.append([f"CH{channel.channel_index + 1}", *row])
    write_csv_atomic(path, ["通道", *columns], rows)
    return str(path)
