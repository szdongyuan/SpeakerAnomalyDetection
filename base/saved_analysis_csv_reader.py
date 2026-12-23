"""Decode supported saved CSV schemas without recomputing results or verdicts."""

from array import array
import csv
import math
import re
from pathlib import Path

import numpy as np

from base.ai.result_summary import AI_HEADER, LEGACY_AI_HEADER, pass_condition
from base.analysis_artifact_names import (
    CHANNEL_ARTIFACT_RE, SPECIFIC_LOUDNESS_HEADER, VIBRATION_RMS_COLUMNS,
    parse_saved_csv_name, split_segment_channel,
)
from base.saved_analysis_models import (
    SavedArtifactDescriptor, SavedCurve, SavedFileResult, SavedLoudnessProfile, SavedMetric,
)
from base.spl_csv_schema import resolve_overall_spl_csv_columns
from base.saved_analysis_models import SAVED_SOUND_QUALITY_ANALYSES as SOUND_QUALITY_ANALYSES


def check_cancel(cancel_requested):
    if cancel_requested and cancel_requested():
        raise InterruptedError("结果读取已停止")


def saved_channel(value):
    segment, channel_text = split_segment_channel(value)
    if not channel_text:
        column = re.match(r"((?:输出负载|时间).*)_(CH[1-9][0-9]*(?:\([^)]*\))?)(?=$|_)", str(value))
        if column:
            segment, channel_text = column.groups()
    match = CHANNEL_ARTIFACT_RE.match(str(channel_text or value or "").strip())
    if not match:
        return segment, "", ""
    return segment, f"CH{match['channel']}", match['label'] or ""


def _header(reader):
    header = [v.strip() for v in next(reader, [])]
    if not header:
        raise ValueError("CSV 缺少表头")
    if len(set(header)) != len(header) or any(not v for v in header):
        raise ValueError("CSV 列名为空或重复")
    return header


def _rows(reader, header, cancel_requested):
    for number, row in enumerate(reader, 2):
        if number % 4096 == 2:
            check_cancel(cancel_requested)
        if not row:
            continue
        if len(row) != len(header):
            raise ValueError(f"第 {number} 行列数与表头不一致")
        yield number, row
    check_cancel(cancel_requested)


def _curve_type(header):
    if len(header) < 2:
        raise ValueError("曲线缺少坐标或测量列")
    x, y = header[:2]
    if (x, y) == SPECIFIC_LOUDNESS_HEADER[:2]:
        return "LOUD"
    if "中心频率" in x:
        return "FBA"
    if "频率" in x and ("幅值" in y or "FFT" in y):
        return "FFT"
    if "时间" in x:
        if re.fullmatch(r"CH[1-9][0-9]*_(?:振动加速度 m/s²|振动电压 V|数字幅值 FS)", y):
            return "VIBRATION_WAVEFORM"
        for token, kind in (("声压级", "SPL"), ("SPL", "SPL"), ("响度", "LOUD"),
                            ("尖锐度", "SHRP"), ("粗糙度", "ROUGH"), ("波动度", "FLUC")):
            if token in y:
                return kind
    raise ValueError("无法从表头识别分析类型")


def describe_saved_csv(path, *, cancel_requested=None):
    """Read identity/header only for curves, and channel rows for summaries."""
    named = parse_saved_csv_name(path)
    if named is None:
        return None, (), ()
    key, kind, role, channel, schema = named
    channels = [(channel, "")] if channel else []
    issues = []
    try:
        check_cancel(cancel_requested)
        with open(path, encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = _header(reader)
            if role == "curve":
                inferred = _curve_type(header)
                if kind and kind != inferred:
                    raise ValueError("文件类型与曲线表头不一致")
                kind = inferred
                for value in header:
                    _, found, label = saved_channel(value)
                    if found:
                        channels.append((found, label))
            elif "通道" in header:
                index = header.index("通道")
                for _, row in _rows(reader, header, cancel_requested):
                    _, found, label = saved_channel(row[index])
                    if found:
                        if channel and channel != found:
                            raise ValueError("通道与文件名不一致")
                        channels.append((found, label))
    except InterruptedError:
        raise
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        issues.append(f"结果文件识别失败：{Path(path).name}（{error}）")
    return SavedArtifactDescriptor(str(path), key, kind, role, channel, schema), tuple(channels), tuple(issues)


def file_signature(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def _number(value, *, row, column):
    text = value.strip()
    if not text or text.lower() == "nan":
        return math.nan
    try:
        number = float(text)
    except ValueError:
        raise ValueError(f"第 {row} 行“{column}”不是有效数值") from None
    if not math.isfinite(number):
        raise ValueError(f"第 {row} 行“{column}”不是有限数值")
    return number


def _unit(text):
    match = re.search(r"(dB\([ABCDZ]\)|dB[ABCDZ]|dB|sone|phon|acum|asper|vacil|m/s²|\bFS|\bV)$", text)
    if not match:
        return ""
    unit = match[1]
    return f"dB({unit[-1]})" if len(unit) == 3 and unit.startswith("dB") else unit


def _limit_columns(header):
    indexes = []
    for prefix in ("下限", "上限"):
        found = [i for i, name in enumerate(header) if name.startswith((prefix, "总体" + prefix))]
        if len(found) > 1:
            raise ValueError(f"存在多个{prefix}列")
        indexes.append(found[0] if found else None)
    units = {_unit(header[i]) for i in indexes if i is not None}
    if len(units) > 1:
        raise ValueError("上下限单位不一致")
    return *indexes, next(iter(units), "")


def _readonly(values):
    values.setflags(write=False)
    return values


def _curve_columns(descriptor, header):
    if _curve_type(header) != descriptor.analysis_type:
        raise ValueError("文件类型与曲线表头不一致")
    if descriptor.schema_kind == "profile":
        if tuple(header) != SPECIFIC_LOUDNESS_HEADER:
            raise ValueError("特征响度曲线表头不匹配")
        return [(1, "", descriptor.channel_id, "")]
    if descriptor.schema_kind == "single":
        _, channel, _ = saved_channel(header[1])
        if channel and channel != descriptor.channel_id:
            raise ValueError("表头通道与文件名不一致")
        return [(1, "", descriptor.channel_id, "")]
    columns = []
    for i, name in enumerate(header[1:], 1):
        segment, channel, label = saved_channel(name)
        if channel:
            columns.append((i, segment, channel, label))
    if not columns:
        raise ValueError("曲线缺少通道列")
    identities = [(segment, channel) for _, segment, channel, _ in columns]
    if len(set(identities)) != len(identities):
        raise ValueError("曲线存在重复通道")
    return columns


def _read_curves(descriptor, header, reader, cancel_requested):
    columns = _curve_columns(descriptor, header)
    lower_col, upper_col, limit_unit = _limit_columns(header)
    profile = descriptor.schema_kind == "profile"
    selected = [0, *(i for i, *_ in columns)]
    if profile:
        selected.extend((2, 3))
    selected += [i for i in (lower_col, upper_col) if i is not None]
    # Store numbers only once; do not keep CSV strings or a dictionary per point.
    buffers = {i: array('d') for i in selected}
    for number, row in _rows(reader, header, cancel_requested):
        for i, buffer in buffers.items():
            buffer.append(_number(row[i], row=number, column=header[i]))
    arrays = {i: _readonly(np.asarray(buffer)) for i, buffer in buffers.items()}
    x = arrays[0]
    if not np.isfinite(x).all():
        raise ValueError("横坐标包含缺失或非有限数值")
    if len(x) > 1 and np.any(np.diff(x) < 0):
        raise ValueError("横坐标顺序异常，不能自动排序或拼接分段")
    lower = arrays.get(lower_col)
    upper = arrays.get(upper_col)
    x_unit = "kHz" if "kHz" in header[0] else "Hz" if "Hz" in header[0] else "s" if "时间" in header[0] else ""
    if profile:
        x_unit = "Bark"
        upper, limit_unit = arrays[2], "sone/Bark"
        if not np.array_equal(np.isfinite(upper), np.isfinite(arrays[3])):
            raise ValueError("参考限值与超限贡献量不匹配")
    curves, issues = [], []
    for i, segment, channel, label in columns:
        y, unit = arrays[i], "sone/Bark" if profile else _unit(header[i])
        if not len(x) or not np.isfinite(y).any():
            issues.append(f"{Path(descriptor.path).name}：{channel} 无有效曲线数据")
            continue
        if not unit:
            issues.append(f"{Path(descriptor.path).name}：{channel} 未记录测量单位")
        if any(a is not None and np.isfinite(a).any() for a in (lower, upper)) and (not unit or unit != limit_unit):
            issues.append(f"{Path(descriptor.path).name}：限值单位与曲线不一致或缺失，未叠加限值")
        curves.append(SavedCurve(channel, label, segment, descriptor.analysis_type, x, y,
                                 header[0], x_unit, header[i], unit, lower, upper,
                                 limit_unit, descriptor.path, arrays[3] if profile else None))
    return SavedFileResult(tuple(curves), issues=tuple(issues))


def _metric_columns(descriptor, header):
    kind = descriptor.analysis_type
    if kind == "VIBRATION_RMS":
        if tuple(header) != ("通道", *VIBRATION_RMS_COLUMNS):
            raise ValueError("振动 RMS 汇总表头不匹配")
        return [(header.index("振动 RMS m/s²"), "振动 RMS", "m/s²")]
    if kind == "SPL":
        if descriptor.schema_kind == "legacy":
            columns, unit = resolve_overall_spl_csv_columns(header)
            return [(header.index(columns[0]), "总体声压级", unit)]
        prefixes = ("总体声压级",)
    elif kind == "LOUD":
        prefixes = ("稳态平均响度", "最大瞬态响度")
    elif kind in SOUND_QUALITY_ANALYSES:
        prefixes = tuple(label for _, label in SOUND_QUALITY_ANALYSES[kind]['metrics'])
    else:
        raise ValueError("不支持的汇总类型")
    columns = []
    for prefix in prefixes:
        found = [i for i, name in enumerate(header) if name.startswith(prefix)]
        if not found and kind == "FLUC":
            continue
        if len(found) != 1:
            raise ValueError(f"缺少或重复的测量列：{prefix}")
        columns.append((found[0], prefix, _unit(header[found[0]])))
    if kind == "LOUD" and "特征响度超限总量(cSones)" in header:
        columns.append((header.index("特征响度超限总量(cSones)"), "特征响度超限总量", "cSones"))
    if not columns and not {"判定指标", "判定结果"}.issubset(header):
        raise ValueError("缺少测量列和判定信息")
    return columns


def _legacy_ai_summary(data):
    index = int(data["WAV 列索引（从 0 开始）"])
    if index < 0 or data["通道"] != f"CH{index + 1}" or data["分析输入"] != f"In{index + 1}":
        raise ValueError("AI 摘要通道与 WAV 列不一致")
    verdict, reason = data["判定结果"], data["错误原因"]
    if data["格式版本"] != "1" or bool(verdict) == bool(reason):
        raise ValueError("AI 摘要版本或判定无效")
    if reason:
        return f"未判定：{reason}", "", ""
    threshold = _number(data["阈值"], row=2, column="阈值")
    if not math.isfinite(threshold):
        raise ValueError("AI 阈值无效")
    condition = pass_condition(data["分数类型"], data["比较符"], threshold, data["总票数"])
    return verdict, data["OK 分数"], condition


def _read_ai_summary(descriptor, header, reader, cancel_requested):
    if tuple(header) not in (AI_HEADER, LEGACY_AI_HEADER):
        raise ValueError("AI 摘要表头不匹配")
    rows = _rows(reader, header, cancel_requested)
    _, row = next(rows, (0, []))
    if not row or next(rows, None) is not None:
        raise ValueError("AI 摘要记录数无效")
    data = dict(zip(header, row))
    _, channel, label = saved_channel(data["通道"])
    if not channel or channel != data["通道"]:
        raise ValueError("AI 摘要通道无效")
    if tuple(header) == LEGACY_AI_HEADER:
        verdict, score, condition = _legacy_ai_summary(data)
    else:
        verdict, score, condition = data["判定结果"], data["分数"], data["通过条件"]
    fields = {"模型名称": data["模型名称"]}
    if verdict in ("OK", "NG"):
        if not math.isfinite(_number(score, row=2, column="分数")) or not condition.strip():
            raise ValueError("AI 分数或通过条件无效")
        fields.update({"分数": score, "通过条件": condition})
    else:
        status, _, reason = verdict.partition("：")
        if status != "未判定" or not reason.strip() or score or condition:
            raise ValueError("AI 摘要判定无效")
        fields["错误原因"] = reason
        verdict = ""
    return SavedFileResult(metrics=tuple(
        SavedMetric(channel, label, "", name, value, "", verdict,
                    judgement_scope="AI 判定", source_path=descriptor.path)
        for name, value in fields.items() if value
    ))


def _loudness_profile(header, row):
    # Historical recordings must use their saved settings, never the current queue.
    if "特征响度曲线口径" not in header:
        return None
    fields = dict(zip(header, row))
    mode = fields["特征响度曲线口径"].strip()
    if mode not in ("稳态平均", "最大响度时刻"):
        mode = ""
    kind = fields.get("参考限值类型", "").strip()
    reference = fields.get("参考曲线/固定限值", "").strip()
    if kind == "参考曲线" and re.fullmatch(r"ref[1-4]", reference, re.IGNORECASE):
        return SavedLoudnessProfile(mode, reference_curve=reference.capitalize())
    if kind == "固定限值(sone/Bark)" and reference:
        try:
            limit = float(reference)
        except ValueError:
            limit = math.nan
        if math.isfinite(limit) and limit > 0:
            return SavedLoudnessProfile(mode, fixed_limit=reference)
    return SavedLoudnessProfile(mode)


def _read_metrics(descriptor, header, reader, cancel_requested):
    if descriptor.analysis_type == "AI":
        return _read_ai_summary(descriptor, header, reader, cancel_requested)
    columns = _metric_columns(descriptor, header)
    lower_col, upper_col, limit_unit = _limit_columns(header)
    channel_col = header.index("通道") if "通道" in header else None
    if channel_col is None and not descriptor.channel_id:
        raise ValueError("缺少通道列")
    verdicts = [i for i, name in enumerate(header) if name in ("result", "判定结果")]
    if len(verdicts) > 1:
        raise ValueError("存在多个判定列")
    limit_metric_col = header.index("判定指标") if "判定指标" in header else None
    metrics, identities = [], set()
    for number, row in _rows(reader, header, cancel_requested):
        segment, channel, label = saved_channel(row[channel_col] if channel_col is not None else descriptor.channel_id)
        if not channel:
            raise ValueError(f"第 {number} 行未识别数值通道")
        if descriptor.channel_id and channel != descriptor.channel_id:
            raise ValueError(f"第 {number} 行通道与文件名不一致")
        identity = segment, channel
        if identity in identities:
            raise ValueError(f"第 {number} 行存在重复通道/分段")
        identities.add(identity)
        window = None
        if descriptor.analysis_type == "VIBRATION_RMS":
            start = _number(row[1], row=number, column=header[1])
            end = _number(row[2], row=number, column=header[2])
            if not 0 <= start < end:
                raise ValueError("分析时间范围无效")
            window = (start, end)
        bounds = []
        for index in (lower_col, upper_col):
            value = math.nan if index is None else _number(row[index], row=number, column=header[index])
            bounds.append(value if math.isfinite(value) else None)
        # A compact FLUC summary omits all judgement columns when disabled.
        verdict = row[verdicts[0]].strip() if verdicts else ""
        if descriptor.analysis_type == "FLUC" and not verdicts and limit_metric_col is None:
            verdict = "未启用"
        limit_metric = row[limit_metric_col].strip() if limit_metric_col is not None else ""
        if not columns:
            # An explicitly empty FLUC selection can still have a recorded verdict.
            metrics.append(SavedMetric(channel, label, segment, "", "", "", verdict, *bounds,
                                       limit_unit, "已保存判定", descriptor.path, limit_metric))
        profile = _loudness_profile(header, row) if descriptor.analysis_type == "LOUD" else None
        for index, name, unit in columns:
            value = _number(row[index], row=number, column=header[index])
            text = row[index].strip() if math.isfinite(value) else "数值不可用"
            # Only the known old overall-SPL schema has the agreed A-weighting fallback.
            bounds_unit = limit_unit
            if descriptor.analysis_type == "SPL" and descriptor.schema_kind == "legacy":
                if not bounds_unit or (bounds_unit == 'dB' and header[index] == '总体声压级dB'):
                    bounds_unit = unit
            metrics.append(SavedMetric(channel, label, segment, name, text, unit, verdict,
                                       *bounds, bounds_unit,
                                       "总体值判定" if descriptor.analysis_type == "SPL" else "已保存判定",
                                       descriptor.path, limit_metric, loudness_profile=profile,
                                       analysis_window=window))
    issues = () if metrics else (f"{Path(descriptor.path).name}：未保存汇总数据",)
    return SavedFileResult(metrics=tuple(metrics), issues=issues)


def read_saved_csv(descriptor, *, cancel_requested=None):
    """A failed file does not erase valid sibling artifacts; cancellation propagates."""
    try:
        check_cancel(cancel_requested)
        before = file_signature(descriptor.path)
        with open(descriptor.path, encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = _header(reader)
            read = _read_curves if descriptor.role == "curve" else _read_metrics
            result = read(descriptor, header, reader, cancel_requested)
        if before != file_signature(descriptor.path):
            raise ValueError("文件在读取期间发生变化，请重新打开")
        return result
    except InterruptedError:
        raise
    except (OSError, UnicodeError, csv.Error, ValueError) as error:
        return SavedFileResult(issues=(f"结果读取失败：{Path(descriptor.path).name}（{error}）",), read_ok=False)
