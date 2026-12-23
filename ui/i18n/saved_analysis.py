"""Display names for saved results. File names, CSV headers and keys stay unchanged."""

import re

from base.ai.result_summary import SCORE_LABELS
from consts.acoustic_analysis.common_consts import SUPPORTED_ANALYSIS_ITEMS
from ui.appearance.typography import english_ui
from ui.i18n.runtime import tr


def saved_item_name(name, analysis_type=""):
    if not english_ui():
        return name
    if analysis_type == "MICROPHONE_WAVEFORM" and name == "麦克风时域波形":
        return tr("麦克风时域波形")
    if analysis_type == "VIBRATION_WAVEFORM" and name in ("振动", "振动时域波形"):
        return tr("振动时域波形")
    if name.endswith("（历史图片）"):
        title = name.removesuffix("（历史图片）")
        return tr("{name}（历史图片）").format(name=saved_item_name(title))
    # The archive replaces spaces in built-in item identifiers with underscores.
    for prefix in SUPPORTED_ANALYSIS_ITEMS:
        for key in (prefix, prefix.replace(" ", "_")):
            if name.startswith(key) and name[len(key):].isdigit():
                return tr(prefix) + name[len(key):]
    return name


def saved_condition(condition):
    """Translate the score kind after the original precision/threshold formatting."""
    for label in SCORE_LABELS.values():
        if condition.startswith(label + " "):
            value = condition[len(label):]
            match = re.search(r"（共 (\d+) 票）$", value)
            if match:
                value = value[:match.start()] + tr("（共 {total} 票）").format(total=match[1])
            return tr(label) + value
    return condition


def saved_segment(text):
    if not english_ui():
        return text
    for prefix in ("时间", "输出负载"):
        if text.startswith(prefix):
            suffix = text[len(prefix):]
            return f"{tr(prefix)} {suffix.lstrip()}"
    return text


def _csv_reason(reason):
    match = re.fullmatch(r"第 (\d+) 行“(.*)”不是(有效|有限)数值", reason)
    if match:
        template = (tr("第 {row} 行“{column}”不是有效数值") if match[3] == "有效"
                    else tr("第 {row} 行“{column}”不是有限数值"))
        return template.format(row=match[1], column=match[2])
    match = re.fullmatch(r"第 (\d+) 行(.+)", reason)
    if match:
        return tr("第 {row} 行{issue}").format(row=match[1], issue=tr(match[2]))
    return tr(reason)


def saved_message(text):
    """Localize known diagnostics while preserving file names and error details."""
    if not text or not english_ui():
        return text
    if text.endswith("，使用默认绘图样式"):
        reason = text.removesuffix("，使用默认绘图样式")
        return tr("{reason}，使用默认绘图样式").format(reason=saved_message(reason))
    if text.startswith("样式来自当前配置：") and text.endswith("；数值与判定来自保存文件"):
        source = text.removeprefix("样式来自当前配置：").removesuffix("；数值与判定来自保存文件")
        return tr("样式来自当前配置：{source}；数值与判定来自保存文件").format(source=source)
    label, sep, value = text.partition("：")
    if sep and label in ("暂不支持查看的结果文件", "无法读取分析结果目录", "数值读取失败",
                         "未识别数值通道", "结果读取失败", "图片读取失败", "结果文件识别失败",
                         "当前样式配置读取失败"):
        if label in ("结果文件识别失败", "结果读取失败", "数值读取失败", "无法读取分析结果目录"):
            subject, bracket, reason = value.rpartition("（")
            if bracket and reason.endswith("）"):
                if label == "无法读取分析结果目录":
                    subject = tr(subject)
                value = f"{subject} ({_csv_reason(reason[:-1])})"
        return tr("{label}：{value}").format(label=tr(label), value=value)
    if sep and label.lower().endswith(".csv"):
        channel, _, detail = value.partition(" ")
        if re.fullmatch(r"CH\d+", channel):
            value = f"{channel} {tr(detail)}"
        else:
            value = tr(value)
        return tr("{label}：{value}").format(label=label, value=value)
    return tr(text)
