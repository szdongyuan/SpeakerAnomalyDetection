"""Localize workbench display strings without changing the result snapshots."""

import re

from base.ai.result_summary import SCORE_LABELS
from ui.appearance.typography import english_ui
from ui.i18n.display import analysis_item_name
from ui.i18n.runtime import tr


def _reading(text):
    prefix, body = _channel_prefix(text)
    suffix = ""
    if body.endswith("（判定冲突）"):
        body = body.removesuffix("（判定冲突）")
        suffix = tr("（判定冲突）")
    if body.endswith("（判定失败）"):
        body = tr("{value}（判定失败）").format(value=body.removesuffix("（判定失败）"))
    elif body.endswith(" 票"):
        body = tr("{count} 票").format(count=body.removesuffix(" 票"))
    else:
        body = tr(body)
    return prefix + body + suffix


def _channel_prefix(line):
    match = re.match(r"CH\d+: ", line)
    return (match[0], line[match.end():]) if match else ("", line)


def station_reading(text, ng, ok):
    """Map the original OK/NG spans onto the translated text, including multiline votes."""
    if not english_ui() or text.isascii():
        return text, ng, ok
    # Each range covers one reading, excluding the channel prefix and conflict suffix.
    offsets = {0: 0}
    parts = []
    start = 0
    for end in sorted({len(text), *(i for span in (*ng, *ok) for i in span)}):
        part = "\n".join(_reading(line) for line in text[start:end].split("\n"))
        parts.append(part)
        offsets[end] = offsets[start] + len(part)
        start = end

    def remap(ranges):
        return tuple((offsets[left], offsets[right]) for left, right in ranges)

    return "".join(parts), remap(ng), remap(ok)


def _detail_line(line):
    prefix, body = _channel_prefix(line)
    label, sep, value = body.partition("：")
    if sep and label in ("判定结果", "分析模型", "分析通道", "通过条件", *SCORE_LABELS.values()):
        # Everything after the first separator is a name or a formatted measurement.
        return prefix + tr("{label}：{value}").format(label=tr(label), value=value)
    if label == "提前判定" and "，最终判定：" in value:
        early, final = value.split("，最终判定：", 1)
        return prefix + tr("提前判定：{early}，最终判定：{final}").format(early=tr(early), final=tr(final))
    match = re.fullmatch(r"录音缺少 (CH\d+)", body)
    if match:
        return tr("录音缺少 {channel}").format(channel=match[1])
    match = re.fullmatch(r"(.+) (\[\w+\] CH\d+)：(.+)", body)
    if match:
        return tr("{label}：{value}").format(
            label=f"{analysis_item_name(match[1])} {match[2]}", value=tr(match[3]))
    return prefix + tr(body)


def analysis_detail(text):
    if not text or not english_ui():
        return text
    return "\n".join(_detail_line(line) for line in text.split("\n"))
