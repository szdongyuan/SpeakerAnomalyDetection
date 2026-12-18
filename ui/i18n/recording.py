"""Translate device and archive notices only at the UI boundary."""

import re

from ui.appearance.typography import english_ui
from ui.i18n.display import analysis_item_name
from ui.i18n.runtime import tr


def _model_requirement(text):
    subject, sep, reason = text.partition("：")
    if sep and subject in ("模型加载或张量校验失败", "重采样失败"):
        return tr("{label}：{value}").format(label=tr(subject), value=_model_requirement(reason))
    shape = re.fullmatch(r"模型维度 (.+) 与声明 (.+) 不匹配", text)
    if shape:
        return tr("模型维度 {actual} 与声明 {expected} 不匹配").format(actual=shape[1], expected=shape[2])
    tensor = re.fullmatch(r"预处理输出 (.+) 与模型输入 (.+) 不匹配", text)
    if tensor:
        return tr("预处理输出 {actual} 与模型输入 {expected} 不匹配").format(actual=tensor[1], expected=tensor[2])
    rate = re.fullmatch(r"采样率不匹配：需要 (\d+) Hz，实际 (\d+) Hz", text)
    if rate:
        return tr("采样率不匹配：需要 {expected} Hz，实际 {actual} Hz").format(expected=rate[1], actual=rate[2])
    size = re.fullmatch(r"长度不匹配：需要 (\d+) 点，实际 (\d+) 点", text)
    if size:
        return tr("长度不匹配：需要 {expected} 点，实际 {actual} 点").format(expected=size[1], actual=size[2])
    rate = re.fullmatch(r"模型要求采样率 (\d+) Hz", text)
    if rate:
        return tr("模型要求采样率 {rate} Hz").format(rate=rate[1])
    samples = re.fullmatch(r"模型要求 (\d+) 个采样点，预计输入 (\d+) 点", text)
    if samples:
        return tr("模型要求 {required} 个采样点，预计输入 {actual} 点").format(
            required=samples[1], actual=samples[2])
    channel = re.fullmatch(r"(.+) (In\d+) 不可用，请改选声压通道。", text)
    if channel:
        return tr("{station} {channel} 不可用，请改选声压通道。").format(
            station=channel[1], channel=channel[2])
    return tr(text)


def _recording_line(line):
    if line.startswith("AI 分析检查未通过："):
        return tr("AI 分析检查未通过：{error}").format(error=_recording_line(line.split("：", 1)[1]))
    match = re.fullmatch(r"已保存的声卡 (.+) 不可用，请在硬件设置中重新选择输入设备。", line)
    if match:
        return tr("已保存的声卡 {device} 不可用，请在硬件设置中重新选择输入设备。").format(device=match[1])
    # workbench_binding reports the original condition and queue names before the item.
    match = re.fullmatch(r"(.+) · 队列 (.+) · ([^：]+)(?:：(.+))?", line)
    if match:
        where = tr("{condition} · 队列 {queue} · {item}").format(
            condition=match[1], queue=match[2], item=analysis_item_name(match[3]))
        return tr("{label}：{value}").format(label=where, value=_model_requirement(match[4])) if match[4] else where
    station, sep, issue = line.partition("：")
    if sep:
        label, _, detail = issue.partition("：")
        if label in ("分析进程尚未就绪", "正在预热 AI 模型…", "AI 模型预热失败", "无法提交 AI 模型预热任务"):
            message = tr(label)
            if detail:
                message = tr("{label}：{value}").format(label=message, value=_model_requirement(detail))
            return tr("{label}：{value}").format(label=station, value=message)
    return _model_requirement(line)


def recording_message(message):
    if not message or not english_ui():
        return message
    return "\n".join(_recording_line(line) for line in message.split("\n"))


def vibration_error(error):
    """Use the same channel diagnostics in the live plot and in CSV export warnings."""
    text = str(error)
    match = re.fullmatch(r"(CH\d+) (与录制的振动通道不匹配|包含无效样本)", text)
    if not match:
        return tr(text)
    template = (tr("{channel} 包含无效样本") if match[2] == "包含无效样本"
                else tr("{channel} 与录制的振动通道不匹配"))
    return template.format(channel=match[1])


def archive_error(error):
    text = str(error)
    if not english_ui():
        return text
    registration = re.fullmatch(r"工况「(.*)」音频已保存，入库失败：(.*)", text)
    if registration:
        return tr("工况「{name}」音频已保存，入库失败：{error}").format(
            name=registration[1], error=archive_error(registration[2]))
    retry = re.fullmatch(r"写入已尝试 (\d+) 次：(.*)", text, re.DOTALL)
    if retry:
        return tr("写入已尝试 {count} 次：{error}").format(count=retry[1], error=archive_error(retry[2]))
    reason, check, detail = text.partition("。无法核对数据库路径：")
    if check:
        issue, _, target = detail.rpartition("。WAV 移动目标：")
        return tr("{reason}。无法核对数据库路径：{error}。WAV 移动目标：{path}").format(
            reason=archive_error(reason), error=issue, path=target)
    cause, rollback, detail = text.partition("。恢复原位置失败：")
    if rollback:
        issue, _, path = detail.rpartition("\n录音路径尚未同步。WAV 当前位置：")
        return tr("{reason}。恢复原位置失败：{error}\n录音路径尚未同步。WAV 当前位置：{path}").format(
            reason=archive_error(cause), error=archive_error(issue), path=tr(path) if path == "无法确认" else path)
    for suffix in ("。录音已保留在原路径：", "。录音已按未标记保留在原路径："):
        if suffix in text:
            reason, path = text.split(suffix, 1)
            return archive_error(reason) + tr(suffix) + path
    if text.endswith("。录音路径尚未同步，无法确认归档结果。"):
        return archive_error(text.removesuffix("。录音路径尚未同步，无法确认归档结果。")) + tr("。录音路径尚未同步，无法确认归档结果。")
    subject, sep, value = text.partition("：")
    if sep and tr(subject) != subject:
        return tr("{label}：{value}").format(label=tr(subject), value=value)
    return tr(text)


def deletion_error(message):
    if not english_ui():
        return message
    name, sep, detail = message.partition("：")
    if not sep:
        return archive_error(message)
    status, retry, reason = detail.partition("，数据库记录删除失败，可重试。")
    if retry:
        detail = tr("{status}，数据库记录删除失败，可重试。{reason}").format(
            status=tr(status), reason=archive_error(reason))
    else:
        detail = archive_error(detail)
    return tr("{label}：{value}").format(label=name, value=detail)
