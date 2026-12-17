"""Stable AI summary shared by the station table, review and CSV archive."""

from decimal import Decimal
from math import ceil

import numpy as np

SCORE_LABELS = {"probability": "OK 概率", "vote_ratio": "OK 得票率",
                "decision": "决策分数", "vote_count": "OK 票数"}
COMPARISONS = {"ge": "≥", "le": "≤", "gt": ">", "lt": "<"}
PERCENT_KINDS = ("probability", "vote_ratio")

AI_HEADER = ("通道", "判定结果", "模型名称", "分数", "通过条件")
LEGACY_AI_HEADER = (
    "格式版本", "通道", "判定结果", "错误阶段", "错误原因", "分析输入", "WAV 列索引（从 0 开始）",
    "模型名称", "模型版本", "OK 分数", "分数类型", "比较符", "阈值", "总票数", "OK 索引",
    "全部输出", "模型 ID", "模型包 ID", "模型包摘要", "采样率 Hz", "输入单位", "起点 s",
    "终点 s", "标定来源", "标定系数", "预处理 ms", "推理 ms",
)


def pass_condition(kind, comparison, threshold, n_models=None):
    if kind not in SCORE_LABELS or comparison not in COMPARISONS:
        raise ValueError("AI 分数类型或比较符无效")
    if kind == "vote_count":
        # Inference compares the integer count with n_models * threshold.
        total = int(n_models or 0)
        if not 1 <= total <= 2**24 or not 0 <= threshold <= 1:
            raise ValueError("AI 投票参数无效")
        threshold = f"{ceil(total * threshold)}（共 {total} 票）"
    return f"{SCORE_LABELS[kind]} {COMPARISONS[comparison]} {threshold}"


def _display_score(score, threshold, *, percent=False):
    text = f"{score:.2%}" if percent else f"{score:.2f}"
    rounded = float(text[:-1]) / 100 if percent else float(text)
    if not rounded:
        text = text.lstrip("-")
    # ONNX compares float32 outputs. CSV and UI floats must use that same
    # precision before deciding whether rounding needs a direction marker.
    score, threshold, rounded = np.float32(score), np.float32(threshold), np.float32(rounded)
    if score < rounded and score <= threshold <= rounded:
        return "<" + text
    if rounded < score and rounded <= threshold <= score:
        return ">" + text
    return text


def _percent_threshold(threshold):
    # Preserve finer configured limits without exposing binary float noise.
    value = Decimal(str(threshold)) * 100
    return f"{value:.2f}%" if value == round(value, 2) else f"{value.normalize():f}%"


def archived_score_and_condition(score, condition):
    # Vote counts are integers, not fractional scores.
    value = float(score)
    if condition.startswith(SCORE_LABELS["vote_count"]) and value.is_integer():
        return str(int(value)), condition
    prefix, _, limit = condition.strip().rpartition(" ")
    try:
        threshold = float(limit)
    except ValueError:
        return f"{value:.2f}", condition
    if 0 <= threshold <= 1 and any(prefix.startswith(SCORE_LABELS[kind] + " ") for kind in PERCENT_KINDS):
        return _display_score(value, threshold, percent=True), f"{prefix} {_percent_threshold(threshold)}"
    return _display_score(value, threshold), condition


def score_text(metrics):
    score = metrics["score"]
    kind = metrics["score_kind"]
    if kind in PERCENT_KINDS:
        return _display_score(score, metrics["threshold"], percent=True)
    if kind == "vote_count":
        return f"{int(score)}/{metrics['n_models']} 票"
    return _display_score(score, metrics["threshold"])


def prediction_detail(metrics, index):
    model = metrics["model_name"]
    version = metrics["model_version"]
    if not model.endswith(f"@ {version}"):
        model = f"{model} @ {version}"
    operator = COMPARISONS[metrics["comparison"]]
    threshold = str(metrics["threshold"])
    if metrics["score_kind"] == "vote_count":
        threshold = f"{metrics['n_models']} × {threshold}"
        score = str(int(metrics["score"]))
    else:
        score = score_text(metrics)
        if metrics["score_kind"] in PERCENT_KINDS:
            threshold = _percent_threshold(metrics["threshold"])
    return (
        f"分析模型：{model}\n"
        f"分析通道：In{index + 1}\n"
        f"{SCORE_LABELS[metrics['score_kind']]}：{score}\n"
        f"通过条件：{operator} {threshold}"
    )
