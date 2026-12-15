"""Display labels for sequence items. Stored configuration names stay unchanged."""

from base.language_manager import translate
from base.polarity_messages import POLARITY_ITEM_LABEL


ACQUISITION_LABELS = ("播放与录制", "录制音频", "导入音频", "导入激励与音频")

# The legacy name generator appends the counter directly, including any spacing here.
ANALYSIS_LABELS = {
    "POL": POLARITY_ITEM_LABEL,
    "SPL": "声压级 (SPL) ",
    "SPLF": "声压级-频率 (SPLF) ",
    "FFT": "快速傅里叶变换 (FFT) ",
    "Spec": "频谱分析 (Spec) ",
    "RSC": "参考频谱对比 (RSC) ",
    "FR": "频响 (FR) ",
    "FBA": "频段能量 (FBA) ",
    "LOUD": "响度 (LOUD) ",
    "HD": "谐波失真 (HD) ",
    "RB": "高阶谐波失真 (RB) ",
    "PRB": "感知失真 (PRB) ",
    "LP": "松散颗粒 (LP) ",
    "PD": "峰值检测 (PD) ",
    "PM": "模式匹配(PM)",
    "AI": "AI 分析 ",
    "ED": "事件检测 (ED) ",
    "Excel": "结果导出 (Excel) ",
}


def analysis_display_name(name, analysis_type):
    """Translate only the generated name for this type, preserving custom names."""
    label = ANALYSIS_LABELS.get(analysis_type)
    if not label or not name.startswith(label):
        return name
    number = name[len(label):]
    if not number.isascii() or not number.isdigit() or number.startswith("0"):
        return name
    translated = translate(label)
    if translated == label:
        return name
    return f"{translated.rstrip()} {number}"
