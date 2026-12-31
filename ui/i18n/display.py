"""Display built-in queue names without changing their persisted identifiers."""

from PyQt5.QtWidgets import QStyledItemDelegate

from consts.acoustic_analysis.common_consts import SUPPORTED_ANALYSIS_ITEMS
from .runtime import tr


PLOT_TITLES = (
    "声压级（SPL）", "声压级", "时频图", "频谱（FFT）", "振动 RMS", "振动时域波形", "振动时频图",
)


def plot_title(title):
    """Translate shipped plot headings and the application-owned simulation suffix."""
    suffix = "（模拟数据）"
    if title.endswith(suffix):
        return tr('{value0}（模拟数据）').format(value0=plot_title(title[:-len(suffix)]))
    return tr(title) if title in PLOT_TITLES else title


def hardware_channel_label(label, physical_index):
    suffix = f" / 输入通道 {physical_index + 1}"
    if label.endswith(suffix):
        return tr("{device} / 输入通道 {number}").format(
            device=label[:-len(suffix)], number=physical_index + 1)
    suffix = f" / 物理CH{physical_index + 1}"
    if label.endswith(suffix):
        return tr('{value0} / 物理CH{value1}').format(
            value0=label[:-len(suffix)], value1=physical_index + 1)
    return label


def analysis_item_name(name):
    if name == "录制音频":
        return tr("录制音频")
    for prefix in SUPPORTED_ANALYSIS_ITEMS:
        if name.startswith(prefix) and name[len(prefix):].isdigit():
            return tr(prefix) + name[len(prefix):]
    return name


class AnalysisItemDelegate(QStyledItemDelegate):
    """Paint a translated label; editing and model lookups keep the original key."""

    def initStyleOption(self, option, index):
        super().initStyleOption(option, index)
        option.text = analysis_item_name(option.text)
