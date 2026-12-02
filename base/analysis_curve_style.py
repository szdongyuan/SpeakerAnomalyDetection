"""Pure curve-color configuration helpers for analysis runtimes and UI."""

from colorsys import rgb_to_hsv
import re
from typing import NamedTuple

from consts.acoustic_analysis.curve_style_consts import DEFAULT_CURVE_COLORS


class ChannelCurveStyle(NamedTuple):
    color: str
    line_style: str


LINE_STYLES = ('solid', 'dashed', 'dotted', 'dash_dot')
_CHANNEL_COLORS = ('#2563EB', '#166534', '#C026D3', '#D97706', '#0891B2')


def _similar_color(left, right):
    def hsv(color):
        return rgb_to_hsv(*(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))
    h1, s1, v1 = hsv(left)
    h2, s2, v2 = hsv(right)
    gap = abs(h1 - h2)
    return left == right or (min(s1, s2, v1, v2) > .18 and min(gap, 1 - gap) < 1 / 12)


def resolve_channel_styles(config, wav_channels):
    """Resolve one-based WAV identities before filtering any visible channels."""
    channels = sorted(set(wav_channels))
    base = resolve_curve_colors(config)['main_curve_color']
    display = config.get('display') or {}
    saved = display.get('channel_curve_styles') if isinstance(display, dict) else None
    saved = saved if isinstance(saved, dict) else {}
    result = {}
    for channel in channels:
        entry = saved.get(str(channel))
        if isinstance(entry, dict):
            color = normalize_curve_color(entry.get('color'), None)
            if color:
                result[channel] = color
    used = list(result.values())
    styles = {}
    for index, channel in enumerate(channels):
        color = result.get(channel)
        if color is None:
            palette = (base, *_CHANNEL_COLORS)
            color = next((c for c in palette if not any(_similar_color(c, u) for u in used)),
                         palette[index % len(palette)])
            used.append(color)
        entry = saved.get(str(channel))
        style = entry.get('line_style') if isinstance(entry, dict) else None
        styles[channel] = ChannelCurveStyle(color, style if style in LINE_STYLES
                                            else LINE_STYLES[index % len(LINE_STYLES)])
    return styles


def show_threshold_lines(config):
    """Resolve display-only visibility; old configurations keep their limits."""
    display = config.get("display", {}) if isinstance(config, dict) else {}
    if not isinstance(display, dict):
        return True
    return display.get("show_threshold_lines", True) is not False


def normalize_curve_color(value, fallback):
    """Return an uppercase #RRGGBB color or the supplied fallback."""
    if not isinstance(value, str):
        return fallback
    color = value.strip().upper()
    if re.fullmatch(r"#[0-9A-F]{6}", color):
        return color
    return fallback


def resolve_curve_colors(config):
    """Resolve curve colors from an analysis configuration dictionary."""
    display_config = config.get("display", {}) if isinstance(config, dict) else {}
    if not isinstance(display_config, dict):
        display_config = {}
    return {
        key: normalize_curve_color(display_config.get(key), default)
        for key, default in DEFAULT_CURVE_COLORS.items()
    }


def build_curve_color_config(config, colors):
    """Build the nested display config while preserving unrelated fields."""
    source_display = config.get("display", {}) if isinstance(config, dict) else {}
    display_config = dict(source_display) if isinstance(source_display, dict) else {}
    for key, default in DEFAULT_CURVE_COLORS.items():
        display_config[key] = normalize_curve_color(colors.get(key), default)
    return {"display": display_config}


__all__ = [
    "ChannelCurveStyle", "LINE_STYLES", "resolve_channel_styles",
    "show_threshold_lines",
    "build_curve_color_config",
    "normalize_curve_color",
    "resolve_curve_colors",
]
