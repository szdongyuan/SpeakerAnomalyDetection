"""Immutable view data; no Qt widgets, queue ownership or calculation logic."""

from collections.abc import Mapping
from dataclasses import dataclass

from base.analysis_curve_style import ChannelCurveStyle


@dataclass(frozen=True)
class ConditionSegmentDisplay:
    condition_id: str
    name: str
    duration_seconds: float | None = None
    channels: tuple[tuple[int, str], ...] = ()
    x_unit: str = ''
    y_unit: str = ''
    warning: str = ''
    curve_colors: tuple[tuple[str, str], ...] = ()
    analysis_type: str = ''
    show_threshold_lines: bool = True
    channel_styles: tuple[tuple[int, ChannelCurveStyle], ...] = ()
    missing_analysis: bool = False
    heading_suffix: str = ''


@dataclass(frozen=True)
class ConditionPlotDisplay:
    settings: Mapping
    conditions: tuple[ConditionSegmentDisplay, ...]
    station_id: str = ''
    summary_rows: int = 0
    channel_preference_key: str = ''


@dataclass(frozen=True)
class WorkbenchPlotCellDisplay:
    title: str = ''
    unit: str = ''
    first_condition: str = ''
    second_condition: str = ''
    warning: str = ''
    warning_detail: str = ''
    condition_plot: ConditionPlotDisplay | None = None
    start_warning: str = ''
