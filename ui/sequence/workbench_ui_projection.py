"""Immutable workbench display data derived without retaining analysis test queues."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from urllib.parse import quote

from consts.acoustic_analysis.common_consts import SOUND_QUALITY_ANALYSES
from base.workbench_analysis_config import WorkbenchAnalysisConfig
from base.workbench_config_values import WorkbenchCondition
from base.workbench_ui_config import WorkbenchPlotCell, WorkbenchUiConfig
from base.analysis_curve_style import resolve_channel_styles, resolve_curve_colors, show_threshold_lines
from base.workbench_config_values import _thaw_json
from ui.sequence.workbench_plot_display import (
    ConditionSegmentDisplay, ConditionPlotDisplay, WorkbenchPlotCellDisplay,
)
from ui.sequence.workbench_units import format_workbench_spl_unit


@dataclass(frozen=True)
class WorkbenchPlotBinding:
    station_id: str
    condition_id: str
    analysis_item: str
    analysis_type: str
    wav_channels: tuple[int, ...] = ()


_PlotBindings = tuple[WorkbenchPlotBinding | None, ...]


@dataclass(frozen=True)
class WorkbenchUiProjection:
    stations: tuple[tuple[str, tuple[str, ...]], ...]
    metric_keys: Mapping[str, tuple[str, ...]]  # station ID -> config keys in row order
    column_names: tuple[str, ...]
    cells: tuple[tuple[WorkbenchPlotCellDisplay, ...], ...]
    bindings: tuple[tuple[_PlotBindings, ...], ...]
    preview_time_modes: Mapping[str, str]  # condition ID -> display mode


def _station_display(
    analysis_config: WorkbenchAnalysisConfig, metric_keys: Mapping[str, tuple[str, ...]],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    return tuple(
        (station.station_name, metric_keys[station.station_id])
        for station in analysis_config.context.stations
    )


def _plot_unit(analysis: Mapping[str, object]) -> str:
    if analysis.get("type") in SOUND_QUALITY_ANALYSES:
        return SOUND_QUALITY_ANALYSES[analysis["type"]]["unit"]
    if analysis.get('type') == 'LOUD':
        from base.loudness_analysis_adapter import loudness_unit

        return loudness_unit(analysis)
    return format_workbench_spl_unit(analysis.get("weighting"))


def _plot_cell(
    cell: WorkbenchPlotCell, station_id: str, conditions: tuple[WorkbenchCondition, ...],
    analysis_config: WorkbenchAnalysisConfig,
) -> tuple[WorkbenchPlotCellDisplay, _PlotBindings]:
    # Record readers also import WorkbenchPlotBinding without a Qt application.
    from ui.i18n import tr
    from ui.i18n.display import analysis_item_name

    names = ["", ""]
    units = ["", ""]
    bindings = [None, None]
    issues = []
    for slot, condition in enumerate(conditions):
        names[slot] = condition.condition_name
        test_queue = analysis_config.test_queues[condition.test_queue].analysis_config
        if cell.analysis_item not in test_queue["display_sequence"]:
            detail = tr('缺少分析项「{item}」').format(item=analysis_item_name(cell.analysis_item))
            issues.append(tr("{label}：{value}").format(label=condition.condition_name, value=detail))
            continue
        analysis = test_queue[cell.analysis_item]
        if str(analysis.get("type") or "").strip() != cell.analysis_type:
            detail = tr('分析项「{item}」类型不符').format(item=analysis_item_name(cell.analysis_item))
            issues.append(tr("{label}：{value}").format(label=condition.condition_name, value=detail))
            continue
        units[slot] = _plot_unit(analysis)
        bindings[slot] = WorkbenchPlotBinding(
            station_id, condition.condition_id, cell.analysis_item, cell.analysis_type,
        )

    warning = "分析项不可用" if issues else ""
    if units[0] and units[1] and units[0] != units[1]:
        warning = "单位不一致"
        issues = [f"{name} {unit}" for name, unit in zip(names, units)]
        names[1] = ""
        bindings[1] = None

    display = WorkbenchPlotCellDisplay(
        title=cell.title, unit=units[0] or units[1],
        first_condition=names[0], second_condition=names[1],
        warning=warning, warning_detail="\n".join(issues),
    )
    return display, (bindings[0], bindings[1])


def _plot_conflict(kind, panels, spectrum_modes):
    if kind == 'FFT':
        choices = spectrum_modes
        title, hint = '模式不一致', '请统一频谱显示模式'
    elif kind == 'LOUD':
        choices = {p.condition_id: p.y_unit for p in panels if not p.warning}
        title, hint = '单位不一致', '请统一响度显示单位'
    else:
        return '', '', {}
    if len(set(choices.values())) < 2:
        return '', '', {}
    return title, hint, choices


def _configured_plot_cell(cell, station_id, analysis_config, durations):
    from ui.i18n import tr
    from ui.i18n.display import analysis_item_name

    settings = cell.display_settings
    if settings.get('data_source') == 'simulated':
        # Explicit presentation-only data; no queue or physical channel binding.
        channels = settings['channel_display']['display_wav_channels']
        panels = tuple(ConditionSegmentDisplay(
            condition.condition_id, condition.condition_name, durations.get(condition.condition_id),
            tuple((ch, '单轴' if len(channels) == 1 else {1: 'X', 2: 'Y', 3: 'Z'}.get(ch, f'模拟通道{ch}'))
                  for ch in channels),
            's', settings['value_unit'], '',
        ) for condition in analysis_config.context.conditions if station_id in condition.applicable_station_ids)
        return WorkbenchPlotCellDisplay(
            title=f'{cell.title}（模拟数据）', warning_detail=tr('仅用于展示，不参与测试判定或结果保存'),
            condition_plot=ConditionPlotDisplay(settings, panels, station_id),
        ), (None,) * len(panels)
    station = next(item for item in analysis_config.context.stations if item.station_id == station_id)
    if settings.get("data_source") == "recording_waveform":
        selection = settings["channel_display"]
        vibration_channels = tuple((i, ch.channel_name) for i, ch in enumerate(station.channels, 1)
                                   if ch.signal_type == "acceleration")
        channels = vibration_channels
        if not selection["show_all_analyzed_channels"]:
            channels = tuple(ch for ch in vibration_channels if ch[0] in selection["display_wav_channels"])
        warning = ""
        if not vibration_channels:
            warning = tr("未配置振动通道")
        elif not channels:
            available = tr("、").join(f"CH{i}" for i, _ in vibration_channels)
            warning = tr("请在画板配置中选择振动通道 {channels}").format(channels=available)
        segments = tuple(ConditionSegmentDisplay(
            c.condition_id, c.condition_name, durations.get(c.condition_id), channels, "s", "",
            warning,
        ) for c in analysis_config.context.conditions if station_id in c.applicable_station_ids)
        return WorkbenchPlotCellDisplay(title=cell.title, condition_plot=ConditionPlotDisplay(
            settings, segments, station_id, len(channels),
        )), (None,) * len(segments)
    selectable = settings.get('analysis_style') and cell.analysis_type in (
        'SPL', 'FFT', 'LOUD', 'FLUC', 'SHRP', 'ROUGH')
    preference_key = '/'.join(quote(part, safe='') for part in (
        analysis_config.context.project_id, station_id, cell.analysis_type, cell.analysis_item,
    )) if selectable else ''
    panels, bindings, issues = [], [], []
    weightings, spectrum_modes = {}, {}
    for condition in analysis_config.context.conditions:
        if station_id not in condition.applicable_station_ids:
            continue
        condition_id, name = condition.condition_id, condition.condition_name
        warning, unit, selected = '', '', ()
        queue = analysis_config.test_queues[condition.test_queue].analysis_config
        analysis = queue.get(cell.analysis_item)
        missing_analysis = cell.analysis_item not in queue['display_sequence'] or analysis is None
        if missing_analysis:
            warning = tr('缺少分析项「{item}」').format(item=analysis_item_name(cell.analysis_item))
        elif str(analysis.get('type') or '').strip() != cell.analysis_type:
            warning = tr('分析项「{item}」类型不符').format(item=analysis_item_name(cell.analysis_item))
        else:
            if cell.analysis_type in ('Spec', 'VIBRATION_SPEC'):
                unit = 'Hz'
            elif cell.analysis_type == 'VIBRATION_RMS':
                unit = settings['value_unit']
            else:
                unit = _plot_unit(analysis)
            analyzed = analysis.get('analysis_channels', (analysis.get('analysis_channel', 0),))
            if not isinstance(analyzed, (list, tuple)) or any(type(ch) is not int or ch < 0 for ch in analyzed):
                warning = tr('分析项的通道配置无效')
            else:
                selection = settings['channel_display']
                wanted = (tuple(ch + 1 for ch in analyzed)
                          if selectable or selection['show_all_analyzed_channels']
                          else selection['display_wav_channels'])
                invalid = [ch for ch in wanted if ch > len(station.channels) or ch - 1 not in analyzed]
                if invalid:
                    warning = tr('WAV 通道 {channels} 不存在或未配置该分析项').format(channels=invalid)
                elif not wanted:
                    warning = tr('分析项没有可显示的通道')
                elif cell.analysis_type in ('Spec', 'VIBRATION_SPEC') and len(wanted) != 1:
                    warning = tr('每个时频图只显示一个 WAV 通道，请在绘图配置中指定通道')
                elif cell.analysis_type in ('VIBRATION_RMS', 'VIBRATION_SPEC') and any(
                        station.channels[ch - 1].signal_type != 'acceleration' for ch in wanted):
                    warning = (tr('振动时频图只能显示加速度通道') if cell.analysis_type == 'VIBRATION_SPEC'
                               else tr('振动 RMS 只能显示加速度通道'))
                else:
                    selected = tuple((ch, station.channels[ch - 1].channel_name) for ch in wanted)
        if warning and not missing_analysis:
            issues.append(tr("{label}：{value}").format(label=name, value=warning))
        if not warning and cell.analysis_type in ('SPL', 'FFT'):
            weightings[condition_id] = unit
            if cell.analysis_type == 'FFT':
                delta = analysis.get('baseline_display_mode') == 'delta'
                spectrum_modes[condition_id] = '差值频谱' if delta else '绝对频谱'
                if delta:
                    unit = 'dB'
        bindings.append(None if warning else WorkbenchPlotBinding(
            station_id, condition_id, cell.analysis_item, cell.analysis_type,
            tuple(ch for ch, _ in selected),
        ))
        params = _thaw_json(analysis) if not warning else {}
        analysis_style = not warning and settings.get('analysis_style')
        styled_curve = analysis_style and cell.analysis_type in ('SPL', 'FFT', 'LOUD', 'FLUC', 'SHRP', 'ROUGH')
        panels.append(ConditionSegmentDisplay(
            condition_id, name, durations.get(condition_id), selected,
            'Hz' if cell.analysis_type == 'FFT' else 's', unit, warning,
            tuple(resolve_curve_colors(params).items()) if analysis_style else (),
            cell.analysis_type,
            show_threshold_lines(params),
            tuple(resolve_channel_styles(params, (ch + 1 for ch in analyzed)).items()) if styled_curve else (),
            missing_analysis=missing_analysis,
        ))
    conflict, hint, choices = _plot_conflict(cell.analysis_type, panels, spectrum_modes)
    start_warning = ''
    shared_unit = ''
    if hint:
        hint = tr(hint)
        values = tr('，').join(f'{p.name} {tr(choices[p.condition_id])}' for p in panels if not p.warning)
        start_warning = tr('「{item}」{hint}\n{values}').format(
            item=analysis_item_name(cell.analysis_item), hint=hint, values=values)
        issues.append(start_warning)
        panels = [p if p.warning else replace(p, warning=hint, heading_suffix=tr(choices[p.condition_id]))
                  for p in panels]
        bindings = [None] * len(panels)
    elif len(set(weightings.values())) > 1:
        # Keep the real per-condition units for result and threshold validation.
        shared_unit = 'dB'
        panels = [replace(p, heading_suffix=weightings.get(p.condition_id, '')) for p in panels]
    if not panels:
        issues.append(tr('当前工位没有适用工况'))
    return WorkbenchPlotCellDisplay(
        title=cell.title, unit=shared_unit, warning=conflict or ('配置不匹配' if issues else ''),
        warning_detail='\n'.join(issues), start_warning=start_warning,
        condition_plot=ConditionPlotDisplay(
            settings, tuple(panels), station_id=station_id, channel_preference_key=preference_key,
            summary_rows=max((int(bool(panel.channels)) if selectable else len(panel.channels)
                              for panel in panels), default=0)
            if cell.analysis_type == 'SPL' else 0,
        ),
    ), tuple(bindings)


def build_ui_projection(
    ui_config: WorkbenchUiConfig, analysis_config: WorkbenchAnalysisConfig,
) -> WorkbenchUiProjection:
    """Project validated settings into display values in product and queue order."""
    context = analysis_config.context
    layout = ui_config.layout
    keys_by_station = {station.station_id: {} for station in context.stations}
    for condition in context.conditions:
        sequence = analysis_config.test_queues[condition.test_queue].analysis_config["display_sequence"]
        for station_id in condition.applicable_station_ids:
            keys_by_station[station_id].update(dict.fromkeys(sequence))
    metric_keys = MappingProxyType({
        station_id: tuple(keys) for station_id, keys in keys_by_station.items()
    })
    preview_time_modes = MappingProxyType({
        condition.condition_id: ui_config.preview_time_modes[condition.test_queue]
        for condition in context.conditions
    })
    if layout is None:
        return WorkbenchUiProjection(
            stations=_station_display(analysis_config, metric_keys), metric_keys=metric_keys,
            column_names=(), cells=(), bindings=(),
            preview_time_modes=preview_time_modes,
        )
    dynamic_columns = layout.column_source == 'product_stations'
    columns = len(context.stations) if dynamic_columns else layout.columns
    padding = columns - len(context.stations)
    names = tuple(station.station_name for station in context.stations) + ("",) * padding
    station_conditions = tuple(
        tuple(condition for condition in context.conditions
              if station.station_id in condition.applicable_station_ids)[:2]
        for station in context.stations
    )
    display_rows = []
    binding_rows = []
    empty_cell = WorkbenchPlotCellDisplay()
    for row in layout.cells:
        displays = [empty_cell] * columns
        bindings: list[_PlotBindings] = [(None, None)] * columns
        for column, (station, conditions) in enumerate(zip(context.stations, station_conditions)):
            cell = row[0] if dynamic_columns else row[column]
            if cell.display_settings is not None:
                displays[column], bindings[column] = _configured_plot_cell(
                    cell, station.station_id, analysis_config, ui_config.condition_durations,
                )
            else:
                displays[column], bindings[column] = _plot_cell(
                    cell, station.station_id, conditions, analysis_config,
                )
        display_rows.append(tuple(displays))
        binding_rows.append(tuple(bindings))
    # Align line-chart headings using configured summary space, never live results.
    summary_rows = max((
        cell.condition_plot.summary_rows for row in display_rows for cell in row
        if cell.condition_plot is not None
    ), default=0)
    display_rows = [tuple(
        replace(cell, condition_plot=replace(cell.condition_plot, summary_rows=summary_rows))
        if cell.condition_plot is not None and cell.condition_plot.settings['chart_type'] == 'line'
        else cell
        for cell in row
    ) for row in display_rows]
    return WorkbenchUiProjection(
        stations=_station_display(analysis_config, metric_keys),
        metric_keys=metric_keys,
        column_names=names,
        cells=tuple(display_rows),
        bindings=tuple(binding_rows),
        preview_time_modes=preview_time_modes,
    )
