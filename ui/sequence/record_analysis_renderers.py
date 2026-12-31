"""Native curve, frequency-band and matrix strategies; no computation or I/O."""

from ui.i18n import tr
from ui.i18n.analysis_results import analysis_detail
from ui.i18n.display import analysis_item_name
from ui.appearance.typography import font_family, font_pixels
from numbers import Real
import re

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QGridLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from base.analysis_curve_style import (
    resolve_channel_styles, resolve_curve_colors, show_threshold_lines, wav_channel_color,
)
from base.analysis_display_format import (
    VIBRATION_SPEC_COLOR_DEFAULTS, format_analysis_measurement, spectrogram_color_limit,
)
from consts.acoustic_analysis.common_consts import SOUND_QUALITY_ANALYSES
from base.ai.result_summary import prediction_detail
from consts.ui_style_const import MAIN_UI_SMALL_FONT_FAMILY_NAME, MOTOR_STATION_STATUS_COLORS
from ui.plot_view import apply_plot_view_range
from ui.plotting import heatmap, renderers
from ui.sequence.frequency_band_axis import FrequencyBandAxis
from ui.sequence.record_analysis_results import RecordAnalysisPanel
from ui.sequence.spectrogram_data import bin_edges
from ui.sequence.station_plot_cell import _BottomAxis
from ui.sequence.station_plot_legend import StationPlotLegend
from ui.sequence.station_plot_style import StyledGridAxis
from ui.sequence.station_plot_validation import validate_curve_series, validate_heatmap_data
from ui.sequence.workbench_units import format_workbench_spl_unit


class RecordAnalysisContent(QWidget):
    """Own all graphics and their full data for exactly one selection."""

    def __init__(self, channel_numbers=()):
        super().__init__()
        self.channel_numbers = channel_numbers
        self.setStyleSheet('background:white;')
        self.content_layout = QVBoxLayout(self)
        self.content_layout.setContentsMargins(10, 8, 10, 8)
        self.content_layout.setSpacing(6)
        self.plots, self.curves, self.images, self.colorbars = [], [], [], []
        self.bars, self.annotations = [], []
        self.legends, self.title_labels = [], []
        self.summary_labels, self.card_labels, self.diagnostics = [], [], []
        self.judgement_cells = {}
        self.summary_table = None
        self.pending_rms = None
        self.display_units = {}
        self._connections = []
        self.disposed = False

    def label(self, text):
        label = QLabel(text)
        label.setWordWrap(True)
        label.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.content_layout.addWidget(label)
        return label

    def diagnostic_text(self):
        return '\n'.join(label.text() for label in self.diagnostics)

    def show_channel_summary(self, rows):
        if self.summary_table is not None:
            self.content_layout.removeWidget(self.summary_table)
            self.summary_table.hide()
            self.summary_table.deleteLater()
            self.summary_table = None
            self.summary_labels.clear()
            self.judgement_cells.clear()
        columns = list(dict.fromkeys(key for _, values in rows for key in values))
        if not columns:
            return
        table = QWidget()
        self.summary_table = table
        table.setObjectName('channelSummary')
        table.setStyleSheet(
            'QWidget#channelSummary QLabel { padding:3px 8px; color:#293b4d; }'
            'QWidget#channelSummary QLabel[heading="true"] { background:#eff4f8; color:#46617d; }')
        grid = QGridLayout(table)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(0)
        headings = [tr('通道'), *(tr(label) + tr('（{unit}）').format(unit=unit) if unit else tr(label)
                                  for label, unit in columns), tr('判定结果')]
        lines = [headings]
        for channel, values in rows:
            lines.append([f'CH{channel.wav_channel}', *(values.get(key, '—') for key in columns),
                          channel.judgement_text])
        for row, line in enumerate(lines):
            for column, text in enumerate(line):
                cell = QLabel(tr(text) if row and column == len(headings) - 1 else text)
                cell.setTextFormat(Qt.PlainText)
                cell.setWordWrap(True)
                cell.setProperty('heading', row == 0)
                if row and column == len(headings) - 1:
                    color = MOTOR_STATION_STATUS_COLORS.get(text, MOTOR_STATION_STATUS_COLORS['--'])
                    cell.setStyleSheet(f'color:{color};')
                    self.judgement_cells[rows[row - 1][0].wav_channel] = cell
                cell.setTextInteractionFlags(Qt.TextSelectableByMouse)
                grid.addWidget(cell, row, column)
                self.summary_labels.append(cell)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.content_layout.insertWidget(0, table)

    def dispose(self):
        if self.disposed:
            return
        self.disposed = True
        for signal, callback in self._connections:
            signal.disconnect(callback)
        self._connections.clear()
        for legend in self.legends:
            legend.set_entries([])
            legend.hide()
            legend.deleteLater()
        self.legends.clear()
        for title in self.title_labels:
            title.hide()
            title.deleteLater()
        self.title_labels.clear()
        for curve in self.curves:
            curve.full_x = curve.full_y = np.array([], dtype=float)
            curve._selected = None
            curve.clear()
        for image in self.images:
            image.image = None
            image.x_edges = image.y_edges = np.array([], dtype=float)
        for widget in self.plots:
            widget.record_metadata.clear()
            widget.clear()
            widget.hide()
            widget.deleteLater()
        self.curves.clear()
        self.images.clear()
        self.colorbars.clear()
        self.bars.clear()
        self.annotations.clear()
        self.plots.clear()
        self.display_units.clear()


def _plot(content, panel):
    bottom = FrequencyBandAxis(panel.band_labels) if panel.kind == 'bands' else _BottomAxis('bottom')
    widget = pg.PlotWidget(background='w', axisItems={
        'bottom': bottom, 'left': StyledGridAxis('left')})
    widget.setMinimumSize(240, 220)
    # Let a single canvas use the viewport instead of imposing PlotWidget's
    # large preferred height through word-wrapped labels' height-for-width.
    # Multiple canvases retain their minimum height and scroll normally.
    widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
    widget.record_panel_key = panel.key
    widget.record_x_unit, widget.record_y_unit = panel.x_unit, panel.y_unit
    widget.record_metadata = dict(panel.metadata or {})
    plot = widget.getPlotItem()
    plot.layout.setContentsMargins(7, 8, 7, 5)
    if panel.kind in ('curve', 'bands'):
        legend = StationPlotLegend(content)
        legend.align_right = True
        content.content_layout.addWidget(legend)
        content.legends.append(legend)
    plot.showGrid(x=True, y=True, alpha=.15)
    axis_font = QFont(font_family(MAIN_UI_SMALL_FONT_FAMILY_NAME))
    axis_font.setPixelSize(font_pixels(16))
    for name in ('left', 'bottom'):
        axis = plot.getAxis(name)
        axis.setPen('#afc0d6')
        axis.setTextPen('#64748b')
        axis.setTickFont(axis_font)
        axis.label.setFont(axis_font)
        axis.enableAutoSIPrefix(False)
    if panel.x_unit == 's':
        x_label = tr('时间（s）')
    elif panel.x_unit in ('Hz', 'kHz'):
        x_label = tr('频率（{unit}）').format(unit=panel.x_unit)
    else:
        x_label = panel.x_label or panel.x_unit
    plot.setLabel('bottom', x_label)
    unit = content.display_units[id(panel)]
    plot.setLabel('left', unit if unit != panel.y_unit else tr(panel.y_label or unit))
    content.plots.append(widget)
    content.content_layout.addWidget(widget, 1)
    return widget


def _legend_entry(entries, seen, raw, pen):
    channel, role = raw['wav_channel'], raw.get('role', 'curve')
    key = (channel, role, pen.color().rgba(), pen.widthF(), pen.style())
    if key in seen or not len(raw['x']):
        return
    name = raw.get('name') or f'CH{channel}'
    if role != 'curve':
        role_label = {'upper': '上限', 'lower': '下限',
                      'exceedance': '超限', 'baseline': '参考'}[role]
        if raw.get('limit_scope') == 'scalar':
            role_label = {'upper': '总体上限', 'lower': '总体下限'}.get(role, role_label)
        name = f'CH{channel} ' + tr(role_label)
    entries.append((name, pen))
    seen.add(key)


def _bind_curve_sampling(content, widget, curves):
    view = widget.getViewBox()

    def refresh(*_):
        bounds = view.viewRange()[0]
        width = max(1, view.width())
        for curve in curves:
            curve.refresh_display(bounds, width)

    for signal in (view.sigXRangeChanged, view.sigResized):
        signal.connect(refresh)
        content._connections.append((signal, refresh))
    refresh()


def render_waveform(waveform, channels, channel_index, *, waveform_colors=None):
    numbers = tuple(ch.wav_channel for ch in channels)
    content = RecordAnalysisContent(numbers)
    selected = channels[0].channel_index if channel_index is None else channel_index
    unit = waveform.units[selected] if waveform.units else '幅值'
    if unit == 'V':
        content.diagnostics.append(content.label(tr('未配置灵敏度')))
        return content
    panel = RecordAnalysisPanel('waveform', 'curve', 's', unit,
                                y_label=tr('数字幅值') if unit == 'FS' else '')
    content.display_units[id(panel)] = panel.y_unit
    widget = _plot(content, panel)
    widget.setMaximumHeight(480)
    plot = widget.getPlotItem()
    entries = []
    for channel in channels:
        index, number = channel.channel_index, channel.wav_channel
        if channel_index is not None and index != channel_index:
            continue
        label = f'CH{number}'
        pen = pg.mkPen(wav_channel_color(number, waveform_colors), width=1)
        entries.append((label, pen))
        curve = renderers.draw_curve(
            plot, waveform.times, waveform.samples[:, index], name=label, pen=pen,
            sampling={'method': 'waveform_m4', 'indices': waveform.indices[index]})
        content.curves.append(curve)
    content.legends[0].set_entries(entries)
    widget.setXRange(0, len(waveform.times) / waveform.sample_rate, padding=0)
    _bind_curve_sampling(content, widget, content.curves)
    return content


class CurveRenderer:
    _channel_styles = ((Qt.SolidLine, 'o'), (Qt.DashDotLine, 't'),
                       (Qt.DotLine, 's'), (Qt.DashDotDotLine, 'd'))

    def render(self, content, panels, parameters):
        panel = panels[0]
        widget = _plot(content, panel)
        plot = widget.getPlotItem()
        legend = content.legends[-1]
        entries, seen = [], set()
        if panel.key == 'FFT':
            # Match the FFT adapter's normalization, including old queue configs.
            scale = str(parameters.get('x_axis_scale', 'log') or 'log').lower()
            if scale not in {'linear', 'log'}:
                scale = 'log'
            x_log = scale == 'log'
        else:
            x_log = parameters.get('x_axis_scale', parameters.get('x_axis', {}).get('scale')) == 'log'
        y_log = parameters.get('y_axis', {}).get('scale') == 'log'
        plot.setLogMode(x=x_log, y=y_log)
        colors = resolve_curve_colors(parameters)
        limits_visible = show_threshold_lines(parameters)
        styles = resolve_channel_styles(parameters, content.channel_numbers)
        owned = []
        for current in panels:
            checked = validate_curve_series(current.series, context=panel.key, allow_gaps=True)
            for raw, data in zip(current.series, checked):
                role = raw.get('role', 'curve')
                if role in ('upper', 'lower') and not limits_visible:
                    continue
                curve_pen = renderers.analysis_curve_pen(role, colors, panel.key,
                                                         channel_style=styles[raw['wav_channel']])
                index = content.channel_numbers.index(raw['wav_channel'])
                line_style, symbol = self._channel_styles[index % len(self._channel_styles)]
                if role == 'exceedance':
                    curve_pen.setStyle(line_style)
                options = {}
                if role == 'exceedance':
                    options.update(symbol=symbol, symbolSize=5, symbolPen=None, symbolBrush=curve_pen.color())
                sampling = parameters.get('display_downsampling', {'method': 'preserve_min_max', 'pixel_bucket_width': 1})
                if role != 'curve' or x_log:
                    # Log-domain viewport sampling needs transformed X; retain all original points.
                    sampling = {'method': 'none'}
                curve = renderers.draw_curve(plot, data['x'], data['y'], sampling=sampling,
                                             name=data['name'] if role == 'curve' else None,
                                             pen=curve_pen, **options)
                curve.record_role = role
                content.curves.append(curve)
                owned.append(curve)
                if panel.key == 'specific_loudness_profile' and role == 'upper':
                    entries.append((f"CH{raw['wav_channel']} " + tr("参考限值"), curve.opts['pen']))
                else:
                    _legend_entry(entries, seen, raw, curve.opts['pen'])
        legend.set_entries(entries)

        if (panel.metadata or {}).get('zero_based'):
            high = max((np.nanmax(curve.full_y) for curve in owned if curve.full_y.size), default=1)
            plot.setYRange(0, max(float(high) * 1.05, 1e-6), padding=0)
        if panel.key in ('SPL', 'FFT') or panel.key in SOUND_QUALITY_ANALYSES:
            apply_plot_view_range(widget, parameters)
        _bind_curve_sampling(content, widget, owned)


class BandRenderer:
    """Place returned band values and limits on equal-spaced channel groups."""

    def render(self, content, panels, parameters):
        panel = panels[0]
        widget = _plot(content, panel)
        plot = widget.getPlotItem()
        legend = content.legends[-1]
        entries, seen = [], set()
        plot.showGrid(x=False, y=True, alpha=.15)
        widget.record_band_labels = panel.band_labels
        positions = np.arange(len(panel.band_labels), dtype=float)
        width = .7 / len(panels)
        colors = resolve_curve_colors(parameters)
        styles = resolve_channel_styles(parameters, content.channel_numbers, analysis_type='FBA')
        exceeded_pen = renderers.analysis_curve_pen('exceedance', colors)
        exceeded_color = exceeded_pen.color()
        limits_visible = show_threshold_lines(parameters)
        for index, current in enumerate(panels):
            checked = validate_curve_series(current.series, context=panel.key, allow_gaps=True)
            series = {raw.get('role', 'curve'): data for raw, data in zip(current.series, checked)}
            main = series['curve']
            channel = next(raw['wav_channel'] for raw in current.series if raw.get('role') == 'curve')
            normal_pen = renderers.analysis_curve_pen('curve', dict(colors, main_curve_color=styles[channel].color))
            normal = normal_pen.color()
            centers = positions - .35 + width * (index + .5)
            finite = np.isfinite(main['y'])
            exceeded = np.zeros(positions.size, dtype=bool)
            if 'exceedance' in series:
                exceeded = np.isfinite(series['exceedance']['y']) & finite
            brushes = [pg.mkBrush((189, 189, 189) if not valid else exceeded_color if ng else normal)
                       for valid, ng in zip(finite, exceeded)]
            bar = renderers.draw_bars(plot, x=centers, height=np.where(finite, main['y'], 0.), width=width,
                                      brush=pg.mkBrush(normal), brushes=brushes, pen=pg.mkPen('w', width=.5))
            bar.setToolTip(main['name'])
            raw_series = {raw.get('role', 'curve'): raw for raw in current.series}
            _legend_entry(entries, seen, raw_series['curve'], normal_pen)
            content.bars.append(bar)
            for role, symbol, size in (('upper', 'o', 4), ('lower', 't', 6)):
                if role not in series or not limits_visible:
                    continue
                curve_pen = renderers.analysis_curve_pen(role, colors)
                curve = renderers.draw_curve(plot, centers, series[role]['y'], sampling={'method': 'none'},
                                             pen=curve_pen, symbol=symbol,
                                             symbolSize=size, symbolBrush=curve_pen.color())
                curve.record_role, curve.record_channel = role, channel
                content.curves.append(curve)
                _legend_entry(entries, seen, raw_series[role], curve.opts['pen'])
            if exceeded.any():
                _legend_entry(entries, seen, raw_series['exceedance'], exceeded_pen)
            for x, y in zip(centers[exceeded], main['y'][exceeded]):
                text = renderers.draw_text(plot, 'NG', (x, y), color=exceeded_color, anchor=(.5, 1.))
                text.record_channel = channel
                content.annotations.append(text)
        legend.set_entries(entries)
        apply_plot_view_range(widget, parameters, allow_x=False)


class HeatmapRenderer:
    def render(self, content, panels, parameters):
        panel, = panels
        data = panel.heatmap
        x, y, z = data['x'], data['y'], data['z']
        metadata = panel.metadata or {}
        if panel.key == 'Spec':
            name = str(parameters.get('color_map', 'viridis') or 'viridis')
        else:
            name = metadata.get('color_map', parameters.get('color_map', 'viridis'))
        # Validate colormap/levels through the shared native plotting boundary.
        levels = None
        finite = z[np.isfinite(z)]
        try:
            if parameters.get('custom_limit'):
                if panel.key == 'Spec':
                    # Match _calculate_spec's queue defaults, numeric conversion,
                    # and effective color range without changing the matrix.
                    bottom = float(parameters.get('bottom_limit', 50))
                    top = float(parameters.get('top_limit', 70))
                    middle = (top - bottom) / 2.0
                    levels = (bottom - middle, top + middle)
                elif panel.key == 'VIBRATION_SPEC':
                    levels = tuple(
                        spectrogram_color_limit(parameters.get(key), VIBRATION_SPEC_COLOR_DEFAULTS[key])
                        for key in ('bottom_limit', 'top_limit')
                    )
                else:
                    levels = (parameters['bottom_limit'], parameters['top_limit'])
            settings = validate_heatmap_data(None, levels=levels, colormap=name, context=panel.key)
        except (TypeError, ValueError) as error:
            # Color interpretation requires Qt. Numeric/style settings can be
            # malformed independently of the mapped matrix. Preserve summaries
            # and other panels while exposing the bad display setting.
            content.diagnostics.append(content.label(
                tr('{key} 内容不可用：{error}').format(key=panel.key, error=tr(str(error)))))
            return
        if levels is None:
            low, high = float(finite.min()), float(finite.max())
            levels = (low, high) if low < high else (low - 1, high + 1)
        widget = _plot(content, panel)
        plot = widget.getPlotItem()

        def edges(axis):
            return bin_edges(axis) if len(axis) > 1 else np.array([axis[0] - .5, axis[0] + .5])

        x_edges, y_edges = edges(x), edges(y)
        scale = parameters.get('freq_scale_type')
        if panel.key == 'Spec':
            scale = str(scale or 'linear').lower()
        log_y = scale == 'log' and panel.y_unit == 'Hz'
        if log_y:
            first = 1 if y[0] == 0 else 0
            y, z, y_edges = y[first:], z[first:], y_edges[first:]
            y_edges[0] = max(y[0] / 2, y_edges[0])
            y_edges = np.log10(y_edges)
            plot.setLogMode(y=True)
        elif panel.y_unit == 'Hz':
            y_edges[0] = max(0, y_edges[0])
        if panel.y_unit == 'Hz':
            axis = plot.getAxis('left')
            axis.setScale(.001)
            axis.setLabel('kHz')
        image = heatmap.draw_binned_image(plot, z, x_edges, y_edges, levels, settings['colormap'],
                                         (x_edges[0], x_edges[-1]))
        content.images.append(image)
        plot.setRange(xRange=(x_edges[0], x_edges[-1]), yRange=(y_edges[0], y_edges[-1]), padding=0)
        bar = pg.ColorBarItem(values=levels, colorMap=settings['colormap'], interactive=False, width=12)
        bar.axis.setLabel(tr(panel.value_label or panel.value_unit))
        if panel.key == 'Spec':
            bar.setToolTip(tr('变换幅度（dB re 20 µPa）。颜色范围仅用于显示，不代表判定限值。'))
        elif panel.key == 'VIBRATION_SPEC':
            bar.axis.setWidth(74)
            bar.setToolTip(tr('加速度峰值（dB re 1 m/s²）。颜色范围仅用于显示，不代表判定限值。'))
        bar.axis.setTextPen('#64748b')
        bar.setImageItem([], insert_in=plot)
        content.colorbars.append(bar)


def _normalize_absolute_unit(unit):
    match = re.fullmatch(r'dB\(?([ABCDZ])\)?', unit)
    return format_workbench_spl_unit(match[1]) if match else unit


def _display_unit(analysis_type, metrics, panel_unit, parameters):
    """Resolve display text only; returned models and source units stay intact."""
    if analysis_type == 'SPL':
        if 'weighting' in metrics:
            return format_workbench_spl_unit(metrics['weighting'])
        for unit in (metrics.get('unit') or '', panel_unit):
            normalized = _normalize_absolute_unit(unit)
            if normalized.startswith('dB('):
                return normalized
        return format_workbench_spl_unit(parameters.get('weighting'))
    return _normalize_absolute_unit(panel_unit or metrics.get('unit') or '')


def _threshold_values(kind, basis, unit):
    def number(value):
        if kind == 'FLUC':
            return f'{value:.4f}'
        return f'{value:.2f}' if round(value, 2) == value else f'{value:.6g}'

    parts = []
    bound_prefix = ''
    if basis['measured'] is not None:
        labels = {'rms': '振动 RMS', 'overall_spl': '总体声压级', 'steady_state_average': '稳态平均响度',
                  'max_transient': '最大瞬态响度', 'specific_loudness_summed_exceedance': '特征响度超限总量'}
        labels.update(SOUND_QUALITY_ANALYSES.get(kind, {}).get('metrics', ()))
        measured = basis['measured']
        reading = format_analysis_measurement(measured, kind)
        parts.append((labels[basis['metric']], reading, unit))
    else:
        # The adjacent overall level or FFT peak is not the bounded quantity.
        bound_prefix = {'FBA': '频段', 'FFT': '频谱', 'SPL': '曲线'}.get(kind, '')
    for side, label in (('upper', '上限'), ('lower', '下限')):
        if side in basis['bounds']:
            low, high = basis['bounds'][side]
            value = number(low) if low == high else f'{number(low)}～{number(high)}'
            parts.append((bound_prefix + label, value, unit))
    return parts


def _measurement_text(label, value, unit):
    measurement = f'{value} {unit}'.rstrip()
    return tr('{label}：{value}').format(label=tr(label), value=measurement)


def update_rms_summary(content, keys, results, status):
    """Refresh interval measurements without rebuilding or resetting the WAV plot."""
    rows = []
    for key in keys:
        result = results.get(key)
        if result is None:
            continue
        for channel in result.channels:
            values = {('分析项', ''): analysis_item_name(key)}
            metrics = channel.metrics or {}
            start, end = metrics.get('analysis_start_time_sec'), metrics.get('analysis_end_time_sec')
            if isinstance(start, Real) and isinstance(end, Real):
                values['分析区间', 's'] = f'{start:g}–{end:g}'
            if channel.judgement_status == 'completed' and channel.judgement_basis:
                for label, value, unit in _threshold_values(
                        'VIBRATION_RMS', channel.judgement_basis, metrics.get('unit', 'm/s²')):
                    values[label, unit] = value
            elif channel.summary_cards:
                card = channel.summary_cards[0]
                values[card['label'], card['unit']] = format_analysis_measurement(card['value'], 'VIBRATION_RMS')
            if channel.diagnostic:
                values['提示', ''] = analysis_detail(channel.diagnostic)
            rows.append((channel, values))
    content.show_channel_summary(rows)
    if any(key not in results for key in keys):
        message = ' · '.join(tr(text) for text in status if text)
        if content.pending_rms is None:
            content.pending_rms = content.label('')
        content.pending_rms.setText(f'{tr("振动 RMS")} · {message}')
    elif content.pending_rms is not None:
        content.pending_rms.hide()
        content.pending_rms.deleteLater()
        content.pending_rms = None


class RecordAnalysisRenderer:
    def __init__(self):
        self.strategies = {'curve': CurveRenderer(), 'bands': BandRenderer(), 'heatmap': HeatmapRenderer()}

    def render(self, result, parameters, *, channel_index=None):
        content = RecordAnalysisContent(tuple(sorted(ch.wav_channel for ch in result.channels)))
        for channel in result.channels:
            for panel in channel.panels:
                content.display_units[id(panel)] = _display_unit(
                    result.analysis_type, channel.metrics or {}, panel.y_unit, parameters)
        selected = next((ch for ch in result.channels if ch.channel_index == channel_index), None)
        heatmap_channel = selected or next((ch for ch in result.channels
                                            if any(p.kind == 'heatmap' for p in ch.panels)), None)
        channel_rows = []
        for channel in result.channels:
            metrics = channel.metrics or {}
            if result.analysis_type == "AI" and channel.judgement_status == "completed":
                detail = prediction_detail(metrics, channel.channel_index)
                content.summary_labels.append(content.label(analysis_detail(detail)))
            fallback_unit = channel.panels[0].y_unit if channel.panels else ''
            unit = _display_unit(result.analysis_type, metrics, metrics.get('unit') or fallback_unit, parameters)
            values = []
            measurements = {
                'SPL': (('overall_spl', '总体声压级', unit),) if parameters.get('show_overall_spl') else (),
                'FFT': (('peak_value', '峰值', unit), ('peak_frequency_hz', '峰值频率', 'Hz')),
                'FBA': (('overall_weighted_db', '总体频段声级', unit),),
            }.get(result.analysis_type, ())
            bound_unit = _normalize_absolute_unit(metrics.get('limit_unit') or unit)
            basis = channel.judgement_basis if channel.judgement_status == 'completed' else None
            scalar = basis['metric'] if basis and basis['measured'] is not None else None
            bounds = () if basis else (
                ('overall_upper_limit', '上限', bound_unit), ('overall_lower_limit', '下限', bound_unit))
            for key, label, measurement_unit in (*measurements, *bounds):
                if key == scalar:
                    continue
                value = metrics.get(key)
                if isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value):
                    values.append((label, format_analysis_measurement(value, result.analysis_type), measurement_unit))
            if basis:
                values.extend(_threshold_values(result.analysis_type, basis, bound_unit))
            cards = []
            for card in channel.summary_cards:
                if scalar and card['unit'] == bound_unit and card['key'] in (scalar, f'{scalar}_{bound_unit}'):
                    continue
                cards.append((card['label'], format_analysis_measurement(card['value'], result.analysis_type), card['unit']))
            if len(result.channels) > 1:
                channel_rows.append((channel, {
                    (label, unit): value for label, value, unit in (*cards, *values)}))
            else:
                if values:
                    text = '  ·  '.join(_measurement_text(*value) for value in values)
                    content.summary_labels.append(content.label(text))
                for label, value, unit in cards:
                    content.card_labels.append(content.label(_measurement_text(label, value, unit)))
            if channel.diagnostic:
                content.diagnostics.append(content.label(analysis_detail(channel.diagnostic)))
        if channel_rows:
            content.show_channel_summary(channel_rows)
        grouped = {}
        for channel in result.channels:
            if selected is not None and channel is not selected:
                continue
            for panel in channel.panels:
                if panel.kind == 'heatmap' and channel is not heatmap_channel:
                    continue
                key = (panel.key, panel.kind, panel.x_unit, panel.y_unit, panel.value_unit)
                key += (content.display_units[id(panel)],)
                if panel.kind == 'bands':
                    main = next(series for series in panel.series if series['role'] == 'curve')
                    key += (panel.band_labels, tuple(main['x']))
                grouped.setdefault(key, []).append(panel)
        for panels in grouped.values():
            self.strategies[panels[0].kind].render(content, panels, parameters)
            if len(grouped) == 1 and panels[0].kind == 'curve':
                content.plots[0].setMaximumHeight(480)
                content.content_layout.addStretch(0)
        if len(content.plots) > 1:
            for widget in content.plots:
                widget.setMinimumHeight(360)
        if not grouped and not content.card_labels and not content.summary_labels and not content.diagnostics:
            content.diagnostics.append(content.label(analysis_detail(result.diagnostic or result.status or '结果不可用')))
        if not content.plots:
            content.content_layout.addStretch(1)
        return content
