"""A standalone saved-result canvas using shared plotting primitives."""

from html import escape

import numpy as np
import pyqtgraph as pg
from PyQt5.QtCore import QObject, Qt, pyqtSlot
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from ui.i18n import tr
from ui.i18n.saved_analysis import saved_segment
from base.analysis_curve_style import resolve_curve_colors, wav_channel_color
from base.analysis_display_format import format_analysis_measurement
from consts.ui_style_const import MAIN_UI_SMALL_FONT_FAMILY_NAME
from ui.plotting import renderers
from ui.sequence.frequency_band_axis import FrequencyBandAxis
from ui.sequence.station_plot_legend import StationPlotLegend
from ui.sequence.toolbar_eliding_widgets import ElidingLabel


def _profile_summary(curve, metrics):
    if curve.analysis_type != "LOUD" or curve.x_unit != "Bark":
        return ""
    saved = [m for m in metrics if m.channel_id == curve.channel_id
             and m.segment_label == curve.segment_label and m.loudness_profile is not None]
    if not saved:
        return ""
    profile = saved[0].loudness_profile
    parts = [tr(profile.mode) if profile.mode else tr("曲线口径未记录")]
    total = next((m for m in saved if m.metric == "特征响度超限总量"), None)
    if profile.reference_curve:
        parts.append(tr("参考曲线 {name}").format(name=profile.reference_curve))
    elif profile.fixed_limit:
        parts.append(tr("固定限值 {value} sone/Bark").format(value=profile.fixed_limit))
    elif total is not None or (curve.upper is not None and np.isfinite(curve.upper).any()):
        parts.append(tr("参考限值未记录"))
    else:
        parts.append(tr("超限计算未启用"))
        return "  |  ".join(parts)
    if total is None or total.value == "数值不可用":
        parts.append(tr("超限总量未记录"))
    else:
        value = format_analysis_measurement(float(total.value), "LOUD")
        parts.append(tr("超限总量 {value} cSones").format(value=value))
    return "  |  ".join(parts)


class _PlotDataRelease(QObject):
    """Release Python arrays before Qt destroys the graph children."""

    def __init__(self, curves, parent):
        super().__init__(parent)
        self.curves = curves

    @pyqtSlot()
    def release(self):
        for curve in self.curves:
            curve.full_x = curve.full_y = np.array([], dtype=float)


class SavedAnalysisPlotView(QScrollArea):
    """Own graph objects and viewport subscriptions, never files or verdict logic."""

    def __init__(self, parent=None, *, waveform_colors=None):
        super().__init__(parent)
        self._waveform_colors = waveform_colors
        self.setWidgetResizable(True)
        self.setFrameShape(self.NoFrame)
        self.plots = []
        self.curves = []
        self.limit_items = []
        self._connections = []
        self._legends = []
        self._result_data = {}
        self.result = None
        self.limits_visible = True
        self._body = QWidget()
        self._layout = QVBoxLayout(self._body)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._header = QWidget(self._body)
        self._header_layout = QHBoxLayout(self._header)
        self._header_layout.setContentsMargins(0, 0, 10, 0)
        self._header_layout.setSpacing(12)
        self.limits_check = QCheckBox(tr('显示限值'), self._header)
        self.limits_check.setStyleSheet(
            'QCheckBox { font-size: 12px; color: #64748b; spacing: 6px; }'
            'QCheckBox:disabled { color: #a0a0a0; }'
        )
        self.limits_check.setFixedHeight(24)
        self.limits_check.setChecked(True)
        self.limits_check.toggled.connect(self._toggle_limits)
        self._header_layout.addWidget(self.limits_check)
        self._layout.addWidget(self._header)
        self.setWidget(self._body)
        # Parent destruction skips closeEvent. Bind plain containers, not callbacks
        # that dereference this widget while its Python/Qt wrapper is being freed.
        self._data_release = _PlotDataRelease(self.curves, self)
        self.destroyed.connect(self._data_release.release)
        for container in (self._connections, self._legends, self.curves,
                          self.limit_items, self.plots, self._result_data):
            self.destroyed.connect(container.clear)

    @property
    def result(self):
        return self._result_data.get('result')

    @result.setter
    def result(self, value):
        self._result_data['result'] = value

    def _plot_heading(self, legend, summary):
        if not summary:
            return legend
        heading = QWidget(self._body)
        row = QHBoxLayout(heading)
        row.setContentsMargins(8, 0, 0, 0)
        label = ElidingLabel(heading)
        label.setObjectName("loudnessProfileSummary")
        label.setTextFormat(Qt.PlainText)
        label.setStyleSheet("color: #314965; font-size: 14px;")
        label.setText(summary)
        row.addWidget(label)
        legend.setMinimumWidth(56)
        row.addWidget(legend, 1)
        return heading

    def set_result(self, result, style=None):
        self.clear_result()
        self.result = result
        styles = dict(style.channel_styles) if style is not None else {}
        for curve in result.curves:
            waveform = curve.analysis_type in ("MICROPHONE_WAVEFORM", "VIBRATION_WAVEFORM")
            number = int(curve.channel_id[2:]) if curve.channel_id else None
            channel_style = styles.get(number)
            colors = dict(style.colors) if channel_style is not None else resolve_curve_colors({})
            if number and channel_style is None:
                colors['main_curve_color'] = wav_channel_color(number, self._waveform_colors if waveform else None)
            elif waveform and self._waveform_colors is not None and channel_style is not None:
                # A legacy vibration CSV may inherit the RMS item's pen.
                channel_style = channel_style._replace(color=wav_channel_color(number, self._waveform_colors))
            if curve.segment_label:
                title = QLabel(saved_segment(curve.segment_label))
                title.setTextFormat(Qt.PlainText)
                self._layout.addWidget(title)
            axes = {}
            if curve.analysis_type == 'FBA':
                labels = [f'{v / 1000:g}k' if curve.x_unit == 'Hz' and v >= 1000 else f'{v:g}'
                          for v in curve.x]
                axes['bottom'] = FrequencyBandAxis(labels)
            widget = pg.PlotWidget(background='w', axisItems=axes)
            widget.setMinimumHeight(200 if len(result.curves) > 1 else 120)
            plot = widget.getPlotItem()
            font = QFont(MAIN_UI_SMALL_FONT_FAMILY_NAME)
            font.setPixelSize(14)
            for side in ('left', 'bottom'):
                plot.getAxis(side).setTickFont(font)
                if waveform:
                    plot.getAxis(side).enableAutoSIPrefix(False)
            plot.showGrid(x=True, y=True, alpha=.15)
            plot.setLabel('bottom', escape(tr(curve.x_label)))
            unit = tr("数字幅值") if waveform and curve.y_unit == "FS" else curve.y_unit
            plot.setLabel('left', escape(unit or tr('单位未记录')))
            legend = StationPlotLegend(self._body)
            legend.align_right = True
            heading = self._plot_heading(legend, _profile_summary(curve, result.metrics))
            if not self._legends:
                self._header_layout.insertWidget(0, heading, 1)
            else:
                self._layout.addWidget(heading)
            self._layout.addWidget(widget, 1)
            self.plots.append(widget)
            entries, sampled = [], []
            if curve.analysis_type == 'FBA':
                x = np.arange(len(curve.x), dtype=float)
                finite = np.isfinite(curve.y)
                bars = renderers.draw_bars(plot, x=x[finite], height=curve.y[finite], width=.7,
                                           brush=channel_style.color if channel_style else colors['main_curve_color'], pen=None)
                entries.append((bars, tr('频段值'), False))
                for i in np.flatnonzero(~finite):
                    renderers.draw_text(plot, tr('缺失'), (float(i), 0), anchor=(.5, 1), color='#596b82')
            else:
                x = curve.x
                item = self._draw_curve(plot, x, curve.y, colors, 'curve', curve.analysis_type, channel_style)
                sampled.append(item)
                if waveform and curve.channel_id and curve.source_path.lower().endswith(".wav"):
                    item.setPen(pg.mkPen(item.opts['pen'].color(), width=1))
                entries.append((item, curve.channel_id if waveform else tr('分析曲线'), False))
            if curve.y_unit and curve.y_unit == curve.limit_unit:
                for role, values in (('lower', curve.lower), ('upper', curve.upper)):
                    if values is not None and np.isfinite(values).any():
                        item = self._draw_curve(plot, x, values, colors, role, curve.analysis_type)
                        sampled.append(item)
                        self.limit_items.append(item)
                        label = tr('下限') if role == 'lower' else tr('上限')
                        entries.append((item, tr("参考限值") if curve.x_unit == "Bark" else label, True))
            if curve.contributions_csones is not None:
                highlight = renderers.draw_exceedance(plot, x, curve.y, curve.contributions_csones > 0,
                                                      marker_size=3)
                if highlight is not None:
                    entries.append((highlight, tr("超限部分"), False))
            self._scalar_limits(plot, curve, result.metrics, colors, entries)
            self._legends.append((legend, entries))
            self.curves.extend(sampled)

            def refresh(*_, view_widget=widget, owned=tuple(sampled)):
                view = view_widget.getViewBox()
                bounds = view.viewRange()[0]
                if bounds[1] > bounds[0]:
                    for item in owned:
                        item.refresh_display(bounds, max(1, view.width()))

            for signal in (widget.getViewBox().sigXRangeChanged, widget.getViewBox().sigResized):
                signal.connect(refresh)
                self._connections.append((signal, refresh))
            refresh()
        self.set_limits_visible(self.limits_visible)
        self.restore_view()

    @staticmethod
    def _draw_curve(plot, x, y, colors, role, kind, channel_style=None):
        return renderers.draw_curve(plot, x, y,
                                    sampling={'method': 'preserve_min_max', 'pixel_bucket_width': 1},
                                    pen=renderers.analysis_curve_pen(role, colors, kind, channel_style=channel_style))

    def _scalar_limits(self, plot, curve, metrics, colors, entries):
        # A saved overall SPL verdict never turns instantaneous samples into NG.
        if curve.analysis_type != 'SPL':
            return
        for metric in metrics:
            if (metric.metric != '总体声压级' or metric.segment_label != curve.segment_label
                    or not metric.limit_unit or metric.limit_unit != curve.y_unit):
                continue
            low, high = float(curve.x[0]), float(curve.x[-1])
            if low == high:
                low, high = low - .5, high + .5
            items = renderers.draw_scalar_limits(plot, [low, high], metric.upper, metric.lower, colors=colors)
            self.limit_items.extend(items)
            labels = []
            if metric.upper is not None:
                labels.append(tr('总体上限（参考）'))
            if metric.lower is not None:
                labels.append(tr('总体下限（参考）'))
            entries.extend((item, label, True) for item, label in zip(items, labels))

    def _toggle_limits(self, visible):
        self.set_limits_visible(visible)
        # Newly shown limits can lie outside the range fitted to the curve alone.
        self.restore_view()

    def set_limits_visible(self, visible):
        self.limits_visible = bool(visible)
        for item in self.limit_items:
            item.setVisible(self.limits_visible)
        for legend, entries in self._legends:
            legend.set_entries([
                (label, item.opts.get('pen') or pg.mkPen(pg.mkBrush(item.opts['brush']).color(), width=2))
                for item, label, is_limit in entries if not is_limit or self.limits_visible
            ])

    def restore_view(self):
        for widget in self.plots:
            widget.getViewBox().autoRange()

    def clear_result(self):
        for signal, callback in self._connections:
            signal.disconnect(callback)
        for legend, _ in self._legends:
            legend.set_entries([])
        if self._legends:
            heading = self._header_layout.takeAt(0).widget()
            heading.hide()
            heading.deleteLater()
        for curve in self.curves:
            curve.full_x = curve.full_y = np.array([], dtype=float)
            curve.clear()
        for widget in self.plots:
            widget.clear()
        # The header and its checkbox survive selection changes.
        while self._layout.count() > 1:
            item = self._layout.takeAt(1)
            item.widget().hide()
            item.widget().deleteLater()
        self._release_references()

    def _release_references(self):
        self._connections.clear()
        self._legends.clear()
        self.curves.clear()
        self.limit_items.clear()
        self.plots.clear()
        self.result = None

    def dispose(self):
        self.clear_result()
