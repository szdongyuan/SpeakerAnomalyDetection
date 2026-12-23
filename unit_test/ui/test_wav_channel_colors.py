"""A WAV channel keeps its default color across filtering and review views."""

from dataclasses import replace

import numpy as np
import pytest

from base.analysis_curve_style import ChannelCurveStyle, resolve_channel_styles
from base.saved_analysis_models import SavedCurve, SavedPlotStyle, SavedSelectionResult
from base.workbench_plot_config import parse_plot_templates
from ui.saved_analysis_plot_view import SavedAnalysisPlotView
from ui.sequence.record_analysis_renderers import render_waveform
from ui.sequence.record_analysis_results import RecordAnalysisChannelResult
from ui.sequence.record_waveform import RecordWaveform, m4_indices
from unit_test.ui.test_condition_plot_layout import configuration, grid, show
from unit_test.ui.test_shared_plot_pipeline import station_layout


COLORS = {1: '#33c44d', 2: '#2563eb', 3: '#e68a2e', 4: '#9a63c3'}


def test_analysis_colors_use_wav_numbers_before_filtering():
    for numbers in ((1, 2, 3, 4), (4, 2), (3,), (1, 3)):
        styles = resolve_channel_styles({}, numbers)
        assert {n: style.color.lower() for n, style in styles.items()} == {n: COLORS[n] for n in numbers}


def test_custom_band_color_is_shared_unless_a_channel_overrides_it():
    config = {'display': {'main_curve_color': '#127239', 'channel_curve_styles': {'3': {'color': '#AA1234'}}}}
    styles = resolve_channel_styles(config, (1, 3, 4), analysis_type='FBA')
    assert [styles[n].color for n in (1, 3, 4)] == ['#127239', '#AA1234', '#127239']


@pytest.mark.parametrize('palette,expected', [
    (None, '#993322'), ({}, COLORS[2]), ({2: '#123456'}, '#123456'),
])
def test_saved_waveform_with_rms_style_uses_global_color_only_for_waveform(qt_app, palette, expected):
    from PyQt5.QtCore import Qt

    view = SavedAnalysisPlotView(waveform_colors=palette)
    style = SavedPlotStyle((), ((2, ChannelCurveStyle('#993322', 'dotted')),), True, 'RMS')
    try:
        for kind, color in [('VIBRATION_WAVEFORM', expected), ('SPL', '#993322')]:
            curve = SavedCurve('CH2', '', '', kind, np.arange(2.), np.ones(2), '时间', 's', '', 'm/s²',
                               source_path='result.csv')
            view.set_result(SavedSelectionResult(kind, 'CH2', (curve,)), style)
            pen = view.curves[0].opts['pen']
            assert pen.color().name() == color
            assert pen.style() == Qt.DotLine
            assert view._legends[0][0].entries[0][1] == pen
    finally:
        view.dispose()
        view.close()


@pytest.mark.parametrize('vibration', [(1,), (2,), (3,), (4,), (2, 4)])
@pytest.mark.parametrize('custom', [False, True])
def test_four_channel_waveform_colors_across_views(configuration, grid, qt_app, vibration, custom):
    layout = station_layout()
    expected = COLORS.copy()
    if custom:
        layout['waveform_channel_colors'] = {'2': '#115577', '3': '#aacc11'}
        expected.update({2: '#115577', 3: '#aacc11'})
        layout['plot_templates']['spl']['plot_style']['channel_curve_styles'] = [
            {'wav_channel': 2, 'curve_color': '#000000', 'curve_line_width': 3}]
    layout['plot_templates']['spl'].update(analysis_type='VIBRATION_WAVEFORM', data_source='recording_waveform')
    context = configuration.analysis.context
    station = context.stations[0]
    channels = tuple(replace(station.channels[0], channel_name=f'CH{n}',
                             signal_type='acceleration' if n in vibration else 'sound_pressure') for n in COLORS)
    stations = (replace(station, channels=channels), *context.stations[1:])
    config = replace(configuration, analysis=replace(configuration.analysis, context=replace(context, stations=stations)),
                     ui=replace(configuration.ui, layout=parse_plot_templates(layout)))
    show(grid, config, qt_app)
    cell = grid._cells[0, 0]
    x = np.arange(100) / 100
    y = np.column_stack([x * n for n in COLORS])
    values = [(dict(wav_channel=n, name=f'CH{n}', x=x, y=y[:, n - 1]), 'm/s²', None) for n in vibration]
    grid.set_vibration_data(0, 0, next(iter(cell.conditions)), values)
    cell.open_detail()
    for view in (cell, cell._detail_dialog.cell):
        assert [p.color().name() for _, p in view.legend_bar.entries] == [expected[n] for n in vibration]
        assert [c.opts['pen'].color().name() for c in view.plot_widget.listDataItems()] == [
            expected[n] for n in vibration]
        if custom and 2 in vibration:
            assert view.legend_bar.entries[vibration.index(2)][1].widthF() == 3

    results = tuple(RecordAnalysisChannelResult(n - 1, n, f'CH{n}', '') for n in COLORS)
    units = tuple('m/s²' if n in vibration else 'Pa' for n in COLORS)
    waveform = RecordWaveform(100, x, y, tuple(m4_indices(col) for col in y.T), results, units)
    colors = config.ui.layout.waveform_channel_colors
    saved = SavedAnalysisPlotView(waveform_colors=colors)
    try:
        for n in COLORS:
            group = tuple(ch for ch in results if (ch.wav_channel in vibration) == (n in vibration))
            detail = render_waveform(waveform, group, n - 1, waveform_colors=colors)
            try:
                assert detail.curves[0].opts['pen'].color().name() == expected[n]
                assert detail.legends[0].entries[0][1].color().name() == expected[n]
            finally:
                detail.dispose()
                detail.close()
            kind = 'VIBRATION_WAVEFORM' if n in vibration else 'MICROPHONE_WAVEFORM'
            curve = SavedCurve(f'CH{n}', '', '', kind, x, y[:, n - 1], '时间', 's', '', units[n - 1],
                               source_path='station.wav')
            saved.set_result(SavedSelectionResult(kind, curve.channel_id, (curve,)))
            assert saved.curves[0].opts['pen'].color().name() == expected[n]
            assert saved._legends[0][0].entries[0][1].color().name() == expected[n]
    finally:
        saved.dispose()
        saved.close()
