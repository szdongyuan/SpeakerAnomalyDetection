"""Main/detail plots preserve the backend's physical time/frequency bins."""
import numpy as np
import pytest
from base.analysis_algorithm_adapters import _calculate_spec
from base.workbench_plot_config import parse_plot_templates
from ui.plotting.geometry import bin_edges, frequency_bin_geometry
from ui.sequence.condition_heatmap_cell import ConditionHeatmapCell
from ui.sequence.workbench_plot_display import (
    ConditionPlotDisplay, ConditionSegmentDisplay, WorkbenchPlotCellDisplay,
)
from unit_test.ui.test_plot_surface_consistency import close
from unit_test.ui.test_shared_plot_pipeline import station_layout


@pytest.mark.parametrize('bounds,expected', [
    (dict(bottom_limit=-60, top_limit=10), (-60, 10)),
    (dict(top_limit=10), (-80, 10)),
    (dict(bottom_limit=-60), (-60, 20)),
    (dict(bottom_limit=None, top_limit=20), (-80, 20)),
    (dict(bottom_limit=0, top_limit=None), (0, 20)),
    (dict(bottom_limit=None, top_limit=None), (-80, 20)),
    (dict(bottom_limit='', top_limit=0), (-80, 0)),
    (dict(bottom_limit=-60.5, top_limit=10.25), (-60.5, 10.25)),
    ({}, (-80, 20)),
])
def test_vibration_spec_history_display_and_fixed_levels(qt_app, bounds, expected):
    from base.record_analysis_request import RecordAnalysisItem
    from ui.sequence.record_analysis_renderers import RecordAnalysisRenderer
    from ui.sequence.record_analysis_results import build_record_analysis_results

    kind = 'VIBRATION_SPEC'
    params = dict(custom_limit=True, **bounds)
    item = RecordAnalysisItem('vib', kind, (1,), params)
    matrix = [[-120., -10.], [0., 6.]]
    payload = dict(kind='spectrogram', matrix_axes=['frequency', 'time'], time_s=[0., .1],
                   frequency_hz=[0., 100.], values_db=np.asarray(matrix, dtype=np.float32))
    instance = dict(config_key='vib', analysis_type=kind, channel_index=1,
                    execution_status='分析完成', judgement_status='not_enabled',
                    metrics=dict(unit='dB re 1 m/s² (peak)'), display_payload=payload)
    mapped = build_record_analysis_results((item,), dict(instance_results=[instance]))['vib']
    content = RecordAnalysisRenderer().render(mapped, params)
    try:
        assert content.colorbars[0].axis.labelText == 'dB re 1 m/s²'
        assert content.colorbars[0].levels() == expected
        assert not content.diagnostic_text()
        np.testing.assert_array_equal(content.images[0].values, matrix)
    finally:
        content.dispose()
        content.close()


def test_vibration_spec_reference_and_matrix_survive_enlargement(qt_app):
    main = make_main_cell('linear', 'VIBRATION_SPEC')
    values = np.array([[-70., -65., -60.], [-45., -35., -25.], [-50., -55., -55.]])
    try:
        main.set_condition_heatmap_data('c1', dict(
            time_s=np.array([0., .1, .2]), frequency_hz=np.array([0., 100., 200.]),
            values_db=values, wav_channel=1,
        ))
        main.open_detail()
        qt_app.processEvents()
        for cell in (main, main._detail_dialog.cell):
            assert cell._colorbar.axis.labelText == 'dB re 1 m/s²'
            assert '1 m/s²' in cell._colorbar.toolTip()
            np.testing.assert_array_equal(cell._images[0].values, values)
    finally:
        close(main)


def make_main_cell(scale, kind='Spec'):
    layout = station_layout()
    template = layout['plot_templates']['spl']
    template.update(analysis_type=kind, chart_type='heatmap',
                    channel_display={'show_all_analyzed_channels': False, 'display_wav_channels': [1]},
                    x_axis={'label': 'Time', 'scale': 'linear', 'auto_range': True},
                    y_axis={'label': 'Frequency', 'scale': scale, 'auto_range': True},
                    spectrogram={'color_range': {'mode': 'auto'}})
    settings = parse_plot_templates(layout).cells[0][0].display_settings
    segment = ConditionSegmentDisplay('c1', 'condition', duration_seconds=1.,
                                      channels=((1, 'CH1'),), x_unit='s', y_unit='Hz', analysis_type=kind)
    return ConditionHeatmapCell(WorkbenchPlotCellDisplay(
        title='Spec', condition_plot=ConditionPlotDisplay(settings, (segment,))))


@pytest.mark.parametrize('scale', ['linear', 'log'])
@pytest.mark.parametrize('factor', [1., 2.])
def test_main_and_detail_preserve_calibrated_matrix_and_bin_centres(qt_app, scale, factor):
    rate = 48000
    time = np.arange(rate) / rate
    signal = (.02 * np.sin(2 * np.pi * 3000 * time)).astype(np.float32)
    config = dict(n_fft=256, hop_length=64, window_func='hann', freq_scale_type=scale)
    result = _calculate_spec(signal, rate, config, factor, full_spectrogram=True)['plot']
    main = make_main_cell(scale)
    try:
        main.set_condition_heatmap_data('c1', dict(time_s=result['x'], frequency_hz=result['y'],
                                                   values_db=result['z'], wav_channel=1))
        first, expected_edges = frequency_bin_geometry(result['y'], logarithmic=scale == 'log')
        if scale == 'log':
            expected_edges = np.log10(expected_edges)
        main.open_detail()
        qt_app.processEvents()
        for view in (main, main._detail_dialog.cell):
            image = view._images[0]
            np.testing.assert_array_equal(image.values, result['z'][first:])
            np.testing.assert_allclose(image.y_edges, expected_edges)
            np.testing.assert_allclose(image.x_edges, view._map_x('c1', bin_edges(result['x'])))
            if scale == 'linear':
                row = int(np.flatnonzero(result['y'] == 3000.)[0])
                assert (image.y_edges[row] + image.y_edges[row + 1]) / 2 == pytest.approx(3000.)
        main.set_condition_state('c1', '', clear=True)
        assert not main._images and not main._detail_dialog.cell._images
    finally:
        close(main)
