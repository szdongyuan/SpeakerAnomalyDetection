import gc
import hashlib
import threading
import weakref

import numpy as np
import pytest
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QWidget

from base.audio_analysis_result_source import discover_recording_results, read_saved_selection
from base.saved_analysis_csv_reader import describe_saved_csv
from base.saved_analysis_models import SavedCurve, SavedSelectionResult
from base.saved_analysis_models import SavedMetric
from ui.archive_audio_analysis_dialog import ArchiveAudioAnalysisDialog
from ui.audio_analysis_result_loader import SavedCsvCache
from ui.plotting import renderers
from ui.saved_analysis_plot_view import SavedAnalysisPlotView
from unit_test.base.test_saved_analysis_csv_reader import current_artifacts, write
from unit_test.ui.test_archive_audio_analysis_dialog import close_view, save_image, table_text, wait_until
from unit_test.base.test_saved_analysis_plot_style import config_files, styled_setup


@pytest.mark.parametrize('kind,metric,key,unit,value,expected', [
    ('SPL', '总体声压级', 'overall_spl', 'dB(A)', 65.23456, '65.23'),
    ('LOUD', '稳态平均响度', 'steady_state_average', 'sone', 1.167649948, '1.17'),
    ('SHRP', '最大尖锐度', 's_max_acum', 'acum', 3.648566511, '3.65'),
    ('ROUGH', '平均粗糙度', 'r_mean_asper', 'asper', .123456, '0.12'),
    ('FLUC', '平均波动度', 'f_mean_vacil_hms', 'vacil', .0123456, '0.0123'),
])
def test_saved_details_and_station_measurement_precision_match(qt_app, kind, metric, key, unit, value, expected):
    from types import SimpleNamespace
    from ui.sequence.record_analysis_renderers import RecordAnalysisRenderer
    from ui.sequence.workbench_result_state import _metric_text

    saved = SavedMetric('CH1', '', '', metric, str(value), unit, 'OK')
    channel = SimpleNamespace(panels=(), metrics={'unit': unit}, channel_index=0, wav_channel=1,
                              judgement_status='not_enabled', judgement_basis=None,
                              summary_cards=({'key': key, 'label': metric, 'value': value, 'unit': unit},),
                              diagnostic='', status='完成')
    content = RecordAnalysisRenderer().render(SimpleNamespace(
        channels=(channel,), analysis_type=kind, diagnostic='', status='完成'), {})
    try:
        assert ArchiveAudioAnalysisDialog._display_scalar_value(saved) == expected
        assert content.card_labels[0].text() == f'{metric}：{expected} {unit}'
        assert _metric_text(value, {'analysis_type': kind}, unit) == f'{expected} {unit}'
        assert saved.value == str(value)
    finally:
        content.dispose()
        content.close()


@pytest.mark.parametrize('kind', ['SPL', 'FFT', 'FBA', 'LOUD', 'SHRP', 'ROUGH', 'FLUC'])
def test_native_view_uses_shared_renderers_and_saved_values(qt_app, tmp_path, monkeypatch, kind):
    wav, _ = current_artifacts(tmp_path, kind)
    item = discover_recording_results(wav).items[0]
    result = read_saved_selection(item, 'CH1')
    calls = []
    original = renderers.draw_curve
    def draw(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(renderers, 'draw_curve', draw)
    bars = []
    original_bars = renderers.draw_bars
    def draw_bars(*args, **kwargs):
        bars.append(kwargs)
        return original_bars(*args, **kwargs)
    monkeypatch.setattr(renderers, 'draw_bars', draw_bars)
    view = SavedAnalysisPlotView()
    view.resize(700, 400)
    view.show()
    try:
        view.set_result(result)
        qt_app.processEvents()
        assert len(view.plots) == 1 and view.result is result
        if kind == 'FBA':
            assert len(bars) == 1
            np.testing.assert_array_equal(bars[0]['height'], result.curves[0].y)
        else:
            assert calls and calls[0]['sampling']['method'] == 'preserve_min_max'
            np.testing.assert_array_equal(view.curves[0].full_y, result.curves[0].y)
        assert view.limit_items
        view.set_limits_visible(False)
        assert all(not i.isVisible() for i in view.limit_items)
        assert all(m.judgement == 'OK' for m in result.metrics)
        view.set_limits_visible(True)
        view.restore_view()
        assert all(i.isVisible() for i in view.limit_items)
    finally:
        view.dispose()
        view.close()
    assert view.result is None and not view.curves and not view._connections


def test_saved_fba_labels_fit_viewport_and_follow_zoom(qt_app):
    import pyqtgraph as pg
    from unit_test.ui.test_station_plot_cell import axis_draw_specs

    x = np.array([20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500,
                  630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000,
                  10000, 12500, 16000, 20000])
    y = np.linspace(-50, -10, len(x))
    curve = SavedCurve('CH1', '', '', 'FBA', x, y, '中心频率 (Hz)', 'Hz', '频段值', 'dB(A)')
    view = SavedAnalysisPlotView()
    try:
        view.set_result(SavedSelectionResult('test', 'CH1', (curve,)))
        view.show()
        plot, = view.plots
        axis = plot.getAxis('bottom')
        bar, = [item for item in plot.plotItem.items if isinstance(item, pg.BarGraphItem)]
        for width in (920, 500, 1440):
            view.resize(width, 360)
            qt_app.processEvents()
            _, ticks, labels = axis_draw_specs(axis)
            assert len(ticks) == len(x)
            assert labels[0][2] == '20' and labels[-1][2] == '20k'
            assert all(b[0].left() - a[0].right() >= 5 for a, b in zip(labels, labels[1:]))
        plot.setXRange(16.5, 20.5, padding=0)
        qt_app.processEvents()
        assert [label for _, _, label in axis_draw_specs(axis)[2]] == ['1k', '1.25k', '1.6k', '2k']
        plot.getViewBox().invertX(True)
        qt_app.processEvents()
        reversed_labels = sorted(axis_draw_specs(axis)[2], key=lambda spec: spec[0].left())
        assert [label for _, _, label in reversed_labels] == ['2k', '1.6k', '1.25k', '1k']
        view.restore_view()
        qt_app.processEvents()
        assert len(axis_draw_specs(axis)[1]) == len(x)
        np.testing.assert_array_equal(bar.opts['x'], np.arange(len(x)))
        np.testing.assert_array_equal(bar.opts['height'], y)
        assert curve.x[-1] == 20000
    finally:
        view.dispose()
        view.close()


def test_saved_fba_already_in_khz_keeps_its_unit(qt_app):
    curve = SavedCurve('CH1', '', '', 'FBA', np.array([1., 1.25, 20.]), np.ones(3),
                       '中心频率 (kHz)', 'kHz', '频段值', 'dB')
    view = SavedAnalysisPlotView()
    try:
        view.set_result(SavedSelectionResult('test', 'CH1', (curve,)))
        axis = view.plots[0].getAxis('bottom')
        assert axis.labels == ('1', '1.25', '20')
        assert axis.labelText == '中心频率 (kHz)'
    finally:
        view.dispose()
        view.close()


def test_large_curve_sampling_retains_spike_gap_and_restores_zoom(qt_app):
    x = np.linspace(0, 10, 200000)
    y = np.zeros_like(x)
    y[54321], y[60000:61000] = 90., np.nan
    curve = SavedCurve('CH1', '', '', 'SPL', x, y, '时间(s)', 's', '声压级', 'dB(A)')
    result = SavedSelectionResult('test', 'CH1', (curve,))
    view = SavedAnalysisPlotView()
    view.resize(640, 400)
    view.show()
    try:
        view.set_result(result)
        qt_app.processEvents()
        drawn = view.curves[0]
        assert len(drawn.xData) < len(x) / 10
        assert np.nanmax(drawn.yData) == 90
        assert np.isnan(drawn.yData).any()
        assert drawn.dataBounds(1)[1] == 90
        target = x[54321]
        view.plots[0].getViewBox().setXRange(target-.001, target+.001, padding=0)
        qt_app.processEvents()
        visible = (drawn.xData >= target-.001) & (drawn.xData <= target+.001)
        assert visible.sum() > 20
        assert len(drawn.full_x) == 200000
    finally:
        view.dispose()
        view.close()


def test_incompatible_limits_never_draw_on_other_units(qt_app):
    curve = SavedCurve('CH1', '', '', 'LOUD', np.array([0., 1.]), np.array([30., 40.]),
                       '时间(s)', 's', '响度', 'phon', upper=np.array([.8, .8]), limit_unit='sone')
    view = SavedAnalysisPlotView()
    try:
        view.set_result(SavedSelectionResult('test', 'CH1', (curve,)))
        assert len(view.curves) == 1 and not view.limit_items
    finally:
        view.dispose()


def test_csv_window_and_explicit_image_switch_preserve_source(qt_app, main_ui_font, tmp_path):
    wav, _ = current_artifacts(tmp_path)
    directory = wav.parent.parent.parent / 'images' / wav.stem
    directory.mkdir(parents=True)
    save_image(directory / '自定义_CH7_SPL_CH1.png', 'blue')
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    dialog.show()
    try:
        wait_until(lambda: dialog.loader._thread is None and dialog._selection is not None)
        assert dialog.stack.currentWidget() is dialog.plot_view
        assert not dialog.source_label.isVisible()
        assert dialog.source_combo.count() == 2
        assert dialog.source_combo.isVisible()
        assert dialog.source_combo.width() >= dialog.source_combo.fontMetrics().horizontalAdvance('历史图片') + 20
        assert '24.00' in table_text(dialog) and '总体值判定' in table_text(dialog)
        assert dialog.restore_button.isVisible() and not dialog.original_button.isVisible()
        selection = dialog._selection
        dialog.source_combo.setCurrentIndex(1)
        wait_until(lambda: dialog.loader._thread is None)
        assert dialog.stack.currentWidget() is dialog.image_view
        assert '摘要来自 CSV' in dialog.source_label.text()
        assert dialog.source_label.isVisible()
        dialog.source_combo.setCurrentIndex(0)
        assert dialog.stack.currentWidget() is dialog.plot_view
        assert not dialog.source_label.isVisible()
        assert dialog.plot_view.result is selection
        assert dialog.loader._thread is None
    finally:
        close_view(dialog)
    assert not dialog.loader.cache.entries


def test_cache_reuses_arrays_checks_files_and_evicts(tmp_path, monkeypatch):
    import ui.audio_analysis_result_loader as loading
    paths = [write(tmp_path / f'项目{i}_CH1_曲线.csv', ['时间(s)', '声压级dB(A)'], [[0, i], [1, i+1]]) for i in range(3)]
    descriptors = [describe_saved_csv(p)[0] for p in paths]
    actual = loading.read_saved_csv
    reads = []
    def counted(descriptor, **kwargs):
        reads.append(descriptor.path)
        return actual(descriptor, **kwargs)
    monkeypatch.setattr(loading, 'read_saved_csv', counted)
    cache = SavedCsvCache(max_bytes=64, max_entries=2)
    first = cache.read(descriptors[0], None)
    assert cache.read(descriptors[0], None) is first
    assert len(reads) == 1
    cache.read(descriptors[1], None)
    cache.read(descriptors[2], None)
    assert descriptors[0] not in cache.entries and cache.array_bytes <= 64
    write(paths[2], ['时间(s)', '声压级dB(A)'], [[0, 99], [1, 100]])
    assert cache.read(descriptors[2], None).curves[0].y[0] == 99
    paths[2].unlink()
    assert cache.read(descriptors[2], None).issues
    assert descriptors[2] not in cache.entries
    cache.clear()
    assert not cache.entries and cache.array_bytes == 0


def test_plot_dispose_releases_large_arrays(qt_app):
    x, y = np.arange(1000.), np.arange(1000.)
    ref = weakref.ref(y)
    view = SavedAnalysisPlotView()
    view.set_result(SavedSelectionResult('a', 'CH1', (
        SavedCurve('CH1', '', '', 'SPL', x, y, '时间(s)', 's', '声压级', 'dB(A)'),)))
    del x, y
    view.dispose()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    qt_app.processEvents()
    gc.collect()
    assert ref() is None


def test_parent_destroyed_after_loading_releases_data(qt_app, tmp_path):
    wav, _ = current_artifacts(tmp_path)
    parent = QWidget()
    dialog = ArchiveAudioAnalysisDialog(str(wav), parent)
    loader = dialog.loader
    dialog.show()
    wait_until(lambda: loader._thread is None and dialog._selection is not None)
    curve_ref = weakref.ref(dialog._selection.curves[0].y)
    released = []
    loader.released.connect(lambda: released.append(True))
    parent.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    wait_until(lambda: released)
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()
    assert not loader.cache.entries
    assert curve_ref() is None


def test_close_during_selected_csv_read_discards_result_and_clears_cache(qt_app, tmp_path, monkeypatch):
    import ui.audio_analysis_result_loader as loading
    wav, _ = current_artifacts(tmp_path)
    original = loading.read_saved_csv
    entered, release = threading.Event(), threading.Event()
    def delayed(descriptor, **kwargs):
        entered.set()
        assert release.wait(5)
        return original(descriptor, **kwargs)
    monkeypatch.setattr(loading, 'read_saved_csv', delayed)
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    loader = dialog.loader
    received, released = [], []
    loader.completed.connect(lambda seq, kind, result, error: received.append(kind))
    loader.released.connect(lambda: released.append(True))
    dialog.show()
    wait_until(entered.is_set)
    try:
        dialog.close()
        assert loader._thread.isRunning() and not released
    finally:
        release.set()
        wait_until(lambda: released)
    assert 'selection' not in received
    assert not loader.cache.entries


def test_latest_channel_wins_while_selected_csv_is_loading(qt_app, tmp_path, monkeypatch):
    import ui.audio_analysis_result_loader as loading
    wav, _ = current_artifacts(tmp_path, channel=0)
    current_artifacts(tmp_path, channel=1)
    current_artifacts(tmp_path, channel=2)
    original = loading.read_saved_csv
    entered, release = threading.Event(), threading.Event()
    def delayed(descriptor, **kwargs):
        if descriptor.channel_id == 'CH1':
            entered.set()
            assert release.wait(5)
        return original(descriptor, **kwargs)
    monkeypatch.setattr(loading, 'read_saved_csv', delayed)
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    dialog.show()
    delivered = []
    dialog.loader.completed.connect(lambda seq, kind, result, error:
                                    delivered.append(result.channel_id) if kind == 'selection' and result else None)
    try:
        wait_until(entered.is_set)
        dialog.channel_combo.setCurrentIndex(1)
        dialog.channel_combo.setCurrentIndex(2)
        assert not dialog.scalar_table.isVisible()
        release.set()
        wait_until(lambda: dialog.loader._thread is None and dialog._selection is not None)
        assert delivered == ['CH3']
        assert dialog.plot_view.result.channel_id == 'CH3'
        assert all(v.channel_id == 'CH3' for v in dialog.scalars)
    finally:
        release.set()
        close_view(dialog)


def test_warnings_are_cached_but_missing_files_are_not(tmp_path):
    path = write(tmp_path / '响度_CH1_曲线.csv', ['时间(s)', '响度phon', '上限sone'], [[0, 30, .5]])
    descriptor = describe_saved_csv(path)[0]
    cache = SavedCsvCache()
    result = cache.read(descriptor, None)
    assert result.issues and result.read_ok
    assert cache.read(descriptor, None) is result
    path.unlink()
    assert not cache.read(descriptor, None).read_ok
    assert not cache.entries


def test_viewer_never_starts_analysis_or_writes_saved_artifacts(qt_app, tmp_path, monkeypatch):
    from base.analysis.service import AnalysisService
    from base.db_manager import DataSave
    from base.recording_management import RecordingManager

    wav, _ = current_artifacts(tmp_path)
    wav.parent.mkdir(parents=True)
    wav.write_bytes(b'not audio: viewing saved results must not decode WAV')

    def forbidden(*args, **kwargs):
        pytest.fail('Saved-result viewing must not start analysis or mutate records')

    monkeypatch.setattr(AnalysisService, '__init__', forbidden)
    monkeypatch.setattr(AnalysisService, 'submit_batch', forbidden)
    monkeypatch.setattr(RecordingManager, 'update_audio_label', forbidden)
    monkeypatch.setattr(DataSave, 'connect', forbidden)
    for method in ('insert_data_into_db', 'update_table_data', 'delete_all',
                   'delete_with_condition', 'delete_by_fields'):
        monkeypatch.setattr(DataSave, method, forbidden)

    def snapshot():
        return {str(p.relative_to(tmp_path)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in tmp_path.rglob('*') if p.is_file()}

    before = snapshot()
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    dialog.show()
    try:
        wait_until(lambda: dialog.loader._thread is None and dialog._selection is not None)
        assert dialog.plot_view.result.curves
        dialog.limits_check.setChecked(False)
        dialog.plot_view.restore_view()
        assert snapshot() == before
    finally:
        close_view(dialog)
    assert snapshot() == before


def test_configured_styles_flow_through_loader_without_replacing_saved_limits(qt_app, config_files, monkeypatch):
    import ui.audio_analysis_result_loader as loading
    from base.saved_analysis_plot_style import apply_saved_plot_styles
    from base.workbench_audio_paths import saved_csv_directory
    from PyQt5.QtCore import Qt

    repo, wav, _ = styled_setup(config_files)
    data = saved_csv_directory(wav, wav.parents[2])
    for channel in (1, 3, 4):
        write(data / f'B_CH{channel}_曲线.csv',
              ['时间(s)', '声压级dB(A)', '上限dB(A)'], [[0, 20, 40], [1, 25, 40]])
    monkeypatch.setattr(loading, 'apply_saved_plot_styles',
                        lambda path, items, **kw: apply_saved_plot_styles(path, items, repository=repo, **kw))
    dialog = ArchiveAudioAnalysisDialog(str(wav))
    dialog.show()
    try:
        wait_until(lambda: dialog.loader._thread is None and dialog._selection is not None)
        assert not dialog.limits_check.isChecked()
        main, upper = dialog.plot_view.curves
        assert main.opts['pen'].color().name().upper() == '#123456'
        assert main.opts['pen'].style() == Qt.DashDotLine
        assert upper.opts['pen'].color().name().upper() == '#112233'
        assert not upper.isVisible()
        np.testing.assert_equal(upper.full_y, [40., 40.])
        assert dialog.plot_view.plots[0].getViewBox().viewRange()[1][1] < 40
        dialog.limits_check.setChecked(True)
        assert upper.isVisible()
        assert dialog.plot_view.plots[0].getViewBox().viewRange()[1][1] >= 40
        dialog.channel_combo.setCurrentIndex(1)
        wait_until(lambda: dialog.loader._thread is None)
        assert dialog.limits_check.isChecked()
        assert dialog.plot_view.curves[0].opts['pen'].style() == Qt.DotLine
        assert dialog.plot_view.curves[0].opts['pen'].color().name().upper() == '#ABCDEF'
        dialog.channel_combo.setCurrentIndex(2)
        wait_until(lambda: dialog.loader._thread is None)
        assert dialog.channel_combo.currentData() == 'CH4'
        assert dialog.plot_view.curves[0].opts['pen'].color().name().upper() == '#9A63C3'
        assert '未匹配此 WAV 通道' in dialog.limits_check.toolTip()
    finally:
        close_view(dialog)


def test_custom_band_color_matches_external_legend(qt_app, tmp_path):
    from base.analysis_curve_style import ChannelCurveStyle
    from base.saved_analysis_models import SavedPlotStyle

    wav, _ = current_artifacts(tmp_path, 'FBA')
    result = read_saved_selection(discover_recording_results(wav).items[0], 'CH1')
    style = SavedPlotStyle((('main_curve_color', '#FF0000'), ('upper_limit_color', '#123456'),
                            ('lower_limit_color', '#654321')),
                           ((1, ChannelCurveStyle('#0000FF', 'dotted')),), True, 'test')
    view = SavedAnalysisPlotView()
    try:
        view.set_result(result, style)
        legend, _ = view._legends[0]
        assert legend.entries[0][1].color().name().upper() == '#0000FF'
        assert view.limit_items[0].opts['pen'].color().name().upper() == '#654321'
    finally:
        view.dispose()
