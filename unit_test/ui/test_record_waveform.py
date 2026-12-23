"""Peak selection and real WAV review without a production analysis task."""

from dataclasses import replace
from threading import get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QDialog

from base.record_analysis_reference import RecordAnalysisReference
from base.record_analysis_request import RecordAnalysisItem
from base.workbench_recording_protocol import StationWavChannel
from ui.sequence.record_analysis_coordinator import RecordAnalysisCoordinator
from ui.sequence.record_analysis_dialog import RecordAnalysisDialog
from ui.sequence.record_analysis_presenter import RecordAnalysisPresenter
from ui.sequence.record_analysis_results import RecordAnalysisChannelResult, build_record_analysis_results
from ui.sequence.record_waveform import RecordWaveform, m4_indices, read_waveform
from unit_test.ui.test_record_analysis_coordinator import ports


@pytest.mark.parametrize('length', (1, 7, 8, 9, 12, 15, 16, 101, 48000))
def test_m4_keeps_original_peak_times_and_tail(length):
    y = np.random.default_rng(12).normal(size=length)
    expected = set()
    for start in range(0, length, 8):
        part = y[start:start + 8]
        expected.update((start, start + len(part) - 1, start + part.argmin(), start + part.argmax()))
    indices = m4_indices(y)
    assert expected.issubset(indices)
    assert np.all(np.diff(indices) > 0)
    whole, tail = divmod(length, 8)
    assert len(indices) == 4 * whole + tail
    np.testing.assert_array_equal(indices[4 * whole:], np.arange(8 * whole, length))


def test_m4_keeps_four_distinct_points_even_when_peaks_coincide_with_endpoints():
    blocks = np.array([
        np.zeros(8), np.arange(8), np.arange(8)[::-1],
        [0, 1, 2, 3, 4, 9, 6, 7], [0, 1, -1, 3, 4, 5, 6, 7],
        [5, 2, 3, 8, 1, 6, 4, 7],
    ])
    indices = m4_indices(blocks.ravel()).reshape(-1, 4)
    for i, block in enumerate(blocks):
        offsets = indices[i] - 8 * i
        assert np.all(np.diff(offsets) > 0)
        assert {0, 7, block.argmin(), block.argmax()}.issubset(offsets)


def create_view(record, parent):
    view = RecordAnalysisDialog(parent)
    return view, RecordAnalysisPresenter(view)


@pytest.fixture
def review(qt_app, tmp_path):
    path = tmp_path / 'audio' / 'NG' / 'pulse.wav'
    path.parent.mkdir(parents=True)
    channels = tuple(StationWavChannel(str(i), f'输入{i+1}', 'sound_pressure', 'device', i, i)
                     for i in range(2))
    reference = RecordAnalysisReference('id', 'station', 'condition', str(path), channels)
    record = SimpleNamespace(file_name=path.name, result='NG', analysis_reference=reference)
    ledger = Mock()
    coordinator = RecordAnalysisCoordinator(Mock(), lambda: (None, None), create_view, file_ownership=ledger)
    parent = QDialog()

    def open_view():
        view = coordinator.open_record(record, parent)
        assert view.navigation.item(0).text() == '麦克风时域波形'
        return view

    yield path, open_view, ledger
    coordinator.begin_shutdown()
    parent.close()


def wait_for(predicate):
    for _ in range(200):
        if predicate():
            return
        QTest.qWait(10)
    assert predicate()


def test_lazy_preview_without_queue_zoom_and_switch_channels(review, monkeypatch):
    path, open_view, ledger = review
    samples = np.random.default_rng(4).uniform(-.1, .1, (48000, 2)).astype('float32')
    samples[21:23, 0] = [.95, -.9]
    sf.write(path, samples, 48000, subtype='FLOAT')
    original = path.read_bytes()
    reads = []

    def observe(reference):
        reads.append(get_ident())
        return read_waveform(reference)

    monkeypatch.setattr('ui.sequence.record_waveform.read_waveform', observe)
    view = open_view()
    assert not reads and not ledger.try_acquire_mutation.called
    view.navigation.setCurrentRow(0)
    wait_for(lambda: ledger.release_mutation.called)
    assert len(reads) == 1 and reads[0] != get_ident()
    assert open_view() is view
    assert path.read_bytes() == original
    path.rename(path.with_name('moved.wav'))
    view.navigation.setCurrentRow(0)
    assert view.content is not None
    curve, _ = view.content.curves
    np.testing.assert_array_equal(curve.getData()[1], samples[m4_indices(samples[:, 0]), 0])
    assert not view.current_result.isVisible()
    view.content.plots[0].setXRange(0, 100 / 48000, padding=0)
    np.testing.assert_array_equal(curve.getData()[1][:100], samples[:100, 0])
    view.channel_selector.setCurrentIndex(2)
    only, = view.content.curves
    np.testing.assert_array_equal(only.full_y, samples[:, 1])
    ledger.try_acquire_mutation.assert_called_once()
    ledger.release_mutation.assert_called_once_with(ledger.try_acquire_mutation.return_value)
    assert len(reads) == 1


def test_bad_wav_releases_file_and_can_retry_without_changing_selection(review):
    path, open_view, ledger = review
    path.write_bytes(b'invalid')
    view = open_view()
    view.navigation.setCurrentRow(0)
    wait_for(lambda: ledger.release_mutation.called)
    assert '无法显示波形' in view.status.text()
    assert view.content is None and not view.current_result.isVisible()
    assert view.retry_button.isVisible()
    sf.write(path, np.zeros((100, 2)), 48000)
    view.retry_button.click()
    wait_for(lambda: view.content is not None)
    assert view.retry_button.isHidden() and ledger.release_mutation.call_count == 2


def test_select_while_loading_does_not_start_another_read(review, monkeypatch):
    path, open_view, ledger = review
    sf.write(path, np.zeros((100, 2)), 48000)
    pending = []
    monkeypatch.setattr('ui.sequence.record_waveform.WaveformReader.start',
                        lambda self, ref, done: pending.append((ref, done)))
    view = open_view()
    assert not pending
    view.navigation.setCurrentRow(0)
    view.navigation.setCurrentRow(-1)
    view.navigation.setCurrentRow(0)
    assert len(pending) == 1
    assert view.status.text() == '正在读取波形…'
    (ref, done), = pending
    done(read_waveform(ref), '')
    assert view.content is not None
    ledger.release_mutation.assert_called_once()


def test_waveform_retry_stays_on_waveform_when_both_reads_were_blocked(qt_app, ports, tmp_path):
    path = tmp_path / 'audio' / 'NG' / 'same.wav'
    path.parent.mkdir(parents=True)
    sf.write(path, np.zeros((100, 2)), 48000)
    reference = replace(ports.record.analysis_reference, wav_path=str(path))
    ledger = Mock()
    ledger.try_acquire_mutation.return_value = None
    coordinator = RecordAnalysisCoordinator(ports.service, lambda: tuple(ports.current), create_view,
                                            file_ownership=ledger)
    parent = QDialog()
    view = coordinator.open_record(replace(ports.record, analysis_reference=reference), parent)
    try:
        assert view.retry_button.isVisible()
        view.navigation.setCurrentRow(2)
        assert view.status.text() == '无法显示波形' and view.retry_button.isVisible()
        ledger.try_acquire_mutation.return_value = object()
        view.retry_button.click()
        wait_for(lambda: view.content is not None)
        assert view.navigation.currentRow() == 2 and view.retry_button.isHidden()
        assert not ports.service.payloads
        view.navigation.setCurrentRow(0)
        assert view.retry_button.isVisible()
        view.navigation.setCurrentRow(2)
        assert view.content.curves and view.retry_button.isHidden()
        ledger.release_mutation.assert_called_once()
    finally:
        coordinator.begin_shutdown()
        parent.close()


def test_split_waveforms_share_one_read_and_update_rms_without_redrawing(qt_app):
    view = RecordAnalysisDialog()
    presenter = RecordAnalysisPresenter(view, waveform_colors={2: '#114499', 3: '#ff8800'})
    load = Mock()
    signals = ('sound_pressure', 'acceleration', 'sound_pressure')
    channels = tuple(StationWavChannel(str(i), f'CH{i+1}', kind, 'device', i, i)
                     for i, kind in enumerate(signals))
    items = tuple(RecordAnalysisItem(key, 'VIBRATION_RMS', (1,), {}) for key in ('窗口', '全段'))
    samples = np.random.default_rng(4).normal(size=(100, 3))
    waveform = RecordWaveform(100, np.arange(100) / 100, samples,
                              tuple(m4_indices(col) for col in samples.T),
                              tuple(RecordAnalysisChannelResult(i, i + 1, ch.channel_name, '')
                                    for i, ch in enumerate(channels)), ('Pa', 'm/s²', 'Pa'))
    try:
        presenter.enable_waveform(load, channels)
        presenter.set_items(items)
        presenter.show_status('分析中')
        assert view.status.text() == '请选择波形'
        assert [view.navigation.item(i).text() for i in range(view.navigation.count())] == [
            '麦克风时域波形', '振动时域波形']
        load.assert_not_called()
        view.navigation.setCurrentRow(0)
        view.navigation.setCurrentRow(1)
        load.assert_called_once()
        presenter.show_waveform(waveform, '')
        plot, = view.content.plots
        assert plot.record_y_unit == 'm/s²'
        assert view.content.curves[0].opts['pen'].color().name() == '#114499'
        np.testing.assert_array_equal(view.content.curves[0].full_y, samples[:, 1])
        for i, item in enumerate(items):
            rms = 2.5 + i
            instance = dict(config_key=item.config_key, analysis_type=item.analysis_type, channel_index=1,
                            execution_status='分析完成', judgement_status='completed', judgement='NG',
                            metrics=dict(rms=rms, unit='m/s²', analysis_start_time_sec=0, analysis_end_time_sec=1),
                            judgement_basis=dict(metric='rms', measured=rms, bounds={'upper': (2, 2)}),
                            display_payload=dict(kind='curve', x=[0, 1], y=[rms, rms], x_unit='s', y_unit='m/s²'))
            presenter.show_result(build_record_analysis_results((item,), {'instance_results': [instance]}))
            assert view.content.plots == [plot]
        assert view.content.pending_rms is None
        text = ' '.join(label.text() for label in view.content.summary_labels)
        for value in ('窗口', '全段', 'CH2', '2.5', '3.5', '上限', '2.00', 'NG', '0–1'):
            assert value in text
        view.navigation.setCurrentRow(0)
        assert not view.content.summary_labels and view.content.plots[0].record_y_unit == 'Pa'
        assert view.content.channel_numbers == (1, 3)
        view.channel_selector.setCurrentIndex(2)
        curve, = view.content.curves
        assert curve.opts['pen'].color().name() == '#ff8800'
        np.testing.assert_array_equal(curve.full_y, samples[:, 2])
        view.navigation.setCurrentRow(1)
        assert view.content.summary_labels and len(view.content.curves) == 1
        load.assert_called_once()
    finally:
        view.close()


def test_vibration_only_summary_arrives_before_first_waveform_click(qt_app):
    view, presenter = create_view(None, None)
    load = Mock()
    try:
        presenter.enable_waveform(load, (StationWavChannel('acc', 'CH1', 'acceleration', 'd', 0, 0),))
        presenter.set_items(())
        assert view.status.text() == '请选择波形'
        item = RecordAnalysisItem('窗口', 'VIBRATION_RMS', (0,), {})
        presenter.set_items((item,))
        presenter.show_status('分析中')
        instance = dict(config_key='窗口', analysis_type='VIBRATION_RMS', channel_index=0,
                        execution_status='分析完成', judgement_status='not_enabled', judgement=None,
                        metrics=dict(rms=0.125, unit='m/s²'),
                        display_payload=dict(kind='curve', x=[0, 1], y=[0.125, 0.125], x_unit='s', y_unit='m/s²'))
        presenter.show_result(build_record_analysis_results((item,), {'instance_results': [instance]}))
        assert view.status.text() == '请选择波形' and view.content.pending_rms is None
        assert '0.125' in {label.text() for label in view.content.summary_labels}
        load.assert_not_called()
        view.navigation.setCurrentRow(0)
        load.assert_called_once()
        presenter.show_waveform(None, '文件不可用')
        assert '0.125' in {label.text() for label in view.content.summary_labels}
        assert not view.content.plots and not view.retry_button.isHidden()
    finally:
        view.close()
