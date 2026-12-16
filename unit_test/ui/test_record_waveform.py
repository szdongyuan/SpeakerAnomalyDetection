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
from base.workbench_recording_protocol import StationWavChannel
from ui.sequence.record_analysis_coordinator import RecordAnalysisCoordinator
from ui.sequence.record_analysis_dialog import RecordAnalysisDialog
from ui.sequence.record_analysis_presenter import RecordAnalysisPresenter
from ui.sequence.record_waveform import m4_indices, read_waveform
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
        assert view.navigation.item(0).text() == '时域波形'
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


def test_preload_without_queue_zoom_and_switch_channels(review, monkeypatch):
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
    wait_for(lambda: ledger.release_mutation.called)
    view.navigation.setCurrentRow(0)
    assert '无法显示波形' in view.status.text()
    assert view.content is None and not view.current_result.isVisible()
    assert view.retry_button.isVisible()
    sf.write(path, np.zeros((100, 2)), 48000)
    view.retry_button.click()
    wait_for(lambda: view.content is not None)
    assert view.retry_button.isHidden() and ledger.release_mutation.call_count == 2


def test_select_while_preloading_does_not_start_another_read(review, monkeypatch):
    path, open_view, ledger = review
    sf.write(path, np.zeros((100, 2)), 48000)
    pending = []
    monkeypatch.setattr('ui.sequence.record_waveform.WaveformReader.start',
                        lambda self, ref, done: pending.append((ref, done)))
    view = open_view()
    assert len(pending) == 1
    view.navigation.setCurrentRow(0)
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
