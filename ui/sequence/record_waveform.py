"""Read a saved WAV once and retain sample positions for 2:1 M4 display."""

from dataclasses import dataclass

import numpy as np
import soundfile as sf
from PyQt5.QtCore import QObject, Qt, QThreadPool, pyqtSignal

from base.recorded_waveform import read_waveform_samples, waveform_columns
from ui.sequence.record_analysis_results import RecordAnalysisChannelResult


def m4_indices(samples):
    """Keep four original points per full block of eight and all trailing samples."""
    whole, tail = divmod(len(samples), 8)
    blocks = samples[:whole * 8].reshape(whole, 8)
    low = blocks.argmin(axis=1)
    high = blocks.argmax(axis=1)

    # Endpoints are already included. Fill a duplicate in the opposite half
    # from the other interior point, including when both extrema are endpoints.
    low = np.where((low == 0) | (low == 7), np.where(high < 4, 5, 2), low)
    high = np.where((high == 0) | (high == 7), np.where(low < 4, 5, 2), high)

    indices = np.empty(whole * 4 + tail, dtype=np.intp)
    groups = indices[:whole * 4].reshape(whole, 4)
    starts = np.arange(whole) * 8
    groups[:, 0] = starts
    groups[:, 1] = starts + np.minimum(low, high)
    groups[:, 2] = starts + np.maximum(low, high)
    groups[:, 3] = starts + 7
    indices[whole * 4:] = np.arange(whole * 8, len(samples))
    return indices


@dataclass(frozen=True)
class RecordWaveform:
    sample_rate: int
    times: np.ndarray
    samples: np.ndarray
    indices: tuple
    channels: tuple
    units: tuple = ()


def read_waveform(reference):
    columns = waveform_columns(reference.wav_path, reference.channels)
    samples, rate = read_waveform_samples(reference.wav_path, columns)
    channels = tuple(RecordAnalysisChannelResult(i, i + 1, ch.channel_name, '')
                     for i, ch in enumerate(reference.channels))
    return RecordWaveform(rate, np.arange(len(samples)) / rate, samples,
                          tuple(m4_indices(column) for column in samples.T), channels,
                          tuple(column.unit for column in columns))


class WaveformReader(QObject):
    finished = pyqtSignal(object, str)

    def start(self, reference, callback):
        self.finished.connect(callback, Qt.QueuedConnection)

        def read():
            try:
                waveform = read_waveform(reference)
            except (OSError, sf.SoundFileError, ValueError, MemoryError) as error:
                self.finished.emit(None, str(error) or '录音过大，内存不足')
            else:
                self.finished.emit(waveform, '')

        QThreadPool.globalInstance().start(read)
