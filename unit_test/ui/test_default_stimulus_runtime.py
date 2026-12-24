import os
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from base import stimulus_defaults
from base.data_struct.data_deal_struct import DataDealStruct
from ui.sequence import sequence_widget


class QueueRuntime:
    init_data_struct_stimulus_config = sequence_widget.SequenceWindow.init_data_struct_stimulus_config
    reset_work_pram = sequence_widget.SequenceWindow.reset_work_pram
    import_audio_and_analyze = sequence_widget.SequenceWindow.import_audio_and_analyze
    on_sequence_config_updated = sequence_widget.SequenceWindow.on_sequence_config_updated
    _prepare_import_stimulus = sequence_widget.SequenceWindow._prepare_import_stimulus
    _refresh_import_stimulus_analysis_reference = sequence_widget.SequenceWindow._refresh_import_stimulus_analysis_reference
    _has_runtime_samples = sequence_widget.SequenceWindow._has_runtime_samples
    _has_imported_recording_runtime_state = sequence_widget.SequenceWindow._has_imported_recording_runtime_state
    _has_import_stimulus_runtime_reference = sequence_widget.SequenceWindow._has_import_stimulus_runtime_reference

    def __init__(self, mode, directory):
        self.using_config_path = str(directory / "queue.json")
        self.detail = {
            "default_stimulus_source": {},
            "load_stimulus_signal_path": "original.wav",
            "stimulus_info": {
                "sample_rate": 48000, "stimulus_method": "chirp", "stimulus_type": "log",
                "start_freq": 100, "stop_freq": 4000, "total_time": 0.05, "repeat_times": 1,
                "use_custom_stimulus": False,
            },
        }
        self.sequence_config = [{"seq1": {"acq": {"mode": mode, "detail": self.detail}}}]
        self.analysis_config = {}
        self.count_board = None
        self.data_btn = SimpleNamespace(setEnabled=lambda enabled: None)
        self.mic = {"samplerate": 48000, "hostapi": 0, "index": 0}
        self.speaker = {"samplerate": 48000, "hostapi": 0, "index": 1}
        self.data_struct = SimpleNamespace(sample_rate=None, stimulus_data=None, stimulus_info=None)
        self.data_struct.clear_data = lambda: DataDealStruct.clear_data(self.data_struct)
        self.lineedit_type = SimpleNamespace(text=lambda: "model")
        self.lineedit_s_or_n = SimpleNamespace(text=lambda: "unit")
        self.lineedit_count = SimpleNamespace(text=lambda: "1")

    def _prepare_output_calibration(self, detail):
        return SimpleNamespace(error=None, amplitude=0.25)

    def _build_current_wav_calibration_metadata(self):
        return {}

    def noop(self, *args):
        pass

    _clear_plot_area = noop
    plot_waveform_to_workspace = noop
    update_using_file_combobox = noop
    init_fft_and_stft_flag = noop


@pytest.fixture
def output(tmp_path, monkeypatch):
    output = tmp_path / "stimulus"
    monkeypatch.setattr(stimulus_defaults, "DEFAULT_DIR", str(tmp_path) + os.sep)
    monkeypatch.setattr(stimulus_defaults.model_consts, "STORED_STIMULUS_PATH", str(output))
    monkeypatch.setattr(sequence_widget, "get_recorded_info", lambda *args: (str(tmp_path / "record.wav"), {}))
    monkeypatch.setattr(sequence_widget, "read_wav_calibration_metadata", lambda *args, **kwargs: {"test": True})
    monkeypatch.setattr(sequence_widget.MessageBox, "warning", lambda *args: pytest.fail(str(args[-1])))
    return output


def test_playback_rechecks_wav_and_only_writes_when_recording_starts(tmp_path, output):
    window = QueueRuntime("PLAY_AND_RECORD", tmp_path)
    original = tmp_path / "original.wav"
    samples = np.full(480, 0.25, dtype=np.float32)
    wavfile.write(original, 48000, samples)
    raw = deepcopy(window.detail)

    window.init_data_struct_stimulus_config()
    assert not output.exists()
    playback, _, rate = window.reset_work_pram("test")
    np.testing.assert_array_equal(playback["data"], samples)
    assert not output.exists()

    original.unlink()
    playback, _, rate = window.reset_work_pram("test")
    [generated] = output.rglob("*.wav")
    wav_rate, wav_samples = wavfile.read(generated)
    assert wav_rate == rate == 48000
    assert len(wav_samples) == 2400
    np.testing.assert_array_equal(wav_samples, playback["data"])
    assert window.detail == raw


def test_import_only_writes_default_at_recording_rate_and_defers_queue_edits(tmp_path, output, monkeypatch):
    window = QueueRuntime("IMPORT_STIMULUS_AUDIO", tmp_path)
    recording = tmp_path / "input.wav"
    wavfile.write(recording, 32000, np.zeros(1600, dtype=np.float32))
    monkeypatch.setattr(sequence_widget.QFileDialog, "getOpenFileName", lambda *args: (str(recording), ""))
    window.init_data_struct_stimulus_config()
    assert not output.exists()

    window.import_audio_and_analyze()
    [generated] = output.rglob("*.wav")
    rate, samples = wavfile.read(generated)
    assert rate == window.data_struct.sample_rate == 32000
    np.testing.assert_array_equal(samples, window.data_struct.stimulus_data)

    def reload_queue():
        window.detail["stimulus_info"]["stop_freq"] = 2500

    window.get_sequence_config_from_json = reload_queue
    window.on_sequence_config_updated()
    assert list(output.rglob("*.wav")) == [generated]
    assert window.data_struct.store_wave_data is not None
    assert window.data_struct.stimulus_data is None

    assert window._refresh_import_stimulus_analysis_reference(window.detail)
    assert len(list(output.rglob("*.wav"))) == 2


@pytest.mark.parametrize("change_stimulus", [False, True])
def test_saving_playback_queue_preserves_only_a_matching_recording(tmp_path, output, change_stimulus):
    window = QueueRuntime("PLAY_AND_RECORD", tmp_path)
    played, _, _ = window.reset_work_pram("test")
    completed_recording = played["data"].copy()
    window.data_struct.store_wave_data = completed_recording

    def reload_queue():
        if change_stimulus:
            window.detail["stimulus_info"]["stop_freq"] = 2500

    window.get_sequence_config_from_json = reload_queue
    window.on_sequence_config_updated()

    assert len(list(output.rglob("*.wav"))) == 1
    if change_stimulus:
        assert window.data_struct.store_wave_data is None
    else:
        assert window.data_struct.store_wave_data is completed_recording
        assert window.data_struct.stimulus_data is played["data"]
