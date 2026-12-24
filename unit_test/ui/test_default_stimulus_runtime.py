import os
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.io import wavfile

from base import stimulus_defaults, stimulus_resolver
from base.data_struct.data_deal_struct import DataDealStruct
from consts import model_consts
from ui.sequence import sequence_widget


class QueueRuntime:
    init_data_struct_stimulus_config = sequence_widget.SequenceWindow.init_data_struct_stimulus_config
    start_this_play = sequence_widget.SequenceWindow.start_this_play
    checked_work_status_message = sequence_widget.SequenceWindow.checked_work_status_message
    judge_play_and_record = sequence_widget.SequenceWindow.judge_play_and_record
    on_using_file_combobox_changed = sequence_widget.SequenceWindow.on_using_file_combobox_changed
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
        self.stimulus_cache = stimulus_resolver.QueueStimulusCache()
        self.count_board = None
        self.tcp_flag = False
        self.clicked_player_flag = False
        self.analysis_window = []
        self._analysis_result_summary_window = None
        self.player_status_flag = False
        self.last_play_count = 1
        self.default_logger = Mock()
        self._ensure_pending_recorded_count = lambda: 2
        self._validate_sn_regex_before_start = lambda **kwargs: True
        self._should_use_streaming_recording = lambda: False
        self.replayer_btn = Mock()
        self._start_blocking_recording = Mock()
        self._start_streaming_recording = Mock()
        self.data_btn = Mock()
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

    _set_sn_input_recording_read_only = noop
    _cleanup_streaming_resources = noop
    _clear_pending_recorded_count = noop
    _begin_recording_output_attempt = noop
    update_player_btn_is_playing = noop
    update_player_btn_is_paused = noop
    refresh_channel_windows = noop
    _clear_plot_area = noop
    plot_waveform_to_workspace = noop
    update_using_file_combobox = noop
    init_fft_and_stft_flag = noop


@pytest.fixture
def output(tmp_path, monkeypatch):
    output = tmp_path / "stimulus"
    monkeypatch.setattr(stimulus_defaults, "DEFAULT_DIR", str(tmp_path) + os.sep)
    monkeypatch.setattr(stimulus_resolver, "DEFAULT_DIR", str(tmp_path) + os.sep)
    monkeypatch.setattr(model_consts, "STORED_STIMULUS_PATH", str(output))
    monkeypatch.setattr(sequence_widget, "get_recorded_info", lambda *args: (str(tmp_path / "record.wav"), {}))
    monkeypatch.setattr(sequence_widget, "read_wav_calibration_metadata", lambda *args, **kwargs: {"test": True})
    monkeypatch.setattr(sequence_widget.MessageBox, "warning", lambda *args: pytest.fail(str(args[-1])))
    return output


def test_playback_uses_manual_wav_then_generates_in_memory_when_source_is_removed(tmp_path, output):
    window = QueueRuntime("PLAY_AND_RECORD", tmp_path)
    original = tmp_path / "original.wav"
    samples = np.full(480, 0.25, dtype=np.float32)
    wavfile.write(original, 48000, samples)
    raw = deepcopy(window.detail)

    window.init_data_struct_stimulus_config()
    playback, _, rate = window.reset_work_pram("test")
    np.testing.assert_array_equal(playback["data"], samples)
    assert not output.exists()
    assert window.detail == raw

    del window.detail["load_stimulus_signal_path"]
    raw = deepcopy(window.detail)
    playback, _, rate = window.reset_work_pram("test")
    assert rate == 48000
    expected, _ = stimulus_resolver.StimulusSignal.generate_chirps(**window.detail["stimulus_info"])
    np.testing.assert_array_equal(playback["data"], expected.astype(np.float32))
    assert not output.exists()
    assert window.detail == raw


def test_playback_reports_deleted_manual_wav(tmp_path, output):
    window = QueueRuntime("PLAY_AND_RECORD", tmp_path)
    original = tmp_path / "original.wav"
    wavfile.write(original, 48000, np.full(480, 0.25, dtype=np.float32))
    window.init_data_struct_stimulus_config()
    original.unlink()

    with pytest.raises(ValueError, match="Cannot load stimulus WAV: original.wav"):
        window.reset_work_pram("test")

    assert not output.exists()


def test_import_generates_default_in_memory_at_recording_rate_and_defers_queue_edits(tmp_path, output, monkeypatch):
    window = QueueRuntime("IMPORT_STIMULUS_AUDIO", tmp_path)
    del window.detail["load_stimulus_signal_path"]
    window.detail["stimulus_info"]["total_time"] = 0.05002
    recording = tmp_path / "input.wav"
    wavfile.write(recording, 32000, np.zeros(1600, dtype=np.float32))
    monkeypatch.setattr(sequence_widget.QFileDialog, "getOpenFileName", lambda *args: (str(recording), ""))
    window.init_data_struct_stimulus_config()
    assert not output.exists()

    window.import_audio_and_analyze()
    assert window.data_struct.sample_rate == 32000
    info = {**window.detail["stimulus_info"], "sample_rate": 32000}
    expected, _ = stimulus_resolver.StimulusSignal.generate_chirps(**info)
    np.testing.assert_array_equal(window.data_struct.stimulus_data, expected.astype(np.float32))
    assert window.data_struct.stimulus_info["total_time"] == pytest.approx(1600 / 32000)
    assert window.data_struct.stimulus_info["playback_sample_count"] == 1600
    assert not output.exists()

    def reload_queue():
        window.detail["stimulus_info"]["stop_freq"] = 2500

    window.get_sequence_config_from_json = reload_queue
    window.on_sequence_config_updated()
    assert not output.exists()
    assert window.data_struct.store_wave_data is not None
    assert window.data_struct.stimulus_data is None

    assert window._refresh_import_stimulus_analysis_reference(window.detail)
    assert not output.exists()
    assert not np.array_equal(window.data_struct.stimulus_data, expected.astype(np.float32))


@pytest.mark.parametrize("change_stimulus", [False, True])
def test_saving_playback_queue_preserves_only_a_matching_recording(tmp_path, output, change_stimulus):
    window = QueueRuntime("PLAY_AND_RECORD", tmp_path)
    del window.detail["load_stimulus_signal_path"]
    played, _, _ = window.reset_work_pram("test")
    completed_recording = played["data"].copy()
    window.data_struct.store_wave_data = completed_recording

    def reload_queue():
        if change_stimulus:
            window.detail["stimulus_info"]["stop_freq"] = 2500

    window.get_sequence_config_from_json = reload_queue
    window.on_sequence_config_updated()

    assert not output.exists()
    if change_stimulus:
        assert window.data_struct.store_wave_data is None
    else:
        assert window.data_struct.store_wave_data is completed_recording
        assert window.data_struct.stimulus_data is played["data"]


@pytest.fixture
def generated(monkeypatch):
    calls = []

    def generate(**info):
        calls.append(info)
        rate = info["sample_rate"]
        count = int(info["total_time"] * rate)
        return np.full(count, len(calls) / 10, dtype=np.float32), rate

    monkeypatch.setattr(stimulus_resolver.StimulusSignal, "generate_noise", staticmethod(generate))
    return calls


def _noise_queue(mode, directory):
    window = QueueRuntime(mode, directory)
    del window.detail["load_stimulus_signal_path"]
    window.detail["stimulus_info"].update(stimulus_method="noise", stimulus_type="white_noise")
    return window


@pytest.mark.parametrize("streaming", [False, True])
def test_start_prepares_first_waveform_and_shares_it_with_followup_capture(
    tmp_path, output, generated, monkeypatch, streaming,
):
    window = _noise_queue("PLAY_AND_RECORD", tmp_path)
    window._should_use_streaming_recording = lambda: streaming
    monkeypatch.setattr(sequence_widget, "QApplication", SimpleNamespace(processEvents=lambda: None))
    window.init_data_struct_stimulus_config()
    assert window.data_struct.stimulus_data is None
    assert generated == []

    window.analysis_window = [object()]
    window._analysis_result_summary_window = object()
    window.start_this_play("first")
    assert window.analysis_window == []
    assert window._analysis_result_summary_window is None
    start = window._start_streaming_recording if streaming else window._start_blocking_recording
    first = start.call_args.args[0]["data"]
    assert window.data_struct.stimulus_data is first

    for is_replay in (False, True):
        window._record_workflow_busy = False
        window.player_status_flag = False
        window.judge_play_and_record("repeat", is_replay=is_replay)
        assert start.call_args.args[0]["data"] is first

    assert len(generated) == 1
    assert start.call_count == 3
    assert not output.exists()


@pytest.mark.parametrize("blocker", ["unavailable", "rate-mismatch"])
def test_start_preflight_rejects_device_errors_before_preparing(tmp_path, output, generated, monkeypatch, blocker):
    window = _noise_queue("PLAY_AND_RECORD", tmp_path)
    if blocker == "unavailable":
        window.audio_devices_available = False
    else:
        window.speaker["samplerate"] = 44100
    warnings = []
    monkeypatch.setattr(sequence_widget.MessageBox, "warning", lambda *args: warnings.append(args[-1]))

    window.start_this_play()

    assert warnings
    assert ("设备不可用" if blocker == "unavailable" else "采样率") in warnings[-1]
    assert generated == []
    window._start_blocking_recording.assert_not_called()


def test_effective_config_and_runtime_rate_control_cache(tmp_path, output, generated):
    window = _noise_queue("PLAY_AND_RECORD", tmp_path)
    first = window.reset_work_pram("first")[0]["data"]
    window.data_struct.store_wave_data = first.copy()

    # Preview runs independently, even if it generates different random samples.
    preview = SimpleNamespace()
    stimulus_resolver.set_data_struct_stimulus_signal(preview, window.detail, runtime_sample_rate=48000)
    assert not np.array_equal(preview.stimulus_data, first)

    def analysis_edit():
        window.analysis_config["new"] = {"type": "FR"}
        window.detail["stimulus_signal_path"] = {"arbitrary": True}
        window.detail["stray"] = 42
        window.detail["stimulus_info"]["stray"] = 19

    window.get_sequence_config_from_json = analysis_edit
    window.on_sequence_config_updated()
    assert window.data_struct.stimulus_data is first
    assert window.data_struct.store_wave_data is not None
    assert window.reset_work_pram("same")[0]["data"] is first

    window.mic["samplerate"] = window.speaker["samplerate"] = 44100
    second = window.reset_work_pram("new rate")[0]["data"]
    assert generated[-1]["sample_rate"] == 44100
    assert not np.array_equal(second, first)

    window.detail["stimulus_info"]["repeat_times"] = 2
    third = window.reset_work_pram("new definition")[0]["data"]
    assert not np.array_equal(third, second)
    assert len(generated) == 4


def test_switching_or_reopening_queue_discards_generated_stimulus(tmp_path, output, generated, monkeypatch):
    window = _noise_queue("PLAY_AND_RECORD", tmp_path)
    window.get_sequence_config_from_json = window.noop
    window.using_file_combobox = Mock()
    window.lineedit_s_or_n.isEnabled = lambda: True
    window.lineedit_s_or_n.setFocus = window.noop
    monkeypatch.setattr(sequence_widget.LoadUiConfig, "update_using_config_path", window.noop)

    window.reset_work_pram("initial")
    for path in (window.using_config_path, str(tmp_path / "other.json"), window.using_config_path):
        window.using_file_combobox.currentData.return_value = path
        count = len(generated)
        window.on_using_file_combobox_changed("queue")
        assert len(generated) == count
        assert window.data_struct.stimulus_data is None
        window.reset_work_pram("opened")
        assert len(generated) == count + 1

    window.using_file_combobox.currentData.return_value = str(tmp_path / "missing.json")
    window.get_sequence_config_from_json = window.sequence_config.clear
    window.on_using_file_combobox_changed("missing")
    assert window.data_struct.stimulus_data is None
    assert window.data_struct.sample_rate is None


def test_failed_generation_cannot_reuse_old_reference(tmp_path, output, generated, monkeypatch):
    window = _noise_queue("PLAY_AND_RECORD", tmp_path)
    window.reset_work_pram("old")
    window.data_struct.alignment_sample_count = 17
    window.detail["stimulus_info"]["repeat_times"] = 2

    def fail(**info):
        raise RuntimeError("broken generator")

    monkeypatch.setattr(stimulus_resolver.StimulusSignal, "generate_noise", staticmethod(fail))
    monkeypatch.setattr(sequence_widget, "QApplication", SimpleNamespace(processEvents=lambda: None))
    warnings = []
    monkeypatch.setattr(sequence_widget.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    window.start_this_play()

    window._start_blocking_recording.assert_not_called()
    window._start_streaming_recording.assert_not_called()
    assert any("broken generator" in warning for warning in warnings)
    assert window.data_struct.stimulus_data is None
    assert window.data_struct.stimulus_info is None
    assert not hasattr(window.data_struct, "alignment_sample_count")


def test_manual_wav_is_read_on_each_capture(tmp_path, output, generated):
    window = QueueRuntime("PLAY_AND_RECORD", tmp_path)
    del window.detail["default_stimulus_source"]
    path = tmp_path / "original.wav"
    for level in (0.25, 0.5):
        samples = np.full(480, level, dtype=np.float32)
        wavfile.write(path, 48000, samples)
        played = window.reset_work_pram("manual")[0]["data"]
        np.testing.assert_array_equal(played, samples)
    assert generated == []


def test_generated_import_reuses_reference_through_config_save_and_analysis_edits(
    tmp_path, output, generated, monkeypatch,
):
    window = _noise_queue("IMPORT_STIMULUS_AUDIO", tmp_path)
    del window.detail["default_stimulus_source"]
    window.get_sequence_config_from_json = window.noop
    window.on_sequence_config_updated()
    assert generated == []

    recording = tmp_path / "input.wav"
    wavfile.write(recording, 32000, np.zeros(1600, dtype=np.float32))
    monkeypatch.setattr(sequence_widget.QFileDialog, "getOpenFileName", lambda *args: (str(recording), ""))
    window.import_audio_and_analyze()
    reference = window.data_struct.stimulus_data
    imported = window.data_struct.store_wave_data
    assert len(generated) == 1
    assert generated[0]["sample_rate"] == 32000

    def analysis_edit():
        window.analysis_config["new"] = {"type": "FR"}
        window.detail["stray"] = "ignored"

    window.get_sequence_config_from_json = analysis_edit
    window.on_sequence_config_updated()
    assert len(generated) == 1
    assert window.data_struct.stimulus_data is reference
    assert window.data_struct.store_wave_data is imported

    window.import_audio_and_analyze()
    assert len(generated) == 1
    assert window.data_struct.stimulus_data is reference


def test_voltage_edit_reuses_samples_with_current_metadata_and_independent_snapshot(tmp_path, output, generated):
    window = _noise_queue("PLAY_AND_RECORD", tmp_path)
    info = window.detail["stimulus_info"]
    info.update(voltage=1.0, voltage_type="RMS", amplitude=0.25, stimulus_name="old")
    first, _, _ = window.reset_work_pram("first")
    previous = window.data_struct.stimulus_info
    old_values = deepcopy(previous)

    def edit():
        info.update(voltage=2.0, voltage_type="Vpp", amplitude=0.5, stimulus_name="current")

    window.get_sequence_config_from_json = edit
    window.on_sequence_config_updated()
    second, _, _ = window.reset_work_pram("second")

    assert len(generated) == 1
    assert second["data"] is first["data"]
    published = window.data_struct.stimulus_info
    assert published == {**old_values, "voltage": 2.0, "voltage_type": "Vpp",
                         "amplitude": 0.5, "stimulus_name": "current"}
    assert published is not previous
    assert previous == old_values


@pytest.mark.parametrize("method,invalid_repeat", [("chirp", 1.0), ("frequency_stepped", True)])
def test_warm_and_cold_captures_reject_the_same_invalid_repeat_value(tmp_path, output, method, invalid_repeat):
    window = QueueRuntime("PLAY_AND_RECORD", tmp_path)
    del window.detail["load_stimulus_signal_path"]
    info = window.detail["stimulus_info"]
    if method == "frequency_stepped":
        info.update(stimulus_method=method, frequency_mode="custom_linear", num_steps=3,
                    min_duration=0.01, min_cycles=4)

    window.reset_work_pram("valid")

    def edit():
        info["repeat_times"] = invalid_repeat

    window.get_sequence_config_from_json = edit
    window.on_sequence_config_updated()
    with pytest.raises(ValueError, match="Failed to generate"):
        window.reset_work_pram("invalid warm capture")
    assert window.data_struct.stimulus_data is None

    window.stimulus_cache.clear()
    with pytest.raises(ValueError, match="Failed to generate"):
        window.reset_work_pram("invalid cold capture")


@pytest.mark.parametrize("source_failure", ["missing_wav", "failed_generation"])
@pytest.mark.parametrize("is_replay", [False, True])
def test_capture_preparation_failure_keeps_previous_recording_and_analysis(
    tmp_path, output, generated, monkeypatch, source_failure, is_replay,
):
    window = _noise_queue("PLAY_AND_RECORD", tmp_path)
    played, _, rate = window.reset_work_pram("completed")
    recorded = played["data"].copy()
    previous_info = window.data_struct.stimulus_info
    previous_calibration = {"recorded_channels": [{"channel": 0}]}
    previous_signal = {"file_path": "completed.wav"}
    previous_windows = [object()]
    previous_summary = object()
    window.analysis_window = previous_windows
    window._analysis_result_summary_window = previous_summary
    window.data_struct.store_wave_data = recorded
    window.data_struct.store_wave_data_multi = recorded.reshape(-1, 1)
    window.data_struct.wav_calibration_metadata = previous_calibration
    window.recorded_path = "completed.wav"
    window.recorded_signal_info = previous_signal
    window.data_btn.isEnabled.return_value = True
    window.replayer_btn.isEnabled.return_value = True

    if source_failure == "missing_wav":
        window.detail["load_stimulus_signal_path"] = "missing.wav"
    else:
        window.detail["stimulus_info"]["repeat_times"] = 2

        def fail(**info):
            raise RuntimeError("broken generator")

        monkeypatch.setattr(stimulus_resolver.StimulusSignal, "generate_noise", staticmethod(fail))

    warnings = []
    monkeypatch.setattr(sequence_widget.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(sequence_widget, "QApplication", SimpleNamespace(processEvents=lambda: None))
    if is_replay:
        window.judge_play_and_record(is_replay=True)
    else:
        window.start_this_play()

    diagnostic = "Cannot load stimulus WAV" if source_failure == "missing_wav" else "broken generator"
    assert any(diagnostic in warning for warning in warnings)
    assert window.data_struct.store_wave_data is recorded
    assert window.data_struct.stimulus_data is played["data"]
    assert window.data_struct.stimulus_info is previous_info
    assert window.data_struct.sample_rate == rate
    assert window.data_struct.wav_calibration_metadata is previous_calibration
    assert window.recorded_path == "completed.wav"
    assert window.recorded_signal_info is previous_signal
    assert window.analysis_window is previous_windows
    assert window._analysis_result_summary_window is previous_summary
    window.data_btn.setEnabled.assert_called_with(True)
    window.replayer_btn.setEnabled.assert_called_with(True)
    window._start_blocking_recording.assert_not_called()
    window._start_streaming_recording.assert_not_called()
