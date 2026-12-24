import logging
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication
from scipy.io import wavfile

from base import stimulus_resolver
from base.data_struct.data_deal_struct import DataDealStruct
from base.data_struct.sequence_data import SequenceData
from base.load_config import LoadUiConfig
from base.stimulus_defaults import get_default_generated_noise, set_default_generated_noise
from ui import operation_sequence
from ui.sequence import sequence_widget


class Button:
    def __init__(self):
        self.enabled = False

    def isEnabled(self):
        return self.enabled

    def setEnabled(self, enabled):
        self.enabled = enabled

    def setDisabled(self, disabled):
        self.enabled = not disabled


class RuntimeWindow:
    checked_work_status_message = sequence_widget.SequenceWindow.checked_work_status_message
    reset_work_pram = sequence_widget.SequenceWindow.reset_work_pram
    init_data_struct_stimulus_config = sequence_widget.SequenceWindow.init_data_struct_stimulus_config
    import_audio_and_analyze = sequence_widget.SequenceWindow.import_audio_and_analyze
    on_sequence_config_updated = sequence_widget.SequenceWindow.on_sequence_config_updated
    judge_play_and_record = sequence_widget.SequenceWindow.judge_play_and_record
    _run_analysis = sequence_widget.SequenceWindow._run_analysis
    _has_runtime_samples = sequence_widget.SequenceWindow._has_runtime_samples
    _has_imported_recording_runtime_state = sequence_widget.SequenceWindow._has_imported_recording_runtime_state
    _has_import_stimulus_runtime_reference = sequence_widget.SequenceWindow._has_import_stimulus_runtime_reference
    _refresh_import_stimulus_analysis_reference = sequence_widget.SequenceWindow._refresh_import_stimulus_analysis_reference
    _ensure_pending_recorded_count = sequence_widget.SequenceWindow._ensure_pending_recorded_count
    _clear_pending_recorded_count = sequence_widget.SequenceWindow._clear_pending_recorded_count

    def __init__(self, path):
        self.using_config_path = str(path)
        self.get_sequence_config_from_json()
        self.mic = {"samplerate": 48000, "hostapi": 0, "index": 0}
        self.speaker = {"samplerate": 48000, "hostapi": 0, "index": 1}
        self.data_struct = SimpleNamespace(
            sample_rate=None, stimulus_data=None, stimulus_info=None, analysis_result_dict={}
        )
        self.data_struct.clear_data = lambda: DataDealStruct.clear_data(self.data_struct)
        self.lineedit_type = SimpleNamespace(text=lambda: "Model")
        self.lineedit_s_or_n = SimpleNamespace(text=lambda: "Serial")
        self.lineedit_count = SimpleNamespace(text=lambda: "1")
        self.default_logger = logging.getLogger(__name__)
        self.playbacks = []
        self.data_btn = Button()
        self.replayer_btn = Button()
        self.tcp_flag = True
        self.last_play_count = 1
        self.analysis_window = []
        self._analysis_result_summary_window = None
        self.player_status_flag = False
        self._record_workflow_busy = False
        self._pending_recorded_count = None
        self.count_board = None

    @property
    def detail(self):
        return self.sequence_config[0]["seq1"]["acq"]["detail"]

    def get_sequence_config_from_json(self):
        _, self.sequence_config = LoadUiConfig().load_sequence_config_from_json(self.using_config_path)
        sequence = self.sequence_config[0]["seq1"]
        self.mode = sequence["acq"]["mode"]
        self.analysis_config = sequence["analysis_list"]

    def _start_blocking_recording(self, stimulus, recording, rate):
        self.playbacks.append((stimulus, recording, rate))
        self._clear_pending_recorded_count()
        self._record_workflow_busy = False

    def screen(self):
        return SimpleNamespace(size=lambda: SimpleNamespace(width=lambda: 1500, height=lambda: 1000))

    def _should_use_streaming_recording(self):
        return False

    def _prepare_output_calibration(self, detail):
        return SimpleNamespace(amplitude=0.25, error=None)

    def _build_current_wav_calibration_metadata(self):
        return {"recorded_channels": []}

    def noop(self, *args):
        pass

    _set_sn_input_recording_read_only = noop
    _clear_plot_area = noop
    _cleanup_streaming_resources = noop
    update_player_btn_is_playing = noop
    update_player_btn_is_paused = noop
    _begin_recording_output_attempt = noop
    _maybe_show_analysis_result_summary = noop
    _send_tcp_analysis_result_callback = noop
    update_using_file_combobox = noop
    init_fft_and_stft_flag = noop
    plot_waveform_to_workspace = noop


def _detail(**overrides):
    return {
        "default_stimulus_source": {},
        "load_stimulus_signal_path": "preferred.wav",
        "stimulus_info": {
            "sample_rate": 44100,
            "use_custom_stimulus": False,
            "stimulus_method": "chirp",
            "stimulus_type": "log",
            "start_freq": 200.0,
            "stop_freq": 2000.0,
            "repeat_times": 1,
            "total_time": 0.05,
            **overrides,
        },
    }


def _save_queue(path, mode, detail):
    config = [{"seq1": {"acq": {"name": mode, "mode": mode, "detail": detail}, "analysis_list": {}}}]
    assert LoadUiConfig.save_sequence_config_to_json(config, str(path))


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    root = str(tmp_path) + os.sep
    generated = tmp_path / "stimulus"
    monkeypatch.setattr(stimulus_resolver, "DEFAULT_DIR", root)
    monkeypatch.setattr(stimulus_resolver.model_consts, "STORED_STIMULUS_PATH", str(generated))
    monkeypatch.setattr(operation_sequence, "DEFAULT_DIR", root)
    warnings = []
    monkeypatch.setattr(sequence_widget.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    monkeypatch.setattr(sequence_widget, "get_recorded_info", lambda *args: (str(tmp_path / "out.wav"), {}))
    monkeypatch.setattr(sequence_widget, "read_wav_calibration_metadata", lambda *args, **kwargs: {"calibrated": True})
    return SimpleNamespace(
        app=app,
        queue=tmp_path / "queue.json",
        preferred=tmp_path / "preferred.wav",
        recording=tmp_path / "recording.wav",
        generated=generated,
        warnings=warnings,
    )


@pytest.mark.parametrize("is_replay", [False, True])
def test_default_playback_reselects_source_only_at_start(runtime, is_replay):
    wavfile.write(runtime.preferred, 48000, np.full(480, 0.25, dtype=np.float32))
    detail = _detail()
    _save_queue(runtime.queue, "PLAY_AND_RECORD", detail)
    window = RuntimeWindow(runtime.queue)
    window.init_data_struct_stimulus_config()

    assert window.data_struct.stimulus_data is None
    assert not list(runtime.generated.rglob("*.wav"))
    assert window.checked_work_status_message() is False
    if is_replay:
        window.judge_play_and_record()
        played_wav, _, _ = window.playbacks.pop()
        np.testing.assert_array_equal(played_wav["data"], np.full(480, 0.25, dtype=np.float32))
        assert not list(runtime.generated.rglob("*.wav"))
    runtime.preferred.unlink()
    window.judge_play_and_record(is_replay=is_replay)

    [(played, recorded, sample_rate)] = window.playbacks
    assert sample_rate == recorded["sample_rate"] == 48000
    assert len(played["data"]) == 2400
    [generated] = list(runtime.generated.rglob("*.wav"))
    file_rate, file_data = wavfile.read(generated)
    assert file_rate == 48000
    np.testing.assert_array_equal(file_data, played["data"])
    assert window.detail["stimulus_info"] == detail["stimulus_info"]
    assert runtime.warnings == []


def test_default_playback_generation_failure_does_not_start_recording(runtime):
    _save_queue(runtime.queue, "PLAY_AND_RECORD", _detail(stop_freq=0))
    window = RuntimeWindow(runtime.queue)
    window.init_data_struct_stimulus_config()
    window.data_btn.setEnabled(True)

    window.judge_play_and_record()

    assert window.playbacks == []
    assert not window.data_btn.isEnabled()
    assert window.data_struct.stimulus_data is None
    assert not window._record_workflow_busy
    assert window._pending_recorded_count is None
    assert not list(runtime.generated.rglob("*.wav"))
    assert len(runtime.warnings) == 1
    assert "stop_freq" in runtime.warnings[0]


@pytest.mark.parametrize("acquisition_change", ["none", "noise_association", "parameters"])
def test_default_playback_config_save_preserves_completed_capture_for_analysis_only_edits(
    runtime, monkeypatch, acquisition_change,
):
    detail = _detail(
        stimulus_method="frequency_stepped", frequency_mode="custom_linear",
        num_steps=3, min_duration=0.02, min_cycles=4,
    )
    _save_queue(runtime.queue, "PLAY_AND_RECORD", detail)
    window = RuntimeWindow(runtime.queue)
    window.judge_play_and_record()
    data = window.data_struct
    previous_reference = data.stimulus_data
    previous_info = data.stimulus_info
    previous_alignment_count = data.alignment_sample_count
    previous_calibration = {"recorded_channels": [{"v2pa_factor": 2.5}]}
    data.wav_calibration_metadata = previous_calibration
    data.wav_calibration_metadata_authoritative = True
    data.store_wave_data_multi = previous_reference.reshape(-1, 1).copy()
    previous_recording = data.store_wave_data = data.store_wave_data_multi[:, 0]
    window.data_btn.setEnabled(True)
    staged = deepcopy(window.sequence_config)
    sequence = staged[0]["seq1"]
    sequence["analysis_list"]["display_sequence"] = ["FR"]
    if acquisition_change == "noise_association":
        set_default_generated_noise(sequence["acq"]["detail"], {"path": "new-association.wav"})
    if acquisition_change == "parameters":
        sequence["acq"]["detail"]["stimulus_info"]["repeat_times"] = 2
    assert LoadUiConfig.save_sequence_config_to_json(staged, str(runtime.queue))
    monkeypatch.setattr(
        operation_sequence.AnalysisModelSelect, "set_data_struct_stimulus_signal",
        lambda *args, **kwargs: pytest.fail("saving a queue must not prepare a default stimulus"),
    )

    window.on_sequence_config_updated()

    assert window.analysis_config["display_sequence"] == ["FR"]
    assert len(list(runtime.generated.rglob("*.wav"))) == 1
    if acquisition_change == "parameters":
        assert data.stimulus_data is None
        assert not window.data_btn.isEnabled()
    else:
        assert data.store_wave_data is previous_recording
        assert data.stimulus_data is previous_reference
        assert data.stimulus_info is previous_info
        assert data.sample_rate == 48000
        assert data.alignment_sample_count == previous_alignment_count
        assert data.wav_calibration_metadata is previous_calibration
        assert data.wav_calibration_metadata_authoritative
        assert window.data_btn.isEnabled()


def _open_recording(window, runtime, monkeypatch):
    wavfile.write(runtime.recording, 32000, np.linspace(0.1, 0.5, 1600, dtype=np.float32))
    monkeypatch.setattr(
        sequence_widget.QFileDialog, "getOpenFileName", lambda *args: (str(runtime.recording), "")
    )
    window.import_audio_and_analyze()


def test_default_import_uses_recorded_audio_rate(runtime, monkeypatch):
    wavfile.write(runtime.preferred, 48000, np.full(480, 0.25, dtype=np.float32))
    _save_queue(runtime.queue, "IMPORT_STIMULUS_AUDIO", _detail())
    window = RuntimeWindow(runtime.queue)
    window.init_data_struct_stimulus_config()
    runtime.preferred.unlink()
    assert not list(runtime.generated.rglob("*.wav"))

    _open_recording(window, runtime, monkeypatch)

    assert window.data_struct.sample_rate == 32000
    assert window.data_struct.stimulus_info["sample_rate"] == 32000
    assert window.data_struct.audio_lenth == len(window.data_struct.stimulus_data) == 1600
    [generated] = list(runtime.generated.rglob("*.wav"))
    sample_rate, samples = wavfile.read(generated)
    assert sample_rate == 32000
    np.testing.assert_array_equal(samples, window.data_struct.stimulus_data)
    assert window.data_btn.isEnabled()
    assert runtime.warnings == []


def test_default_import_wav_write_failure_prompts_and_logs_path(runtime, monkeypatch, caplog):
    _save_queue(runtime.queue, "IMPORT_STIMULUS_AUDIO", _detail())
    runtime.generated.write_text("blocked output", encoding="utf-8")
    window = RuntimeWindow(runtime.queue)

    _open_recording(window, runtime, monkeypatch)

    assert window.data_struct.stimulus_data is None
    assert window.data_struct.store_wave_data_multi is None
    assert not window.data_btn.isEnabled()
    _assert_write_failure_reported(runtime, caplog)


def _assert_write_failure_reported(runtime, caplog):
    assert len(runtime.warnings) == 1
    assert "Cannot save generated default stimulus WAV" in runtime.warnings[0]
    assert str(runtime.generated) in runtime.warnings[0]
    assert "Cannot save generated default stimulus WAV" in caplog.text
    assert str(runtime.generated) in caplog.text


def test_default_import_config_save_defers_reference_until_analysis(runtime, monkeypatch):
    wavfile.write(runtime.preferred, 32000, np.full(1600, 0.25, dtype=np.float32))
    _save_queue(runtime.queue, "IMPORT_STIMULUS_AUDIO", _detail())
    window = RuntimeWindow(runtime.queue)
    _open_recording(window, runtime, monkeypatch)
    previous_recording = window.data_struct.store_wave_data_multi
    assert window.data_struct.stimulus_data[0] == pytest.approx(0.25)
    runtime.preferred.unlink()

    _save_queue(runtime.queue, "IMPORT_STIMULUS_AUDIO", _detail(start_freq=500))
    window.on_sequence_config_updated()

    assert window.data_struct.stimulus_data is None
    assert window.data_struct.stimulus_info is None
    assert window.data_struct.store_wave_data_multi is previous_recording
    assert window.data_struct.wav_calibration_metadata == {"calibrated": True}
    assert not list(runtime.generated.rglob("*.wav"))
    assert window.data_btn.isEnabled()

    window._run_analysis()

    assert window.data_struct.stimulus_info["start_freq"] == 500
    assert window.data_struct.stimulus_info["sample_rate"] == 32000
    assert len(list(runtime.generated.rglob("*.wav"))) == 1
    assert runtime.warnings == []


def test_default_import_failed_refresh_preserves_recording_and_disables_analysis(runtime, monkeypatch):
    wavfile.write(runtime.preferred, 32000, np.full(1600, 0.25, dtype=np.float32))
    _save_queue(runtime.queue, "IMPORT_STIMULUS_AUDIO", _detail())
    window = RuntimeWindow(runtime.queue)
    _open_recording(window, runtime, monkeypatch)
    previous_recording = window.data_struct.store_wave_data_multi
    runtime.preferred.unlink()
    _save_queue(runtime.queue, "IMPORT_STIMULUS_AUDIO", _detail(stop_freq=0))
    window.on_sequence_config_updated()

    window._run_analysis()

    assert window.data_struct.store_wave_data_multi is previous_recording
    assert window.data_struct.stimulus_data is None
    assert window.data_struct.stimulus_info is None
    assert not window.data_btn.isEnabled()
    assert not list(runtime.generated.rglob("*.wav"))
    assert len(runtime.warnings) == 1
    assert "stop_freq" in runtime.warnings[0]


@pytest.mark.parametrize("mode", ["PLAY_AND_RECORD", "IMPORT_STIMULUS_AUDIO"])
def test_default_noise_association_survives_queue_reopen(runtime, monkeypatch, mode):
    detail = _detail(stimulus_method="noise", stimulus_type="white_noise")
    _save_queue(runtime.queue, mode, detail)
    window = RuntimeWindow(runtime.queue)
    window.init_data_struct_stimulus_config()
    assert not list(runtime.generated.rglob("*.wav"))
    assert get_default_generated_noise(window.detail) is None

    def prepare(active_window):
        if mode == "PLAY_AND_RECORD":
            active_window.judge_play_and_record()
        else:
            _open_recording(active_window, runtime, monkeypatch)
        return active_window.data_struct.stimulus_data

    initial = prepare(window)
    reopened = RuntimeWindow(runtime.queue)
    reopened.init_data_struct_stimulus_config()
    noise = get_default_generated_noise(reopened.detail)
    assert noise is not None
    assert noise == get_default_generated_noise(window.detail)
    assert reopened.detail["load_stimulus_signal_path"] == detail["load_stimulus_signal_path"]
    np.testing.assert_array_equal(prepare(reopened), initial)
    assert len(list(runtime.generated.rglob("*.wav"))) == 1
    assert runtime.warnings == []


def test_default_noise_queue_write_failure_retries_with_same_waveform(runtime, monkeypatch):
    _save_queue(runtime.queue, "PLAY_AND_RECORD", _detail(stimulus_method="noise", stimulus_type="white_noise"))
    original = runtime.queue.read_bytes()
    window = RuntimeWindow(runtime.queue)
    window.init_data_struct_stimulus_config()
    save = LoadUiConfig.save_sequence_config_to_json
    attempted_associations = []

    def fail_once(config, path):
        attempted_associations.append(get_default_generated_noise(config[0]["seq1"]["acq"]["detail"]))
        return len(attempted_associations) != 1 and save(config, path)

    monkeypatch.setattr(LoadUiConfig, "save_sequence_config_to_json", staticmethod(fail_once))

    window.judge_play_and_record()

    assert runtime.queue.read_bytes() == original
    assert get_default_generated_noise(window.detail) is None
    assert len(runtime.warnings) == 1
    assert str(runtime.queue) in runtime.warnings[0]
    original_waveform = window.data_struct.stimulus_data.copy()

    window.judge_play_and_record(is_replay=True)

    assert attempted_associations[0] == attempted_associations[1] == get_default_generated_noise(window.detail)
    np.testing.assert_array_equal(window.data_struct.stimulus_data, original_waveform)
    assert len(list(runtime.generated.rglob("*.wav"))) == 1
    assert get_default_generated_noise(RuntimeWindow(runtime.queue).detail) == attempted_associations[0]


@pytest.mark.parametrize("write_failure", [False, True])
def test_default_golden_capture_adopts_noise_association(runtime, monkeypatch, caplog, write_failure):
    wavfile.write(runtime.preferred, 48000, np.full(480, 0.25, dtype=np.float32))
    detail = _detail(stimulus_method="noise", stimulus_type="white_noise")
    item = SequenceData("seq1")
    item.mode = "PLAY_AND_RECORD"
    item.detail = deepcopy(detail)
    item.display_sequence = ["FR"]
    item.analysis_list["FR"] = {"type": "FR", "golden_sample_checked": True}
    data_struct = SimpleNamespace(sample_rate=None, stimulus_data=None)
    dialog = SimpleNamespace(
        using_config_path=str(runtime.queue),
        select_list=SimpleNamespace(config=[item], data_struct=data_struct),
        mic={"samplerate": 48000, "hostapi": 0, "index": 0},
        speaker={"samplerate": 48000, "hostapi": 0, "index": 1},
        default_logger=logging.getLogger(__name__),
        set_data_struct_stimulus_signal=operation_sequence.AnalysisModelSelect.set_data_struct_stimulus_signal,
    )
    played = []

    def record(processor, recording, stimulus, path, calibration_metadata=None):
        played.append(stimulus["data"])
        return 0, stimulus["data"]

    monkeypatch.setattr(operation_sequence, "resolve_output_amplitude", lambda *args: SimpleNamespace(
        amplitude=0.25, error=None
    ))
    monkeypatch.setattr(operation_sequence, "get_class_mapping", lambda: {})
    monkeypatch.setattr(operation_sequence.SoundcardAudioProcessor, "sd_play_rec", record)
    monkeypatch.setattr(operation_sequence.QFileDialog, "getSaveFileName", lambda *args, **kwargs: ("", ""))
    runtime.preferred.unlink()
    assert not list(runtime.generated.rglob("*.wav"))
    if write_failure:
        runtime.generated.write_text("blocked output", encoding="utf-8")

    operation_sequence.AnalysisModelSelect.record_golden_sample_btn_clicked(dialog)

    if write_failure:
        assert played == []
        assert get_default_generated_noise(item.detail) is None
        _assert_write_failure_reported(runtime, caplog)
        return

    [actual] = played
    association = get_default_generated_noise(item.detail)
    assert association is not None
    rate, samples = wavfile.read(Path(stimulus_resolver.DEFAULT_DIR) / association["path"])
    assert rate == 48000
    np.testing.assert_array_equal(samples, actual)
    assert data_struct.stimulus_data is None
    assert item.detail["stimulus_info"] == detail["stimulus_info"]
    assert LoadUiConfig.save_sequence_config_to_json([item.config_info], str(runtime.queue))
    assert get_default_generated_noise(RuntimeWindow(runtime.queue).detail) == association
    assert runtime.warnings == []
