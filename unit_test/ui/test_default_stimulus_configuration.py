import json
import logging
import os
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5.QtWidgets import QApplication
from scipy.io import wavfile

from base import stimulus_defaults
from base.load_config import LoadUiConfig
from ui import operation_sequence, stimulus_window


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def paths(app, tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    config_dir = data_dir / "ui/ui_config"
    config_dir.mkdir(parents=True)
    output = data_dir / "stimulus"
    queue_dir = tmp_path / "queue"
    queue_dir.mkdir()
    queue = queue_dir / "sequence.json"
    queue.write_text("[]", encoding="utf-8")
    for module in (operation_sequence, stimulus_window, stimulus_defaults):
        monkeypatch.setattr(module, "DEFAULT_DIR", str(data_dir) + os.sep)
    monkeypatch.setattr(stimulus_defaults.model_consts, "STORED_STIMULUS_PATH", str(output))
    monkeypatch.setattr(operation_sequence, "load_acquisition_defaults", lambda **kwargs: {})
    monkeypatch.setattr(stimulus_window.StimulusWindow, "get_max_input_voltage", lambda self: 5.0)
    monkeypatch.setattr(stimulus_window.StimulusWindow, "set_ai_popup", lambda self: None)
    warnings = []
    monkeypatch.setattr(stimulus_window.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    return SimpleNamespace(default=config_dir / "default_stimulus.json", queue=queue, output=output, warnings=warnings)


def write_default(paths, **overrides):
    raw = {
        "stimulus_info": {
            "total_time": 1.0, "repeat_times": 1, "voltage": 0.1, "voltage_type": "RMS",
            "stimulus_method": "chirp", "stimulus_type": "log", "start_freq": 100,
            "stop_freq": 8000, "sample_rate": 48000, "use_custom_stimulus": False,
        },
        "load_stimulus_signal_path": None,
        "stimulus_signal_path": None,
        **overrides,
    }
    paths.default.write_text(json.dumps(raw), encoding="utf-8")
    return raw


@pytest.mark.parametrize("mode", ["播放与录制", "导入激励与音频"])
@pytest.mark.parametrize("source", ["missing", "corrupt", "readable"])
def test_add_and_save_default_queue_without_materializing_wav(paths, mode, source):
    name = "original.wav"
    wav = paths.queue.parent / name
    if source == "readable":
        wavfile.write(wav, 48000, np.full(9600, 0.25, dtype=np.float32))
    elif source == "corrupt":
        wav.write_bytes(b"bad wav")
    raw = write_default(paths, load_stimulus_signal_path=name)
    device = {"name": "test", "samplerate": 48000}
    items = operation_sequence.OptionList(logging.getLogger(__name__), str(paths.queue), mic=device, speaker=device)
    items.set_sound_item(mode)

    detail = items.config[0].detail
    assert stimulus_defaults.has_default_stimulus(detail)
    assert detail["stimulus_info"] == raw["stimulus_info"]
    if mode == "播放与录制":
        assert items.signal_len == (9600 if source == "readable" else 48000)
    assert LoadUiConfig.save_sequence_config_to_json([item.config_info for item in items.config], str(paths.queue))
    assert not paths.output.exists()
    assert paths.warnings == []


@pytest.mark.parametrize("source", ["missing", "corrupt", "backup"])
def test_restore_default_previews_wave_and_preserves_definition(paths, source):
    old_wav = paths.queue.parent / "old.wav"
    if source != "missing":
        old_wav.write_bytes(b"bad wav")
    backup = paths.queue.parent / "backup.wav"
    if source == "backup":
        wavfile.write(backup, 48000, np.full(1000, 0.125, dtype=np.float32))
    raw = write_default(paths, load_stimulus_signal_path=old_wav.name, stimulus_signal_path=backup.name)
    window = stimulus_window.StimulusWindow(offline_reference_authoring=True, using_config_path=str(paths.queue))
    window.default_config_btn_clicked()
    if source == "backup":
        np.testing.assert_array_equal(window.stimulus_data, np.full(1000, 0.125, dtype=np.float32))
    else:
        assert len(window.stimulus_data) == 48000
    window.ok_btn_clicked()
    assert window.final_save_data == dict(raw, default_stimulus_source={})
    assert not paths.output.exists()
    assert paths.warnings == []
