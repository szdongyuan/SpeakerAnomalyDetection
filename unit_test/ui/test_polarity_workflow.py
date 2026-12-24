"""Exercise real polarity widgets and the production summary adapters."""

import ast
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf
from openpyxl import load_workbook
from PyQt5.QtWidgets import QApplication
from scipy.signal import chirp

from base import polarity_reference
from base.excel_export_selection import available_excel_outputs
from base.excel_result_exporter import export_analysis_to_excel
from base.polarity_reference import PolaritySetupCache, create_reference_metadata
from ui.polarity_analysis_window import PolarityAnalysisWindow
from ui.ui_analysis_config.polarity_config_dialog import PolarityConfigWindow


@pytest.fixture(scope="module")
def app():
    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture
def setup(tmp_path, request):
    sr = getattr(request, "param", 24000)
    t = np.arange(sr // 2) / sr
    waveform = (0.2 * chirp(t, 100, .5, 9000) * np.hanning(len(t))).astype(np.float32)
    wav = tmp_path / "reference.wav"
    sf.write(wav, waveform, sr, subtype="FLOAT")
    metadata = create_reference_metadata(wav, waveform, sr)
    metadata["wav_path"] = wav.name
    path = tmp_path / "reference.json"
    path.write_text(json.dumps({"polarity_reference": metadata}), encoding="utf-8")
    data = SimpleNamespace(sample_rate=sr, stimulus_data=waveform,
        store_wave_data=waveform, analysis_result_dict={}, stimulus_info={"stimulus_method": "chirp"})
    return data, path


def _production_summary(data):
    source = Path(__file__).resolve().parents[2] / "ui/sequence/sequence_widget.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SequenceWindow")
    names = {"_summarize_ok_ng", "_can_output_ok_ng", "_get_tcp_callback_label", "_validate_mes_summary_input"}
    methods = [node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name in names]
    namespace = dict(np=np)
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), str(source), "exec"), namespace)
    harness = type("ProductionSummary", (), {key: namespace[key] for key in names})()
    harness.data_struct = data
    harness.analysis_config = {"display_sequence": ["POL1"], "POL1": {"type": "POL"}}
    return harness


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("setup", [48000], indirect=True)
@pytest.mark.parametrize("different_stimulus", [False, True])
def test_polarity_validates_prepared_stimulus_before_recording(app, setup, monkeypatch, streaming, different_stimulus):
    from base.data_struct.data_deal_struct import DataDealStruct
    from base.stimulus_resolver import QueueStimulusCache, StimulusSignal
    from ui.sequence import sequence_widget

    data, path = setup
    fixture_waveform = data.stimulus_data
    sample_rate = data.sample_rate
    data.clear_data = lambda: DataDealStruct.clear_data(data)
    analysis_config = {
        "display_sequence": ["POL1"], "POL1": {"type": "POL"},
        "golden_sample_result_path": str(path),
    }
    window = Mock(
        data_struct=data, analysis_config={}, using_config_path="sequence.json",
        sequence_config=[{"seq1": {"acq": {"mode": "PLAY_AND_RECORD", "detail": {
            "stimulus_info": {"stimulus_method": "chirp", "stop_freq": 3000, "total_time": 0.5}
        }}}}],
        stimulus_cache=QueueStimulusCache(),
        mic={"samplerate": data.sample_rate}, speaker={"samplerate": data.sample_rate}, mic_channels=[0],
        count_board=None, player_status_flag=False, _record_workflow_busy=False, tcp_flag=False,
        analysis_window=[], _analysis_result_summary_window=None,
        _polarity_setup_cache=PolaritySetupCache(),
    )
    window.get_sequence_config_from_json.side_effect = lambda: setattr(window, "analysis_config", analysis_config)
    window.init_data_struct_stimulus_config.side_effect = (
        lambda: sequence_widget.SequenceWindow.init_data_struct_stimulus_config(window)
    )
    window.checked_work_status_message.return_value = False
    window.reset_work_pram.side_effect = (
        lambda *args, **kwargs: sequence_widget.SequenceWindow.reset_work_pram(window, *args, **kwargs)
    )
    window._prepare_output_calibration.return_value = SimpleNamespace(error=None, amplitude=0.25)
    window._build_current_wav_calibration_metadata.return_value = {}
    monkeypatch.setattr(sequence_widget, "get_recorded_info", lambda *args: ("recorded.wav", {}))
    if not different_stimulus:
        monkeypatch.setattr(
            StimulusSignal, "generate_chirps", staticmethod(lambda **info: (fixture_waveform, sample_rate))
        )
    warnings = []
    monkeypatch.setattr(sequence_widget.MessageBox, "warning", lambda *args: warnings.append(args[-1]))
    window._should_use_streaming_recording.return_value = streaming
    compare = Mock(wraps=polarity_reference.compare_polarity)
    monkeypatch.setattr(polarity_reference, "compare_polarity", compare)

    sequence_widget.SequenceWindow.on_sequence_config_updated(window)
    assert compare.call_count == 0
    sequence_widget.SequenceWindow.judge_play_and_record(window)
    if different_stimulus:
        assert any("激励已变化，请重新录制黄金样本" in warning for warning in warnings)
        window._start_streaming_recording.assert_not_called()
        window._start_blocking_recording.assert_not_called()
        assert data.store_wave_data is fixture_waveform
        assert data.stimulus_data is fixture_waveform
    else:
        assert compare.call_count == 1
        start = window._start_streaming_recording if streaming else window._start_blocking_recording
        start.assert_called_once()
        stimulus, recorded, rate = start.call_args.args
        assert stimulus["data"] is data.stimulus_data is fixture_waveform
        assert recorded["input_channels"] == [0]
        assert rate == sample_rate
        window._record_workflow_busy = False
        sequence_widget.SequenceWindow.judge_play_and_record(window)
        assert compare.call_count == 1
        assert start.call_count == 2


def test_polarity_window_reuses_only_the_verified_preparation(app, setup, monkeypatch):
    data, path = setup
    item = {"type": "POL"}
    config = {"display_sequence": ["POL1"], "POL1": item, "golden_sample_result_path": str(path)}
    cache = PolaritySetupCache()
    polarity_reference.validate_polarity_setup(data, config, "PLAY_AND_RECORD", path.parent, cache=cache)
    _, metadata = polarity_reference.load_reference(path, data.stimulus_data, data.sample_rate)
    prepared = cache.get_prepared(path, metadata, data.sample_rate, 0, item)
    assert prepared is not None
    assert cache.get_prepared(path, metadata, data.sample_rate, 0, dict(item, max_delay_ms=3)) is None
    assert cache.get_prepared(path, dict(metadata, waveform_sha256="changed"), data.sample_rate, 0, item) is None
    compare = Mock(wraps=prepared.compare)
    monkeypatch.setattr(prepared, "compare", compare)

    window = PolarityAnalysisWindow("POL1")
    window.data_struct = data
    window.analysis_config = dict(item, golden_sample_result_path=str(path))
    window.polarity_setup_cache = cache
    assert window.calculate_polarity()["status"] == "same"
    compare.assert_called_once()

    # A replaced WAV must still pass the file integrity check before cache lookup.
    sf.write(path.with_suffix(".wav"), -data.stimulus_data, data.sample_rate, subtype="FLOAT")
    assert window.calculate_polarity()["reason"] == "reference_changed"
    compare.assert_called_once()
    window.close()


@pytest.mark.parametrize("kind, expected", [("same", "OK"), ("inverted", "NG"), ("silent", "NG"),
    ("malformed", "NG"), ("huge_window", "NG")])
def test_pol_only_widget_summary_and_tcp(app, setup, kind, expected):
    data, path = setup
    window = PolarityAnalysisWindow("POL1")
    window.data_struct = data
    window.analysis_config = {"type": "POL", "golden_sample_result_path": str(path)}
    if kind == "inverted":
        data.store_wave_data = -data.store_wave_data
    elif kind == "silent":
        data.store_wave_data = np.zeros_like(data.store_wave_data)
    elif kind == "malformed":
        path.write_text('{"polarity_reference": null}', encoding="utf-8")
    elif kind == "huge_window":
        window.analysis_config["start_time"] = 1e308
    result = window.calculate_polarity()
    harness = _production_summary(data)
    assert harness._can_output_ok_ng()[0]
    assert harness._summarize_ok_ng()[1] == expected
    assert harness._get_tcp_callback_label() == expected
    assert harness._validate_mes_summary_input(data.analysis_result_dict)[0]
    assert ("OK" if result["passed"] else "NG") == expected
    if expected == "NG":
        assert window.status_label.text()
    if kind == "huge_window":
        assert result["reason"] == "invalid_parameters"
    # Re-analysis must replace a previous OK instead of retaining it on failure.
    path.unlink()
    assert window.calculate_polarity()["passed"] is False
    assert harness._summarize_ok_ng()[1] == "NG"
    window.close()


def test_configuration_round_trip_and_default_save(app):
    saved = []
    manager = SimpleNamespace(load_config=lambda: {"POL1": {"correlation_threshold": .91}},
        save_default_config=lambda kind, config: saved.append((kind, config)) or True)
    dialog = PolarityConfigWindow(manager, "POL1")
    config = dialog.get_default_config()
    assert config["correlation_threshold"] == .91
    assert config["type"] == "POL" and config["golden_sample_checked"]
    dialog.show_default_save_popup = lambda success: None
    dialog.on_default_btn_clicked()
    assert saved[0][0] == "POL"
    assert saved[0][1]["correlation_threshold"] == .91
    dialog.close()


def test_new_pol_item_uses_saved_defaults():
    from base.core_algorithm.polarity import DEFAULT_POLARITY_CONFIG
    from base.polarity_messages import POLARITY_ITEM_LABEL
    path = Path(__file__).resolve().parents[2] / "ui/operation_sequence.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OptionList")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "get_item_default_config")
    namespace = dict(DEFAULT_POLARITY_CONFIG=DEFAULT_POLARITY_CONFIG, POLARITY_ITEM_LABEL=POLARITY_ITEM_LABEL,
        DEFAULT_DIR="", LoadUiConfig=SimpleNamespace(load_data_from_json=lambda path: (0, {"POL": {"correlation_threshold": .93}})))
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])), str(path), "exec"), namespace)
    target = SimpleNamespace(config=[SimpleNamespace(analysis_list={})])
    namespace["get_item_default_config"](target, POLARITY_ITEM_LABEL, "POL1")
    assert target.config[0].analysis_list["POL1"]["correlation_threshold"] == .93


def test_excel_contains_polarity_and_indeterminate_reason(tmp_path):
    config = {"display_sequence": ["POL1"], "POL1": {"type": "POL", "golden_sample_checked": True}}
    assert available_excel_outputs(config["POL1"]) == ("test_curve",)
    result = {"status": "indeterminate", "passed": False, "correlation": .2, "delay_ms": 1, "reason": "low_correlation"}
    target = tmp_path / "polarity.xlsx"
    ret = export_analysis_to_excel({"save_items": ["POL1"], "lock_files": False},
        sn="S1", date_text="2026/12/1 10:00:00", analysis_items_data={"POL1": {"type": "POL", "result": result}},
        analysis_config=config, analysis_result_dict={"POL1": (False, "low_correlation")}, file_path=str(target))
    assert ret.ok, ret.message
    book = load_workbook(target)
    values = list(book["POL1"].values)
    assert "Polarity" in values[0]
    assert "indeterminate" in values[1] and "NG" in values[1] and "low_correlation" in values[1]
    book.close()
