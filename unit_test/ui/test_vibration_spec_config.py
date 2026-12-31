"""Queue editor coverage for the independent vibration spectrogram item."""

import json
from types import SimpleNamespace

import pytest

from base.load_config import ConfigManager, LoadUiConfig
from consts.acoustic_analysis.common_consts import SUPPORTED_ANALYSIS_ITEMS, VIBRATION_SPEC_ITEM
from ui.custom_ui_widget.popuputils import PopupUtils
from ui.operation_sequence import (
    MULTI_CHANNEL_ANALYSIS_TYPES,
    SUPPORTED_ANALYSIS_TYPES,
    _available_channels,
    _item_type,
    _show_wav_channel_labels,
)
from ui.ui_analysis_config.spec_config_dialog import SpecConfigWindow


def test_vibration_spec_uses_only_acceleration_positions():
    kind = _item_type(VIBRATION_SPEC_ITEM)
    assert VIBRATION_SPEC_ITEM in SUPPORTED_ANALYSIS_ITEMS
    assert kind == "VIBRATION_SPEC"
    assert kind in SUPPORTED_ANALYSIS_TYPES and kind in MULTI_CHANNEL_ANALYSIS_TYPES
    options = SimpleNamespace(channel_provider={"acceleration": [1, 2], "sound_pressure": [0]}.get)
    assert _available_channels(options, kind) == ([1, 2], True)
    assert _available_channels(options, "Spec") == ([0], True)
    options.channel_provider = lambda signal: []
    assert _available_channels(options, kind) == ([], True)


def test_vibration_spec_dialog_keeps_defaults_and_wav_selection_separate(qt_app, monkeypatch):
    saved = {}
    config = {"analysis_channel": 1, "analysis_channels": [1, 2]}
    manager = SimpleNamespace(
        load_config=lambda: {"item": config},
        save_default_config=lambda kind, params: saved.update({kind: params}),
    )
    dialog = SpecConfigWindow(
        manager, "item", available_channels=[1, 2], allow_multiple_channels=True,
        restrict_analysis_channel=True, analysis_type="VIBRATION_SPEC",
    )
    acoustic = SpecConfigWindow(manager, "item")
    try:
        _show_wav_channel_labels(dialog, config)
        assert dialog.channel_selector.selected_channels() == [1, 2]
        assert dialog.channel_selector.channel_checkboxes[1].text() == "CH2"
        assert dialog.freq_scale_box.count() == 1
        assert dialog.freq_scale_box.currentText() == "linear"
        assert dialog.fft_size_box.currentText() == "4096"
        assert dialog.hop_length_box.currentText() == "256"
        assert acoustic.fft_size_box.currentText() == "2048"
        assert acoustic.freq_scale_box.count() == 2
        dialog.custom_limit_checkbox.setChecked(True)
        dialog.bottom_limit_spinbox.setValue(-90)
        dialog.top_limit_spinbox.setValue(-10)
        monkeypatch.setattr(PopupUtils, "save_popup", staticmethod(lambda *args, **kwargs: None))
        dialog.on_default_btn_clicked()
        assert set(saved) == {"VIBRATION_SPEC"}
        assert saved["VIBRATION_SPEC"]["bottom_limit"] == -90
        assert saved["VIBRATION_SPEC"]["top_limit"] == -10
        monkeypatch.setattr(LoadUiConfig, "load_data_from_json", staticmethod(lambda path: (0, saved)))
        dialog.semantic_restore_btn.click()
        assert dialog.fft_size_box.currentText() == "4096"
        assert dialog.bottom_limit_spinbox.value() == -90
        assert dialog.top_limit_spinbox.value() == -10
        assert dialog.channel_selector.selected_channels() == [1, 2]
        assert dialog.channel_selector.channel_checkboxes[2].text() == "CH3"
    finally:
        dialog.deleteLater()
        acoustic.deleteLater()


@pytest.mark.parametrize("kind, low, high", [("Spec", 50, 70), ("VIBRATION_SPEC", -80, 20)])
@pytest.mark.parametrize("missing", ["bottom_limit", "top_limit"])
@pytest.mark.parametrize("enabled", [False, True])
def test_spec_dialog_handles_null_colour_limit(qt_app, kind, low, high, missing, enabled):
    config = {"custom_limit": enabled, "bottom_limit": 5, "top_limit": 65}
    config[missing] = None
    manager = SimpleNamespace(load_config=lambda: {"item": config})
    dialog = SpecConfigWindow(manager, "item", analysis_type=kind)
    try:
        assert dialog.custom_limit_checkbox.isChecked() == enabled
        assert dialog.bottom_limit_spinbox.value() == (low if missing == "bottom_limit" else 5)
        assert dialog.top_limit_spinbox.value() == (high if missing == "top_limit" else 65)
        if enabled:
            assert "dB" in getattr(dialog, f"{missing}_spinbox").toolTip()
        assert config[missing] is None
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("kind", ["Spec", "VIBRATION_SPEC"])
def test_spec_restore_reads_saved_defaults_and_keeps_current_channels(qt_app, monkeypatch, kind):
    saved = {"Spec": {"n_fft": 1024}, "VIBRATION_SPEC": {"n_fft": 1024}}
    config = {"analysis_channel": 1, "analysis_channels": [1], "n_fft": 2048}
    manager = SimpleNamespace(
        load_config=lambda: {"item": config},
        save_default_config=lambda name, params: saved.update({name: params}),
    )
    dialog = SpecConfigWindow(
        manager, "item", available_channels=[1, 2], allow_multiple_channels=True,
        restrict_analysis_channel=True, analysis_type=kind,
    )
    try:
        _show_wav_channel_labels(dialog, config)
        monkeypatch.setattr(LoadUiConfig, "load_data_from_json", staticmethod(lambda path: (0, saved)))
        monkeypatch.setattr(PopupUtils, "save_popup", staticmethod(lambda *args, **kwargs: None))
        dialog.fft_size_box.setCurrentText("8192")
        dialog.semantic_default_btn.click()
        assert saved[kind]["n_fft"] == 8192
        dialog.fft_size_box.setCurrentText("512")
        dialog.channel_selector.channel_checkboxes[2].click()
        dialog.semantic_restore_btn.click()
        assert dialog.fft_size_box.currentText() == "8192"
        assert dialog.channel_selector.selected_channels() == [1, 2]
        assert dialog.channel_selector.channel_checkboxes[2].text() == "CH3"
        assert config["n_fft"] == 2048
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("kind, size", [("Spec", 2048), ("VIBRATION_SPEC", 4096)])
@pytest.mark.parametrize("saved", [(1, "missing"), (0, {}), (0, {"Spec": None, "VIBRATION_SPEC": None})])
def test_spec_restore_falls_back_to_builtin_without_changing_channel(qt_app, monkeypatch, kind, size, saved):
    config = {"analysis_channel": 2, "n_fft": 512}
    manager = SimpleNamespace(load_config=lambda: {"item": config})
    monkeypatch.setattr(LoadUiConfig, "load_data_from_json", staticmethod(lambda path: saved))
    dialog = SpecConfigWindow(manager, "item", analysis_type=kind)
    try:
        dialog.semantic_restore_btn.click()
        assert dialog.get_default_config()["n_fft"] == size
        assert dialog.get_default_config()["analysis_channel"] == 2
    finally:
        dialog.deleteLater()


@pytest.mark.parametrize("kind, low", [("Spec", 50), ("VIBRATION_SPEC", -80)])
def test_spec_first_save_and_restore_from_disk(qt_app, monkeypatch, tmp_path, kind, low):
    root = str(tmp_path) + "/"
    monkeypatch.setattr("base.load_config.DEFAULT_DIR", root)
    monkeypatch.setattr("ui.ui_analysis_config.spec_config_dialog.DEFAULT_DIR", root)
    monkeypatch.setattr(PopupUtils, "save_popup", staticmethod(lambda *args, **kwargs: None))
    path = tmp_path / "ui/ui_config/analysis_default_config.json"
    manager = ConfigManager(str(tmp_path / "unused.json"))
    manager.config = {"item": {"n_fft": 512, "analysis_channel": 1}}
    dialog = SpecConfigWindow(manager, "item", analysis_type=kind)
    try:
        dialog.fft_size_box.setCurrentText("8192")
        dialog.semantic_default_btn.click()
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved[kind]["n_fft"] == 8192
        saved["SPL"] = {"weighting": "Z"}
        saved[kind]["bottom_limit"] = ""
        path.write_text(json.dumps(saved), encoding="utf-8")
        dialog.fft_size_box.setCurrentText("512")
        dialog.on_restore_default_btn_clicked()
        assert dialog.fft_size_box.currentText() == "8192"
        assert dialog.bottom_limit_spinbox.value() == low
        dialog.semantic_default_btn.click()
        assert json.loads(path.read_text(encoding="utf-8"))["SPL"] == saved["SPL"]
    finally:
        dialog.deleteLater()
