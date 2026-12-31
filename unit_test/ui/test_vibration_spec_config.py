"""Queue editor coverage for the independent vibration spectrogram item."""

from types import SimpleNamespace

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
        dialog.semantic_restore_btn.click()
        assert dialog.fft_size_box.currentText() == "4096"
        assert dialog.channel_selector.selected_channels() == [1, 2]
        assert dialog.channel_selector.channel_checkboxes[2].text() == "CH3"
    finally:
        dialog.deleteLater()
        acoustic.deleteLater()
