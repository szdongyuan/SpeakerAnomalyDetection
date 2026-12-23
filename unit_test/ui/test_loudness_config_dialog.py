import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QCheckBox, QComboBox, QLabel

from ui.operation_sequence import (
    SUPPORTED_ANALYSIS_ITEMS,
    SUPPORTED_ANALYSIS_TYPES,
    OptionList,
)
from ui.ui_analysis_config.loudness_config_dialog import LoudnessConfigWindow


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class _ConfigManager:
    def __init__(self, config):
        self.config = config

    def load_config(self):
        return self.config

    def save_default_config(self, model_type, config):
        self.config[model_type] = config
        return True


def test_loudness_is_visible_and_dispatches_existing_config_dialog(qapp):
    config_name = "响度 (LOUD) 1"
    manager = _ConfigManager(
        {
            config_name: {
                "type": "LOUD",
                "analysis_channel": 1,
                "advanced": {"curve_y_unit": "phon"},
            }
        }
    )

    assert "LOUD" in SUPPORTED_ANALYSIS_TYPES
    assert "响度 (LOUD) " in SUPPORTED_ANALYSIS_ITEMS

    dialog = OptionList.create_config_dialog(
        SimpleNamespace(mic_channels=[0, 1], wav_channels=None, config=[]),
        None,
        manager,
        config_name,
        "LOUD",
        0,
    )

    assert isinstance(dialog, LoudnessConfigWindow)
    assert dialog.channel_selector.current_channel() == 1
    assert dialog.load_config["advanced"]["curve_y_unit"] == "phon"
    assert dialog.load_config["advanced"]["stationary_frame_duration_s"] == 0.1
    dialog.close()


def test_loudness_new_item_uses_code_defaults_without_local_default_file():
    sequence_config = SimpleNamespace(analysis_list={})
    fake_option_list = SimpleNamespace(
        config=[sequence_config],
        default_logger=SimpleNamespace(error=lambda *args, **kwargs: None),
    )

    OptionList.get_item_default_config(
        fake_option_list,
        "响度 (LOUD) ",
        "响度 (LOUD) 1",
    )

    config = sequence_config.analysis_list["响度 (LOUD) 1"]
    assert config["type"] == "LOUD"
    assert config["method"] == "time_varying_iso532_1"
    assert config["analysis_channel"] == 0
    assert config["advanced"]["curve_y_unit"] == "sone"
    assert config["curve_upper_value"] == 20.0


def test_loudness_default_merge_preserves_nested_defaults():
    merged = LoudnessConfigWindow.merge_with_defaults(
        {
            "analysis_channel": 2,
            "display": {"heatmaps": ["specific_loudness"]},
            "advanced": {"curve_y_unit": "phon"},
        }
    )

    assert merged["analysis_channel"] == 2
    assert merged["display"]["heatmaps"] == ["specific_loudness"]
    assert "summary_metrics" in merged["display"]
    assert merged["advanced"]["curve_y_unit"] == "phon"
    assert merged["advanced"]["stationary_hop_duration_s"] == 0.05


def test_loudness_restores_exceedance_controls_without_new_judgement(
    qapp,
):
    config_name = "响度 (LOUD) 1"
    manager = _ConfigManager(
        {
            config_name: {
                "type": "LOUD",
                "display": {
                    "summary_metrics": [
                        "steady_state_average_loudness",
                        "max_transient_loudness",
                        "specific_loudness_sum_sone",
                        "specific_loudness_summed_exceedance",
                    ]
                },
                "advanced": {
                    "specific_loudness_exceedance_threshold_sone_per_bark": 1.25,
                    "specific_loudness_exceedance_ref_line": "ref3",
                },
            }
        }
    )

    dialog = LoudnessConfigWindow(manager, config_name)
    checkbox_texts = {widget.text() for widget in dialog.findChildren(QCheckBox)}
    label_texts = {widget.text() for widget in dialog.findChildren(QLabel)}
    combo_items = {
        widget.itemText(index)
        for widget in dialog.findChildren(QComboBox)
        for index in range(widget.count())
    }

    assert "特征响度总贡献" not in checkbox_texts
    assert "特征响度超限总量" in checkbox_texts
    assert "参考曲线" in label_texts
    assert "参考曲线 (SSTS)" in combo_items
    panel = dialog.panel
    assert panel.show_specific_exceedance_box.isChecked()
    assert panel.specific_exceedance_ref_combo.currentData() == "ref3"
    assert panel.limit_metric_combo.count() == 3
    saved = dialog.get_default_config()
    assert "specific_loudness_summed_exceedance" in saved["display"]["summary_metrics"]
    assert saved["advanced"]["specific_loudness_exceedance_threshold_sone_per_bark"] == 1.25
    assert saved["advanced"]["specific_loudness_exceedance_ref_line"] == "ref3"
    panel.specific_exceedance_mode_combo.setCurrentIndex(1)
    assert not panel.specific_exceedance_threshold_spin.isHidden()
    assert dialog.get_default_config()["advanced"]["specific_loudness_exceedance_ref_line"] == ""
    panel.show_specific_exceedance_box.click()
    assert "specific_loudness_summed_exceedance" not in dialog.get_default_config()["display"]["summary_metrics"]
    dialog.close()


def test_profile_mode_follows_curve_or_exceedance(qapp):
    name = "响度 (LOUD) 1"
    metric = "specific_loudness_summed_exceedance"
    config = {
        "type": "LOUD",
        "display": {"curves": ["loudness_time"], "summary_metrics": [metric]},
        "advanced": {"specific_loudness_profile_mode": "max_loudness",
                     "specific_loudness_exceedance_ref_line": "ref3"},
    }
    dialog = LoudnessConfigWindow(_ConfigManager({name: config}), name)
    try:
        panel = dialog.panel
        mode = panel.specific_profile_mode_widget
        assert not panel.show_specific_profile_box.isChecked()
        assert panel.show_specific_exceedance_box.isChecked()
        assert not mode.isHidden()
        assert panel.specific_profile_mode_combo.currentData() == "max_loudness"
        panel.specific_profile_mode_combo.setCurrentIndex(
            panel.specific_profile_mode_combo.findData("steady_average"))
        saved = dialog.get_default_config()
        assert saved["advanced"]["specific_loudness_profile_mode"] == "steady_average"
        assert "specific_loudness_profile" not in saved["display"]["curves"]
        assert metric in saved["display"]["summary_metrics"]

        panel.show_specific_profile_box.click()
        assert not mode.isHidden()
        panel.show_specific_exceedance_box.click()
        assert not mode.isHidden()
        panel.show_specific_profile_box.click()
        assert mode.isHidden()
        panel.show_specific_exceedance_box.click()
        assert not mode.isHidden()
        assert panel.specific_profile_mode_combo.currentData() == "steady_average"
    finally:
        dialog.close()


def test_loudness_defaults_do_not_request_hidden_specific_contribution_metrics():
    summary_metrics = LoudnessConfigWindow.DEFAULT_CONFIG["display"]["summary_metrics"]

    assert "specific_loudness_sum_sone" not in summary_metrics
    assert "specific_loudness_summed_exceedance" not in summary_metrics


def test_loudness_threshold_ui_switches_between_curve_and_scalar(qapp):
    config_name = "响度 (LOUD) 1"
    manager = _ConfigManager(
        {
            config_name: {
                "type": "LOUD",
                "limit_checked": True,
                "limit_metric": "curve_y",
                "advanced": {"curve_y_unit": "sone"},
            }
        }
    )
    dialog = LoudnessConfigWindow(manager, config_name)
    panel = dialog.panel

    assert panel.limit_checked_box.text() == "阈值"
    assert panel.curve_threshold_widget.isHidden() is False
    assert panel.scalar_limit_widget.isHidden() is True
    assert panel.curve_threshold_widget.csv_mode_radio.text() == "CSV阈值曲线"
    assert panel.curve_threshold_widget.manual_mode_radio.text() == "手动设置"
    assert [
        panel.curve_threshold_widget.manual_input_combo.itemText(index)
        for index in range(panel.curve_threshold_widget.manual_input_combo.count())
    ] == ["编辑曲线", "固定值"]

    scalar_index = panel.limit_metric_combo.findData("steady_state_average")
    panel.limit_metric_combo.setCurrentIndex(scalar_index)

    assert panel.curve_threshold_widget.isHidden() is True
    assert panel.scalar_limit_widget.isHidden() is False
    dialog.close()


def test_loudness_legacy_fixed_limit_migrates_to_shared_threshold_config(qapp):
    config_name = "响度 (LOUD) 1"
    manager = _ConfigManager(
        {
            config_name: {
                "type": "LOUD",
                "limit_checked": True,
                "limit_metric": "curve_y",
                "curve_upper_enabled": True,
                "curve_upper_value": 12.5,
                "curve_lower_enabled": True,
                "curve_lower_value": 1.5,
                "advanced": {"curve_y_unit": "phon"},
            }
        }
    )
    dialog = LoudnessConfigWindow(manager, config_name)
    panel = dialog.panel
    threshold = panel.curve_threshold_widget

    assert threshold.current_limit_mode() == "manual"
    assert threshold.current_manual_input_mode() == "constant"
    assert threshold.constant_upper_spin.value() == pytest.approx(12.5)
    assert threshold.constant_lower_spin.value() == pytest.approx(1.5)
    assert threshold.constant_upper_spin.suffix() == " phon"

    saved = dialog.get_default_config()
    assert saved["limit_mode"] == "manual"
    assert saved["manual_input_mode"] == "constant"
    assert saved["constant_upper_value"] == pytest.approx(12.5)
    assert saved["constant_lower_value"] == pytest.approx(1.5)
    assert saved["curve_limit_unit"] == "phon"
    dialog.close()


@pytest.mark.parametrize("limit", [1.25, 1.23456789, 0.0000004, 1024])
def test_legacy_fixed_limit_roundtrips_without_default_reference(qapp, limit):
    key = "specific_loudness_exceedance_threshold_sone_per_bark"
    config = {"advanced": {key: limit},
              "display": {"summary_metrics": ["specific_loudness_summed_exceedance"]}}
    for _ in range(2):
        dialog = LoudnessConfigWindow(_ConfigManager({"LOUD": config}), "LOUD")
        try:
            assert dialog.panel.specific_exceedance_mode_combo.currentData() == "threshold"
            assert dialog.panel.show_specific_exceedance_box.isChecked()
            assert dialog.panel.specific_exceedance_threshold_spin.value() == limit
            assert dialog.panel.validate_limits()
            config = dialog.get_default_config()
            assert config["advanced"][key] == limit
            assert config["advanced"]["specific_loudness_exceedance_ref_line"] == ""
        finally:
            dialog.close()


@pytest.mark.parametrize("limit", [1.23456789, "1.234567890"])
def test_specific_limit_changes_only_when_edited(qapp, monkeypatch, limit):
    key = "specific_loudness_exceedance_threshold_sone_per_bark"
    ref_key = "specific_loudness_exceedance_ref_line"
    config = {"advanced": {key: limit, ref_key: "ref3"},
              "display": {"summary_metrics": ["specific_loudness_summed_exceedance"]}}
    dialog = LoudnessConfigWindow(_ConfigManager({"LOUD": config}), "LOUD")
    try:
        panel = dialog.panel
        assert dialog.get_default_config()["advanced"][key] == limit
        panel.show_specific_exceedance_box.click()
        assert dialog.get_default_config()["advanced"][key] == limit
        panel.show_specific_exceedance_box.click()
        mode = panel.specific_exceedance_mode_combo
        mode.setCurrentIndex(mode.findData("threshold"))
        QTest.keyClick(panel.specific_exceedance_threshold_spin, Qt.Key_Return)
        assert dialog.get_default_config()["advanced"][key] == limit

        monkeypatch.setattr("ui.ui_analysis_config.loudness_config_dialog.MessageBox.warning", lambda *args: None)
        panel.specific_exceedance_threshold_spin.setValue(0)
        assert not panel.validate_limits()
        panel.specific_exceedance_threshold_spin.setValue(1.234568)
        assert panel.validate_limits()
        saved = dialog.get_default_config()["advanced"]
        assert saved[key] == 1.234568
        assert saved[ref_key] == ""
    finally:
        dialog.close()
