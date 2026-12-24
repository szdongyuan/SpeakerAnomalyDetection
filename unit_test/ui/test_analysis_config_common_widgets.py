import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QSizePolicy, QWidget, QVBoxLayout

from consts.harmonic_detection_consts import (
    HARMONIC_DETECTION_METHOD_FOURIER,
    HARMONIC_DETECTION_METHOD_KEY,
    HARMONIC_DETECTION_METHOD_SYNCHRONOUS,
)
from ui.ui_analysis_config.common_widgets import (
    ChannelSelectorWidget,
    GoldenSampleWidget,
    HarmonicDetectionMethodSelectorWidget,
    HarmonicSelectorWidget,
    OctaveSmoothingSelectorWidget,
    SemanticAnalysisConfigDialogBase,
    TimeSmoothingWidget,
    WeightingSelectorWidget,
)


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def test_channel_selector_uses_available_channel(qapp):
    widget = ChannelSelectorWidget({"analysis_channel": "2"}, [0, 2, 4])

    assert widget.current_channel() == 2
    assert widget.get_config() == {"analysis_channel": 2}


@pytest.mark.parametrize(
    ("cfg", "available_channels", "expected"),
    [
        ({"analysis_channel": "bad"}, [3, 5], 3),
        ({"analysis_channel": 4}, [0, 1], 0),
        ({}, [], 0),
        (None, None, 0),
    ],
)
def test_channel_selector_falls_back_safely(qapp, cfg, available_channels, expected):
    widget = ChannelSelectorWidget(cfg, available_channels)

    assert widget.current_channel() == expected


def test_weighting_selector_saves_z_for_none_display(qapp):
    widget = WeightingSelectorWidget({"weighting": "Z（None）"}, allowed_options=("Z", "A", "C"), default="A")

    assert widget.combo_box.currentText() == "Z（None）"
    assert widget.current_weighting() == "Z"
    assert widget.get_config() == {"weighting": "Z"}


def test_weighting_selector_respects_allowed_options(qapp):
    widget = WeightingSelectorWidget({"weighting": "B"}, allowed_options=("Z", "A", "C"), default="A")

    assert widget.current_weighting() == "A"


def test_harmonic_detection_method_selector_defaults_to_synchronous(qapp):
    widget = HarmonicDetectionMethodSelectorWidget({})

    assert widget.combo_box.currentText() == "同步检波"
    assert widget.current_method() == HARMONIC_DETECTION_METHOD_SYNCHRONOUS
    assert widget.get_config() == {HARMONIC_DETECTION_METHOD_KEY: HARMONIC_DETECTION_METHOD_SYNCHRONOUS}


def test_harmonic_detection_method_selector_loads_fourier(qapp):
    widget = HarmonicDetectionMethodSelectorWidget({HARMONIC_DETECTION_METHOD_KEY: "fourier"})

    assert widget.combo_box.currentText() == "傅里叶变换"
    assert widget.current_method() == HARMONIC_DETECTION_METHOD_FOURIER
    assert widget.get_config() == {HARMONIC_DETECTION_METHOD_KEY: HARMONIC_DETECTION_METHOD_FOURIER}


def test_harmonic_detection_method_selector_normalizes_invalid_saved_value(qapp):
    widget = HarmonicDetectionMethodSelectorWidget({HARMONIC_DETECTION_METHOD_KEY: "bad"})

    assert widget.current_method() == HARMONIC_DETECTION_METHOD_SYNCHRONOUS


def test_octave_smoothing_selector_reads_explicit_key(qapp):
    widget = OctaveSmoothingSelectorWidget({"octave_smoothing": 3})

    assert widget.current_octave_smoothing() == 3
    assert widget.get_config() == {"octave_smoothing": 3}


def test_octave_smoothing_selector_reads_legacy_smooth_checked(qapp):
    widget = OctaveSmoothingSelectorWidget({"smooth_checked": True})

    assert widget.current_octave_smoothing() == 6


def test_octave_smoothing_selector_supports_option_subset(qapp):
    widget = OctaveSmoothingSelectorWidget({"octave_smoothing": 12}, allowed_options=(0, 3, 6), default=0)

    assert widget.current_octave_smoothing() == 0


def test_time_smoothing_widget_outputs_legacy_keys(qapp):
    widget = TimeSmoothingWidget(
        {
            "smooth_enabled": True,
            "smooth_unit": "points",
            "smooth_time_sec": 0.125,
            "smooth_points": 32,
            "smooth_algo": 3,
        }
    )

    assert widget.get_config() == {
        "smooth_enabled": True,
        "smooth_unit": "points",
        "smooth_time_sec": 0.125,
        "smooth_points": 32,
        "smooth_algo": 3,
    }
    assert widget.time_spin.isHidden() is True
    assert widget.points_spin.isHidden() is False


def test_time_smoothing_widget_can_hide_algorithm(qapp):
    widget = TimeSmoothingWidget({"smooth_enabled": True}, show_algorithm=False)

    assert "smooth_algo" not in widget.get_config()


def test_golden_sample_widget_renders_vertical_display_checkboxes(qapp):
    widget = GoldenSampleWidget(
        {
            "golden_sample_checked": True,
            "golden_sample_display_modes": ["deviation", "envelope"],
        }
    )

    assert not hasattr(widget, "display_mode_combo")
    assert widget.deviation_checkbox.text() == "偏差曲线（测试 − 黄金）"
    assert widget.envelope_checkbox.text() == "测试曲线 + 黄金样本上下框线"
    assert widget.deviation_checkbox.isChecked()
    assert widget.envelope_checkbox.isChecked()
    assert widget.display_modes() == ("deviation", "envelope")
    assert widget.limit_value_semantics() == "offset"
    assert widget.layout().indexOf(widget.enabled_checkbox) == 0
    assert widget.display_label_layout.indexOf(widget.display_label) == 0
    assert widget.display_options_layout.indexOf(widget.deviation_checkbox) == 0
    assert widget.display_options_layout.indexOf(widget.envelope_checkbox) == 1


def test_golden_sample_widget_hides_display_rows_when_disabled(qapp):
    widget = GoldenSampleWidget(
        {
            "golden_sample_checked": False,
            "golden_sample_display_modes": ["deviation", "envelope"],
        }
    )

    assert widget.enabled_checkbox.isHidden() is False
    assert widget.display_label.isHidden() is True
    assert widget.deviation_checkbox.isHidden() is True
    assert widget.envelope_checkbox.isHidden() is True


def test_golden_sample_widget_shows_indented_display_rows_when_enabled(qapp):
    widget = GoldenSampleWidget({"golden_sample_checked": True})

    assert widget.display_label.isHidden() is False
    assert widget.deviation_checkbox.isHidden() is False
    assert widget.envelope_checkbox.isHidden() is False
    assert widget.display_label_layout.contentsMargins().left() == 16
    assert widget.display_options_layout.contentsMargins().left() == 32


def test_golden_sample_widget_visibility_toggle_preserves_display_selection(qapp):
    widget = GoldenSampleWidget(
        {
            "golden_sample_checked": True,
            "golden_sample_display_modes": ["deviation", "envelope"],
        }
    )

    widget.show()
    qapp.processEvents()
    enabled_height = widget.sizeHint().height()

    widget.enabled_checkbox.setChecked(False)
    qapp.processEvents()

    assert widget.display_label.isHidden() is True
    assert widget.deviation_checkbox.isHidden() is True
    assert widget.envelope_checkbox.isHidden() is True
    assert widget.display_modes() == ("deviation", "envelope")
    assert widget.limit_value_semantics() == "bounds"
    disabled_height = widget.sizeHint().height()
    assert disabled_height < enabled_height

    widget.enabled_checkbox.setChecked(True)

    qapp.processEvents()
    assert widget.display_label.isHidden() is False
    assert widget.deviation_checkbox.isHidden() is False
    assert widget.envelope_checkbox.isHidden() is False
    assert widget.deviation_checkbox.isEnabled() is True
    assert widget.envelope_checkbox.isEnabled() is True
    assert widget.display_modes() == ("deviation", "envelope")
    assert widget.sizeHint().height() == enabled_height
    widget.hide()


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({}, ("deviation",)),
        ({"golden_sample_display_modes": []}, ("deviation",)),
        ({"golden_sample_display_modes": ["unsupported", 1]}, ("deviation",)),
        ({"golden_sample_display_mode": "deviation"}, ("deviation",)),
        ({"golden_sample_display_mode": "envelope"}, ("envelope",)),
        (
            {
                "golden_sample_display_modes": [
                    "envelope",
                    "unsupported",
                    "deviation",
                    "envelope",
                    1,
                ],
                "golden_sample_display_mode": "envelope",
            },
            ("deviation", "envelope"),
        ),
        (
            {
                "golden_sample_display_modes": ["unsupported", 1],
                "golden_sample_display_mode": "envelope",
            },
            ("envelope",),
        ),
    ],
)
def test_golden_sample_widget_normalizes_new_legacy_and_invalid_modes(qapp, config, expected):
    widget = GoldenSampleWidget(config)

    assert widget.display_modes() == expected


def test_golden_sample_widget_writes_authoritative_plural_selection(qapp):
    widget = GoldenSampleWidget(
        {
            "golden_sample_checked": True,
            "golden_sample_display_modes": ["envelope", "deviation"],
            "golden_sample_display_mode": "envelope",
        }
    )

    assert widget.get_config() == {
        "golden_sample_checked": True,
        "golden_sample_display_modes": ["deviation", "envelope"],
    }


def test_golden_sample_widget_disabled_empty_selection_persists_default(qapp):
    widget = GoldenSampleWidget({"golden_sample_checked": False})
    widget.deviation_checkbox.setChecked(False)
    widget.envelope_checkbox.setChecked(False)

    assert widget.get_config() == {
        "golden_sample_checked": False,
        "golden_sample_display_modes": ["deviation"],
    }


def test_golden_sample_widget_enabled_empty_selection_warns_and_is_invalid(qapp, monkeypatch):
    from ui.ui_analysis_config import common_widgets

    warnings = []
    monkeypatch.setattr(
        common_widgets.MessageBox,
        "warning",
        lambda *args, **kwargs: warnings.append(args),
    )
    widget = GoldenSampleWidget({"golden_sample_checked": True})
    widget.deviation_checkbox.setChecked(False)
    widget.envelope_checkbox.setChecked(False)

    assert widget.validation_error() == "请至少选择一种黄金样本显示方式。"
    assert widget.validate() is False
    assert warnings[-1][1:] == ("设置警告", "请至少选择一种黄金样本显示方式。")


def test_golden_sample_widget_limit_semantics_follow_selected_modes(qapp):
    widget = GoldenSampleWidget({"golden_sample_checked": True})

    assert widget.display_modes() == ("deviation",)
    assert widget.limit_value_semantics() == "bounds"
    widget.deviation_checkbox.setChecked(False)
    widget.envelope_checkbox.setChecked(True)
    assert widget.display_modes() == ("envelope",)
    assert widget.limit_value_semantics() == "offset"
    widget.deviation_checkbox.setChecked(True)
    assert widget.display_modes() == ("deviation", "envelope")
    assert widget.limit_value_semantics() == "offset"


def test_harmonic_selector_filters_to_range(qapp):
    widget = HarmonicSelectorWidget({"selected_labels": [1, 2, "3", 40]}, start_order=2, end_order=35)

    assert widget.selected_labels() == [2, 3]
    assert widget.get_config() == {"selected_labels": [2, 3], "all_checked": False}


def test_harmonic_selector_all_checked_selects_range(qapp):
    widget = HarmonicSelectorWidget({"selected_labels": [10], "all_checked": True}, start_order=10, end_order=12)

    assert widget.selected_labels() == [10, 11, 12]
    assert widget.all_checked() is True
    assert widget.scroll_area.isEnabled() is False


def test_harmonic_selector_toggle_label_updates_selection(qapp):
    widget = HarmonicSelectorWidget({"selected_labels": [2]}, start_order=2, end_order=3)
    first_label = widget.box_layout.itemAt(0).widget()

    first_label.mousePressEvent(None)

    assert widget.selected_labels() == []
    assert first_label.text().startswith("  ")


def _filler_widget(min_height=120):
    widget = QWidget()
    widget.setMinimumHeight(min_height)
    layout = QVBoxLayout(widget)
    layout.addWidget(ChannelSelectorWidget({"analysis_channel": 0}, [0]))
    return widget


def test_golden_sample_widget_toggle_refreshes_semantic_section_height(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    golden = GoldenSampleWidget(
        {
            "golden_sample_checked": True,
            "golden_sample_display_modes": ["deviation", "envelope"],
        }
    )
    dialog.add_semantic_section("reference", widget=golden)
    dialog.resize(630, 520)
    dialog.show()
    qapp.processEvents()

    section = dialog._semantic_sections["reference"]
    initial_dialog_size = dialog.size()
    expanded_heights = (
        golden.minimumHeight(),
        section.minimumHeight(),
        dialog.section_container.minimumHeight(),
    )

    golden.enabled_checkbox.setChecked(False)
    qapp.processEvents()

    collapsed_heights = (
        golden.minimumHeight(),
        section.minimumHeight(),
        dialog.section_container.minimumHeight(),
    )
    assert all(collapsed < expanded for collapsed, expanded in zip(collapsed_heights, expanded_heights))
    assert section.minimumHeight() > golden.sizeHint().height()
    assert dialog.size() == initial_dialog_size
    assert golden.display_modes() == ("deviation", "envelope")

    golden.enabled_checkbox.setChecked(True)
    qapp.processEvents()

    assert (
        golden.minimumHeight(),
        section.minimumHeight(),
        dialog.section_container.minimumHeight(),
    ) == expanded_heights
    assert dialog.size() == initial_dialog_size
    assert golden.display_modes() == ("deviation", "envelope")
    dialog.close()


def test_appended_golden_sample_widget_refreshes_semantic_section_height(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    dialog.add_semantic_section("reference", widget=_filler_widget(40))
    golden = GoldenSampleWidget({"golden_sample_checked": True})
    dialog.add_or_append_semantic_widget("reference", golden)
    dialog.resize(630, 520)
    dialog.show()
    qapp.processEvents()

    section = dialog._semantic_sections["reference"]
    expanded_section_height = section.minimumHeight()
    expanded_container_height = dialog.section_container.minimumHeight()
    initial_dialog_size = dialog.size()

    golden.enabled_checkbox.setChecked(False)
    qapp.processEvents()

    assert section.minimumHeight() < expanded_section_height
    assert dialog.section_container.minimumHeight() < expanded_container_height
    assert dialog.size() == initial_dialog_size
    dialog.close()


@pytest.mark.parametrize("insertion_path", ["direct", "append"])
def test_semantic_dialog_binds_size_hint_changed_once(qapp, insertion_path):
    class CountingSemanticDialog(SemanticAnalysisConfigDialogBase):
        def __init__(self):
            self.refresh_calls = 0
            super().__init__()

        def _refresh_section_container_minimum_height(self):
            self.refresh_calls += 1
            return super()._refresh_section_container_minimum_height()

    dialog = CountingSemanticDialog()
    golden = GoldenSampleWidget({"golden_sample_checked": True})
    if insertion_path == "direct":
        dialog.add_semantic_section("reference", widget=golden)
    else:
        dialog.add_semantic_section("reference", widget=_filler_widget(40))
        dialog.add_or_append_semantic_widget("reference", golden)

    dialog.refresh_calls = 0
    golden.size_hint_changed.emit()

    assert dialog.refresh_calls == 1


def test_semantic_dialog_refresh_respects_nested_group_size_hint(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    nested = QWidget()
    layout = QVBoxLayout(nested)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(_filler_widget(80))
    layout.addWidget(_filler_widget(80))
    dialog.add_semantic_section("compute", widget=nested)
    dialog.show()
    qapp.processEvents()

    dialog._refresh_section_container_minimum_height()

    assert dialog._semantic_sections["compute"].height() >= (
        dialog._semantic_sections["compute"].layout().sizeHint().height()
    )
    dialog.close()


def test_semantic_dialog_refresh_protected_maximum_height(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    capped = QWidget()
    capped_layout = QVBoxLayout(capped)
    capped_layout.addWidget(_filler_widget(80))
    capped_layout.addWidget(_filler_widget(80))
    capped.setMaximumHeight(64)
    dialog.add_semantic_section("compute", widget=capped)
    dialog.show()
    qapp.processEvents()

    dialog._refresh_section_container_minimum_height()

    assert capped.maximumHeight() == 64
    assert capped.minimumHeight() <= capped.maximumHeight()
    dialog.close()


def test_semantic_dialog_refresh_protected_fixed_height(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    fixed = _filler_widget(80)
    fixed.setFixedHeight(64)
    dialog.add_semantic_section("compute", widget=fixed)
    dialog.show()
    qapp.processEvents()

    dialog._refresh_section_container_minimum_height()

    assert fixed.height() == 64
    assert fixed.minimumHeight() == 64
    assert fixed.maximumHeight() == 64
    dialog.close()


def test_semantic_dialog_refresh_protected_fixed_vertical_policy(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    fixed_policy = _filler_widget(80)
    fixed_policy.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
    dialog.add_semantic_section("compute", widget=fixed_policy)
    dialog.show()
    qapp.processEvents()

    dialog._refresh_section_container_minimum_height()

    assert fixed_policy.sizePolicy().verticalPolicy() == QSizePolicy.Fixed
    dialog.close()


def test_semantic_dialog_refresh_protected_visible_container_height(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    dialog.add_semantic_section("input", widget=_filler_widget(90))
    dialog.add_semantic_section("compute", widget=_filler_widget(110))
    dialog.add_semantic_section("display", widget=_filler_widget(100))
    dialog.show()
    qapp.processEvents()

    dialog._refresh_section_container_minimum_height()

    visible_sections = [section for section in dialog._semantic_sections.values() if section.isVisible()]
    expected = sum(section.sizeHint().height() for section in visible_sections)
    expected += dialog.section_layout.spacing() * max(0, len(visible_sections) - 1)
    assert dialog.section_container.minimumHeight() >= expected - 2
    dialog.close()


def test_semantic_dialog_registers_only_added_groups(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    dialog.add_semantic_section("input", widget=_filler_widget())
    dialog.add_semantic_section("compute", widget=_filler_widget())
    dialog.add_semantic_section("judgment", title="判定参数", widget=_filler_widget())

    assert dialog.semantic_group_keys() == ["input", "compute", "judgment"]
    assert set(dialog._semantic_nav_buttons) == {"input", "compute", "judgment"}
    assert dialog.current_semantic_group_key() == "input"
    assert dialog._semantic_nav_buttons["input"].isChecked() is True


def test_semantic_dialog_scrollbars_are_available_when_content_overflows(qapp):
    dialog = SemanticAnalysisConfigDialogBase()

    wide = _filler_widget()
    wide.setMinimumWidth(1000)
    dialog.add_semantic_section("input", widget=wide)
    dialog.resize(670, 500)
    dialog.show()
    qapp.processEvents()
    assert dialog.section_scroll_area.horizontalScrollBarPolicy() == Qt.ScrollBarAsNeeded
    assert dialog.section_scroll_area.horizontalScrollBar().maximum() > 0
    assert dialog.semantic_ok_btn.isVisible()
    dialog.close()
    assert dialog.section_scroll_area.verticalScrollBarPolicy() == Qt.ScrollBarAsNeeded


def test_semantic_dialog_rejects_duplicate_group_keys(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    dialog.add_semantic_section("input", widget=_filler_widget())

    with pytest.raises(ValueError):
        dialog.add_semantic_section("input", widget=_filler_widget())


def test_semantic_dialog_nav_click_updates_active_group(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    dialog.add_semantic_section("input", widget=_filler_widget())
    dialog.add_semantic_section("compute", widget=_filler_widget())

    dialog.scroll_to_semantic_section("compute")

    assert dialog.current_semantic_group_key() == "compute"
    assert dialog._semantic_nav_buttons["compute"].isChecked() is True
    assert dialog._semantic_nav_buttons["input"].isChecked() is False


def test_semantic_dialog_sections_are_collapsible_and_expanded_by_default(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    dialog.add_semantic_section("compute", widget=_filler_widget())

    assert dialog.is_semantic_section_collapsed("compute") is False
    assert dialog._semantic_section_contents["compute"].isHidden() is False

    dialog.toggle_semantic_section("compute")

    assert dialog.is_semantic_section_collapsed("compute") is True
    assert dialog._semantic_section_contents["compute"].isHidden() is True
    assert dialog._semantic_section_indicators["compute"].text() == ">"

    dialog.set_semantic_section_collapsed("compute", False)

    assert dialog.is_semantic_section_collapsed("compute") is False
    assert dialog._semantic_section_contents["compute"].isHidden() is False
    assert dialog._semantic_section_indicators["compute"].text() == "v"


def test_semantic_dialog_scroll_sync_updates_active_group(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    dialog.add_semantic_section("input", widget=_filler_widget(200))
    dialog.add_semantic_section("compute", widget=_filler_widget(200))
    dialog.add_semantic_section("judgment", widget=_filler_widget(200))
    dialog.resize(500, 260)
    dialog.show()
    qapp.processEvents()

    judgment_y = dialog._semantic_sections["judgment"].y()
    dialog.section_scroll_area.verticalScrollBar().setValue(judgment_y)
    qapp.processEvents()

    assert dialog.current_semantic_group_key() == "judgment"
    assert dialog._semantic_nav_buttons["judgment"].isChecked() is True


def test_editor_header_tracks_title_and_closes_through_cancel(qapp):
    from PyQt5.QtWidgets import QToolButton

    dialog = SemanticAnalysisConfigDialogBase()
    dialog.setWindowTitle("Custom FFT")
    calls = []
    dialog.set_semantic_button_callbacks(cancel_callback=lambda: calls.append("cancel"))
    header = dialog.layout().menuBar()
    assert dialog.windowFlags() & Qt.FramelessWindowHint
    assert header.title.text() == "Custom FFT"
    header.findChild(QToolButton, "DialogClose").click()
    assert calls == ["cancel"]
    dialog.close()


def test_semantic_dialog_footer_buttons_call_callbacks(qapp):
    dialog = SemanticAnalysisConfigDialogBase()
    calls = []
    dialog.set_semantic_button_callbacks(
        default_callback=lambda: calls.append("default"),
        restore_callback=lambda: calls.append("restore"),
        ok_callback=lambda: calls.append("ok"),
        cancel_callback=lambda: calls.append("cancel"),
    )

    dialog.semantic_default_btn.click()
    dialog.semantic_restore_btn.click()
    dialog.semantic_cancel_btn.click()
    dialog.semantic_ok_btn.click()

    assert calls == ["default", "restore", "cancel", "ok"]
