import ast
import copy
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtCore import QEvent, QObject, QPoint, Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from consts.acoustic_analysis.curve_style_consts import PLOT_VIEW_DIALOG_WIDTH
from ui.ui_analysis_config.common_widgets import SemanticAnalysisConfigDialogBase


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


def _new_dialog(width, height):
    dialog = SemanticAnalysisConfigDialogBase()
    dialog.apply_semantic_dialog_size(500, 260)
    dialog.resize(width, height)
    return dialog


def _fixed_input(width):
    field = QLineEdit()
    field.setFixedWidth(width)
    return field


def _fixed_control(width, height):
    control = QWidget()
    control.setFixedSize(width, height)
    return control


def _add_field_section(dialog, group, field):
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(field)
    dialog.add_semantic_section(group, widget=row)


def _baseline(dialog):
    dialog.ensurePolished()
    dialog._root_layout.invalidate()
    dialog._root_layout.activate()
    return (
        dialog.size(),
        dialog.nav_widget.width(),
        dialog.section_scroll_area.width(),
        dialog.minimumWidth(),
    )


def _horizontal_chrome(dialog):
    margins = dialog._root_layout.contentsMargins()
    return (
        margins.left() + margins.right()
        + dialog.nav_widget.width() + dialog._content_layout.spacing()
    )


def _field_form_width(dialog, group, field):
    content_layout = dialog._semantic_section_contents[group].layout()
    margins = content_layout.contentsMargins()
    return field.minimumWidth() + margins.left() + margins.right()


def _frame_width(area):
    return area.width() - area.maximumViewportSize().width()


def _assert_field_fits(area, field):
    assert field.isVisible()
    assert field.width() == field.minimumWidth()
    assert field.mapTo(area.viewport(), QPoint()).x() + field.width() <= area.viewport().width()


@pytest.mark.parametrize("width", [520, 680, 920])
def test_opening_width_grows_only_by_right_pane_shortfall(qapp, width):
    dialog = _new_dialog(520, 400)
    field = _fixed_input(464)
    _add_field_section(dialog, "compute", field)
    area = dialog.section_scroll_area

    _baseline(dialog)
    required_outer_width = _field_form_width(dialog, "compute", field) + _frame_width(area)
    if width == 680:
        width = required_outer_width + _horizontal_chrome(dialog)
    dialog.resize(width, 400)
    initial_size, initial_nav, initial_outer, initial_minimum = _baseline(dialog)
    increase = max(0, required_outer_width - initial_outer)

    try:
        dialog.show()
        qapp.processEvents()
        assert dialog.width() == initial_size.width() + increase
        assert area.width() == initial_outer + increase
        assert dialog.height() == initial_size.height()
        assert dialog.nav_widget.width() == initial_nav
        assert dialog.minimumWidth() == initial_minimum
        _assert_field_fits(area, field)
    finally:
        dialog.close()


def test_opening_width_measures_mutually_exclusive_rows(qapp):
    class ModeFields(QWidget):
        def opening_visibility_cases(self):
            return (
                {narrow: True, wide: False},
                {narrow: False, wide: True},
            )

    dialog = _new_dialog(520, 400)
    card = ModeFields()
    layout = QVBoxLayout(card)
    layout.setContentsMargins(0, 0, 0, 0)
    modes = QHBoxLayout()
    narrow_mode = QRadioButton("Narrow")
    wide_mode = QRadioButton("Wide")
    modes.addWidget(narrow_mode)
    modes.addWidget(wide_mode)
    layout.addLayout(modes)
    row = QHBoxLayout()
    narrow = _fixed_input(180)
    wide = _fixed_input(440)
    unavailable = _fixed_input(900)
    for field in (narrow, wide, unavailable):
        row.addWidget(field)
    layout.addLayout(row)
    narrow_mode.setChecked(True)
    wide.hide()
    unavailable.hide()
    dialog.add_semantic_section("compute", widget=card)
    changes = []

    def change_mode(wide_selected):
        changes.append(wide_selected)
        narrow.setVisible(not wide_selected)
        wide.setVisible(wide_selected)

    wide_mode.toggled.connect(change_mode)
    area = dialog.section_scroll_area
    _baseline(dialog)
    expected_outer_width = _field_form_width(dialog, "compute", wide) + _frame_width(area)
    initial_group = dialog.current_semantic_group_key()

    try:
        dialog.show()
        qapp.processEvents()
        assert area.width() == expected_outer_width
        assert narrow_mode.isChecked()
        assert not wide_mode.isChecked()
        assert wide.isHidden()
        assert unavailable.isHidden()
        assert changes == []
        assert dialog.current_semantic_group_key() == initial_group
        assert dialog._semantic_nav_buttons[initial_group].isChecked()
        _assert_field_fits(area, narrow)

        wide_mode.click()
        qapp.processEvents()
        assert narrow.isHidden()
        _assert_field_fits(area, wide)
        assert area.width() == expected_outer_width
    finally:
        dialog.close()


@pytest.mark.parametrize("independent_overflow", [False, True])
def test_opening_width_tracks_scrollbar_for_each_reachable_layout(qapp, independent_overflow):
    def create_dialog(width):
        dialog = _new_dialog(width, 330)
        wide = _fixed_control(440, 40)
        tall = _fixed_control(240, 480)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(wide)
        row.addWidget(tall)
        tall.hide()
        dialog.add_semantic_section("compute", layout=row)
        if independent_overflow:
            overflow = _fixed_control(200, 480)
            _add_field_section(dialog, "output", overflow)
        return dialog, wide, tall

    reference, reference_wide, reference_tall = create_dialog(1000)
    try:
        reference.show()
        qapp.processEvents()
        reference_area = reference.section_scroll_area
        wide_chrome = reference_area.width() - reference_area.viewport().width()
        assert reference_area.verticalScrollBar().isVisible() is independent_overflow
        _assert_field_fits(reference_area, reference_wide)
        reference_wide.hide()
        reference_tall.show()
        reference._refresh_section_container_minimum_height()
        qapp.processEvents()
        assert reference_area.verticalScrollBar().isVisible()
    finally:
        reference.close()

    dialog, wide, tall = create_dialog(520)
    dialog.add_opening_visibility_cases(
        {wide: True, tall: False},
        {wide: False, tall: True},
    )
    area = dialog.section_scroll_area
    required_outer = _field_form_width(dialog, "compute", wide) + wide_chrome
    try:
        dialog.show()
        qapp.processEvents()
        assert area.verticalScrollBarPolicy() == Qt.ScrollBarAsNeeded
        assert area.verticalScrollBar().isVisible() is independent_overflow
        assert area.width() == required_outer
        _assert_field_fits(area, wide)
        assert tall.isHidden()
        wide.hide()
        tall.show()
        dialog._refresh_section_container_minimum_height()
        qapp.processEvents()
        assert area.verticalScrollBar().isVisible()
        assert area.width() == required_outer
        _assert_field_fits(area, tall)
    finally:
        dialog.close()


def test_opening_width_tracks_scrollbar_with_wrapped_text(qapp):
    def create_dialog(width):
        dialog = _new_dialog(width, 300)
        wide = _fixed_input(440)
        _add_field_section(dialog, "compute", wide)
        text = QLabel("Settings apply to the selected analysis channel only. " * 24)
        text.setWordWrap(True)
        text.setMaximumWidth(wide.minimumWidth())
        dialog.add_semantic_section("output", widget=text)
        return dialog, wide, text

    reference, _, reference_text = create_dialog(1000)
    try:
        reference.show()
        qapp.processEvents()
        reference_area = reference.section_scroll_area
        assert reference_text.heightForWidth(300) > reference_text.heightForWidth(440)
        assert reference_area.verticalScrollBar().isVisible()
        wide_chrome = reference_area.width() - reference_area.viewport().width()
    finally:
        reference.close()

    dialog, wide, _ = create_dialog(520)
    try:
        dialog.show()
        qapp.processEvents()
        area = dialog.section_scroll_area
        assert area.verticalScrollBar().isVisible()
        assert area.width() == _field_form_width(dialog, "compute", wide) + wide_chrome
        _assert_field_fits(area, wide)
    finally:
        dialog.close()


def test_opening_width_keeps_caller_width_on_show_and_modal_reopen(qapp):
    dialog = _new_dialog(620, 400)
    field = _fixed_input(460)
    _add_field_section(dialog, "compute", field)
    area = dialog.section_scroll_area
    _baseline(dialog)
    chrome = _horizontal_chrome(dialog)
    required_outer = _field_form_width(dialog, "compute", field) + _frame_width(area)

    try:
        dialog.resize(920, 400)
        dialog.show()
        qapp.processEvents()
        assert dialog.width() == 920
        assert area.width() == 920 - chrome
        _assert_field_fits(area, field)
        dialog.hide()

        modal_geometry = []

        def capture_modal_geometry():
            modal_geometry.append((dialog.width(), area.width(), field.width()))
            dialog.reject()

        QTimer.singleShot(0, capture_modal_geometry)
        dialog.resize(520, 400)
        dialog.exec_()

        expected_outer = max(520 - chrome, required_outer)
        assert modal_geometry == [(expected_outer + chrome, expected_outer, field.minimumWidth())]
    finally:
        dialog.close()

    empty_dialog = _new_dialog(520, 400)
    try:
        empty_dialog.show()
        qapp.processEvents()
        assert empty_dialog.width() == 520
    finally:
        empty_dialog.close()


def test_opening_width_preserves_scroll_position_and_active_group_on_reopen(qapp):
    dialog = _new_dialog(640, 330)
    for group in ("input", "compute", "display", "output"):
        _add_field_section(dialog, group, _fixed_control(210, 235))
    folded = _fixed_control(460, 300)
    layout = dialog._semantic_section_contents["input"].layout()
    layout.addWidget(folded)
    folded.hide()
    dialog.add_opening_visibility_cases({folded: True})
    bar = dialog.section_scroll_area.verticalScrollBar()
    try:
        dialog.show()
        qapp.processEvents()
        bar.setValue(dialog._semantic_sections["display"].y())
        initial_position = bar.value()
        initial_group = dialog.current_semantic_group_key()
        assert initial_position > 0
        assert initial_group == "display"
        dialog.hide()

        reopened = []

        def capture_scroll_position():
            position = bar.value()
            group = dialog.current_semantic_group_key()
            checked = dialog._semantic_nav_buttons[initial_group].isChecked()
            bar.setValue(0)
            reopened.append((
                position,
                bar.maximum(),
                group,
                checked,
                folded.isHidden(),
                dialog.current_semantic_group_key(),
            ))
            dialog.reject()

        QTimer.singleShot(0, capture_scroll_position)
        dialog.exec_()
        [(position, maximum, group, checked, hidden, group_after_scroll)] = reopened
        assert maximum >= initial_position
        assert position == initial_position
        assert group == initial_group
        assert checked
        assert hidden
        assert group_after_scroll == "input"
    finally:
        dialog.close()


@pytest.mark.parametrize("entry", ["show", "open", "exec_", "exec", "setVisible"])
def test_opening_width_failure_propagates_and_restores_state(qapp, monkeypatch, entry):
    class FailingProvider(QWidget):
        def opening_visibility_cases(self):
            measurements.append(self)
            if fail:
                # A layout change can move the scroll bar before a provider fails.
                bar.setValue(0)
                raise RuntimeError("opening layout failed")
            return ({field: True},)

    dialog = _new_dialog(640, 330)
    area = dialog.section_scroll_area
    bar = area.verticalScrollBar()
    provider = FailingProvider()
    layout = QHBoxLayout(provider)
    field = _fixed_input(480)
    layout.addWidget(field)
    field.hide()
    dialog.add_semantic_section("input", widget=provider)
    for group in ("compute", "display", "output"):
        _add_field_section(dialog, group, _fixed_control(210, 235))

    measurements = []
    fail = False
    unhandled = []
    monkeypatch.setattr(sys, "excepthook", lambda *error: unhandled.append(error))
    timer = QTimer()
    timer.setSingleShot(True)
    open_dialog = getattr(dialog, entry)
    args = (True,) if entry == "setVisible" else ()

    try:
        dialog.show()
        qapp.processEvents()
        bar.setValue(dialog._semantic_sections["display"].y())
        position = bar.value()
        assert position > 0
        assert dialog.current_semantic_group_key() == "display"
        dialog.hide()
        initial_size = dialog.size()
        initial_minimum = dialog.section_container.minimumSize()
        initial_policy = area.verticalScrollBarPolicy()

        fail = True
        # A broken modal entry can enter its event loop before propagating the error.
        timer.timeout.connect(qapp.exit)
        timer.start(0)
        with pytest.raises(RuntimeError, match="opening layout failed"):
            open_dialog(*args)
        timer.stop()
        timer.timeout.disconnect(qapp.exit)

        assert unhandled == []
        assert dialog.isHidden()
        assert field.isHidden()
        assert dialog.size() == initial_size
        assert dialog.section_container.minimumSize() == initial_minimum
        assert area.verticalScrollBarPolicy() == initial_policy
        assert bar.value() == position
        assert dialog.current_semantic_group_key() == "display"
        assert dialog._semantic_nav_buttons["display"].isChecked()
        assert not dialog._syncing_scroll

        fail = False
        measurements.clear()
        if entry in {"exec_", "exec"}:
            timer.timeout.connect(dialog.reject)
            timer.start(0)
        open_dialog(*args)
        assert measurements == [provider]
    finally:
        timer.stop()
        dialog.close()


@pytest.mark.parametrize("with_plot", [False, True])
def test_opening_width_keeps_sufficient_standard_and_plot_baselines(qapp, with_plot):
    dialog = SemanticAnalysisConfigDialogBase()
    dialog.apply_semantic_dialog_size()
    field = _fixed_input(150)
    _add_field_section(dialog, "compute", field)
    if with_plot:
        dialog.enable_plot_view_config({}, allow_x=False, allow_y=False)
    initial_size, _, initial_outer, _ = _baseline(dialog)
    required_width = PLOT_VIEW_DIALOG_WIDTH if with_plot else dialog.DEFAULT_DIALOG_WIDTH
    assert initial_size.width() == required_width

    try:
        dialog.show()
        qapp.processEvents()
        assert dialog.size() == initial_size
        assert dialog.section_scroll_area.width() == initial_outer
        _assert_field_fits(dialog.section_scroll_area, field)
    finally:
        dialog.close()


@pytest.fixture
def real_configs(monkeypatch):
    from pyqtgraph import GraphicsView

    monkeypatch.setattr(GraphicsView, "paintEvent", lambda self, event: None)
    root = Path(__file__).resolve().parents[2]
    config_path = root / "deployment/defaults/ui/ui_config/analysis_default_config.json"
    return json.loads(config_path.read_text(encoding="utf-8"))


class _ConfigManager:
    def __init__(self, configs):
        self.configs = configs

    def load_config(self):
        return self.configs


@contextmanager
def _ui_language(app, language):
    from base.font_manager import install_ui_fonts
    from base.language_manager import _install_translator

    original_font = app.font()
    previous_translator = getattr(app, "_speaker_translator", None)
    previous_original_font = getattr(app, "_speaker_original_font", None)
    try:
        assert _install_translator(app, language) == language
        install_ui_fonts(app, english=language == "en_US")
        yield
    finally:
        _install_translator(app, "zh_CN")
        if previous_translator is not None:
            app.installTranslator(previous_translator)
            app._speaker_translator = previous_translator
        install_ui_fonts(app, english=False)
        app.setFont(original_font)
        if previous_original_font is not None:
            app._speaker_original_font = previous_original_font


def _option_list_dialog(item, configs):
    from ui.ui_analysis_config.loudness_config_dialog import LoudnessConfigWindow
    from ui.ui_analysis_config.spl_config_dialog import SplConfigWindow

    # Load the real factory without importing unrelated acquisition dependencies.
    source = Path(__file__).resolve().parents[2] / "ui/operation_sequence.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    option_list = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "OptionList"
    )
    factory = next(
        node for node in option_list.body
        if isinstance(node, ast.FunctionDef) and node.name == "create_config_dialog"
    )
    namespace = dict(
        QDialog=QDialog,
        ConfigManager=_ConfigManager,
        LoudnessConfigWindow=LoudnessConfigWindow,
        SplConfigWindow=SplConfigWindow,
    )
    exec(compile(ast.Module(body=[factory], type_ignores=[]), str(source), "exec"), namespace)
    parent = SimpleNamespace(config=[SimpleNamespace(mode="RECORD_ONLY")], mic_channels=[0])
    return namespace["create_config_dialog"](parent, None, _ConfigManager(configs), item, item, 0)


class _FirstShow(QObject):
    def __init__(self, dialog):
        super().__init__(dialog)
        self.geometry = None

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Show and self.geometry is None:
            self.geometry = watched.size(), watched.section_scroll_area.width()
        return super().eventFilter(watched, event)


def _open_modal(dialog, check):
    first_show = _FirstShow(dialog)
    dialog.installEventFilter(first_show)
    errors = []

    def inspect_shown_dialog():
        try:
            check(first_show.geometry)
        except Exception as error:
            # Qt calls this callback, so raise failures after the modal loop exits.
            errors.append(error)
        finally:
            dialog.reject()

    QTimer.singleShot(0, inspect_shown_dialog)
    dialog.exec_()
    if errors:
        raise errors[0]


def _opening_state(dialog, fields):
    return (
        dialog.get_default_config(),
        tuple(dialog._semantic_sections),
        dialog.current_semantic_group_key(),
        tuple(field.isHidden() for field in fields),
    )


def _assert_first_frame(dialog, first_frame, baseline):
    initial_size, initial_nav, initial_area, initial_minimum = baseline
    shown_size, shown_area = first_frame
    assert shown_size == dialog.size()
    assert shown_area == dialog.section_scroll_area.width()
    assert shown_size.height() == initial_size.height()
    assert dialog.nav_widget.width() == initial_nav
    assert dialog.minimumWidth() == initial_minimum
    increase = shown_size.width() - initial_size.width()
    assert increase == shown_area - initial_area
    print(
        f"{type(dialog).__name__} first show window={shown_size.width()} "
        f"pane={shown_area} increase={increase}"
    )


def _open_sections(dialog):
    for key in dialog._semantic_sections:
        dialog.set_semantic_section_collapsed(key, False)


def _assert_controls_fit(dialog, qapp, opening_width, *fields):
    qapp.processEvents()
    area = dialog.section_scroll_area
    viewport = area.viewport()
    measurements = [
        (field, field.mapTo(viewport, QPoint()).x() + field.width()) for field in fields
    ]
    print(
        f"{type(dialog).__name__} window={dialog.width()} pane={area.width()} "
        f"viewport={viewport.width()} right_edges={[right for _, right in measurements]}"
    )
    assert dialog.width() == opening_width
    for field, right in measurements:
        assert field.isVisible()
        assert right <= viewport.width(), f"{field!r} ends at {right}, viewport is {viewport.width()}"
    assert dialog.section_layout.totalMinimumSize().width() <= viewport.width()


def _select_value(combo, value):
    index = combo.findData(value)
    assert index >= 0
    combo.setCurrentIndex(index)


def test_loudness_opening_width_fits_chinese_full_form(qapp, real_configs):
    with _ui_language(qapp, "zh_CN"):
        dialog = _option_list_dialog("LOUD", real_configs)
        panel = dialog.panel
        fields = (
            panel.background_noise_file_widget,
            panel.curve_y_unit_widget,
            panel.specific_profile_mode_widget,
            panel.specific_colormap_widget,
            panel.specific_exceedance_threshold_widget,
            panel.specific_exceedance_t_widget,
            panel.specific_exceedance_ref_widget,
        )
        before = _opening_state(dialog, fields)
        stored = copy.deepcopy(real_configs)
        baseline = _baseline(dialog)

        def check(first_frame):
            _assert_first_frame(dialog, first_frame, baseline)
            assert dialog.windowTitle() == "响度分析配置"
            assert _opening_state(dialog, fields) == before
            assert real_configs == stored
            opening_width = dialog.width()

            _open_sections(dialog)
            for checkbox in (
                panel.background_noise_enabled_box,
                panel.show_curve_box,
                panel.show_specific_profile_box,
                panel.show_specific_box,
                panel.show_specific_exceedance_box,
            ):
                if not checkbox.isChecked():
                    checkbox.click()
            time_range = panel.analysis_time_range_widget
            controls = (
                panel.background_noise_path_edit,
                panel.curve_y_unit_combo,
                panel.specific_profile_mode_combo,
                panel.specific_colormap_combo,
                panel.specific_exceedance_mode_combo,
                time_range.start_spin,
                time_range.end_spin,
                panel.limit_metric_combo,
                panel.upper_spin,
                panel.lower_spin,
            )
            _select_value(panel.specific_exceedance_mode_combo, "threshold")
            _assert_controls_fit(
                dialog, qapp, opening_width, *controls, panel.specific_exceedance_threshold_spin
            )
            assert panel.specific_exceedance_ref_widget.isHidden()
            _select_value(panel.specific_exceedance_mode_combo, "ref_line")
            _assert_controls_fit(
                dialog, qapp, opening_width, *controls, panel.specific_exceedance_ref_combo
            )
            assert panel.specific_exceedance_t_widget.isHidden()

        _open_modal(dialog, check)


def _expand_spl_display_and_assert_fit(dialog, qapp, opening_width):
    color = dialog.curve_color_widget
    axes = dialog.plot_view_config_widget
    color.expand_button.click()
    axes.expand_button.click()
    for checkbox in (axes.x_enabled_checkbox, axes.y_enabled_checkbox):
        if not checkbox.isChecked():
            checkbox.click()
    _assert_controls_fit(
        dialog, qapp, opening_width, *color._color_buttons.values(), color.preview_widget,
        axes.x_max_spinbox, axes.y_max_spinbox,
    )


def test_spl_opening_width_fits_english_color_preview_and_axis_bounds(qapp, real_configs):
    with _ui_language(qapp, "en_US"):
        dialog = _option_list_dialog("SPL", real_configs)
        color = dialog.curve_color_widget
        axes = dialog.plot_view_config_widget
        fields = color.content_widget, axes.content_widget
        before = _opening_state(dialog, fields)
        stored = copy.deepcopy(real_configs)
        baseline = _baseline(dialog)
        assert baseline[0].width() == PLOT_VIEW_DIALOG_WIDTH
        assert before[-1] == (True, True)

        def check(first_frame):
            _assert_first_frame(dialog, first_frame, baseline)
            assert _opening_state(dialog, fields) == before
            assert real_configs == stored
            assert dialog.width() > baseline[0].width()
            opening_width = dialog.width()

            _open_sections(dialog)
            _expand_spl_display_and_assert_fit(dialog, qapp, opening_width)
            bottom = dialog.section_scroll_area.verticalScrollBar()
            assert bottom.isVisible()
            assert bottom.maximum() > 0
            bottom.setValue(bottom.maximum())
            qapp.processEvents()
            assert bottom.value() == bottom.maximum()
            viewport = dialog.section_scroll_area.viewport()
            assert axes.y_max_spinbox.mapTo(viewport, QPoint()).y() >= 0
            assert axes.y_max_spinbox.mapTo(viewport, QPoint(0, axes.y_max_spinbox.height())).y() <= viewport.height()

        _open_modal(dialog, check)


def _real_mode_dialog(item, manager):
    from ui.ui_analysis_config.fba_config_dialog import FbaConfigWindow
    from ui.ui_analysis_config.fft_config_dialog import FftConfigWindow
    from ui.ui_analysis_config.reference_spectrum_config_dialog import ReferenceSpectrumConfigWindow
    from ui.ui_analysis_config.spec_config_dialog import SpecConfigWindow
    from ui.ui_analysis_config.spl_config_dialog import SplConfigWindow

    dialog_class = {
        "FFT": FftConfigWindow, "FBA": FbaConfigWindow, "Spec": SpecConfigWindow,
        "RSC": ReferenceSpectrumConfigWindow, "SPL": SplConfigWindow, "SPLF": SplConfigWindow,
    }[item]
    return dialog_class(manager, item)


def _check_config_modes(dialog, item, qapp):
    opening_width = dialog.width()
    _open_sections(dialog)

    if item == "FFT":
        assert dialog.spectrum_content_widget.isHidden()
        dialog.spectrum_expand_button.click()
        _assert_controls_fit(
            dialog, qapp, opening_width, dialog.x_axis_combo, dialog.focus_max_spin
        )
    elif item == "FBA":
        _select_value(dialog.strategy_combo, "等宽")
        assert dialog.custom_widget.isHidden()
        _assert_controls_fit(dialog, qapp, opening_width, dialog.bandwidth_spin)
        _select_value(dialog.strategy_combo, "自定义")
        assert dialog.bandwidth_widget.isHidden()
        _assert_controls_fit(dialog, qapp, opening_width, dialog.custom_bands_edit)
    elif item == "Spec":
        from consts.acoustic_analysis.specific_consts import spec_consts

        assert dialog.mel_param_group.isHidden()
        _select_value(dialog.freq_scale_box, spec_consts.SPEC_MODE_MEL)
        _assert_controls_fit(
            dialog, qapp, opening_width, dialog.mel_n_mels_spinbox,
            dialog.mel_fmin_spinbox, dialog.mel_fmax_spinbox,
        )
    elif item == "RSC":
        for checkbox in (
            dialog.custom_band_checkbox, dialog.show_advanced_checkbox,
            dialog.enable_threshold_checkbox, dialog.custom_channel_name_checkbox,
        ):
            if not checkbox.isChecked():
                checkbox.click()
        _assert_controls_fit(
            dialog, qapp, opening_width, dialog.end_freq_spinbox, dialog.nperseg_combo_box,
            dialog.upper_offset_spinbox, *dialog._channel_name_inputs.values(),
        )
    elif item == "SPL":
        for unit_control in (dialog.spl_window_widget, dialog.time_smoothing_widget):
            _select_value(unit_control.unit_combo, "time")
            assert unit_control.points_spin.isHidden()
            _assert_controls_fit(dialog, qapp, opening_width, unit_control.time_spin)
            _select_value(unit_control.unit_combo, "points")
            assert unit_control.time_spin.isHidden()
            _assert_controls_fit(dialog, qapp, opening_width, unit_control.points_spin)
        assert dialog.time_smoothing_widget.enabled_checkbox.isHidden()
        _expand_spl_display_and_assert_fit(dialog, qapp, opening_width)
    elif item == "SPLF":
        golden = dialog.golden_chk_box
        assert golden.display_label.isHidden()
        golden.enabled_checkbox.click()
        _assert_controls_fit(
            dialog, qapp, opening_width, golden.display_label,
            golden.deviation_checkbox, golden.envelope_checkbox,
        )

        threshold = dialog.threshold_widget
        assert threshold.limit_group_box.isHidden()
        threshold.limit_checkbox.click()
        threshold.csv_mode_radio.click()
        assert threshold.manual_widget.isHidden()
        _assert_controls_fit(
            dialog, qapp, opening_width, threshold.csv_mode_radio,
            threshold.manual_mode_radio, threshold.config_dir_box, threshold.limit_graph,
        )
        threshold.manual_mode_radio.click()
        assert threshold.config_dir_box.isHidden()
        _assert_controls_fit(
            dialog, qapp, opening_width, threshold.manual_edit_button, threshold.limit_graph,
        )


@pytest.mark.parametrize("item", ["FFT", "FBA", "Spec", "RSC", "SPL", "SPLF"])
def test_config_modes_fit_after_opening_and_restoring(qapp, real_configs, item):
    with _ui_language(qapp, "en_US"):
        dialog = _real_mode_dialog(item, _ConfigManager(real_configs))
        stored = copy.deepcopy(real_configs)
        initial_size = dialog.size()

        try:
            dialog.show()
            qapp.processEvents()
            _check_config_modes(dialog, item, qapp)

            old_sections = dict(dialog._semantic_sections)
            dialog.semantic_restore_btn.click()
            assert dialog._semantic_sections.keys() == old_sections.keys()
            assert all(
                section is not old_sections[key] for key, section in dialog._semantic_sections.items()
            )

            dialog.hide()
            dialog.resize(initial_size)
            dialog.show()
            qapp.processEvents()
            _check_config_modes(dialog, item, qapp)
            assert real_configs == stored
        finally:
            dialog.close()
