from base.language_manager import translate
from consts.app_paths import resolve_data_path
import copy
import csv
import json
import os
import sys

import librosa
import numpy as np
import pyqtgraph as pg
from librosa.core import spectrum
from librosa.feature import spectral
from librosa.sequence import dtw
from pyqtgraph import mkPen
from PyQt5.QtCore import QEvent, Qt, QModelIndex, QPointF, QRectF, QTimer
from PyQt5.QtGui import QTextCursor, QTextCharFormat, QColor, QFont, QPainter, QPalette, QPicture
from PyQt5.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QVBoxLayout,
    QWidget,
    QTableWidgetItem,
    QHeaderView,
    QLabel,
    QSplitter,
)
from scipy.signal import find_peaks

from base.core_algorithm.harmonic_distortion.weighted import apply_weighting_filter
from base.core_algorithm.response.mel_spectrogram_analyzer import (
    InvalidMelBandConfigurationError,
    MelSpectrogramAnalyzer,
)
from base.core_algorithm.sound_quality import run_sound_quality
from base.data_struct.data_deal_struct import DataDealStruct
from base.load_audio import load_audio_simple
from base.log_manager import LogManager
from base.predict_model import predict_from_audio
from base.pre_processing.audio_thd_frequency_response_analysis import AudioThdFrequencyResponseAnalysis
from base.pre_processing.audio_peak_detection import peak_detection
from base.pre_processing.audio_equalizer import AudioEqualizer
from base.pre_processing.spl_runtime_config import (
    apply_spl_analysis_time_range,
    calculate_overall_spl,
    resolve_spl_smoothing,
    resolve_spl_unit,
    resolve_spl_window_size,
)
from base.soundcard_calibration_manager import resolve_analysis_v2pa_factor_for_channel
from base.wav_calibration_metadata import resolve_wav_channel_v2pa_factor
from base.core_algorithm.response import FftAnalyzer, FrequencyResponseAnalyzer, SplFrequencyAnalyzer
from base.golden_sample_comparison import (
    build_golden_curve_comparison as _build_golden_curve_comparison,
    build_golden_envelope_limits as _build_golden_envelope_limits,
    build_interpolated_golden_envelope_plot as _build_interpolated_golden_envelope_plot,
    build_manual_endpoint_golden_envelope_plot as _build_manual_endpoint_golden_envelope_plot,
    build_golden_offset_deviation_limits as _build_golden_offset_deviation_limits,
    golden_offset_comparison_mask as _golden_offset_comparison_mask,
    interpolate_relative_limits as _interpolate_relative_limits,
    is_invalid_golden_envelope_limit_comparison as _is_invalid_golden_envelope_limit_comparison,
    match_nearest_relative_limits as _match_nearest_relative_limits,
    normalize_golden_sample_display_mode as _normalize_golden_sample_display_mode,
    normalize_golden_sample_display_modes as _normalize_golden_sample_display_modes,
)
from base.golden_sample_export_payload import build_golden_sample_curve_exports
from base.stimulus_signal.methods import analysis_stimulus_method
from consts.frequency_stepped_consts import FREQUENCY_STEPPED_WAV_ERROR_KEY
from base.core_algorithm.response.frequency_band_analyzer import (
    FrequencyBandAnalyzer,
    BandAnalysisResult,
    Threshold as BandThreshold,
)
from base.training_model_management import TrainingModelManagement
from base.utils.smooth import smooth
from base.utils.octave_smoothing import smooth_to_octave_grid
from consts import error_code, ui_style_const
from consts.acoustic_analysis.common_consts import (
    GOLDEN_SAMPLE_CHECKED_KEY,
    GOLDEN_SAMPLE_CURVE_EXPORTS_KEY,
    GOLDEN_SAMPLE_DISPLAY_DEVIATION,
    GOLDEN_SAMPLE_DISPLAY_ENVELOPE,
    GOLDEN_SAMPLE_DISPLAY_MODES,
    GOLDEN_SAMPLE_RESULT_PATH_KEY,
    LIMIT_VALUE_SEMANTICS_BOUNDS,
    LIMIT_VALUE_SEMANTICS_OFFSET,
    REFERENCE_PRESSURE_PA,
)
from consts.acoustic_analysis.curve_style_consts import MAIN_CURVE_COLOR
from consts.acoustic_analysis.specific_consts import spec_consts
from consts.harmonic_detection_consts import (
    HARMONIC_DETECTION_METHOD_KEY,
    normalize_harmonic_detection_method,
)
from consts.running_consts import DEFAULT_DIR
from ui.custom_ui_widget.widgets import MessageBox, TextEdit, Label, TableWidget
from ui.curve_style import resolve_curve_colors
from ui.graph_widget import plot_2d_image, custom_log_tick_strings, LimitPlotUtils
from ui.plot_view import apply_plot_view_range, resolve_plot_view_config
from ui.reference_spectrum_analysis_window import ReferenceSpectrumCompareWindow
from ui.polarity_analysis_window import PolarityAnalysisWindow
from ui.ui_analysis_config.manual_limit_segments import (
    ManualLimitValidationError,
    limits_from_manual_segments,
    manual_limit_plot_data,
)


def _golden_limit_value_semantics(analysis_config) -> str:
    if (
        isinstance(analysis_config, dict)
        and analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY)
        and GOLDEN_SAMPLE_DISPLAY_ENVELOPE
        in _normalize_golden_sample_display_modes(analysis_config)
    ):
        return LIMIT_VALUE_SEMANTICS_OFFSET
    return LIMIT_VALUE_SEMANTICS_BOUNDS


def _resolve_manual_runtime_plot_data(
    analysis_config,
    measured_x,
    display_mode,
    *,
    raw_y=None,
    baseline_aligned=None,
    log_x=False,
    positive_x_support=None,
):
    """Resolve display-only manual geometry without changing judgment arrays."""
    if log_x and positive_x_support is None:
        positive_x_support = measured_x
    plot_x, plot_upper, plot_lower = manual_limit_plot_data(
        analysis_config,
        value_semantics=_golden_limit_value_semantics(analysis_config),
        positive_x_support=positive_x_support if log_x else None,
    )
    if (
        display_mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE
        and raw_y is not None
        and baseline_aligned is not None
    ):
        return _build_manual_endpoint_golden_envelope_plot(
            measured_x,
            raw_y,
            baseline_aligned,
            plot_x,
            plot_upper,
            plot_lower,
    )
    return (
        np.asarray(measured_x, dtype=float),
        None if raw_y is None else np.asarray(raw_y, dtype=float),
        np.asarray(plot_x, dtype=float),
        np.asarray(plot_upper, dtype=float),
        np.asarray(plot_lower, dtype=float),
    )


def _clear_golden_envelope_result(widget) -> None:
    widget.data_struct.analysis_result_dict.pop(widget.title_name, None)


def _warn_invalid_golden_envelope(widget) -> None:
    MessageBox.warning(
        widget,
        translate("提示"),
        translate("黄金样本无效或与测试曲线没有有效频率重叠，已仅显示测试曲线，本次未进行上下框线判定。"),
    )


def _warn_no_golden_envelope_limit_overlap(widget) -> None:
    MessageBox.warning(
        widget,
        translate("提示"),
        translate("测试曲线、黄金样本与上下限没有共同的有效频率范围，已仅显示测试曲线，本次未进行上下框线判定。"),
    )


def get_class_mapping():
    """
    Retrieves the class mapping dictionary.

    This method returns a dictionary where the keys are string identifiers and the values are the corresponding classes.
    This mapping is typically used to dynamically retrieve the appropriate class based on an identifier.

    Returns:
        dict: A dictionary containing the class mapping, in the format {"identifier": class}.
    """
    class_mapping = {
        "POL": PolarityAnalysisWindow,
        "SPL": Spl,
        "SPLF": SplFrequency,
        "FFT": FftAnalysis,
        "FR": Frequency,
        "RSC": ReferenceSpectrumCompareWindow,
        "HD": Distortion,
        "RB": RubAndBuzz,  # Rub & Buzz (high-order 10th-35th harmonic distortion)
        "PRB": PerceptualRubAndBuzz,  # Perceptual Rub & Buzz (2nd-35th harmonics, psychoacoustic loudness in phons)
        "AI": AI,
        "Spec": Spectrogram,
        "LP": LooseParticle,
        "PD": PeakDetection,
        "PM": PatternMatch,
        "ED": PipelinePdPm,
        "FBA": FrequencyBandAnalysis,
        "LOUD": LoudnessAnalysis,
    }
    return class_mapping


def _resolve_golden_baseline_path(path: str):
    if not path or not isinstance(path, str):
        return None
    p = path.replace("\\", "/").strip()
    if not p:
        return None
    if os.path.isabs(p):
        return p
    return os.path.join(DEFAULT_DIR, p).replace("\\", "/")


def _load_golden_baseline_result(analysis_config: dict, title_name: str):
    """
    Load baseline result for a specific analysis item from golden baseline JSON.

    Expected JSON schema:
      {"items": {"<title_name>": {"type": "...", "result": {...}}}}
    """
    if not isinstance(analysis_config, dict):
        return None
    path = analysis_config.get(GOLDEN_SAMPLE_RESULT_PATH_KEY)
    resolved = _resolve_golden_baseline_path(path)
    if not resolved or (not os.path.exists(resolved)):
        return None
    try:
        with open(resolved, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    items = payload.get("items")
    if not isinstance(items, dict):
        return None
    item = items.get(title_name)
    if not isinstance(item, dict):
        return None
    result = item.get("result")
    return result if isinstance(result, dict) else None


def _missing_file_calibration_warning_text():
    return translate("该音频文件未包含有效校准数据，分析结果仅供参考。")


def resolve_imported_wav_v2pa_factor(data_struct, raw_channel, warn_callback=None):
    metadata = getattr(data_struct, "wav_calibration_metadata", None)
    resolution = resolve_wav_channel_v2pa_factor(metadata, raw_channel)
    if (
        not resolution.used_file_metadata
        and warn_callback
        and not getattr(data_struct, "wav_calibration_warning_shown", False)
    ):
        warn_callback(_missing_file_calibration_warning_text())
        data_struct.wav_calibration_warning_shown = True
    return float(resolution.factor)


def resolve_analysis_channel_signal(
    data_struct: DataDealStruct, analysis_config: dict, title_name: str, strict: bool = True
):
    cfg = analysis_config if isinstance(analysis_config, dict) else {}
    channel = int(cfg.get("analysis_channel", 0) or 0)

    multi = getattr(data_struct, "store_wave_data_multi", None)
    if multi is not None:
        arr = np.asarray(multi)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        if arr.ndim != 2:
            raise ValueError(f"[{title_name}] invalid multi-channel data shape: {arr.shape}")
        n_channels = int(arr.shape[1])
        if channel < 0 or channel >= n_channels:
            if strict:
                raise ValueError(
                    f"[{title_name}] analysis_channel={channel} out of range; recorded channels={n_channels}"
                )
            channel = 0
        return np.asarray(arr[:, channel], dtype=np.float32)

    mono = getattr(data_struct, "store_wave_data", None)
    if mono is None:
        raise ValueError(f"[{title_name}] missing recorded signal")
    arr = np.asarray(mono)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if strict and channel != 0:
        raise ValueError(
            f"[{title_name}] analysis_channel={channel} requires multi-channel recording, but only mono data available"
        )
    return np.asarray(arr, dtype=np.float32)


def _abs_deviation_curve(x_current, y_current, x_base, y_base):
    """Return the existing signed deviation curve: current minus golden."""
    deviation, _baseline_aligned = _build_golden_curve_comparison(
        x_current,
        y_current,
        x_base,
        y_base,
    )
    return deviation


def _analysis_stimulus_metadata(stimulus_info: dict, sample_rate):
    stimulus_info = stimulus_info or {}
    stimulus_method = analysis_stimulus_method(stimulus_info.get("stimulus_method", "steps"))
    metadata = {
        "stimulus_method": stimulus_method,
        "start_freq": stimulus_info.get("start_freq"),
        "stop_freq": stimulus_info.get("stop_freq"),
        "num_steps": stimulus_info.get("num_steps"),
        "total_time": stimulus_info.get("total_time"),
        "repeat_times": stimulus_info.get("repeat_times"),
        "sample_rate": sample_rate,
    }
    if stimulus_method != "frequency_stepped":
        metadata["stimulus_type"] = stimulus_info.get("stimulus_type", "linear")
        return metadata

    passthrough_keys = (
        FREQUENCY_STEPPED_WAV_ERROR_KEY,
        "frequency_mode",
        "frequencies",
        "segments",
        "step_durations",
        "min_duration",
        "min_cycles",
        "repeat_times",
        "schedule_sample_rate",
        "schedule_provenance",
        "schedule_algorithm",
        "per_repetition_sample_count",
        "alignment_sample_count",
        "playback_sample_count",
        "effective_start_freq",
        "effective_stop_freq",
        "resolution",
        "transition_hz",
        "safe_max_freq",
        "frequency_clamped",
    )
    for key in passthrough_keys:
        if key in stimulus_info:
            metadata[key] = stimulus_info[key]
    return metadata


def _has_duplicate_finite_frequency_points(frequencies) -> bool:
    freq = np.asarray(frequencies, dtype=float)
    freq = freq[np.isfinite(freq)]
    if freq.size <= 1:
        return False
    return np.unique(freq).size != freq.size


def _sorted_finite_positive_x_for_limits(x_values, y_values):
    x_arr = np.asarray(x_values, dtype=float)
    y_arr = np.asarray(y_values, dtype=float)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr) & (x_arr > 0)
    x_valid = x_arr[mask]
    if x_valid.size > 1:
        x_valid = x_valid[np.argsort(x_valid)]
    return x_valid


def _finite_positive_x_support(x_values):
    x_arr = np.asarray(x_values, dtype=float)
    return x_arr[np.isfinite(x_arr) & (x_arr > 0)]


def _response_curve_points(x_values, y_values):
    try:
        x_arr = np.asarray(x_values, dtype=float)
        y_arr = np.asarray(y_values, dtype=float)
    except (TypeError, ValueError):
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.size != y_arr.size:
        return np.asarray([], dtype=float), np.asarray([], dtype=float)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr) & (x_arr > 0)
    x_valid = x_arr[valid]
    y_valid = y_arr[valid]
    if x_valid.size > 1:
        order = np.argsort(x_valid, kind="stable")
        x_valid = x_valid[order]
        y_valid = y_valid[order]
    return x_valid, y_valid


def _prepare_golden_response_plots(widget, analysis_config):
    golden_enabled = bool(
        isinstance(analysis_config, dict)
        and analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY)
    )
    if golden_enabled:
        selected_modes = _normalize_golden_sample_display_modes(analysis_config)
        widget.configure_golden_sample_plots(selected_modes)
        return selected_modes
    widget.reset_golden_sample_plots()
    widget._primary_analysis_plot.clear()
    widget._last_golden_curve_exports = None
    return ()


def _store_golden_response_exports(widget, selected_modes, series_by_mode):
    payload = build_golden_sample_curve_exports(
        selected_modes,
        {
            mode: series_by_mode.get(mode)
            for mode in selected_modes
        },
    )
    widget._last_golden_curve_exports = payload
    return payload


def _clear_golden_response_plots(widget, selected_modes):
    for plot_widget in widget.iter_analysis_plots():
        plot_widget.clear()
    widget._finalize_plot_view_ranges_after_render()
    return _store_golden_response_exports(widget, selected_modes, {})


def _render_golden_response_mode(
    widget,
    plot_widget,
    mode,
    main_x,
    main_y,
    analysis_config,
    y_label,
    *,
    limit_x=None,
    upper=None,
    lower=None,
    baseline_x=None,
    baseline_y=None,
    out_mask=None,
    out_x=None,
    out_y=None,
):
    has_limits = limit_x is not None and upper is not None and lower is not None
    if has_limits:
        LimitPlotUtils.setup_limit_plot(
            plot_widget,
            main_x,
            main_y,
            limit_x,
            upper,
            lower,
            x_label="Frequency (Hz)",
            y_label=y_label,
            log_x=True,
            curve_colors=widget.curve_colors(analysis_config),
        )
    else:
        plot_widget.clear()
        if np.asarray(main_x).size:
            plot_widget.plot(
                main_x,
                main_y,
                pen=mkPen(
                    color=widget.curve_colors(analysis_config)[MAIN_CURVE_COLOR],
                    width=2,
                ),
            )
        plot_widget.setLabel("left", y_label)
        plot_widget.setLabel("bottom", "Frequency (Hz)")
        plot_widget.setLogMode(x=True, y=False)
        plot_widget.showGrid(x=True, y=True)

    if (
        mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE
        and np.asarray(main_x).size
        and baseline_y is not None
    ):
        golden_x, golden_y = _response_curve_points(baseline_x, baseline_y)
        if golden_x.size:
            plot_widget.plot(
                golden_x,
                golden_y,
                pen=mkPen(color=(160, 160, 160), width=2),
                name=translate("黄金样本"),
            )
    if out_mask is not None and np.any(out_mask):
        LimitPlotUtils.plot_out_segments(
            plot_widget,
            np.asarray(out_x, dtype=float),
            np.asarray(out_y, dtype=float),
            np.asarray(out_mask, dtype=bool),
        )


def _plot_golden_response_views(
    widget,
    frequency_list,
    deviation_y,
    measured_y,
    baseline_aligned,
    analysis_config,
    selected_modes,
    y_label,
):
    freq_arr = np.asarray(frequency_list, dtype=float)
    deviation_arr = np.asarray(deviation_y, dtype=float)
    measured_arr = np.asarray(measured_y, dtype=float)
    baseline_arr = (
        None
        if baseline_aligned is None
        else np.asarray(baseline_aligned, dtype=float)
    )
    deviation_x, deviation_main = _response_curve_points(freq_arr, deviation_arr)
    envelope_x, envelope_main = _response_curve_points(freq_arr, measured_arr)

    limit_active = bool(analysis_config.get("limit_checked"))
    invalid_envelope = _is_invalid_golden_envelope_limit_comparison(
        analysis_config,
        baseline_arr,
        measured_arr,
    )
    if invalid_envelope:
        _clear_golden_envelope_result(widget)
        _warn_invalid_golden_envelope(widget)
        limit_active = False

    limit_mode = str(analysis_config.get("limit_mode", "csv") or "csv").lower()
    judgment_x = judgment_upper = judgment_lower = None
    if limit_active:
        if limit_mode == "manual":
            try:
                manual_limit_x = _sorted_finite_positive_x_for_limits(
                    freq_arr,
                    deviation_arr,
                )
                judgment_x, judgment_upper, judgment_lower = limits_from_manual_segments(
                    analysis_config,
                    manual_limit_x,
                    value_semantics=_golden_limit_value_semantics(analysis_config),
                )
            except ManualLimitValidationError as exc:
                MessageBox.warning(widget, translate("提示"), str(exc))
                _clear_golden_response_plots(widget, selected_modes)
                return False
        else:
            limit_data = analysis_config.get("limit_data")
            if not limit_data:
                _clear_golden_response_plots(widget, selected_modes)
                return False
            judgment_x, judgment_upper, judgment_lower = limit_data

    outcome = None
    comparison_x = deviation_x
    comparison_deviation = deviation_main
    comparison_measured_x, comparison_measured = _response_curve_points(
        freq_arr,
        np.where(np.isfinite(deviation_arr), measured_arr, np.nan),
    )
    if limit_active:
        try:
            if (
                GOLDEN_SAMPLE_DISPLAY_ENVELOPE in selected_modes
                and baseline_arr is not None
            ):
                upper_at_data, lower_at_data = _interpolate_relative_limits(
                    comparison_x,
                    judgment_x,
                    judgment_upper,
                    judgment_lower,
                )
                comparison_mask = _golden_offset_comparison_mask(
                    comparison_deviation,
                    upper_at_data,
                    lower_at_data,
                )
                if not np.any(comparison_mask):
                    _clear_golden_envelope_result(widget)
                    _warn_no_golden_envelope_limit_overlap(widget)
                else:
                    out_mask, deviation, is_ok = LimitPlotUtils.compare_with_limits(
                        comparison_deviation,
                        upper_at_data,
                        lower_at_data,
                        valid_mask=comparison_mask,
                    )
                    outcome = out_mask, deviation, is_ok
            else:
                (
                    out_mask,
                    comparison_x,
                    comparison_deviation,
                    deviation,
                    is_ok,
                ) = LimitPlotUtils.check_interp_limits(
                    comparison_x,
                    comparison_deviation,
                    np.asarray(judgment_x, dtype=float),
                    np.asarray(judgment_upper, dtype=float),
                    np.asarray(judgment_lower, dtype=float),
                )
                outcome = out_mask, deviation, is_ok
        except (IndexError, TypeError, ValueError):
            outcome = (
                np.zeros(len(comparison_x), dtype=bool),
                0.0,
                False,
            )
        if outcome is not None:
            out_mask, deviation, is_ok = outcome
            widget.data_struct.analysis_result_dict[widget.title_name] = (
                is_ok,
                deviation,
            )

    canonical_series = {}
    render_modes = (
        (GOLDEN_SAMPLE_DISPLAY_ENVELOPE, GOLDEN_SAMPLE_DISPLAY_DEVIATION)
        if len(selected_modes) == 2
        else selected_modes
    )
    for mode in render_modes:
        plot_widget = widget.plot_for_golden_mode(mode)
        main_x = envelope_x if mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE else deviation_x
        main_y = envelope_main if mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE else deviation_main
        plot_limit_x = plot_upper = plot_lower = None
        if limit_active:
            if mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE and baseline_arr is not None:
                if limit_mode == "manual":
                    (
                        main_x,
                        main_y,
                        plot_limit_x,
                        plot_upper,
                        plot_lower,
                    ) = _resolve_manual_runtime_plot_data(
                        analysis_config,
                        freq_arr,
                        mode,
                        raw_y=measured_arr,
                        baseline_aligned=baseline_arr,
                        log_x=True,
                        positive_x_support=_finite_positive_x_support(freq_arr),
                    )
                else:
                    (
                        main_x,
                        main_y,
                        plot_upper,
                        plot_lower,
                    ) = _build_interpolated_golden_envelope_plot(
                        freq_arr,
                        measured_arr,
                        baseline_arr,
                        judgment_x,
                        judgment_upper,
                        judgment_lower,
                    )
                    plot_limit_x = main_x
            elif mode == GOLDEN_SAMPLE_DISPLAY_DEVIATION:
                if limit_mode == "manual":
                    (
                        _unused_x,
                        _unused_y,
                        plot_limit_x,
                        plot_upper,
                        plot_lower,
                    ) = _resolve_manual_runtime_plot_data(
                        analysis_config,
                        freq_arr,
                        mode,
                        raw_y=deviation_arr,
                        log_x=True,
                        positive_x_support=_finite_positive_x_support(freq_arr),
                    )
                else:
                    plot_limit_x = judgment_x
                    plot_upper = judgment_upper
                    plot_lower = judgment_lower

        main_x, main_y = _response_curve_points(main_x, main_y)
        if main_x.size:
            canonical_series[mode] = (main_x, main_y)
        out_mask = None if outcome is None else outcome[0]
        if mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE:
            out_x = comparison_measured_x
            out_y = comparison_measured
        else:
            out_x = comparison_x
            out_y = comparison_deviation
        _render_golden_response_mode(
            widget,
            plot_widget,
            mode,
            main_x,
            main_y,
            analysis_config,
            y_label,
            limit_x=plot_limit_x,
            upper=plot_upper,
            lower=plot_lower,
            baseline_x=freq_arr,
            baseline_y=baseline_arr,
            out_mask=out_mask,
            out_x=out_x,
            out_y=out_y,
        )

    widget._finalize_plot_view_ranges_after_render()
    return _store_golden_response_exports(
        widget,
        selected_modes,
        canonical_series,
    )


class AnalysisResultSummaryWindow(QWidget):
    """
    Summary window for DataDealStruct.analysis_result_dict.

    Displays a simple table: Analysis Item / Result(OK/NG).
    """

    def __init__(self, result_dict: dict[str, bool], title: str = None):
        super().__init__()
        self.setWindowTitle(title if title is not None else translate("分析结果汇总"))

        self._overall_label = Label(self)
        self._overall_label.setObjectName("overallResultLabel")
        overall_font = QFont()
        overall_font.setPixelSize(22)
        self._overall_label.setFont(overall_font)
        self._overall_label.setAlignment(Qt.AlignCenter)

        self._table = TableWidget(self)
        self._table.setColumnCount(3)
        self._table.setHorizontalHeaderLabels([translate("分析项"), translate("偏差值"), translate("结果")])
        self._table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self._table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self._table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self._table.verticalHeader().setVisible(False)
        self._table.setEditTriggers(TableWidget.NoEditTriggers)
        self._table.setSelectionBehavior(TableWidget.SelectRows)
        self._table.setSelectionMode(TableWidget.SingleSelection)
        # Avoid default focus/selection highlight on show

        layout = QVBoxLayout()
        layout.addWidget(self._overall_label)
        layout.addWidget(self._table)
        self.setLayout(layout)

        self.set_results(result_dict)
        # Ensure no default selected cell/row
        self._table.clearSelection()
        self._table.setCurrentIndex(QModelIndex())

    def set_results(self, result_dict: dict[str, (bool, float)]):
        items = list(result_dict.items())
        # Stable order (alphabetical by name) for readability
        items.sort(key=lambda kv: kv[0])

        # Overall judgment: all OK -> OK else NG
        overall_ok = True
        for _, (ok, _dev) in items:
            if not bool(ok):
                overall_ok = False
                break
        # set_results 里
        overall_text = "OK" if overall_ok else "NG"
        self._overall_label.setText(translate("最终结果：{0}").format(overall_text))
        self._overall_label.setProperty("resultState", "ok" if overall_ok else "ng")

        # 动态属性变更后，触发重新应用 QSS
        self._overall_label.style().unpolish(self._overall_label)
        self._overall_label.style().polish(self._overall_label)
        self._overall_label.update()

        self._table.setRowCount(len(items))
        for row, (name, (ok, deviation)) in enumerate(items):
            name_item = QTableWidgetItem(str(name))
            if isinstance(deviation, str):
                pass
            elif "SPL" in name:
                deviation = f"{deviation:.2f} dB"
            elif "FR" in name:
                deviation = f"{deviation:.2f} dB"
            elif "RSC" in name:
                deviation = f"{deviation:.2f} dB"
            elif "PRB" in name:
                deviation = f"{deviation:.2f} phon"
            elif "HD" in name or "RB" in name:
                deviation = f"{deviation:.2f} %"
            deviation_item = QTableWidgetItem(str(deviation))
            result_text = "OK" if ok else "NG"
            result_item = QTableWidgetItem(result_text)
            result_item.setTextAlignment(Qt.AlignCenter)

            # color hint
            if ok:
                deviation_item.setForeground(QColor(0, 128, 0))
                result_item.setForeground(QColor(0, 128, 0))
            else:
                deviation_item.setForeground(QColor(200, 0, 0))
                result_item.setForeground(QColor(200, 0, 0))

            self._table.setItem(row, 0, name_item)
            self._table.setItem(row, 1, deviation_item)
            self._table.setItem(row, 2, result_item)
        # Ensure no default selected cell/row after refreshing data
        self._table.clearSelection()
        self._table.setCurrentIndex(QModelIndex())


class AnalysisGraphWidget(QWidget):

    plot_view_allow_x = False
    plot_view_allow_y = False

    def __init__(self):
        super().__init__()

        self.analysis_plot = pg.PlotWidget()
        self._primary_analysis_plot = self.analysis_plot
        self._secondary_analysis_plot = None
        self.golden_plot_widgets = {}
        self._plot_font_size = 20
        self._plot_view_initial_checked = False
        self._plot_view_range_timer = QTimer(self)
        self._plot_view_range_timer.setSingleShot(True)
        self._plot_view_range_timer.timeout.connect(
            self._refresh_plot_view_range_policy
        )

        self.init_ui()
        self.set_plot_font_size(self._plot_font_size)

    def init_ui(self):
        layout = QVBoxLayout()
        self.plot_splitter = QSplitter(Qt.Vertical)
        self.plot_splitter.addWidget(self.analysis_plot)
        self.plot_splitter.setStretchFactor(0, 1)
        layout.addWidget(self.plot_splitter)
        self.setLayout(layout)
        self._initialize_analysis_plot(self.analysis_plot)

    def _initialize_analysis_plot(self, plot_widget):
        plot_widget.setBackground("white")
        self.apply_plot_font_style(plot_widget, self._plot_font_size)
        plot_widget.getAxis("bottom").logTickStrings = custom_log_tick_strings

    def _apply_golden_sample_plot_titles(self):
        titles = {
            GOLDEN_SAMPLE_DISPLAY_DEVIATION: translate("偏差曲线（测试 − 黄金）"),
            GOLDEN_SAMPLE_DISPLAY_ENVELOPE: translate("测试曲线 + 黄金样本上下框线"),
        }
        for mode, plot_widget in self.golden_plot_widgets.items():
            plot_widget.setTitle(titles[mode])

    def configure_golden_sample_plots(self, selected_modes):
        modes = tuple(dict.fromkeys(selected_modes))
        if not modes or any(mode not in GOLDEN_SAMPLE_DISPLAY_MODES for mode in modes):
            raise ValueError("invalid golden-sample display modes")

        primary = self._primary_analysis_plot
        primary.setXLink(None)
        if self._secondary_analysis_plot is not None:
            self._secondary_analysis_plot.setXLink(None)

        if len(modes) == 1:
            if self._secondary_analysis_plot is not None:
                secondary = self._secondary_analysis_plot
                secondary.setXLink(None)
                secondary.setTitle(None)
                secondary.hide()
                secondary.setParent(self)
            if self.plot_splitter.indexOf(primary) < 0:
                self.plot_splitter.insertWidget(0, primary)
            primary.show()
            self.golden_plot_widgets = {modes[0]: primary}
            self._apply_golden_sample_plot_titles()
            self.analysis_plot = primary
            self.plot_splitter.setStretchFactor(0, 1)
            self._refresh_plot_view_range_policy()
            return self.golden_plot_widgets

        if len(modes) != 2 or set(modes) != set(GOLDEN_SAMPLE_DISPLAY_MODES):
            raise ValueError("invalid golden-sample display modes")

        if self._secondary_analysis_plot is None:
            self._secondary_analysis_plot = pg.PlotWidget()
        secondary = self._secondary_analysis_plot
        self._initialize_analysis_plot(secondary)

        if self.plot_splitter.indexOf(primary) < 0:
            self.plot_splitter.insertWidget(0, primary)
        if self.plot_splitter.indexOf(secondary) < 0:
            self.plot_splitter.addWidget(secondary)

        primary.show()
        secondary.show()
        self.plot_splitter.setStretchFactor(0, 1)
        self.plot_splitter.setStretchFactor(1, 1)
        self.plot_splitter.setSizes([1, 1])

        mode_plots = {
            GOLDEN_SAMPLE_DISPLAY_ENVELOPE: primary,
            GOLDEN_SAMPLE_DISPLAY_DEVIATION: secondary,
        }
        self.golden_plot_widgets = {mode: mode_plots[mode] for mode in modes}
        self._apply_golden_sample_plot_titles()
        self.analysis_plot = primary
        self._refresh_plot_view_range_policy()
        return self.golden_plot_widgets

    def reset_golden_sample_plots(self):
        primary = self._primary_analysis_plot
        primary.setXLink(None)
        primary.setTitle(None)
        secondary = self._secondary_analysis_plot
        if secondary is not None:
            secondary.setXLink(None)
            secondary.setTitle(None)
            secondary.clear()
            secondary.hide()
            secondary.setParent(self)
        if self.plot_splitter.indexOf(primary) < 0:
            self.plot_splitter.insertWidget(0, primary)
        primary.show()
        self.golden_plot_widgets = {}
        self.analysis_plot = primary
        self.plot_splitter.setStretchFactor(0, 1)
        self._refresh_plot_view_range_policy()

    def _refresh_plot_view_range_policy(self):
        self._plot_view_initial_checked = False
        if self.isVisible():
            self._apply_plot_view_range_policy()
            self._plot_view_initial_checked = True

    def _finalize_plot_view_ranges_after_render(self):
        if len(self.golden_plot_widgets) == 2:
            primary = self.golden_plot_widgets[GOLDEN_SAMPLE_DISPLAY_ENVELOPE]
            secondary = self.golden_plot_widgets[GOLDEN_SAMPLE_DISPLAY_DEVIATION]
            primary.setXLink(None)
            secondary.setXLink(None)

            for plot_widget in (primary, secondary):
                plot_widget.setLogMode(x=True, y=False)
                plot_widget.setYLink(None)

            analysis_config = getattr(self, "analysis_config", None) or {}
            plot_view_config = resolve_plot_view_config(analysis_config)
            configured_x_applied = bool(
                self.plot_view_allow_x
                and plot_view_config is not None
                and plot_view_config.get("x_enabled")
                and apply_plot_view_range(
                    primary,
                    analysis_config,
                    allow_x=True,
                    allow_y=False,
                )
            )
            if configured_x_applied:
                apply_plot_view_range(
                    secondary,
                    analysis_config,
                    allow_x=True,
                    allow_y=False,
                )
            else:
                calculated_x_ranges = []
                for plot_widget in (primary, secondary):
                    view_box = plot_widget.getViewBox()
                    x_bounds = view_box.childrenBounds()[0]
                    if x_bounds is None or len(x_bounds) != 2:
                        continue
                    lower_bound, upper_bound = x_bounds
                    if not (
                        np.isfinite(lower_bound)
                        and np.isfinite(upper_bound)
                        and lower_bound <= upper_bound
                    ):
                        continue
                    view_box.autoRange()
                    x_range = view_box.viewRange()[0]
                    if (
                        len(x_range) == 2
                        and np.isfinite(x_range[0])
                        and np.isfinite(x_range[1])
                        and x_range[0] <= x_range[1]
                    ):
                        calculated_x_ranges.append(x_range)

                if calculated_x_ranges:
                    primary.setXRange(
                        min(x_range[0] for x_range in calculated_x_ranges),
                        max(x_range[1] for x_range in calculated_x_ranges),
                        padding=0.0,
                    )

            secondary.setXLink(primary)
            for plot_widget in (primary, secondary):
                plot_widget.getViewBox().enableAutoRange(axis=pg.ViewBox.YAxis)
        elif self.plot_view_allow_x:
            plot_widget = self.analysis_plot
            analysis_config = getattr(self, "analysis_config", None) or {}
            configured_x_applied = apply_plot_view_range(
                plot_widget,
                analysis_config,
                allow_x=True,
                allow_y=False,
            )
            if not configured_x_applied:
                view_box = plot_widget.getViewBox()
                view_box.enableAutoRange(axis=pg.ViewBox.XAxis)
                view_box.updateAutoRange()

        self._refresh_plot_view_range_policy()
        if self.isVisible():
            self._plot_view_range_timer.start(0)

    def plot_for_golden_mode(self, mode: str):
        return self.golden_plot_widgets[mode]

    def iter_analysis_plots(self):
        if len(self.golden_plot_widgets) == 2:
            return (
                self.golden_plot_widgets[GOLDEN_SAMPLE_DISPLAY_ENVELOPE],
                self.golden_plot_widgets[GOLDEN_SAMPLE_DISPLAY_DEVIATION],
            )
        if self.golden_plot_widgets:
            return tuple(self.golden_plot_widgets.values())
        return (self.analysis_plot,)

    def curve_colors(self, analysis_config=None):
        if analysis_config is None:
            analysis_config = getattr(self, "analysis_config", None) or {}
        return resolve_curve_colors(analysis_config)

    def _apply_plot_view_range_policy(self):
        analysis_config = getattr(self, "analysis_config", None) or {}
        plots = tuple(self.iter_analysis_plots())
        dual_golden_plots = len(self.golden_plot_widgets) == 2
        # PyQtGraph 0.13 propagates linked range changes in both directions.
        # Block both views while restoring configured ranges so transient axis
        # widths cannot feed a geometry-adjusted range back into the first plot.
        link_states = [(plot.getViewBox(), plot.getViewBox().linksBlocked) for plot in plots] if dual_golden_plots else []
        for view_box, _ in link_states:
            view_box.blockLink(True)
        try:
            for plot_widget in plots:
                apply_plot_view_range(
                    plot_widget,
                    analysis_config,
                    self.plot_view_allow_x,
                    False if dual_golden_plots else self.plot_view_allow_y,
                )
                if dual_golden_plots:
                    plot_widget.enableAutoRange(axis=pg.ViewBox.YAxis)
        finally:
            for view_box, was_blocked in link_states:
                view_box.blockLink(was_blocked)

    def showEvent(self, event):
        super().showEvent(event)
        if self._plot_view_initial_checked:
            return
        self._apply_plot_view_range_policy()
        self._plot_view_initial_checked = True

    def set_plot_font_size(self, font_size: int):
        self._plot_font_size = font_size
        for plot_widget in self.iter_analysis_plots():
            self.apply_plot_font_style(plot_widget, font_size)
            plot_widget.getAxis("bottom").logTickStrings = custom_log_tick_strings

    @staticmethod
    def apply_plot_font_style(plot_widget, font_size: int = 20):
        font_size = ui_style_const.scale_size_px(font_size)
        font = QFont()
        font.setPixelSize(font_size)
        for axis_name in ("bottom", "left"):
            axis = plot_widget.getAxis(axis_name)
            axis.setTickFont(font)
            axis.setTextPen("black")
            axis.setLabel(axis.labelText, **{"font-size": f"{font_size}px"})

    def _resolve_v2pa_factor_for_analysis(self):
        if getattr(self, "_use_pre_resolved_v2pa_factor", False):
            self._use_pre_resolved_v2pa_factor = False
            if self.v2pa_factor is not None:
                return True

        analysis_config = getattr(self, "analysis_config", None) or {}
        raw_channel = getattr(
            self,
            "_v2pa_raw_analysis_channel",
            analysis_config.get("analysis_channel", 0),
        )
        if getattr(self.data_struct, "wav_calibration_metadata_authoritative", False):
            self.v2pa_factor = resolve_imported_wav_v2pa_factor(
                self.data_struct,
                raw_channel,
                warn_callback=lambda message: MessageBox.warning(self, translate("提示"), message),
            )
            return True
        try:
            self.v2pa_factor = resolve_analysis_v2pa_factor_for_channel(
                raw_channel,
                warn_callback=lambda message: MessageBox.warning(self, translate("提示"), message),
            )
            return True
        except Exception as exc:
            self.v2pa_factor = None
            MessageBox.warning(self, translate("提示"), str(exc))
            return False


class Distortion(AnalysisGraphWidget):
    plot_view_allow_x = True
    plot_view_allow_y = True

    def __init__(self, title_name):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.refresh_stimulus_flag = None
        self.selected_label = None
        self.freq_dict = None
        self.base_freq_list = None
        self.analysis_config = None
        self.selected_harmonics = []
        self.result = {}
        self._last_golden_curve_exports = None
        self.v2pa_factor = None
        self.title_name = title_name

        self.setWindowTitle(title_name)

    def _finish_empty_distortion_result(self):
        result = {"freq_value": [], "harmonic": [], "thd": [], "thd_raw": []}
        if (
            isinstance(self.analysis_config, dict)
            and self.analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY)
        ):
            result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = self.plot_graph(
                [],
                [],
                self.analysis_config,
                raw_y=[],
                baseline_aligned=None,
            )
        else:
            self.plot_graph([], [])
        self.result = result
        return self.result

    def calculate_thd(self):
        """
        Calculate THD using the new three-phase architecture.

        Retrieves stimulus metadata from data_struct and calls the modern THD calculation pipeline.
        For mirror chirps, averages the forward and backward sweeps into a single curve.
        """
        # Get selected harmonics from analysis config
        # UI config stores harmonic orders directly (2, 3, 4, 10, 15, etc.)
        # Handle case where config might not have selected_labels (e.g., during initialization)
        if self.analysis_config is None:
            return self._finish_empty_distortion_result()

        self.selected_harmonics = self.analysis_config.get("selected_labels", [])

        if not self.selected_harmonics:
            # No harmonics selected, nothing to calculate
            return self._finish_empty_distortion_result()

        # Get signals and metadata from data_struct
        try:
            recorded_signal = resolve_analysis_channel_signal(self.data_struct, self.analysis_config, self.title_name)
        except Exception as e:
            MessageBox.warning(self, translate("提示"), str(e))
            return self._finish_empty_distortion_result()
        sample_rate = self.data_struct.sample_rate
        stimulus_info = self.data_struct.stimulus_info

        if recorded_signal is None or sample_rate is None or stimulus_info is None:
            raise ValueError("Missing required data: recorded_signal, sample_rate, or stimulus_info")

        # Convert stimulus_info to stimulus_metadata format.
        stimulus_metadata = _analysis_stimulus_metadata(stimulus_info, sample_rate)
        stimulus_method = stimulus_metadata["stimulus_method"]

        # Call the new three-phase architecture
        atfra = AudioThdFrequencyResponseAnalysis()
        detection_method = normalize_harmonic_detection_method(
            self.analysis_config.get(HARMONIC_DETECTION_METHOD_KEY)
        )
        thd_kwargs = {
            "stimulus_metadata": stimulus_metadata,
            "harmonic_orders": self.selected_harmonics,
            HARMONIC_DETECTION_METHOD_KEY: detection_method,
        }

        freq_value, harmonic, thd = atfra.calculate_thd_three_phase(recorded_signal, sample_rate, thd_kwargs)

        # Handle mirror chirps: average forward and backward sweeps
        if stimulus_method == "chirps" and "mirror" in stimulus_metadata["stimulus_type"]:
            # Split data in half (first half = backward sweep, second half = forward sweep)
            mid_point = len(thd) // 2
            thd_backward = thd[:mid_point]
            thd_forward = thd[mid_point:]
            freq_backward = freq_value[:mid_point]
            freq_forward = freq_value[mid_point:]

            # Reverse backward sweep to align frequencies with forward sweep
            thd_backward_reversed = thd_backward[::-1]

            # Average the two sweeps (handle potential length mismatch from odd/even split)
            min_len = min(len(thd_forward), len(thd_backward_reversed))
            thd = (thd_forward[:min_len] + thd_backward_reversed[:min_len]) / 2.0
            freq_value = freq_forward[:min_len]  # Use forward frequencies (ascending order)

        # Apply 1/6 octave smoothing for chirp signals only
        if stimulus_method == "chirps":
            freq_value, thd = smooth_to_octave_grid(freq_value, thd, fraction=6, method="log")

        # Keep the absolute curve for export/saving (do not subtract golden baseline).
        thd_raw = thd
        baseline_aligned = None

        # Golden sample baseline: use the signed current-minus-golden deviation curve.
        if isinstance(self.analysis_config, dict) and self.analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY):
            baseline = _load_golden_baseline_result(self.analysis_config, self.title_name)
            if baseline:
                base_freq = baseline.get("freq_value")
                base_thd = baseline.get("thd")
                if base_freq is not None and base_thd is not None:
                    try:
                        thd, baseline_aligned = _build_golden_curve_comparison(
                            freq_value,
                            thd_raw,
                            base_freq,
                            base_thd,
                        )
                    except Exception:
                        pass
            elif (
                GOLDEN_SAMPLE_DISPLAY_DEVIATION
                in _normalize_golden_sample_display_modes(self.analysis_config)
            ):
                MessageBox.warning(self, translate("提示"), translate("未找到黄金样本基准文件或基准数据，已按原始曲线分析"))

        invalid_golden_envelope = _is_invalid_golden_envelope_limit_comparison(
            self.analysis_config,
            baseline_aligned,
            thd_raw,
        )
        plot_config = self.analysis_config
        if invalid_golden_envelope:
            _clear_golden_envelope_result(self)
            _warn_invalid_golden_envelope(self)
            plot_config = dict(self.analysis_config)
            plot_config["limit_checked"] = False

        # Plot the results with threshold support
        if self.analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY):
            curve_exports = self.plot_graph(
                freq_value,
                thd,
                plot_config,
                raw_y=thd_raw,
                baseline_aligned=baseline_aligned,
            )
        else:
            curve_exports = self.plot_graph(freq_value, thd, plot_config)
        # Convert to list format for result storage
        if isinstance(harmonic, np.ndarray):
            harmonic = harmonic.tolist()
        if isinstance(freq_value, np.ndarray):
            freq_value = freq_value.tolist()
        if isinstance(thd, np.ndarray):
            thd = thd.tolist()
        if isinstance(thd_raw, np.ndarray):
            thd_raw = thd_raw.tolist()

        self.result = {"freq_value": freq_value, "harmonic": harmonic, "thd": thd, "thd_raw": thd_raw}
        if (
            isinstance(self.analysis_config, dict)
            and self.analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY)
        ):
            self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = curve_exports
        return self.result

    def plot_graph(
        self,
        freq_value,
        thd,
        analysis_config=None,
        *,
        raw_y=None,
        baseline_aligned=None,
    ):
        valid_data = self.check_valid_data(freq_value) and self.check_valid_data(thd)
        golden_enabled = (
            isinstance(analysis_config, dict)
            and analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY)
        )
        selected_modes = (
            _normalize_golden_sample_display_modes(analysis_config)
            if golden_enabled
            else ()
        )
        if selected_modes:
            self.configure_golden_sample_plots(selected_modes)
        else:
            self.reset_golden_sample_plots()
            self._last_golden_curve_exports = None

        freq_arr = np.asarray(freq_value, dtype=float)
        deviation_y = np.asarray(thd, dtype=float)
        measured_y = (
            np.asarray(raw_y, dtype=float)
            if raw_y is not None
            else deviation_y
        )
        baseline_arr = (
            np.asarray(baseline_aligned, dtype=float)
            if baseline_aligned is not None
            else None
        )
        envelope_selected = GOLDEN_SAMPLE_DISPLAY_ENVELOPE in selected_modes
        envelope_available = (
            envelope_selected
            and valid_data
            and measured_y.shape == freq_arr.shape
        )
        deviation_available = valid_data and deviation_y.shape == freq_arr.shape

        limit_mode = (
            str(analysis_config.get("limit_mode", "csv") or "csv").lower()
            if isinstance(analysis_config, dict)
            else "csv"
        )
        limit_active = bool(
            valid_data
            and analysis_config
            and analysis_config.get("limit_checked")
        )
        judgment_x = judgment_upper = judgment_lower = None
        matched_upper = matched_lower = None
        comparison_upper = comparison_lower = None
        outcome = None

        if limit_active:
            if limit_mode == "manual":
                try:
                    judgment_x, judgment_upper, judgment_lower = limits_from_manual_segments(
                        analysis_config,
                        freq_arr,
                        value_semantics=_golden_limit_value_semantics(analysis_config),
                    )
                except ManualLimitValidationError as exc:
                    MessageBox.warning(self, translate("提示"), str(exc))
                    return self._clear_unavailable_analysis_plots(
                        selected_modes
                    )
            else:
                limit_data = analysis_config.get("limit_data")
                if not limit_data:
                    return self._clear_unavailable_analysis_plots(
                        selected_modes
                    )
                judgment_x, judgment_upper, judgment_lower = limit_data

            offset_semantics = (
                _golden_limit_value_semantics(analysis_config)
                == LIMIT_VALUE_SEMANTICS_OFFSET
            )
            comparison_upper, comparison_lower = (
                _build_golden_offset_deviation_limits(
                    judgment_upper,
                    judgment_lower,
                )
                if offset_semantics
                else (judgment_upper, judgment_lower)
            )
            if offset_semantics and baseline_arr is not None:
                matched_upper, matched_lower = _match_nearest_relative_limits(
                    freq_arr,
                    judgment_x,
                    judgment_upper,
                    judgment_lower,
                )
                comparison_mask = _golden_offset_comparison_mask(
                    deviation_y,
                    matched_upper,
                    matched_lower,
                )
                if not np.any(comparison_mask):
                    _clear_golden_envelope_result(self)
                    _warn_no_golden_envelope_limit_overlap(self)
                    limit_active = False
            if limit_active:
                outcome = self._highlight_out_of_range_curve(
                    freq_arr,
                    deviation_y,
                    judgment_x,
                    comparison_upper,
                    comparison_lower,
                    covered_limit_margins_only=(
                        limit_mode == "manual" or offset_semantics
                    ),
                    render_out_segments=False,
                    write_result=False,
                )
                is_ok, deviation, out_mask = outcome
                self.data_struct.analysis_result_dict[self.title_name] = (
                    is_ok,
                    deviation,
                )

        if selected_modes:
            render_modes = (
                (GOLDEN_SAMPLE_DISPLAY_ENVELOPE, GOLDEN_SAMPLE_DISPLAY_DEVIATION)
                if len(selected_modes) == 2
                else selected_modes
            )
        else:
            render_modes = (GOLDEN_SAMPLE_DISPLAY_DEVIATION,)

        canonical_series = {}
        for mode in render_modes:
            plot_widget = (
                self.plot_for_golden_mode(mode)
                if selected_modes
                else self.analysis_plot
            )
            display_y = (
                measured_y
                if mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE
                else deviation_y
            )
            mode_shape_valid = (
                envelope_available
                if mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE
                else deviation_available
            )
            main_x = freq_arr
            main_y = display_y
            plot_limit_x = plot_upper = plot_lower = None
            if limit_active and mode_shape_valid:
                if limit_mode == "manual":
                    (
                        main_x,
                        main_y,
                        plot_limit_x,
                        plot_upper,
                        plot_lower,
                    ) = _resolve_manual_runtime_plot_data(
                        analysis_config,
                        freq_arr,
                        mode,
                        raw_y=display_y,
                        baseline_aligned=(
                            baseline_arr
                            if mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE
                            else None
                        ),
                        log_x=True,
                    )
                elif mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE and baseline_arr is not None:
                    main_x = freq_arr
                    main_y = measured_y
                    plot_limit_x = freq_arr
                    plot_upper, plot_lower = _build_golden_envelope_limits(
                        baseline_arr,
                        matched_upper,
                        matched_lower,
                    )
                else:
                    plot_limit_x = judgment_x
                    plot_upper = comparison_upper
                    plot_lower = comparison_lower

            if selected_modes:
                main_x, main_y = self._finite_curve_points(main_x, main_y)
                mode_available = main_x.size > 0
            else:
                mode_available = mode_shape_valid
            self._render_distortion_mode(
                plot_widget,
                mode,
                main_x,
                main_y,
                analysis_config,
                limit_x=plot_limit_x,
                upper=plot_upper,
                lower=plot_lower,
                baseline_x=freq_arr,
                baseline_y=baseline_arr,
                out_mask=None if outcome is None else outcome[2],
                out_x=freq_arr,
                out_y=display_y,
            )
            if mode_available:
                canonical_series[mode] = (main_x, main_y)

        if selected_modes:
            self._apply_golden_sample_plot_titles()
        self._finalize_plot_view_ranges_after_render()
        if not selected_modes:
            return None
        return self._store_golden_curve_exports(
            selected_modes,
            canonical_series,
        )

    def _clear_unavailable_analysis_plots(self, selected_modes):
        self._primary_analysis_plot.clear()
        if self._secondary_analysis_plot is not None:
            self._secondary_analysis_plot.clear()
        self._finalize_plot_view_ranges_after_render()
        return self._store_golden_curve_exports(selected_modes, {})

    def _store_golden_curve_exports(self, selected_modes, series_by_mode):
        if not selected_modes:
            self._last_golden_curve_exports = None
            return None
        payload = build_golden_sample_curve_exports(
            selected_modes,
            {
                mode: self._valid_canonical_series(series_by_mode.get(mode))
                for mode in selected_modes
            },
        )
        self._last_golden_curve_exports = payload
        return payload

    @staticmethod
    def _finite_curve_points(x_data, y_data):
        try:
            x_arr = np.asarray(x_data, dtype=float)
            y_arr = np.asarray(y_data, dtype=float)
        except (TypeError, ValueError):
            return np.asarray([], dtype=float), np.asarray([], dtype=float)
        if (
            x_arr.ndim != 1
            or y_arr.ndim != 1
            or x_arr.size != y_arr.size
        ):
            return np.asarray([], dtype=float), np.asarray([], dtype=float)
        finite = np.isfinite(x_arr) & np.isfinite(y_arr)
        return x_arr[finite], y_arr[finite]

    @classmethod
    def _valid_canonical_series(cls, series):
        if series is None:
            return None
        x_arr, y_arr = cls._finite_curve_points(*series)
        if x_arr.size == 0:
            return None
        return x_arr, y_arr

    def _render_distortion_mode(
        self,
        plot_widget,
        mode,
        main_x,
        main_y,
        analysis_config,
        *,
        limit_x=None,
        upper=None,
        lower=None,
        baseline_x=None,
        baseline_y=None,
        out_mask=None,
        out_x=None,
        out_y=None,
    ):
        has_limits = limit_x is not None and upper is not None and lower is not None
        if has_limits:
            LimitPlotUtils.setup_limit_plot(
                plot_widget,
                main_x,
                main_y,
                limit_x,
                upper,
                lower,
                x_label="Frequency (Hz)",
                y_label=self._distortion_y_label(),
                log_x=True,
                curve_name=self._distortion_curve_label(),
                curve_colors=self.curve_colors(analysis_config),
            )
        else:
            plot_widget.clear()
            if self.check_valid_data(main_x) and self.check_valid_data(main_y):
                plot_widget.plot(
                    main_x,
                    main_y,
                    pen=mkPen(
                        color=self.curve_colors(analysis_config)[MAIN_CURVE_COLOR],
                        width=2,
                    ),
                    name=self._distortion_curve_label(),
                )
            plot_widget.setLabel("left", self._distortion_y_label())
            plot_widget.setLabel("bottom", "Frequency (Hz)")
            plot_widget.setLogMode(x=True, y=False)
            plot_widget.showGrid(x=True, y=True)

        if (
            mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE
            and baseline_y is not None
            and np.asarray(baseline_y).shape == np.asarray(baseline_x).shape
        ):
            plot_widget.plot(
                baseline_x,
                baseline_y,
                pen=mkPen(color=(160, 160, 160), width=2),
                name=translate("黄金样本"),
            )
        title = self._distortion_plot_title()
        if title is not None:
            plot_widget.setTitle(title)
        if out_mask is not None:
            LimitPlotUtils.plot_out_segments(
                plot_widget,
                np.asarray(out_x, dtype=float),
                np.asarray(out_y, dtype=float),
                np.asarray(out_mask, dtype=bool),
            )

    def _distortion_curve_label(self):
        return "THD"

    def _distortion_y_label(self):
        return "Distortion(%)"

    def _distortion_plot_title(self):
        if self.selected_label is None:
            return None
        return f"The Distortion of {self.selected_label.text()} order"

    def _highlight_out_of_range_curve(
        self,
        freq_value,
        y_data,
        csv_freq_list,
        csv_upper_list,
        csv_lower_list,
        *,
        covered_limit_margins_only=False,
        plot_y_data=None,
        render_out_segments=True,
        write_result=True,
    ):
        """
        Highlight out-of-limit segments in THD curve.

        Note:
        - Matching logic: kept here (nearest neighbor + index boundary filter)
        - Deviation calculation: kept here (THD has special logic for compatibility)
        - Out-of-limit plotting: uses LimitPlotUtils.plot_out_segments()

        Args:
            freq_value: Frequency array
            y_data: THD value array
            csv_freq_list: CSV frequency list
            csv_upper_list: Upper limit list
            csv_lower_list: Lower limit list
        """
        is_ok, deviation, out_mask = self._evaluate_distortion_limits(
            freq_value,
            y_data,
            csv_freq_list,
            csv_upper_list,
            csv_lower_list,
            covered_limit_margins_only=covered_limit_margins_only,
        )
        if write_result:
            self.data_struct.analysis_result_dict[self.title_name] = (
                is_ok,
                deviation,
            )
        if render_out_segments:
            plotted_y = (
                np.asarray(y_data)
                if plot_y_data is None
                else np.asarray(plot_y_data)
            )
            LimitPlotUtils.plot_out_segments(
                self.analysis_plot,
                np.asarray(freq_value),
                plotted_y,
                out_mask,
            )
        return is_ok, deviation, out_mask

    def _evaluate_distortion_limits(
        self,
        freq_value,
        y_data,
        csv_freq_list,
        csv_upper_list,
        csv_lower_list,
        *,
        covered_limit_margins_only=False,
    ):
        freq_arr = np.asarray(freq_value)
        y_arr = np.asarray(y_data)
        csv_freq_arr = np.asarray(csv_freq_list)
        csv_upper_arr = np.asarray(csv_upper_list, dtype=float)
        csv_lower_arr = np.asarray(csv_lower_list, dtype=float)

        max_csv_freq = max(csv_freq_list)
        min_csv_freq = min(csv_freq_list)
        freq_arr_capacity = freq_arr.size

        # === 1. THD specific matching and deviation calculation ===
        # Note: original logic retained due to THD's special deviation requirements
        deviation: float = 0.0
        no_deviation_flag = True
        margin_initialized = False
        out_mask = np.zeros(freq_arr_capacity, dtype=bool)

        for i, f in enumerate(freq_arr):
            if covered_limit_margins_only and (not np.isfinite(f) or not np.isfinite(y_arr[i])):
                continue

            # Find nearest CSV frequency point
            table_index = int(np.argmin(np.abs(csv_freq_arr - f)))
            if (i + 1) != freq_arr_capacity:
                next_table_index = int(np.argmin(np.abs(csv_freq_arr - freq_arr[i + 1])))
            else:
                next_table_index = table_index

            # Index boundary filter: skip if current and next point map to same boundary index
            if f < min_csv_freq and table_index == next_table_index:
                continue
            if f > max_csv_freq and table_index == next_table_index:
                continue

            upper_val = csv_upper_arr[table_index]
            lower_val = csv_lower_arr[table_index]
            if covered_limit_margins_only:
                has_upper_limit = np.isfinite(upper_val)
                has_lower_limit = np.isfinite(lower_val)
            else:
                has_upper_limit = not np.isnan(upper_val)
                has_lower_limit = not np.isnan(lower_val)

            is_out = False
            if has_upper_limit and y_arr[i] > upper_val:
                if no_deviation_flag:
                    deviation = 0.0
                    no_deviation_flag = False
                deviation = max(deviation, abs(y_arr[i] - upper_val))
                is_out = True

            if has_lower_limit and y_arr[i] < lower_val:
                if no_deviation_flag:
                    deviation = 0.0
                    no_deviation_flag = False
                deviation = max(deviation, abs(y_arr[i] - lower_val))
                is_out = True

            out_mask[i] = is_out

            if not is_out and no_deviation_flag and covered_limit_margins_only:
                # Manual gaps and one-sided envelope limits use NaN for uncovered sides.
                margins = []
                if has_upper_limit:
                    margins.append(abs(y_arr[i] - upper_val))
                if has_lower_limit:
                    margins.append(abs(y_arr[i] - lower_val))
                if margins:
                    deviation_value = min(margins)
                    deviation = min(deviation, deviation_value) if margin_initialized else deviation_value
                    margin_initialized = True
            elif not is_out and no_deviation_flag:
                # Legacy CSV behavior: compare every data point to both matched table limits.
                deviation_value = min(min(np.abs(y_arr - upper_val)), min(np.abs(y_arr - lower_val)))
                deviation = min(deviation, deviation_value) if deviation > 0 else deviation_value

        deviation = round(deviation, 2)
        is_ok = not np.any(out_mask)
        return is_ok, deviation, out_mask

    @staticmethod
    def check_valid_data(data):
        return isinstance(data, (list, np.ndarray)) and len(data) > 0


class RubAndBuzz(Distortion):
    """
    Rub & Buzz analysis widget - displays high-order harmonic distortion (10th+ harmonics).

    Inherits from Distortion and reuses all calculation methods.
    The only difference is the harmonic range enforced by RbConfigWindow (10-35 instead of 2-35).
    """

    def __init__(self, title_name):
        super().__init__(title_name)
        # Inherits all attributes and methods from Distortion
        # No additional state or overrides needed - harmonic range is controlled by config dialog


class PerceptualRubAndBuzz(RubAndBuzz):
    """
    Perceptual Rub & Buzz analysis widget - displays SC-based perceptual indicator of harmonics (2nd-35th).

    Inherits from RubAndBuzz but uses the SoundCheck/Listen (SC) perceptual model.
    Y-axis shows TotalNL / EHS / TotalNL×EHS (PRB Index or PRB Loudness). Unlike standard RB (10th-35th),
    PRB analyzes the full harmonic range (2nd-35th).
    """

    def __init__(self, title_name):
        super().__init__(title_name)
        self._prb_curve_label = translate("感知失真指数")
        self._prb_y_label = translate("感知失真指数 (phon)")

    def calculate_thd(self):
        """
        Calculate perceptual loudness using three-phase architecture with psychoacoustic models.

        Overrides parent method to use calculate_perceptual_thd_three_phase instead of
        calculate_thd_three_phase.
        """
        # Get selected harmonics from analysis config
        # Handle case where config might not have selected_labels (e.g., during initialization)
        if self.analysis_config is None:
            return self._finish_empty_distortion_result()

        # PRB uses a fixed harmonic range (2nd-35th). The config dialog no longer exposes harmonic selection.
        self.selected_harmonics = list(range(2, 36))

        # PRB supports only the SoundCheck/Listen ("sc") method.
        prb_method = "sc"

        # Get signals and metadata from data_struct
        try:
            recorded_signal = resolve_analysis_channel_signal(self.data_struct, self.analysis_config, self.title_name)
        except Exception as e:
            MessageBox.warning(self, translate("提示"), str(e))
            return self._finish_empty_distortion_result()
        sample_rate = self.data_struct.sample_rate
        stimulus_info = self.data_struct.stimulus_info

        if recorded_signal is None or sample_rate is None or stimulus_info is None:
            raise ValueError("Missing required data: recorded_signal, sample_rate, or stimulus_info")

        if not self._resolve_v2pa_factor_for_analysis():
            self.analysis_plot.clear()
            return self._finish_empty_distortion_result()

        # Convert stimulus_info to stimulus_metadata format.
        stimulus_metadata = _analysis_stimulus_metadata(stimulus_info, sample_rate)
        stimulus_method = stimulus_metadata["stimulus_method"]

        # Call the PERCEPTUAL three-phase architecture
        v2pa_factor = self.v2pa_factor

        atfra = AudioThdFrequencyResponseAnalysis()
        masking_config = {}
        cfg_masking = self.analysis_config.get("masking_config")
        if isinstance(cfg_masking, dict):
            masking_config.update(cfg_masking)
        masking_config["prb_method"] = prb_method

        # Paper-aligned default: plot the combined indicator TotalNL×EHS unless explicitly overridden.
        sc_metric = str(masking_config.get("sc_metric", "totalnl_x_ehs")).strip().lower()
        if sc_metric not in {"totalnl", "totalnl_phons", "ehs", "totalnl_x_ehs"}:
            sc_metric = "totalnl_x_ehs"
        masking_config["sc_metric"] = sc_metric
        if sc_metric == "ehs":
            self._prb_curve_label = "EHS"
            self._prb_y_label = "EHS"
        elif sc_metric == "totalnl_x_ehs":
            self._prb_curve_label = translate("感知失真指数")
            self._prb_y_label = translate("感知失真指数 (phon)")
        else:
            self._prb_curve_label = translate("感知失真响度")
            self._prb_y_label = translate("感知失真响度 (phon)")
        thd_kwargs = {
            "stimulus_metadata": stimulus_metadata,
            "harmonic_orders": self.selected_harmonics,
            "masking_config": masking_config,
        }

        freq_value, harmonic, perceptual_loudness = atfra.calculate_perceptual_thd_three_phase(
            recorded_signal, sample_rate, thd_kwargs, v2pa_factor=v2pa_factor
        )

        # Handle mirror chirps: average forward and backward sweeps
        if stimulus_method == "chirps" and "mirror" in stimulus_metadata["stimulus_type"]:
            # Split data in half
            mid_point = len(perceptual_loudness) // 2
            loudness_backward = perceptual_loudness[:mid_point]
            loudness_forward = perceptual_loudness[mid_point:]
            freq_backward = freq_value[:mid_point]
            freq_forward = freq_value[mid_point:]

            # Reverse backward sweep
            loudness_backward_reversed = loudness_backward[::-1]

            # Average the two sweeps
            min_len = min(len(loudness_forward), len(loudness_backward_reversed))
            perceptual_loudness = (loudness_forward[:min_len] + loudness_backward_reversed[:min_len]) / 2.0
            freq_value = freq_forward[:min_len]

        # Apply 1/6 octave smoothing for chirp signals only
        if stimulus_metadata["stimulus_method"] == "chirps":
            freq_value, perceptual_loudness = smooth_to_octave_grid(
                freq_value, perceptual_loudness, fraction=6, method="log"
            )

        # Keep the absolute curve for export/saving (do not subtract golden baseline).
        perceptual_loudness_raw = perceptual_loudness
        baseline_aligned = None

        # Golden sample baseline: use the signed current-minus-golden deviation curve.
        if isinstance(self.analysis_config, dict) and self.analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY):
            baseline = _load_golden_baseline_result(self.analysis_config, self.title_name)
            if baseline:
                base_freq = baseline.get("freq_value")
                base_y = baseline.get("thd")  # stored under 'thd' for backward compatibility
                if base_freq is not None and base_y is not None:
                    try:
                        perceptual_loudness, baseline_aligned = _build_golden_curve_comparison(
                            freq_value,
                            perceptual_loudness_raw,
                            base_freq,
                            base_y,
                        )
                    except Exception:
                        pass
            elif (
                GOLDEN_SAMPLE_DISPLAY_DEVIATION
                in _normalize_golden_sample_display_modes(self.analysis_config)
            ):
                MessageBox.warning(self, translate("提示"), translate("未找到黄金样本基准文件或基准数据，已按原始曲线分析"))

        invalid_golden_envelope = _is_invalid_golden_envelope_limit_comparison(
            self.analysis_config,
            baseline_aligned,
            perceptual_loudness_raw,
        )
        plot_config = self.analysis_config
        if invalid_golden_envelope:
            _clear_golden_envelope_result(self)
            _warn_invalid_golden_envelope(self)
            plot_config = dict(self.analysis_config)
            plot_config["limit_checked"] = False

        # Plot the results with threshold support (Y-axis will be in phons)
        if self.analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY):
            curve_exports = self.plot_graph(
                freq_value,
                perceptual_loudness,
                plot_config,
                raw_y=perceptual_loudness_raw,
                baseline_aligned=baseline_aligned,
            )
        else:
            curve_exports = self.plot_graph(
                freq_value,
                perceptual_loudness,
                plot_config,
            )
        # Convert to list format for result storage
        if isinstance(harmonic, np.ndarray):
            harmonic = harmonic.tolist()
        if isinstance(freq_value, np.ndarray):
            freq_value = freq_value.tolist()
        if isinstance(perceptual_loudness, np.ndarray):
            perceptual_loudness = perceptual_loudness.tolist()
        if isinstance(perceptual_loudness_raw, np.ndarray):
            perceptual_loudness_raw = perceptual_loudness_raw.tolist()

        # Note: "thd" key name kept for backward compatibility, but contains phons
        self.result = {
            "freq_value": freq_value,
            "harmonic": harmonic,
            "thd": perceptual_loudness,
            "thd_raw": perceptual_loudness_raw,
        }
        if (
            isinstance(self.analysis_config, dict)
            and self.analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY)
        ):
            self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = curve_exports
        return self.result

    def plot_graph(
        self,
        freq_value,
        perceptual_loudness,
        analysis_config=None,
        *,
        raw_y=None,
        baseline_aligned=None,
    ):
        return super().plot_graph(
            freq_value,
            perceptual_loudness,
            analysis_config,
            raw_y=raw_y,
            baseline_aligned=baseline_aligned,
        )

    def _distortion_curve_label(self):
        return self._prb_curve_label

    def _distortion_y_label(self):
        return self._prb_y_label

    def _distortion_plot_title(self):
        if self.selected_label is None:
            return None
        return f"Perceived Loudness of {self.selected_label.text()} order"


class Spl(AnalysisGraphWidget):
    plot_view_allow_x = True
    plot_view_allow_y = True

    def __init__(self, title_name):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.v2pa_factor = None
        self.analysis_config = None
        self.result = {}
        self.title_name = title_name

        self.setWindowTitle(title_name)

    def _get_spl_label(self):
        """Get SPL y-axis label based on weighting type."""
        return f"SPL ({self._get_spl_unit()})"

    def _get_spl_unit(self):
        """Get the display unit based on the configured frequency weighting."""
        weighting = self.analysis_config.get("weighting", "Z") if self.analysis_config else "Z"
        return resolve_spl_unit(weighting)

    def _set_overall_spl_title(self, overall_spl):
        if overall_spl is None:
            self.analysis_plot.setTitle("")
            return
        value_text = "--" if not np.isfinite(overall_spl) else f"{float(overall_spl):.2f}"
        self.analysis_plot.setTitle(
            translate("总体声压级：{0} {1}").format(value_text, self._get_spl_unit()),
            size="14px",
            color="k",
        )

    def _resolve_spl_window_size(self, sample_rate):
        return resolve_spl_window_size(self.analysis_config, sample_rate)

    def _resolve_spl_smoothing(self, sample_rate, series_len):
        return resolve_spl_smoothing(self.analysis_config, sample_rate, series_len)

    def _apply_spl_analysis_time_range(self, recorded_signal, sample_rate):
        return apply_spl_analysis_time_range(recorded_signal, sample_rate, self.analysis_config)

    def calculate_spl(self):
        # calculate Sound Pressure Level according to recorded_signal
        try:
            recorded_signal = resolve_analysis_channel_signal(self.data_struct, self.analysis_config, self.title_name)
        except Exception as e:
            MessageBox.warning(self, translate("提示"), str(e))
            return False
        sample_rate = self.data_struct.sample_rate
        if recorded_signal is None or sample_rate is None:
            MessageBox.warning(self, translate("提示"), translate("声压级分析失败：没有可用录音数据。"))
            return False
        if not self._resolve_v2pa_factor_for_analysis():
            return False
        reference_pressure = 20e-6
        window_size = self._resolve_spl_window_size(sample_rate)
        weighting = self.analysis_config.get("weighting", "Z") if self.analysis_config else "Z"
        if weighting and weighting.upper() not in ["NONE", "Z"]:
            recorded_signal = apply_weighting_filter(
                recorded_signal, sample_rate, weighting=weighting, zero_phase=False
            )
        analysis_signal, analysis_start_sample = self._apply_spl_analysis_time_range(recorded_signal, sample_rate)
        show_overall_spl = bool((self.analysis_config or {}).get("show_overall_spl", False))
        overall_spl = None
        if show_overall_spl:
            overall_spl = calculate_overall_spl(
                analysis_signal,
                reference_pressure,
                v2pa_factor=self.v2pa_factor,
            )
        signal_spl = AudioThdFrequencyResponseAnalysis().spl_calculation(
            analysis_signal,
            reference_pressure,
            window_size=window_size,
            v2pa_factor=self.v2pa_factor,
            trim_edges=True,
        )
        start_index = 0 if len(signal_spl) == len(analysis_signal) else window_size // 2
        signal_duration = (np.arange(len(signal_spl), dtype=float) + float(start_index)) / float(sample_rate)
        signal_duration = signal_duration + (float(analysis_start_sample) / float(sample_rate))

        smoothing = self._resolve_spl_smoothing(sample_rate, len(signal_spl))
        if smoothing:
            # NOTE: Do not apply RMS smoothing on dB values (squaring negatives turns silence into ~100 dB).
            smooth_window_size, smooth_method = smoothing
            signal_spl = smooth(signal_spl, window_size=smooth_window_size, method=smooth_method)
        limit_checked = self.analysis_config.get("limit_checked")
        if limit_checked:
            limit_mode = str(self.analysis_config.get("limit_mode", "csv") or "csv").lower()
            plot_time_list = None
            plot_upper_list = None
            plot_lower_list = None
            if limit_mode == "manual":
                try:
                    csv_time_list, csv_upper_list, csv_lower_list = limits_from_manual_segments(
                        self.analysis_config, signal_duration
                    )
                    _, _, plot_time_list, plot_upper_list, plot_lower_list = (
                        _resolve_manual_runtime_plot_data(
                            self.analysis_config,
                            signal_duration,
                            GOLDEN_SAMPLE_DISPLAY_DEVIATION,
                            log_x=False,
                        )
                    )
                except ManualLimitValidationError as exc:
                    MessageBox.warning(self, translate("提示"), str(exc))
                    return False
            else:
                result = self.analysis_config.get("limit_data")
                if not result:
                    return False
                csv_time_list, csv_upper_list, csv_lower_list = result
            self.plot_spl_with_limits(
                signal_duration,
                signal_spl,
                csv_time_list,
                csv_upper_list,
                csv_lower_list,
                plot_time_list=plot_time_list,
                plot_upper_list=plot_upper_list,
                plot_lower_list=plot_lower_list,
            )
        else:
            self.plot_spl(signal_duration, signal_spl)
        self._set_overall_spl_title(overall_spl)
        self.result = {
            "signal_duration": signal_duration.tolist(),
            "recorded_signal": np.asarray(analysis_signal).tolist(),
            "signal_spl": signal_spl.tolist(),
        }
        if show_overall_spl:
            self.result["overall_spl"] = overall_spl
        return self.result

    def plot_spl_with_limits(
        self,
        signal_duration,
        signal_spl,
        csv_time_list,
        csv_upper_list,
        csv_lower_list,
        *,
        plot_time_list=None,
        plot_upper_list=None,
        plot_lower_list=None,
    ):
        """
        Plot SPL time-domain curve and highlight out-of-limit segments.

        Note:
        - Uses LimitPlotUtils.setup_limit_plot() for canvas, curves, and axis setup
        - Matching logic: kept here (nearest neighbor + time threshold, SPL specific)
        - Limit comparison: uses LimitPlotUtils.compare_with_limits()
        - Out-of-limit plotting: uses LimitPlotUtils.plot_out_segments()

        Args:
            signal_duration: Time axis array
            signal_spl: SPL value array
            csv_time_list: CSV time point list
            csv_upper_list: Upper limit list
            csv_lower_list: Lower limit list
            plot_time_list: Optional plot-only time points
            plot_upper_list: Optional plot-only upper-limit points
            plot_lower_list: Optional plot-only lower-limit points
        """
        plot_time_list = csv_time_list if plot_time_list is None else plot_time_list
        plot_upper_list = csv_upper_list if plot_upper_list is None else plot_upper_list
        plot_lower_list = csv_lower_list if plot_lower_list is None else plot_lower_list

        # === 1. Common plot setup (clear, draw main curve and limit curves, set axes) ===
        # Note: SPL time-domain uses linear scale (log_x=False), Y label is dynamic
        LimitPlotUtils.setup_limit_plot(
            self.analysis_plot,
            signal_duration,
            signal_spl,
            plot_time_list,
            plot_upper_list,
            plot_lower_list,
            x_label="Time (s)",
            y_label=self._get_spl_label(),
            log_x=False,
            curve_colors=self.curve_colors(),
        )

        # === 2. Matching: nearest neighbor + time threshold filter (SPL specific) ===
        max_time_diff = 0.01  # 10 ms threshold
        sig_t = np.asarray(signal_duration, dtype=float)
        sig_spl = np.asarray(signal_spl, dtype=float)
        csv_t = np.asarray(csv_time_list, dtype=float)
        csv_u = np.asarray(csv_upper_list, dtype=float)
        csv_l = np.asarray(csv_lower_list, dtype=float)

        # Use searchsorted for vectorized nearest index lookup (O(N*logM) instead of O(N*M))
        insert_idx = np.searchsorted(csv_t, sig_t)
        insert_idx = np.clip(insert_idx, 0, len(csv_t) - 1)
        left_idx = np.clip(insert_idx - 1, 0, len(csv_t) - 1)
        dist_right = np.abs(csv_t[insert_idx] - sig_t)
        dist_left = np.abs(csv_t[left_idx] - sig_t)
        nearest_idx = np.where(dist_left < dist_right, left_idx, insert_idx)

        # Time threshold filter: points exceeding threshold are invalid
        nearest_time = csv_t[nearest_idx]
        valid_mask = np.abs(nearest_time - sig_t) <= max_time_diff

        # Get upper/lower limits for each signal point
        upper_at = csv_u[nearest_idx]
        lower_at = csv_l[nearest_idx]

        # === 5. Limit comparison using LimitPlotUtils ===
        out_mask, deviation, is_ok = LimitPlotUtils.compare_with_limits(sig_spl, upper_at, lower_at, valid_mask)

        # === 6. Save result ===
        self.data_struct.analysis_result_dict[self.title_name] = (is_ok, deviation)

        # === 7. Plot out-of-limit segments using LimitPlotUtils ===
        LimitPlotUtils.plot_out_segments(self.analysis_plot, sig_t, sig_spl, out_mask)

    def plot_spl(self, signal_duration, signal_spl):
        self.analysis_plot.clear()
        main_color = self.curve_colors()[MAIN_CURVE_COLOR]
        self.analysis_plot.plot(signal_duration, signal_spl, pen=mkPen(color=main_color, width=2))
        self.analysis_plot.setLabel("left", self._get_spl_label())
        self.analysis_plot.setLabel("bottom", "Time (s)")
        self.analysis_plot.showGrid(x=True, y=True)


class SplFrequency(AnalysisGraphWidget):
    """
    SPL vs Frequency analysis (output level curve for the current drive level).

    Requires stimulus_info (step/chirp) to map each segment/frame to a frequency.
    """

    plot_view_allow_x = True
    plot_view_allow_y = True

    def __init__(self, title_name):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.v2pa_factor = None
        self.analysis_config = None
        self.result = {}
        self._last_golden_curve_exports = None
        self.title_name = title_name
        self.setWindowTitle(title_name)

    def calculate_spl(self):
        analysis_config = self.analysis_config or {}
        selected_modes = _prepare_golden_response_plots(self, analysis_config)
        try:
            recorded_signal = resolve_analysis_channel_signal(self.data_struct, self.analysis_config, self.title_name)
        except Exception as e:
            MessageBox.warning(self, translate("提示"), str(e))
            self.result = {"frequency_list": [], "spl_db": [], "spl_db_raw": []}
            if selected_modes:
                self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = (
                    _clear_golden_response_plots(self, selected_modes)
                )
            else:
                self.plot_spl_frequency([], [])
            return self.result
        sample_rate = self.data_struct.sample_rate
        stimulus_info = self.data_struct.stimulus_info or {}

        if recorded_signal is None or sample_rate is None or not stimulus_info:
            self.result = {"frequency_list": [], "spl_db": [], "spl_db_raw": []}
            if selected_modes:
                self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = (
                    _clear_golden_response_plots(self, selected_modes)
                )
            else:
                self.plot_spl_frequency([], [])
            return self.result

        if not self._resolve_v2pa_factor_for_analysis():
            self.result = {"frequency_list": [], "spl_db": [], "spl_db_raw": []}
            if selected_modes:
                self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = (
                    _clear_golden_response_plots(self, selected_modes)
                )
            else:
                self.plot_spl_frequency([], [])
            return self.result

        stimulus_metadata = _analysis_stimulus_metadata(stimulus_info, sample_rate)
        stimulus_method = stimulus_metadata["stimulus_method"]

        try:
            analyzer = SplFrequencyAnalyzer(sample_rate=int(sample_rate))
            result = analyzer.compute(
                recorded_signal,
                stimulus_metadata=stimulus_metadata,
                v2pa_factor=self.v2pa_factor,
                splf_calc_mode=analysis_config.get("splf_calc_mode", "fundamental"),
            )
        except Exception as e:
            MessageBox.warning(self, translate("提示"), translate("声压级-频率计算失败: {0}").format(str(e)[:200]))
            self.result = {"frequency_list": [], "spl_db": [], "spl_db_raw": []}
            if selected_modes:
                self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = (
                    _clear_golden_response_plots(self, selected_modes)
                )
            else:
                self.plot_spl_frequency([], [])
            return self.result

        frequency_list = np.asarray(result.frequencies_hz, dtype=float)
        spl_db = np.asarray(result.spl_db, dtype=float)

        # Optional octave smoothing (frequency-domain).
        octave_smoothing = analysis_config.get("octave_smoothing", None)
        if octave_smoothing is None and analysis_config.get("smooth_checked"):
            octave_smoothing = 6
        try:
            octave_smoothing = int(octave_smoothing) if octave_smoothing is not None else 0
        except Exception:
            octave_smoothing = 0

        skip_smoothing_for_duplicates = (
            stimulus_method == "frequency_stepped" and _has_duplicate_finite_frequency_points(frequency_list)
        )
        if octave_smoothing in {1, 3, 6, 12, 24, 48} and spl_db.size > 1 and not skip_smoothing_for_duplicates:
            try:

                freq = np.asarray(frequency_list, dtype=float)
                val = np.asarray(spl_db, dtype=float)
                mask = np.isfinite(freq) & np.isfinite(val) & (freq > 0.0)
                freq = freq[mask]
                val = val[mask]
                if freq.size > 1:
                    sort_idx = np.argsort(freq)
                    freq = freq[sort_idx]
                    val = val[sort_idx]
                    freq, unique_idx = np.unique(freq, return_index=True)
                    val = val[unique_idx]

                    frequency_list, spl_db = smooth_to_octave_grid(freq, val, fraction=octave_smoothing, method="log")
            except Exception:
                pass

        # Keep the absolute curve for export/saving (do not subtract golden baseline).
        spl_db_raw = spl_db
        baseline_aligned = None

        # Golden sample baseline: use the signed current-minus-golden deviation curve.
        if analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY):
            baseline = _load_golden_baseline_result(analysis_config, self.title_name)
            if baseline:
                base_freq = baseline.get("frequency_list")
                base_spl = baseline.get("spl_db")
                if base_freq is not None and base_spl is not None:
                    try:
                        spl_db, baseline_aligned = _build_golden_curve_comparison(
                            frequency_list,
                            spl_db_raw,
                            base_freq,
                            base_spl,
                        )
                    except Exception:
                        pass
            elif GOLDEN_SAMPLE_DISPLAY_DEVIATION in selected_modes:
                MessageBox.warning(self, translate("提示"), translate("未找到黄金样本基准文件或基准数据，已按原始曲线分析"))

        curve_exports = None
        if selected_modes:
            curve_exports = _plot_golden_response_views(
                self,
                frequency_list,
                spl_db,
                spl_db_raw,
                baseline_aligned,
                analysis_config,
                selected_modes,
                "SPL (dB)",
            )
            if curve_exports is False:
                return False
        elif analysis_config.get("limit_checked"):
            limit_mode = str(analysis_config.get("limit_mode", "csv") or "csv").lower()
            manual_plot_data = None
            if limit_mode == "manual":
                try:
                    manual_limit_x = _sorted_finite_positive_x_for_limits(frequency_list, spl_db)
                    csv_freq_list, csv_upper_list, csv_lower_list = limits_from_manual_segments(
                        analysis_config,
                        manual_limit_x,
                        value_semantics=_golden_limit_value_semantics(analysis_config),
                    )
                    manual_plot_data = _resolve_manual_runtime_plot_data(
                        analysis_config,
                        frequency_list,
                        _normalize_golden_sample_display_mode(analysis_config),
                        raw_y=spl_db_raw,
                        baseline_aligned=baseline_aligned,
                        log_x=True,
                        positive_x_support=_finite_positive_x_support(frequency_list),
                    )
                except ManualLimitValidationError as exc:
                    MessageBox.warning(self, translate("提示"), str(exc))
                    return False
            else:
                result = analysis_config.get("limit_data")
                if not result:
                    return False
                csv_freq_list, csv_upper_list, csv_lower_list = result
            self.plot_spl_frequency_with_limits(
                frequency_list,
                spl_db,
                csv_freq_list,
                csv_upper_list,
                csv_lower_list,
                raw_y=spl_db_raw,
                baseline_aligned=baseline_aligned,
                display_mode=_normalize_golden_sample_display_mode(analysis_config),
                manual_plot_data=manual_plot_data,
            )
        else:
            self.plot_spl_frequency(frequency_list, spl_db)

        self.result = {
            "frequency_list": frequency_list.tolist(),
            "spl_db": spl_db.tolist(),
            "spl_db_raw": spl_db_raw.tolist() if isinstance(spl_db_raw, np.ndarray) else spl_db_raw,
        }
        if selected_modes:
            self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = curve_exports
        return self.result

    def plot_spl_frequency_with_limits(
        self,
        frequency_list,
        spl_db,
        csv_freq_list,
        csv_upper_list,
        csv_lower_list,
        *,
        raw_y=None,
        baseline_aligned=None,
        display_mode=GOLDEN_SAMPLE_DISPLAY_DEVIATION,
        manual_plot_data=None,
    ):
        """
        Plot SPLF (SPL-Frequency) curve and highlight out-of-limit segments.

        Note:
        - Uses LimitPlotUtils.setup_limit_plot() for canvas, curves, and axis setup
        - Uses LimitPlotUtils.check_interp_limits() for interpolation and limit check
        - Uses LimitPlotUtils.plot_out_segments() for out-of-limit plotting

        Args:
            frequency_list: Frequency array
            spl_db: SPL value array
            csv_freq_list: CSV frequency list
            csv_upper_list: Upper limit list
            csv_lower_list: Lower limit list
        """
        # === 1. Preprocess: sort data by frequency ===
        freq_arr = np.asarray(frequency_list, dtype=float)
        spl_arr = np.asarray(spl_db, dtype=float)
        mask = np.isfinite(freq_arr) & np.isfinite(spl_arr) & (freq_arr > 0)
        freq_valid = freq_arr[mask]
        spl_valid = spl_arr[mask]
        envelope_mode = (
            display_mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE
            and raw_y is not None
            and baseline_aligned is not None
        )
        display_valid = np.asarray(raw_y, dtype=float)[mask] if envelope_mode else spl_valid
        if freq_valid.size > 1:
            sort_idx = np.argsort(freq_valid)
            freq_valid = freq_valid[sort_idx]
            spl_valid = spl_valid[sort_idx]
            display_valid = display_valid[sort_idx]

        display_x = freq_valid
        display_y = display_valid
        if envelope_mode:
            if manual_plot_data is not None:
                display_x, display_y, plot_limit_x, plot_upper, plot_lower = manual_plot_data
            else:
                display_x, display_y, plot_upper, plot_lower = _build_interpolated_golden_envelope_plot(
                    freq_arr,
                    raw_y,
                    baseline_aligned,
                    csv_freq_list,
                    csv_upper_list,
                    csv_lower_list,
                )
                plot_limit_x = display_x
        else:
            if manual_plot_data is not None:
                _, _, plot_limit_x, plot_upper, plot_lower = manual_plot_data
            else:
                plot_limit_x = csv_freq_list
                plot_upper = csv_upper_list
                plot_lower = csv_lower_list

        # === 2. Common plot setup (use sorted data for both green and red curves) ===
        LimitPlotUtils.setup_limit_plot(
            self.analysis_plot,
            display_x,
            display_y,
            plot_limit_x,
            plot_upper,
            plot_lower,
            x_label="Frequency (Hz)",
            y_label="SPL (dB)",
            log_x=True,
            curve_colors=self.curve_colors(),
        )

        # === 3. Limit check using LimitPlotUtils ===
        try:
            judgment_upper, judgment_lower = (
                _build_golden_offset_deviation_limits(csv_upper_list, csv_lower_list)
                if envelope_mode
                else (csv_upper_list, csv_lower_list)
            )
            if envelope_mode:
                upper_at_data, lower_at_data = _interpolate_relative_limits(
                    freq_valid,
                    csv_freq_list,
                    judgment_upper,
                    judgment_lower,
                )
                comparison_mask = _golden_offset_comparison_mask(
                    spl_valid,
                    upper_at_data,
                    lower_at_data,
                )
                if not np.any(comparison_mask):
                    _clear_golden_envelope_result(self)
                    _warn_no_golden_envelope_limit_overlap(self)
                    return
                out_mask, deviation, is_ok = LimitPlotUtils.compare_with_limits(
                    spl_valid,
                    upper_at_data,
                    lower_at_data,
                    valid_mask=comparison_mask,
                )
                plot_x, plot_y = freq_valid, spl_valid
            else:
                out_mask, plot_x, plot_y, deviation, is_ok = LimitPlotUtils.check_interp_limits(
                    freq_valid,
                    spl_valid,
                    np.asarray(csv_freq_list, dtype=float),
                    np.asarray(judgment_upper, dtype=float),
                    np.asarray(judgment_lower, dtype=float),
                )
        except Exception:
            is_ok, deviation = False, 0.0
            out_mask = np.zeros(len(freq_valid), dtype=bool)
            plot_x, plot_y = freq_valid, spl_valid

        # === 4. Save result and plot out-of-limit segments ===
        self.data_struct.analysis_result_dict[self.title_name] = (is_ok, deviation)
        plotted_y = display_valid if envelope_mode else plot_y
        LimitPlotUtils.plot_out_segments(self.analysis_plot, plot_x, plotted_y, out_mask)
        self._finalize_plot_view_ranges_after_render()

    def plot_spl_frequency(self, frequency_list, spl_db):
        self.analysis_plot.clear()
        main_color = self.curve_colors()[MAIN_CURVE_COLOR]
        self.analysis_plot.plot(frequency_list, spl_db, pen=mkPen(color=main_color, width=2))
        self.analysis_plot.setLabel("left", "SPL (dB)")
        self.analysis_plot.setLabel("bottom", "Frequency (Hz)")
        self.analysis_plot.setLogMode(x=True, y=False)
        self.analysis_plot.showGrid(x=True, y=True)
        self._finalize_plot_view_ranges_after_render()


class Frequency(AnalysisGraphWidget):

    plot_view_allow_x = True
    plot_view_allow_y = True

    def __init__(self, title_name):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.smooth_flag = False
        self.temp_frequency_list = None
        self.v2pa_factor = None
        self.analysis_config = None
        self.result = {}
        self._last_golden_curve_exports = None
        self.title_name = title_name

        self.setWindowTitle(title_name)

    def calculate_fr(self):
        analysis_config = self.analysis_config or {}
        selected_modes = _prepare_golden_response_plots(self, analysis_config)
        stimulus_signal = self.data_struct.stimulus_data
        try:
            recorded_signal = resolve_analysis_channel_signal(self.data_struct, self.analysis_config, self.title_name)
        except Exception as e:
            MessageBox.warning(self, translate("提示"), str(e))
            self.result = {"fr": [], "frequency_list": [], "fr_raw": []}
            if selected_modes:
                self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = (
                    _clear_golden_response_plots(self, selected_modes)
                )
            else:
                self.plot_fr([], [])
            return self.result
        sr = self.data_struct.sample_rate
        stimulus_info = self.data_struct.stimulus_info or {}

        if stimulus_signal is None or recorded_signal is None or sr is None:
            self.result = {"fr": [], "frequency_list": [], "fr_raw": []}
            if selected_modes:
                self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = (
                    _clear_golden_response_plots(self, selected_modes)
                )
            else:
                self.plot_fr([], [])
            return self.result

        # Convert stimulus_info to metadata (shared convention with harmonic distortion pipeline).
        stimulus_metadata = _analysis_stimulus_metadata(stimulus_info, sr)

        try:
            analyzer = FrequencyResponseAnalyzer(sample_rate=int(sr))
            fr_result = analyzer.compute(
                stimulus_signal,
                recorded_signal,
                stimulus_metadata=stimulus_metadata,
                method="sweep_wiener",
            )

            frequency_list = np.asarray(fr_result.frequencies_hz, dtype=float)
            fr = np.asarray(fr_result.magnitude_db, dtype=float)

            # Optional octave smoothing (frequency-domain).
            octave_smoothing = analysis_config.get("octave_smoothing", None)
            if octave_smoothing is None and analysis_config.get("smooth_checked"):
                octave_smoothing = 6
            try:
                octave_smoothing = int(octave_smoothing) if octave_smoothing is not None else 0
            except Exception:
                octave_smoothing = 0

            if octave_smoothing in {1, 3, 6, 12, 24, 48} and fr.size > 1:
                try:
                    freq = np.asarray(frequency_list, dtype=float)
                    val = np.asarray(fr, dtype=float)
                    mask = np.isfinite(freq) & np.isfinite(val) & (freq > 0.0)
                    freq = freq[mask]
                    val = val[mask]
                    if freq.size > 1:
                        sort_idx = np.argsort(freq)
                        freq = freq[sort_idx]
                        val = val[sort_idx]
                        freq, unique_idx = np.unique(freq, return_index=True)
                        val = val[unique_idx]

                        frequency_list, fr = smooth_to_octave_grid(freq, val, fraction=octave_smoothing, method="log")
                except Exception:
                    pass
        except Exception as e:
            MessageBox.warning(self, translate("提示"), translate("频响计算失败: {0}").format(str(e)[:200]))
            self.result = {"fr": [], "frequency_list": [], "fr_raw": []}
            if selected_modes:
                self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = (
                    _clear_golden_response_plots(self, selected_modes)
                )
            else:
                self.plot_fr([], [])
            return self.result

        # Keep the absolute curve for export/saving (do not subtract golden baseline).
        fr_raw = fr
        baseline_aligned = None

        # Golden sample baseline: use the signed current-minus-golden deviation curve.
        if analysis_config.get(GOLDEN_SAMPLE_CHECKED_KEY):
            baseline = _load_golden_baseline_result(analysis_config, self.title_name)
            if baseline:
                base_freq = baseline.get("frequency_list")
                base_fr = baseline.get("fr")
                if base_freq is not None and base_fr is not None:
                    try:
                        fr, baseline_aligned = _build_golden_curve_comparison(
                            frequency_list,
                            fr_raw,
                            base_freq,
                            base_fr,
                        )
                    except Exception:
                        pass
            elif GOLDEN_SAMPLE_DISPLAY_DEVIATION in selected_modes:
                MessageBox.warning(self, translate("提示"), translate("未找到黄金样本基准文件或基准数据，已按原始曲线分析"))

        curve_exports = None
        if selected_modes:
            curve_exports = _plot_golden_response_views(
                self,
                frequency_list,
                fr,
                fr_raw,
                baseline_aligned,
                analysis_config,
                selected_modes,
                "Amplitude (dB)",
            )
            if curve_exports is False:
                return False
        elif analysis_config.get("limit_checked"):
            limit_mode = str(analysis_config.get("limit_mode", "csv") or "csv").lower()
            manual_plot_data = None
            if limit_mode == "manual":
                try:
                    manual_limit_x = _sorted_finite_positive_x_for_limits(frequency_list, fr)
                    csv_freq_list, csv_upper_list, csv_lower_list = limits_from_manual_segments(
                        analysis_config,
                        manual_limit_x,
                        value_semantics=_golden_limit_value_semantics(analysis_config),
                    )
                    manual_plot_data = _resolve_manual_runtime_plot_data(
                        analysis_config,
                        frequency_list,
                        _normalize_golden_sample_display_mode(analysis_config),
                        raw_y=fr_raw,
                        baseline_aligned=baseline_aligned,
                        log_x=True,
                        positive_x_support=_finite_positive_x_support(frequency_list),
                    )
                except ManualLimitValidationError as exc:
                    MessageBox.warning(self, translate("提示"), str(exc))
                    return False
            else:
                result = analysis_config.get("limit_data")
                if not result:
                    return False
                csv_freq_list, csv_upper_list, csv_lower_list = result
            self.plot_fr_with_limits(
                frequency_list,
                fr,
                csv_freq_list,
                csv_upper_list,
                csv_lower_list,
                raw_y=fr_raw,
                baseline_aligned=baseline_aligned,
                display_mode=_normalize_golden_sample_display_mode(analysis_config),
                manual_plot_data=manual_plot_data,
            )
        else:
            self.plot_fr(frequency_list, fr)
        self.result = {
            "fr": fr.tolist(),
            "frequency_list": frequency_list.tolist(),
            "fr_raw": fr_raw.tolist() if isinstance(fr_raw, np.ndarray) else fr_raw,
        }
        if selected_modes:
            self.result[GOLDEN_SAMPLE_CURVE_EXPORTS_KEY] = curve_exports
        return self.result

    @staticmethod
    def load_excel_limit(excel_path):
        if not excel_path:
            MessageBox.warning(None, translate("提示"), translate("Excel路径为空, 请选择一个Excel文件路径！"))
            return None
        ext = os.path.splitext(excel_path)[1].lower()
        if ext == ".csv":
            with open(excel_path, "r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                rows = list(reader)
        else:
            MessageBox.warning(None, translate("提示"), translate("不支持对这种Excel格式的分析:\n{0}").format(excel_path))
            return None

        if not rows or len(rows) == 0:
            MessageBox.warning(None, translate("提示"), translate("CSV文件为空或格式不正确:\n{0}").format(excel_path))
            return None

        csv_freq_list, csv_upper_list, csv_lower_list = [], [], []
        lenth = len(rows[0])
        if lenth == 3 and rows[0][1] == "upperbound":
            upperbound = True
        elif lenth == 3 and rows[0][1] == "lowerbound":
            upperbound = False
        elif lenth == 2 and rows[0][1] == "upperbound":
            upperbound = True
        elif lenth == 2 and rows[0][1] == "lowerbound":
            upperbound = False
        else:
            MessageBox.warning(None, translate("提示"), translate("Excel/CSV 格式不符合要求!"))
            return None
        for index, row in enumerate(rows[1:], start=2):
            csv_line_no = index
            if lenth == 3 and upperbound:
                try:
                    fval = float(row[0])
                    uval = float(row[1])
                    lval = float(row[2])
                except ValueError:
                    MessageBox.warning(None, translate("提示"), translate("CSV 数据错误:第 {0} 行存在空值或非数字,无法解析\n").format(csv_line_no))
                    return None
                csv_freq_list.append(fval)
                csv_upper_list.append(uval)
                csv_lower_list.append(lval)
            elif lenth == 3 and not upperbound:
                try:
                    fval = float(row[0])
                    uval = float(row[2])
                    lval = float(row[1])
                except ValueError:
                    MessageBox.warning(None, translate("提示"), translate("CSV 数据错误:第 {0} 行存在空值或非数字,无法解析\n").format(csv_line_no))
                    return None
                csv_freq_list.append(fval)
                csv_upper_list.append(uval)
                csv_lower_list.append(lval)
            elif lenth == 2 and upperbound:
                try:
                    fval = float(row[0])
                    uval = float(row[1])
                except ValueError:
                    MessageBox.warning(None, translate("提示"), translate("CSV 数据错误:第 {0} 行存在空值或非数字,无法解析\n").format(csv_line_no))
                    return None
                csv_freq_list.append(fval)
                csv_upper_list.append(uval)
                csv_lower_list.append(np.nan)
            elif lenth == 2 and not upperbound:
                try:
                    fval = float(row[0])
                    lval = float(row[1])
                except ValueError:
                    MessageBox.warning(None, translate("提示"), translate("CSV 数据错误:第 {0} 行存在空值或非数字,无法解析\n").format(csv_line_no))
                    return None
                csv_freq_list.append(fval)
                csv_upper_list.append(np.nan)
                csv_lower_list.append(lval)
        for i, (x, u, l) in enumerate(zip(csv_freq_list, csv_upper_list, csv_lower_list)):
            if (u is not None) and (l is not None) and (not np.isnan(u)) and (not np.isnan(l)):
                if l > u:
                    MessageBox.warning(
                        None,
                        translate("提示"),
                        translate("CSV 上下限配置错误：下限不能大于上限。\n位置: 第{0}条数据, X={1}\nlower={2}, upper={3}\n文件: {4}").format(i + 2, x, l, u, excel_path),
                    )
                    return None
        return (
            np.asarray(csv_freq_list, dtype=float),
            np.asarray(csv_upper_list, dtype=float),
            np.asarray(csv_lower_list, dtype=float),
        )

    def plot_fr_with_limits(
        self,
        frequency_list,
        fr,
        csv_freq_list,
        csv_upper_list,
        csv_lower_list,
        *,
        raw_y=None,
        baseline_aligned=None,
        display_mode=GOLDEN_SAMPLE_DISPLAY_DEVIATION,
        manual_plot_data=None,
    ):
        """
        Plot Frequency Response (FR) curve and highlight out-of-limit segments.

        Note:
        - Uses LimitPlotUtils.setup_limit_plot() for canvas, curves, and axis setup
        - Uses LimitPlotUtils.check_interp_limits() for interpolation and limit check
        - Uses LimitPlotUtils.plot_out_segments() for out-of-limit plotting

        Args:
            frequency_list: Frequency array
            fr: Frequency response value array
            csv_freq_list: CSV frequency list
            csv_upper_list: Upper limit list
            csv_lower_list: Lower limit list
        """
        # fr_disp = fr + 94 + self.v2pa_factor  # Todo: modify later
        fr_disp = fr

        # === 1. Preprocess: sort data by frequency ===
        freq_arr = np.asarray(frequency_list, dtype=float)
        fr_arr = np.asarray(fr_disp, dtype=float)
        mask = np.isfinite(freq_arr) & np.isfinite(fr_arr) & (freq_arr > 0)
        freq_valid = freq_arr[mask]
        fr_valid = fr_arr[mask]
        envelope_mode = (
            display_mode == GOLDEN_SAMPLE_DISPLAY_ENVELOPE
            and raw_y is not None
            and baseline_aligned is not None
        )
        display_valid = np.asarray(raw_y, dtype=float)[mask] if envelope_mode else fr_valid
        if freq_valid.size > 1:
            sort_idx = np.argsort(freq_valid)
            freq_valid = freq_valid[sort_idx]
            fr_valid = fr_valid[sort_idx]
            display_valid = display_valid[sort_idx]

        display_x = freq_valid
        display_y = display_valid
        if envelope_mode:
            if manual_plot_data is not None:
                display_x, display_y, plot_limit_x, plot_upper, plot_lower = manual_plot_data
            else:
                display_x, display_y, plot_upper, plot_lower = _build_interpolated_golden_envelope_plot(
                    freq_arr,
                    raw_y,
                    baseline_aligned,
                    csv_freq_list,
                    csv_upper_list,
                    csv_lower_list,
                )
                plot_limit_x = display_x
        else:
            if manual_plot_data is not None:
                _, _, plot_limit_x, plot_upper, plot_lower = manual_plot_data
            else:
                plot_limit_x = csv_freq_list
                plot_upper = csv_upper_list
                plot_lower = csv_lower_list

        # === 2. Common plot setup (use sorted data for both green and red curves) ===
        LimitPlotUtils.setup_limit_plot(
            self.analysis_plot,
            display_x,
            display_y,
            plot_limit_x,
            plot_upper,
            plot_lower,
            x_label="Frequency (Hz)",
            y_label="Amplitude (dB)",
            log_x=True,
            curve_colors=self.curve_colors(),
        )

        # === 3. Limit check using LimitPlotUtils ===
        try:
            judgment_upper, judgment_lower = (
                _build_golden_offset_deviation_limits(csv_upper_list, csv_lower_list)
                if envelope_mode
                else (csv_upper_list, csv_lower_list)
            )
            if envelope_mode:
                upper_at_data, lower_at_data = _interpolate_relative_limits(
                    freq_valid,
                    csv_freq_list,
                    judgment_upper,
                    judgment_lower,
                )
                comparison_mask = _golden_offset_comparison_mask(
                    fr_valid,
                    upper_at_data,
                    lower_at_data,
                )
                if not np.any(comparison_mask):
                    _clear_golden_envelope_result(self)
                    _warn_no_golden_envelope_limit_overlap(self)
                    return
                out_mask, deviation, is_ok = LimitPlotUtils.compare_with_limits(
                    fr_valid,
                    upper_at_data,
                    lower_at_data,
                    valid_mask=comparison_mask,
                )
                plot_x, plot_y = freq_valid, fr_valid
            else:
                out_mask, plot_x, plot_y, deviation, is_ok = LimitPlotUtils.check_interp_limits(
                    freq_valid,
                    fr_valid,
                    np.asarray(csv_freq_list, dtype=float),
                    np.asarray(judgment_upper, dtype=float),
                    np.asarray(judgment_lower, dtype=float),
                )
        except Exception:
            is_ok, deviation = False, 0.0
            out_mask = np.zeros(len(freq_valid), dtype=bool)
            plot_x, plot_y = freq_valid, fr_valid

        # === 4. Save result and plot out-of-limit segments ===
        self.data_struct.analysis_result_dict[self.title_name] = (is_ok, deviation)
        plotted_y = display_valid if envelope_mode else plot_y
        LimitPlotUtils.plot_out_segments(self.analysis_plot, plot_x, plotted_y, out_mask)
        self._finalize_plot_view_ranges_after_render()

    def plot_fr(self, frequency_list, fr):
        self.analysis_plot.clear()
        # fr = fr + 94 + self.v2pa_factor  # Todo: modify later
        main_color = self.curve_colors()[MAIN_CURVE_COLOR]
        self.analysis_plot.plot(frequency_list, fr, pen=mkPen(color=main_color, width=2))
        self.analysis_plot.setLabel("left", "Amplitude (dB)")
        self.analysis_plot.setLabel("bottom", "Frequency (Hz)")
        self.analysis_plot.setLogMode(x=True, y=False)
        self.analysis_plot.showGrid(x=True, y=True)
        self._finalize_plot_view_ranges_after_render()


class FftAnalysis(AnalysisGraphWidget):
    """Welch FFT spectrum analysis window."""

    plot_view_allow_x = True
    plot_view_allow_y = True

    def __init__(self, title_name):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.v2pa_factor = None
        self.analysis_config = None
        self.result = {}
        self.title_name = title_name
        self.setWindowTitle(title_name)

    def calculate_fft(self):
        config = self.analysis_config or {}
        try:
            recorded_signal = resolve_analysis_channel_signal(
                self.data_struct,
                config,
                self.title_name,
            )
        except Exception as exc:
            MessageBox.warning(self, translate("提示"), str(exc))
            self.plot_fft(np.array([]), np.array([]), x_axis_scale=config.get("x_axis_scale", "log"))
            self.result = {}
            return False

        sample_rate = self.data_struct.sample_rate
        if sample_rate is None:
            return False
        if not self._resolve_v2pa_factor_for_analysis():
            return False

        try:
            n_fft = int(config.get("n_fft", 4096))
            window = str(config.get("window", "hann") or "hann")
            overlap_ratio = float(config.get("overlap_ratio", 0.5))
            weighting = str(config.get("weighting", "Z") or "Z")
            analyzer = FftAnalyzer()
            main_result = analyzer.analyze(
                recorded_signal,
                fs=int(sample_rate),
                n_fft=n_fft,
                window=window,
                overlap_ratio=overlap_ratio,
                weighting=weighting,
                v2pa_factor=self.v2pa_factor or 1.0,
            )
        except Exception as exc:
            MessageBox.warning(self, translate("提示"), translate("FFT 分析失败: {0}").format(str(exc)[:200]))
            self.plot_fft(np.array([]), np.array([]), x_axis_scale=config.get("x_axis_scale", "log"))
            self.result = {}
            return False

        frequency = np.asarray(main_result.frequencies_hz, dtype=float)
        fft_db = np.asarray(main_result.spectrum_db, dtype=float)
        baseline_db = self._load_baseline(
            config,
            analyzer,
            frequency,
            sample_rate=int(sample_rate),
            n_fft=n_fft,
            window=window,
            overlap_ratio=overlap_ratio,
            weighting=weighting,
        )

        display_mode = str(config.get("baseline_display_mode", "overlay") or "overlay")
        curves = self._build_display_curves(frequency, fft_db, baseline_db, display_mode)
        plot_y = np.asarray(curves["plot_y"], dtype=float)
        delta_db = curves["delta_db"]

        x_axis_scale = str(config.get("x_axis_scale", "log") or "log")
        focus_enabled = bool(config.get("focus_range_enabled", True))
        focus_min_hz = float(config.get("focus_min_hz", 100) or 100)
        focus_max_hz = float(config.get("focus_max_hz", 20000) or 20000)
        mask = self._build_frequency_mask(
            frequency,
            focus_enabled,
            focus_min_hz,
            focus_max_hz,
            x_axis_scale,
        )

        plot_x = frequency[mask]
        display_y = plot_y[mask]
        display_baseline = baseline_db[mask] if baseline_db is not None else None
        display_fft = fft_db[mask]
        display_delta = delta_db[mask] if isinstance(delta_db, np.ndarray) else None

        y_label = f"FFT Spectrum [dB({weighting}) SPL]" if weighting != "Z" else "FFT Spectrum [dB SPL]"
        if display_mode == "delta" and display_delta is not None:
            y_label = "FFT - Baseline [dB]"

        if bool(config.get("limit_checked", False)):
            limit_data = config.get("limit_data")
            if not limit_data:
                MessageBox.warning(self, translate("提示"), translate("已启用阈值，但未加载 CSV 配置文件。"))
                return False
            csv_x, csv_upper, csv_lower = limit_data
            self.plot_fft_with_limits(
                plot_x,
                display_y,
                csv_x,
                csv_upper,
                csv_lower,
                x_axis_scale=x_axis_scale,
                y_label=y_label,
                baseline_y=display_baseline if display_mode == "overlay" else None,
            )
        else:
            self.plot_fft(
                plot_x,
                display_y,
                x_axis_scale=x_axis_scale,
                y_label=y_label,
                baseline_y=display_baseline if display_mode == "overlay" else None,
            )

        self.result = {
            "frequency_bins": plot_x.tolist(),
            "fft_db": display_fft.tolist(),
            "baseline_db": display_baseline.tolist() if isinstance(display_baseline, np.ndarray) else [],
            "delta_db": display_delta.tolist() if isinstance(display_delta, np.ndarray) else [],
            "plot_db": display_y.tolist(),
            "weighting": weighting,
            "display_mode": display_mode,
            "baseline_smooth_third_octave": bool(config.get("baseline_smooth_third_octave", False)),
            "n_fft": n_fft,
            "window": window,
            "overlap_ratio": overlap_ratio,
            "x_axis_scale": x_axis_scale,
        }
        return self.result

    def _load_baseline(
        self,
        config,
        analyzer,
        frequency,
        *,
        sample_rate,
        n_fft,
        window,
        overlap_ratio,
        weighting,
    ):
        baseline_file_path = str(config.get("baseline_file_path", "") or "").strip()
        if not baseline_file_path:
            return None
        try:
            baseline_signal, _ = librosa.load(
                baseline_file_path,
                sr=sample_rate,
                mono=True,
            )
            baseline_result = analyzer.analyze(
                baseline_signal,
                fs=sample_rate,
                n_fft=n_fft,
                window=window,
                overlap_ratio=overlap_ratio,
                weighting=weighting,
                v2pa_factor=self.v2pa_factor or 1.0,
            )
            baseline_db = np.interp(
                frequency,
                np.asarray(baseline_result.frequencies_hz, dtype=float),
                np.asarray(baseline_result.spectrum_db, dtype=float),
                left=np.nan,
                right=np.nan,
            )
            if bool(config.get("baseline_smooth_third_octave", False)):
                baseline_db = self._smooth_baseline_third_octave(frequency, baseline_db)
            return baseline_db
        except Exception as exc:
            MessageBox.warning(self, translate("提示"), translate("背景噪声基线加载失败: {0}").format(str(exc)[:200]))
            return None

    @staticmethod
    def _build_display_curves(frequency, spectrum_db, baseline_db, display_mode):
        spectrum = np.asarray(spectrum_db, dtype=float)
        baseline = None if baseline_db is None else np.asarray(baseline_db, dtype=float)
        delta = None
        plot_y = spectrum
        if str(display_mode or "overlay") == "delta" and baseline is not None:
            delta = spectrum - baseline
            plot_y = delta
        elif baseline is not None:
            delta = spectrum - baseline
        return {
            "frequency": frequency,
            "plot_y": plot_y,
            "fft_db": spectrum,
            "baseline_db": baseline,
            "delta_db": delta,
        }

    @staticmethod
    def _smooth_baseline_third_octave(frequency, baseline_db):
        frequency = np.asarray(frequency, dtype=float)
        baseline = np.asarray(baseline_db, dtype=float)
        smoothed = np.full_like(baseline, np.nan, dtype=float)
        factor = 2.0 ** (1.0 / 6.0)

        valid_points = np.isfinite(frequency) & np.isfinite(baseline)
        if not np.any(valid_points):
            return smoothed

        sorted_indices = np.argsort(frequency[valid_points])
        sorted_frequency = frequency[valid_points][sorted_indices]
        sorted_power = np.power(10.0, baseline[valid_points][sorted_indices] / 10.0)
        prefix_power = np.concatenate(([0.0], np.cumsum(sorted_power)))

        valid_centers = np.isfinite(frequency) & (frequency > 0)
        if not np.any(valid_centers):
            return smoothed

        lower_frequency = frequency[valid_centers] / factor
        upper_frequency = frequency[valid_centers] * factor
        left_indices = np.searchsorted(sorted_frequency, lower_frequency, side="left")
        right_indices = np.searchsorted(sorted_frequency, upper_frequency, side="right")
        counts = right_indices - left_indices
        power_sum = prefix_power[right_indices] - prefix_power[left_indices]

        center_values = np.full(counts.shape, np.nan, dtype=float)
        non_empty = counts > 0
        center_values[non_empty] = 10.0 * np.log10(
            np.maximum(power_sum[non_empty] / counts[non_empty], 1e-30)
        )
        smoothed[valid_centers] = center_values
        return smoothed

    @staticmethod
    def _build_frequency_mask(frequency, focus_enabled, focus_min_hz, focus_max_hz, x_axis_scale):
        frequency = np.asarray(frequency, dtype=float)
        mask = np.isfinite(frequency)
        if str(x_axis_scale or "linear").lower() == "log":
            mask &= frequency > 0
        if focus_enabled:
            mask &= (frequency >= float(focus_min_hz)) & (frequency <= float(focus_max_hz))
        return mask

    def plot_fft(
        self,
        frequency,
        spectrum_db,
        *,
        x_axis_scale="log",
        y_label="FFT Spectrum [dB SPL]",
        baseline_y=None,
    ):
        self.analysis_plot.clear()
        self.analysis_plot.plot(
            frequency,
            spectrum_db,
            pen=mkPen(color=self.curve_colors()[MAIN_CURVE_COLOR], width=2),
            name="FFT",
        )
        if baseline_y is not None:
            self.analysis_plot.plot(
                frequency,
                baseline_y,
                pen=mkPen(color=(128, 128, 128), width=2),
                name="Baseline",
            )
        self.analysis_plot.setLabel("left", y_label)
        self.analysis_plot.setLabel("bottom", "Frequency (Hz)")
        self.analysis_plot.setLogMode(x=str(x_axis_scale).lower() == "log", y=False)
        self.analysis_plot.showGrid(x=True, y=True)

    def plot_fft_with_limits(
        self,
        frequency,
        spectrum_db,
        csv_freq_list,
        csv_upper_list,
        csv_lower_list,
        *,
        x_axis_scale="log",
        y_label="FFT Spectrum [dB SPL]",
        baseline_y=None,
    ):
        frequency = np.asarray(frequency, dtype=float)
        spectrum_db = np.asarray(spectrum_db, dtype=float)
        mask = np.isfinite(frequency) & np.isfinite(spectrum_db)
        if str(x_axis_scale).lower() == "log":
            mask &= frequency > 0
        valid_frequency = frequency[mask]
        valid_spectrum = spectrum_db[mask]
        sort_indices = None
        if valid_frequency.size > 1:
            sort_indices = np.argsort(valid_frequency)
            valid_frequency = valid_frequency[sort_indices]
            valid_spectrum = valid_spectrum[sort_indices]

        LimitPlotUtils.setup_limit_plot(
            self.analysis_plot,
            valid_frequency,
            valid_spectrum,
            np.asarray(csv_freq_list, dtype=float),
            np.asarray(csv_upper_list, dtype=float),
            np.asarray(csv_lower_list, dtype=float),
            x_label="Frequency (Hz)",
            y_label=y_label,
            log_x=str(x_axis_scale).lower() == "log",
            curve_name="FFT",
            curve_colors=self.curve_colors(),
        )
        if baseline_y is not None:
            baseline = np.asarray(baseline_y, dtype=float)[mask]
            if sort_indices is not None:
                baseline = baseline[sort_indices]
            self.analysis_plot.plot(
                valid_frequency,
                baseline,
                pen=mkPen(color=(128, 128, 128), width=2),
                name="Baseline",
            )

        try:
            out_mask, plot_x, plot_y, deviation, is_ok = LimitPlotUtils.check_interp_limits(
                valid_frequency,
                valid_spectrum,
                np.asarray(csv_freq_list, dtype=float),
                np.asarray(csv_upper_list, dtype=float),
                np.asarray(csv_lower_list, dtype=float),
            )
        except Exception:
            is_ok, deviation = False, 0.0
            out_mask = np.zeros(len(valid_frequency), dtype=bool)
            plot_x, plot_y = valid_frequency, valid_spectrum
        self.data_struct.analysis_result_dict[self.title_name] = (is_ok, deviation)
        LimitPlotUtils.plot_out_segments(self.analysis_plot, plot_x, plot_y, out_mask)


class AI(QWidget):
    def __init__(self, title_name):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.analysis_config = None
        self.result = None
        self.export_detail = None
        self.default_logger = LogManager.set_log_handler("core")
        self.title_name = title_name

        self.init_ui()
        self.setWindowTitle(title_name)

    def init_ui(self):
        ai_analyse_layout = self.create_ai_analyse_layout()
        self.setLayout(ai_analyse_layout)

    def create_ai_analyse_layout(self):
        ai_analyse_layout = QVBoxLayout()
        analyse_score_layout = QHBoxLayout()
        self.ai_analyse_score_textedit = TextEdit()
        self.ai_analyse_score_textedit.setAlignment(Qt.AlignCenter)
        self.ai_analyse_score_textedit.setDisabled(True)

        analyse_score_layout.addWidget(self.ai_analyse_score_textedit)
        analyse_score_layout.setContentsMargins(20, 0, 20, 0)

        ai_analyse_layout.addLayout(analyse_score_layout)

        return ai_analyse_layout

    def highlight_keywords(self, keyword, text_edit):
        cursor = text_edit.textCursor()
        format = QTextCharFormat()
        format.setForeground(QColor("red"))

        matches = []
        cursor.movePosition(QTextCursor.Start)
        while True:
            cursor = text_edit.document().find(keyword, cursor)
            if cursor.isNull():
                break
            matches.append(cursor)

        if len(matches) == 2:
            first_match = matches[0]
            first_match.mergeCharFormat(format)

    def calculate_ai_scores(self, mode, analysis_config, acq_mode=None):
        model_name = self.analysis_config["analyse_model_name"]
        try:
            ai_signal = resolve_analysis_channel_signal(self.data_struct, self.analysis_config, self.title_name)
        except Exception as e:
            self.ai_analyse_score_textedit.setPlainText(str(e))
            return

        if acq_mode in ["IMPORT_AUDIO", "IMPORT_STIMULUS_AUDIO"]:
            query_code, query_result = TrainingModelManagement().get_input_dim_info_by_name(model_name)
            if query_code == error_code.OK:
                input_dim = str(query_result).split("x")[0].strip()
                if input_dim != str(len(ai_signal)):
                    self.ai_analyse_score_textedit.setPlainText(translate("模型与音频时长不匹配"))
                    return
                else:
                    self.default_logger.info("The model matches the audio duration. Starting analysis...")
            else:
                self.ai_analyse_score_textedit.setPlainText(translate("查询数据库模型时长失败"))
                return
        code, result = self.get_model_info(model_name, self.default_logger)
        if code != error_code.OK or not os.path.exists(result[0]):
            self.ai_analyse_score_textedit.setPlainText(translate("模型不存在，请重新选择！"))
        else:
            model_path, config_path = result
            kwargs = {"config_path": config_path}
            result_text = self.model_predict(model_path, model_name, signal_data=ai_signal, **kwargs)
            self.ai_analyse_score_textedit.setPlainText(result_text)
            self.highlight_keywords("ng", self.ai_analyse_score_textedit)

    def model_predict(self, model_path, model_name, signal_data=None, **kwargs):
        if signal_data is None:
            signal_data = resolve_analysis_channel_signal(self.data_struct, self.analysis_config, self.title_name)
        ret_str, pred_config = predict_from_audio(
            signals=[np.array(signal_data, dtype=np.float32)],
            file_names=["modelpredict.wav"],
            fs=[self.data_struct.sample_rate],
            load_model_path=model_path,
            **kwargs,
        )
        ret_dict = json.loads(ret_str)
        predict_result = ret_dict["result"]
        predict_label = predict_result[0][1]
        ok_scores = float(predict_result[0][2]) * 100
        ng_scores = 100 - ok_scores
        deviation = round(abs(float(predict_result[0][2]) - float(pred_config.get("acc_req", 0.5))), 2)
        is_passed_bool = True if predict_label == "OK" else False
        self.data_struct.analysis_result_dict[self.title_name] = (is_passed_bool, deviation)
        self.result = predict_label
        self.export_detail = {
            "label": predict_label,
            "ok_score": round(ok_scores, 2),
            "ng_score": round(ng_scores, 2),
            "model_name": model_name,
        }
        result_text = (
            translate("评分结果: {0} \n \n  评分模型: {1}\n  OK Score: {2:.2f}%\n  NG Score: {3:.2f}%").format(predict_label, model_name, ok_scores, ng_scores)
        )
        return result_text

    @staticmethod
    def get_model_info(selected_model, logger: LogManager):
        query_code, query_result = TrainingModelManagement().get_model_path_from_db(selected_model)
        if query_code == error_code.OK:
            model_path, config_path = query_result[0]
            really_model_path = resolve_data_path(model_path, DEFAULT_DIR)
            really_config_path = resolve_data_path(config_path, DEFAULT_DIR)
            return error_code.OK, (really_model_path, really_config_path)
        else:
            logger.error(f"Failed to get the model {selected_model} information.")
            return error_code.INVALID_QUERY, "Failed to get the model information."


class Spectrogram(QWidget):
    def __init__(self, title_name):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.analysis_config = None
        self.title_name = title_name
        self.current_plot_widget = None
        self.stft_plot_widget = None
        self.img_item = None
        self.stft_colorbar = None
        self.linear_colorbar = None
        self.default_logger = LogManager.set_log_handler("core")
        self.init_ui()
        self.setWindowTitle(title_name)

    def init_ui(self):
        self.main_layout = QVBoxLayout(self)

        self.plot_container = QWidget()
        self.plot_container_layout = QVBoxLayout(self.plot_container)
        self.plot_container_layout.setContentsMargins(0, 0, 0, 0)

        self.main_layout.addWidget(self.plot_container)

        self._init_stft_plot_components()

    def _init_stft_plot_components(self):
        self.stft_plot_widget = pg.PlotWidget()
        self.stft_plot_widget.setBackground("white")
        self.img_item = pg.ImageItem()
        self.stft_plot_widget.addItem(self.img_item)

    def set_color_font_size(self):
        plot_widgets = self.plot_container.findChildren(pg.PlotWidget)
        for plot_widget in plot_widgets:
            font = QFont()
            font.setPixelSize(20)
            b_axis = plot_widget.getAxis("bottom")
            l_axis = plot_widget.getAxis("left")
            b_axis.setTickFont(font)
            l_axis.setTickFont(font)
            b_axis.setTextPen("black")
            l_axis.setTextPen("black")
            b_axis.setLabel(b_axis.labelText, **{"font-size": "20px"})
            l_axis.setLabel(l_axis.labelText, **{"font-size": "20px"})

            current_title = plot_widget.plotItem.titleLabel.text  # 获取当前标题
            plot_widget.setTitle(current_title, size="20px", color="black")

        if self.stft_colorbar:
            color_bar_axis = self.stft_colorbar.axis
            color_bar_font = QFont()
            color_bar_font.setPixelSize(20)  # 设置颜色条字体大小为 14px
            color_bar_axis.setTickFont(color_bar_font)
            color_bar_axis.setTextPen("black")
            # color_bar_axis.setStyle(tickTextOffset=10)

    def calculate_spec(self):
        config = self.analysis_config or {}
        freq_scale_type = config.get(
            "freq_scale_type", spec_consts.DEFAULT_SPEC_MODE
        )
        try:
            self._calculate_spec()
        except Exception as exc:
            self.default_logger.exception(
                "频谱分析失败: mode=%s, sample_rate=%s Hz, n_fft=%s, "
                "hop_length=%s, n_mels=%s, fmin_hz=%s, "
                "fmax_mode=%s, fmax_hz=%s",
                freq_scale_type,
                self.data_struct.sample_rate,
                config.get("n_fft", spec_consts.DEFAULT_SPEC_N_FFT),
                config.get("hop_length", spec_consts.DEFAULT_SPEC_HOP_LENGTH),
                config.get("mel_n_mels", spec_consts.DEFAULT_MEL_BAND_COUNT),
                config.get("mel_fmin_hz", spec_consts.DEFAULT_MEL_FMIN_HZ),
                config.get("mel_fmax_mode", spec_consts.DEFAULT_MEL_FMAX_MODE),
                config.get("mel_fmax_hz"),
            )
            if isinstance(exc, InvalidMelBandConfigurationError):
                message = translate("Mel 频谱计算失败，请减少 Mel 频带数量或增大 FFT 窗长。")
            else:
                message = translate("频谱分析失败，请检查参数设置。")
            MessageBox.warning(self, translate("提示"), message)
            return False
        return True

    def _calculate_spec(self):
        config = self.analysis_config or {}
        recorded_signal = resolve_analysis_channel_signal(self.data_struct, config, self.title_name)
        sample_rate = self.data_struct.sample_rate

        n_fft = config.get("n_fft", spec_consts.DEFAULT_SPEC_N_FFT)
        hop_length = config.get("hop_length", spec_consts.DEFAULT_SPEC_HOP_LENGTH)
        color_map = config.get("color_map", spec_consts.DEFAULT_SPEC_COLOR_MAP)
        window_func = config.get("window_func", spec_consts.DEFAULT_SPEC_WINDOW)
        freq_scale_type = config.get("freq_scale_type", spec_consts.DEFAULT_SPEC_MODE)
        top_limit = config.get("top_limit", spec_consts.DEFAULT_SPEC_TOP_LIMIT)
        bottom_limit = config.get("bottom_limit", spec_consts.DEFAULT_SPEC_BOTTOM_LIMIT)
        custom_limit_flag = config.get("custom_limit", spec_consts.DEFAULT_SPEC_CUSTOM_LIMIT)
        custom_z_range = (bottom_limit, top_limit) if custom_limit_flag else None

        if freq_scale_type == spec_consts.SPEC_MODE_MEL:
            self._calculate_mel_spectrogram(
                recorded_signal,
                sample_rate,
                config,
                z_range=custom_z_range,
            )
            self.set_color_font_size()
            return
        elif freq_scale_type == spec_consts.SPEC_MODE_LOG:
            fmin_cqt = librosa.note_to_hz(spec_consts.SPEC_CQT_MIN_NOTE)
            CQT_complex, freqs, times = AudioThdFrequencyResponseAnalysis().compute_cqt(
                y=recorded_signal, sr=sample_rate, hop_length=hop_length, n_fft=n_fft, fmin=fmin_cqt
            )

            CQT_mag = np.abs(CQT_complex)
            CQT_db = librosa.amplitude_to_db(CQT_mag, ref=REFERENCE_PRESSURE_PA)
            Z = CQT_db.T

            major_ticks = []
            custom_y_ticks = None

            y_min_hz, y_max_hz = freqs.min(), freqs.max()
            for freq in spec_consts.SPEC_LOG_FREQUENCY_TICKS_HZ:
                if y_min_hz <= freq <= y_max_hz:
                    label = f"{freq} Hz" if freq < 1000 else f"{freq/1000:.0f} kHz"
                    major_ticks.append((freq, label))

            custom_y_ticks = [major_ticks, []] if major_ticks else None

            cqt_plot_widget, self.stft_colorbar = plot_2d_image(
                x=times,
                y=freqs,
                z=Z,
                title=translate("对数频谱"),
                xlabel=translate("时间 (s)"),
                ylabel=translate("频率 (Hz)"),
                colormap=color_map,
                x_range=(times.min(), times.max()),
                y_range=(freqs.min(), freqs.max()),
                y_ticks=custom_y_ticks,
                background_color="white",
            )
            self._show_plot_widget(cqt_plot_widget)

        else:
            spec = np.abs(librosa.stft(y=recorded_signal, n_fft=n_fft, hop_length=hop_length, window=window_func))
            spec_dB = librosa.amplitude_to_db(spec, ref=REFERENCE_PRESSURE_PA)
            freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=n_fft)
            times = librosa.times_like(spec_dB, sr=sample_rate, hop_length=hop_length)

            if self.stft_plot_widget is None or self.img_item is None:
                self._init_stft_plot_components()

            self.img_item.setImage(spec_dB.T, autoLevels=False)

            times_min, times_max = times.min(), times.max()
            freqs_min, freqs_max = freqs.min(), freqs.max()
            width = times_max - times_min
            height = freqs_max - freqs_min

            self.img_item.setRect(pg.QtCore.QRectF(times_min, freqs_min, width, height))

            self.stft_plot_widget.setTitle(translate("线性频谱"))
            self.stft_plot_widget.setLabel("bottom", translate("时间 (s)"))
            self.stft_plot_widget.setLabel("left", translate("频率 (Hz)"))
            self.stft_plot_widget.setLogMode(x=False, y=False)

            pos = np.linspace(0.0, 1.0, spec_consts.SPEC_COLOR_MAP_TABLE_SIZE)

            colors = pg.colormap.get(color_map).getLookupTable(
                nPts=spec_consts.SPEC_COLOR_MAP_TABLE_SIZE
            )
            cmap = pg.ColorMap(pos, colors)
            db_min, db_max = np.nanmin(spec_dB), np.nanmax(spec_dB)

            lut = cmap.getLookupTable(nPts=spec_consts.SPEC_COLOR_MAP_TABLE_SIZE)
            self.img_item.setLookupTable(lut)
            self.img_item.setLevels([db_min, db_max])

            view_box = self.stft_plot_widget.getViewBox()
            if view_box:
                view_box.setDefaultPadding(0.0)

            self.stft_plot_widget.setXRange(times_min, times_max, padding=0)
            self.stft_plot_widget.setYRange(freqs_min, freqs_max, padding=0)
            plot_item = self.stft_plot_widget.getPlotItem()
            if plot_item:
                if self.linear_colorbar is None:
                    self.linear_colorbar = pg.ColorBarItem(values=(db_min, db_max), width=25, colorMap=cmap)
                    self.linear_colorbar.setImageItem(self.img_item, insert_in=plot_item)
                else:
                    self.linear_colorbar.setColorMap(cmap)
                    self.linear_colorbar.setLevels((db_min, db_max))
                self.stft_colorbar = self.linear_colorbar
            else:
                self.stft_colorbar = None
            self._show_plot_widget(self.stft_plot_widget)

        if custom_z_range is not None:
            self.stft_colorbar.setLevels(custom_z_range)

        self.set_color_font_size()

    def _calculate_mel_spectrogram(
        self, recorded_signal, sample_rate, config, z_range=None
    ):
        configured_fmax_hz = self._resolve_mel_fmax_hz(config)
        times_s, mel_frequencies_hz, mel_power_db = MelSpectrogramAnalyzer().analyze(
            recorded_signal,
            sample_rate,
            n_fft=int(config.get("n_fft", spec_consts.DEFAULT_SPEC_N_FFT)),
            hop_length=int(config.get("hop_length", spec_consts.DEFAULT_SPEC_HOP_LENGTH)),
            n_mels=int(config.get("mel_n_mels", spec_consts.DEFAULT_MEL_BAND_COUNT)),
            fmin_hz=float(
                config.get("mel_fmin_hz", spec_consts.DEFAULT_MEL_FMIN_HZ)
                or spec_consts.DEFAULT_MEL_FMIN_HZ
            ),
            fmax_hz=configured_fmax_hz,
            window=str(
                config.get("window_func", spec_consts.DEFAULT_SPEC_WINDOW)
                or spec_consts.DEFAULT_SPEC_WINDOW
            ),
        )
        mel_plot_widget, self.stft_colorbar = plot_2d_image(
            x=times_s,
            y=mel_frequencies_hz,
            z=mel_power_db.T,
            title=translate("Mel 频谱"),
            xlabel=translate("时间 (s)"),
            ylabel=translate("频率 (Hz)"),
            colormap=str(
                config.get("color_map", spec_consts.DEFAULT_SPEC_COLOR_MAP)
                or spec_consts.DEFAULT_SPEC_COLOR_MAP
            ),
            x_range=(float(times_s.min()), float(times_s.max())),
            y_range=(float(mel_frequencies_hz.min()), float(mel_frequencies_hz.max())),
            z_range=z_range,
            y_ticks=[self._mel_frequency_ticks(mel_frequencies_hz), []],
            background_color="white",
        )
        self._show_plot_widget(mel_plot_widget)

    @staticmethod
    def _resolve_mel_fmax_hz(config):
        mel_fmax_mode = config.get(
            "mel_fmax_mode", spec_consts.DEFAULT_MEL_FMAX_MODE
        )
        if mel_fmax_mode == spec_consts.MEL_FMAX_MODE_NYQUIST:
            return None
        if mel_fmax_mode == spec_consts.MEL_FMAX_MODE_MANUAL:
            if "mel_fmax_hz" not in config:
                raise ValueError(translate("手动 Mel 频率上限缺少 mel_fmax_hz"))
            return float(config["mel_fmax_hz"])
        raise ValueError(translate("不支持的 Mel 频率上限模式: {0}").format(mel_fmax_mode))

    @staticmethod
    def _mel_frequency_ticks(mel_frequencies_hz):
        frequencies = np.asarray(mel_frequencies_hz, dtype=float)
        if frequencies.size == 0:
            return []
        lower_hz = float(frequencies.min())
        upper_hz = float(frequencies.max())
        ticks = []
        for frequency_hz in spec_consts.SPEC_MEL_FREQUENCY_TICKS_HZ:
            if lower_hz <= frequency_hz <= upper_hz:
                label = (
                    f"{frequency_hz} Hz"
                    if frequency_hz < 1000
                    else f"{frequency_hz / 1000:g} kHz"
                )
                ticks.append((frequency_hz, label))
        return ticks

    def _show_plot_widget(self, plot_widget):
        if self.current_plot_widget is plot_widget:
            return
        if self.current_plot_widget is not None:
            previous_plot_widget = self.current_plot_widget
            self.plot_container_layout.removeWidget(previous_plot_widget)
            previous_plot_widget.hide()
            if previous_plot_widget is not self.stft_plot_widget:
                previous_plot_widget.deleteLater()
        self.plot_container_layout.addWidget(plot_widget)
        plot_widget.show()
        self.current_plot_widget = plot_widget


class LooseParticle(AnalysisGraphWidget):
    def __init__(self, title_name):
        super().__init__()
        self.setObjectName("LooseParticle")
        self.data_struct = DataDealStruct()
        self.result = None
        self.analysis_config = None
        self.title_name = title_name
        self.lp_num_label = Label(translate("LP 数量: %s") % self.result)
        self.status_label = Label()
        self.v2pa_factor = None
        self.threshould = None
        self.setWindowTitle(title_name)
        self.add_label_to_layout()

    def add_label_to_layout(self):
        lp_num_layout = QHBoxLayout()
        lp_num_layout.addStretch()
        lp_num_layout.addWidget(self.status_label)
        lp_num_layout.addWidget(self.lp_num_label)
        lp_num_layout.setSpacing(20)

        self.layout().insertLayout(0, lp_num_layout)

    def calculate_loose_particle(self):
        recorded_signal = resolve_analysis_channel_signal(self.data_struct, self.analysis_config, self.title_name)
        if not self._resolve_v2pa_factor_for_analysis():
            return None
        filtered_spl, deviation = AudioThdFrequencyResponseAnalysis.calculate_loose_particle_spl(
            recorded_signal, self.analysis_config.get("cutoff_freq"), self.data_struct.sample_rate, 67, self.v2pa_factor
        )
        self.plot_graph(filtered_spl, deviation)
        self.lp_num_label.setText(translate("LP 数量: %s") % self.result)
        if self.result > self.analysis_config.get("loose_particle_num"):
            self.status_label.setText(translate("状态: 异常"))
        else:
            self.status_label.setText(translate("状态: 正常"))

    @staticmethod
    def downsample_min_max(x_data, y_data, window_size=8):
        x_data = np.asarray(x_data)
        y_data = np.asarray(y_data)
        if x_data.size <= 2 or y_data.size <= 2 or x_data.size != y_data.size or window_size <= 1:
            return x_data, y_data

        downsampled_x = []
        downsampled_y = []
        for start in range(0, y_data.size, window_size):
            end = min(start + window_size, y_data.size)
            window_x = x_data[start:end]
            window_y = y_data[start:end]
            if window_y.size == 0:
                continue

            max_idx = int(np.argmax(window_y))
            min_idx = int(np.argmin(window_y))
            selected_indices = sorted({min_idx, max_idx})
            for idx in selected_indices:
                downsampled_x.append(window_x[idx])
                downsampled_y.append(window_y[idx])

        return np.asarray(downsampled_x), np.asarray(downsampled_y)

    def plot_graph(self, amplitude, deviation):
        signal_duration = np.linspace(0, len(amplitude) / (self.data_struct.sample_rate), len(amplitude))
        self.result = self.detect_peaks(
            amplitude,
            self.analysis_config.get("trigger_threshold"),
            self.analysis_config.get("hysterests_threshold"),
            self.analysis_config.get("min_check_duration"),
            self.analysis_config.get("max_check_duration"),
            self.data_struct.sample_rate,
        )
        amplitude = amplitude - deviation
        plot_x, plot_y = self.downsample_min_max(signal_duration, amplitude)
        self.analysis_plot.plot(plot_x, plot_y, pen=mkPen(color=(51, 196, 77), width=2))
        self.plot_loose_particle_waveform(self.threshould, signal_duration, deviation)
        self.analysis_plot.setLabel("left", "Amplitude (dB)")
        self.analysis_plot.setLabel("bottom", "Time (s)")
        self.analysis_plot.showGrid(x=True, y=True)

    def detect_peaks(
        self, filtered_db, max_threshold, hysterests_threshold, min_check_duration, max_check_duration, sampling_rate
    ):
        num = 0
        peaks, _ = find_peaks(filtered_db, max_threshold)
        first_iteration = True
        last_peak = None
        current_out_range = []
        self.threshould = np.full_like(
            filtered_db, self.analysis_config.get("trigger_threshold") - float(hysterests_threshold) / 2
        )
        for peak in peaks:
            if first_iteration:
                first_iteration = False
            else:
                if (peak - last_peak) * 4 * 1000 / sampling_rate < min_check_duration or end_index > peak:
                    continue
            start_index = peak
            last_peak = peak
            end_index = start_index
            iterator_index_flag = False
            while end_index + 1 < len(filtered_db) and filtered_db[end_index] >= max_threshold - hysterests_threshold:
                if filtered_db[end_index] < max_threshold:
                    iterator_index_flag = True
                elif iterator_index_flag and filtered_db[end_index] > max_threshold:
                    current_out_range = []
                    iterator_index_flag = False
                    break
                current_out_range.append((end_index, filtered_db[end_index]))
                end_index += 1

            peak_duration = (end_index - start_index + 1) / (sampling_rate // 2)
            if peak_duration * 1000 >= min_check_duration and peak_duration * 1000 < max_check_duration:
                if filtered_db[end_index] > max_threshold - hysterests_threshold:
                    current_out_range = []
                    continue
                if current_out_range:
                    self.get_peak_duration(current_out_range, max_threshold, hysterests_threshold)
                num += 1
            current_out_range = []
        return num

    def get_peak_duration(self, signal_duration, max_threshold, hysteresis):
        for key, value in signal_duration:
            if value < max_threshold - float(hysteresis) / 2:
                self.threshould[key] = max_threshold - hysteresis
            else:
                self.threshould[key] = value

    def plot_loose_particle_waveform(self, out_range_points, signal_duration, deviation):
        pen = pg.mkPen(color="orange", width=2)
        out_range_points = np.array(out_range_points) - deviation
        plot_x, plot_y = self.downsample_min_max(signal_duration, out_range_points)
        out_range_plot = pg.PlotDataItem(plot_x, plot_y, pen=pen)
        self.analysis_plot.addItem(out_range_plot)


class PeakDetection(AnalysisGraphWidget):
    def __init__(self, title_name):
        super().__init__()
        self.setObjectName("PeakDetection")
        self.data_struct = DataDealStruct()
        self.analysis_config = None
        self.result = None
        self.v2pa_factor = None
        self.title_name = title_name
        self.setWindowTitle(title_name)

        # top status bar
        self.status_label = Label()
        self.PD_num_label = Label(translate("PD 数量: -"))
        pd_num_layout = QHBoxLayout()
        pd_num_layout.addStretch()
        pd_num_layout.addWidget(self.status_label)
        pd_num_layout.addWidget(self.PD_num_label)
        pd_num_layout.setSpacing(20)
        self.layout().insertLayout(0, pd_num_layout)

    def _update_fonts(self):
        # only adjust the font size of the upper time series plot
        self.set_plot_font_size(20)

    def calculate_peak_detection(self):
        """
        calculate and plot PD analysis: the upper plot is SPL time series with peak annotation;
        """
        sample_rate = self.data_struct.sample_rate
        if sample_rate is None:
            return None
        try:
            recorded_signal = resolve_analysis_channel_signal(
                self.data_struct, self.analysis_config, self.title_name, strict=False
            )
        except Exception:
            return None
        if getattr(self, "_use_pre_resolved_v2pa_factor", False) and self.v2pa_factor is not None:
            self._use_pre_resolved_v2pa_factor = False
        elif not self._resolve_v2pa_factor_for_analysis():
            return None

        try:
            self.result = peak_detection(
                np.asarray(recorded_signal, dtype=np.float64),
                int(sample_rate),
                self.analysis_config,
                v2pa_factor=self.v2pa_factor,
            )
        except Exception as e:
            self.status_label.setText(translate("状态: 异常({0})").format(e.__class__.__name__))
            self.PD_num_label.setText(translate("PD 数量: -"))
            # clear the image and return
            self.analysis_plot.clear()
            return None

        # save the grid points (sample point indices) corresponding to the peaks
        peak_indices = self.result.get("peaks_index", []) if isinstance(self.result, dict) else []
        indices_list = [int(i) for i in peak_indices] if len(peak_indices) > 0 else []
        analysis_key = self.windowTitle()
        self.data_struct.pd_peak_grid_points_map[analysis_key] = indices_list
        # SPL time series + peak annotation
        self.analysis_plot.clear()
        spl_series = np.asarray(self.result.get("spl_db_series", []), dtype=float)
        if spl_series.size == 0:
            spl_series = AudioThdFrequencyResponseAnalysis.spl_calculation(
                recorded_signal, v2pa_factor=self.v2pa_factor
            )
        time_axis = np.linspace(0, len(spl_series) / sample_rate, len(spl_series))
        self.analysis_plot.plot(time_axis, spl_series, pen=mkPen(color=(51, 196, 77), width=2))

        peak_times = self.result.get("peaks_time_sec", [])
        if peak_times:
            peak_indices = np.clip((np.array(peak_times) * sample_rate).astype(int), 0, len(spl_series) - 1)
            peak_values = spl_series[peak_indices]
            scatter = pg.ScatterPlotItem(
                x=np.array(peak_times), y=peak_values, pen=pg.mkPen(None), brush=pg.mkBrush(200, 0, 0, 200), size=8
            )
            self.analysis_plot.addItem(scatter)

        self.analysis_plot.setLabel("left", "SPL (dB)")
        self.analysis_plot.setLabel("bottom", "Time (s)")
        self.analysis_plot.showGrid(x=True, y=True)

        # update the number and status
        num_peaks = int(self.result.get("num_peaks", 0))
        self.PD_num_label.setText(translate("PD 数量: {0}").format(num_peaks))
        self.status_label.setText(translate("状态: 正常") if self.result.get("passed", False) else translate("状态: 异常"))

        self._update_fonts()
        return self.result


class PatternMatch(QWidget):
    def __init__(self, title_name):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.target_data = self.data_struct.store_wave_data
        self.pattern_data = None
        self.analysis_config = None
        self.sample_rate = self.data_struct.sample_rate
        self.init_ui()
        self.setWindowTitle(title_name)

    def init_ui(self):
        self.main_layout = QVBoxLayout(self)
        self.result_display = TextEdit()
        self.result_display.setReadOnly(True)

        self.main_layout.addWidget(self.result_display)
        self.setLayout(self.main_layout)

    def calculate_pattern_match(self, target_data=None, analysis_config=None):
        if target_data is not None:
            self.target_data = target_data
        if analysis_config is not None:
            self.analysis_config = analysis_config
        if self.target_data is None or self.analysis_config is None:
            self.result_display.setText(translate("错误：数据或配置不完整"))
        self.pattern_data = self.load_pattern_data()
        if self.pattern_data is None:
            self.result_display.setText(translate("错误：模版数据不存在"))
            return

        algorithm_name = self.analysis_config.get("algorithm", "dtw")
        threshold_method = self.analysis_config.get("threshold_strategy")

        threshold = 0.9
        if threshold_method == "fixed_threshold":
            threshold = self.analysis_config.get("threshold_value", 0.9)

        similarity_metric = self.analysis_config.get("similarity_metric", "euclidean")
        apply_filter = self.analysis_config.get("apply_filter", False)

        if apply_filter:
            filter_range_hz = self.analysis_config.get("filter_range_hz")
            start_freq, end_freq = filter_range_hz
            self.target_data = AudioEqualizer.apply_equalizer(
                self.target_data, self.sample_rate, start_freq=start_freq, end_freq=end_freq
            )
            self.pattern_data = AudioEqualizer.apply_equalizer(
                self.pattern_data, self.sample_rate, start_freq=start_freq, end_freq=end_freq
            )
        feature_type = self.analysis_config.get("feature_type", "mfcc")
        target_features, pattern_features = self.feature_extraction_handle(
            self.target_data, self.pattern_data, feature_type
        )

        result_dict = self.algorithm_handle(
            algorithm_name,
            target_features,
            pattern_features,
            distance_measure_method=similarity_metric,
            threshold=threshold,
        )
        if result_dict:
            is_match = result_dict["is_match"]
            score = result_dict["score"]
            used_threshold = result_dict["threshold"]

            if is_match:
                match_status = translate("匹配成功")
            else:
                match_status = translate("匹配失败")

            result_text = (
                translate("  匹配结果: {0}\n\n  相似度评分: {1:.2f}%\n  判定阈值: {2:.2f}%").format(match_status, score * 100, used_threshold * 100)
            )
            self.result_display.setPlainText(result_text)
            return result_dict
        else:
            self.result_display.setText(translate("分析执行时发生错误!"))
            return None

    @staticmethod
    def algorithm_handle(algorithm_name, target_data, pattern_data, distance_measure_method=None, threshold=None):
        if algorithm_name == "dtw":
            if threshold is None:
                raise ValueError("A threshold must be provided to determine similarity.")

            target_data = target_data
            pattern_data = pattern_data

            D, wp = dtw(X=target_data, Y=pattern_data, metric=distance_measure_method, backtrack=True)

            distance = D[-1, -1]
            similarity = 1 / (1 + distance)
            is_match = similarity >= threshold

            return {"is_match": is_match, "score": similarity, "threshold": threshold}
        return None

    def feature_extraction_handle(self, target_data, pattern_data, feature_type):
        if feature_type != "waveform":
            feature_params = self.analysis_config["feature_params"]
            if feature_type == "mfcc":
                target_data = spectral.mfcc(y=target_data, sr=self.sample_rate, **feature_params)
                pattern_data = spectral.mfcc(y=pattern_data, sr=self.sample_rate, **feature_params)
            elif feature_params == "spec":
                target_data = np.abs(spectrum.stft(y=target_data, **feature_params))
                pattern_data = np.abs(spectrum.stft(y=pattern_data, **feature_params))
            elif feature_params == "fft":
                target_len = len(target_data)
                pattern_len = len(pattern_data)
                target_data = np.abs(np.fft.fft(target_data) / target_len)[: target_len // 2]
                pattern_data = np.abs(np.fft.fft(pattern_data) / pattern_len)[: pattern_len // 2]
        return target_data, pattern_data

    def load_pattern_data(self):
        re_path = self.analysis_config.get("pattern_save_path")
        pattern_data_path = None
        if re_path:
            pattern_data_path = os.path.join(DEFAULT_DIR, re_path)
        if not pattern_data_path or not os.path.exists(pattern_data_path):
            self.result_display.setText(translate("错误：模版数据不存在"))
            return
        pattern_data, _ = load_audio_simple(pattern_data_path)
        return pattern_data


class PipelinePdPm(QWidget):
    _supports_pre_resolved_v2pa_factor = True

    def __init__(self, title_name):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.analysis_config = None  # structure: {"head": {...}, "tail": {...}}
        self.v2pa_factor = None
        self.default_logger = LogManager.set_log_handler("core")
        self._init_ui()
        self.setWindowTitle(title_name)

    def _calc_left_right_from_array(self, pattern_segment: np.ndarray):
        """
        calculate the left and right grid points from the array
        """
        pattern_segment = np.asarray(pattern_segment).astype(float)
        seg_len = int(pattern_segment.size)
        if seg_len <= 0:
            return 0, 0, 0
        abs_seg = np.abs(pattern_segment)
        peaks, _ = find_peaks(abs_seg)
        if isinstance(peaks, (list, np.ndarray)) and len(peaks) > 0:
            try:
                peak_idx = int(peaks[int(np.argmax(abs_seg[peaks]))])
            except Exception:
                peak_idx = int(np.argmax(abs_seg))
        else:
            peak_idx = int(np.argmax(abs_seg))
        left_point = max(0, min(peak_idx, seg_len - 1))
        right_point = max(0, seg_len - peak_idx - 1)
        return seg_len, left_point, right_point

    def _init_ui(self):
        self.main_layout = QVBoxLayout(self)
        # plot area for summary
        self.plot_widget = pg.PlotWidget(background="white")
        self.plot_widget.showGrid(x=True, y=True, alpha=0.5)
        self.plot_widget.setLabel("left", "SPL (dB)")
        self.plot_widget.setLabel("bottom", "Time (s)")

        self.result_display = TextEdit()
        self.result_display.set_font_size(20)
        self.result_display.setObjectName("resultDisplay")
        self.result_display.setReadOnly(True)
        # match result table
        self.table_widget = TableWidget()
        self.table_widget.setColumnCount(5)
        self.table_widget.setHorizontalHeaderLabels([translate("序号"), translate("时间(s)"), translate("长度(ms)"), translate("相似度"), "SPL(dB)"])
        header = self.table_widget.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)
        #  vertical stacking, right: table; overall left and right side by side, right about 2/5
        content_layout = QHBoxLayout()
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.addWidget(self.result_display)
        left_layout.addWidget(self.plot_widget)
        content_layout.addWidget(left_container)
        content_layout.addWidget(self.table_widget)
        content_layout.setStretch(0, 3)
        content_layout.setStretch(1, 2)
        self.main_layout.addLayout(content_layout)
        self.setLayout(self.main_layout)

        self._right_view = None
        self._bars_item = None
        self._last_spl_series = None

    def _setup_dual_axis_if_needed(self):
        if self._right_view is not None:
            return
        plot_item = self.plot_widget.getPlotItem()
        plot_item.showAxis("right")
        right_axis = plot_item.getAxis("right")
        right_axis.setLabel(translate("相似度"))
        self._right_view = pg.ViewBox()
        self._right_view.setXLink(plot_item.vb)
        plot_item.scene().addItem(self._right_view)
        right_axis.linkToView(self._right_view)

        def _update_views_geometry():
            self._right_view.setGeometry(plot_item.vb.sceneBoundingRect())
            self._right_view.linkedViewChanged(plot_item.vb, self._right_view.XAxis)

        plot_item.vb.sigResized.connect(_update_views_geometry)
        _update_views_geometry()

    def _prepare_pipeline_context(self):
        """
        prepare the input data for the pipeline, including the recorded signal, sample rate, and the analysis config
        """
        sample_rate = self.data_struct.sample_rate
        if sample_rate is None:
            return None

        cfg = self.analysis_config or {}
        head = cfg.get("head", {}) or {}
        tail = cfg.get("tail", {}) or {}
        if not head or not tail:
            return None
        head_config = head.get("config", {}) or {}
        try:
            recorded_signal = resolve_analysis_channel_signal(
                self.data_struct, head_config, self.windowTitle(), strict=False
            )
        except Exception:
            return None

        class_mapping = get_class_mapping()
        pd_cls = class_mapping.get("PD")
        pm_cls = class_mapping.get("PM")
        if not pd_cls or not pm_cls:
            return None

        return recorded_signal, sample_rate, cfg, head, tail, pd_cls, pm_cls

    def _execute_pd(self, pd_cls, head_cfg):
        pd_instance = pd_cls(f"{self.windowTitle()}-PD")
        pd_instance.data_struct = self.data_struct
        pd_instance.v2pa_factor = self.v2pa_factor
        pd_instance._use_pre_resolved_v2pa_factor = True
        pd_instance.analysis_config = head_cfg.get("config", {})
        pd_result = pd_instance.calculate_peak_detection()

        peak_indices = []
        if isinstance(pd_result, dict):
            peak_indices = [int(i) for i in pd_result.get("peaks_index", [])]
        return pd_result, peak_indices

    def _compute_segment_window(self, cfg, pm_cfg):
        """
        for auto length mode, calculate the length, left and right grid points from the peak of the pattern
        """
        auto_equal = bool(cfg.get("auto_equal_length", False))
        seg_len, left_point, right_point = 0, 0, 0

        if auto_equal:
            rel_path = pm_cfg.get("pattern_save_path")
            pattern_data_path = os.path.join(DEFAULT_DIR, rel_path) if rel_path else None
            pattern_data, _ = load_audio_simple(pattern_data_path)
            segment = np.asarray(pattern_data)
            seg_len, left_point, right_point = self._calc_left_right_from_array(segment)
        else:
            left_point = int(cfg.get("left_grid", 0) or 0)
            right_point = int(cfg.get("right_grid", 0) or 0)
            seg_len = max(0, int(left_point + right_point))
        return seg_len, left_point, right_point

    def _execute_pm(self, pm_cls, sample_rate, recorded_signal, peak_indices, seg_len, left_point, right_point, pm_cfg):
        n = len(recorded_signal)
        pm_instance = pm_cls(f"{self.windowTitle()}-PM")
        pm_instance.sample_rate = sample_rate

        results = []
        for pk in peak_indices:
            center = int(pk)
            start = max(0, center - left_point)
            stop = min(n, start + seg_len)
            if stop - start <= 0:
                continue
            segment = np.asarray(recorded_signal[start:stop])
            result_dict = pm_instance.calculate_pattern_match(target_data=segment, analysis_config=pm_cfg)

            if result_dict:
                results.append(
                    {
                        "peak_index": center,
                        "time_sec": center / float(sample_rate),
                        "is_match": bool(result_dict.get("is_match", False)),
                        "score": float(result_dict.get("score", 0.0)),
                        "threshold": float(result_dict.get("threshold", 0.0)),
                        "segment_len": int(stop - start),
                        "start_index": int(start),
                        "stop_index": int(stop),
                    }
                )
        return results

    def _render_plots(self, pd_result, recorded_signal, sample_rate, peak_indices, results):
        self.plot_widget.clear()
        plot_item = self.plot_widget.getPlotItem()
        spl_series = []
        if isinstance(pd_result, dict):
            spl_series = np.asarray(pd_result.get("spl_db_series", []), dtype=float)
        if spl_series is None or len(spl_series) == 0:
            spl_series = AudioThdFrequencyResponseAnalysis.spl_calculation(
                recorded_signal, v2pa_factor=self.v2pa_factor
            )
        time_axis = np.linspace(0, len(spl_series) / sample_rate, len(spl_series))
        plot_item.plot(time_axis, spl_series, pen=mkPen(color=(51, 196, 77), width=2))
        self._last_spl_series = np.asarray(spl_series)

        if peak_indices:
            peak_indices_arr = np.clip(np.asarray(peak_indices, dtype=int), 0, len(spl_series) - 1)
            peak_times = peak_indices_arr / float(sample_rate)
            peak_values = np.asarray(spl_series)[peak_indices_arr]
            scatter = pg.ScatterPlotItem(
                x=peak_times, y=peak_values, pen=pg.mkPen(None), brush=pg.mkBrush(200, 0, 0, 200), size=8
            )
            plot_item.addItem(scatter)

        self._setup_dual_axis_if_needed()
        if self._bars_item is not None:
            self._right_view.removeItem(self._bars_item)
            self._bars_item = None

        if results:
            times = np.array([r.get("time_sec", 0.0) for r in results], dtype=float)
            scores = np.array([r.get("score", 0.0) for r in results], dtype=float)
            if times.size > 0:
                duration = max(time_axis[-1] - time_axis[0], 1e-6)
                bar_width = max(duration * 0.002, duration / 1000.0)
                bars = pg.BarGraphItem(
                    x=times,
                    height=scores,
                    width=bar_width,
                    brush=pg.mkBrush(100, 149, 237, 180),
                    pen=pg.mkPen(100, 149, 237, 220),
                )
                self._right_view.addItem(bars)
                self._bars_item = bars
                self._right_view.setYRange(0.0, np.max(scores), padding=0.05)

    def _update_table(self, sample_rate, results):
        # update the PM result table
        if not hasattr(self, "table_widget"):
            return
        rows = len(results) if isinstance(results, list) else 0
        self.table_widget.setRowCount(rows)
        for idx, r in enumerate(results or []):
            time_sec = float(r.get("time_sec", 0.0))
            start_idx = int(r.get("start_index", 0))
            stop_idx = int(r.get("stop_index", start_idx))
            seg_len = max(0, stop_idx - start_idx)
            length_ms = seg_len / float(sample_rate) * 1000.0
            score = float(r.get("score", 0.0)) * 100.0
            # get the maximum SPL in the segment
            spl_db = float("nan")
            try:
                if isinstance(self._last_spl_series, np.ndarray) and seg_len > 0:
                    seg = self._last_spl_series[start_idx:stop_idx]
                    if seg.size > 0:
                        spl_db = float(np.max(seg))
            except Exception:
                spl_db = float("nan")

            items = [
                QTableWidgetItem(str(idx + 1)),
                QTableWidgetItem(f"{time_sec:.3f}"),
                QTableWidgetItem(f"{length_ms:.1f}"),
                QTableWidgetItem(f"{score:.2f}%"),
                QTableWidgetItem(f"{spl_db:.2f}" if not np.isnan(spl_db) else "-"),
            ]
            for col, it in enumerate(items):
                it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                self.table_widget.setItem(idx, col, it)

    def _summarize_and_notify(self, results, pass_condition=None):
        # statistics
        total = len(results) if isinstance(results, list) else 0
        matched = sum(1 for r in (results or []) if r.get("is_match"))

        # pass condition: n1 <= matched points <= n2; if not provided, return to "if there is a match, pass"
        passed = False
        if isinstance(pass_condition, dict) and pass_condition:
            try:
                n1 = int(pass_condition.get("n1", 1))
                n2 = int(pass_condition.get("n2", 1))
                if n2 < n1:
                    n2 = n1
                passed = (matched >= n1) and (matched <= n2)
            except Exception:
                passed = matched > 0
        else:
            passed = matched > 0

        status_text = "OK" if passed else "NG"
        color = "#2e7d32" if passed else "#c62828"
        summary_line = translate("<span style='color:{0};font-weight:bold'>{1}</span>  检测到峰值数: {2}，匹配片段数: {3}").format(color, status_text, total, matched)
        self.result_display.setHtml(summary_line)
        return {"results": results, "matched": matched, "total": total, "passed": passed}

    def calculate_pipeline_pd_pm(self):
        context = self._prepare_pipeline_context()
        if context is None:
            return None

        recorded_signal, sample_rate, cfg, head, tail, pd_cls, pm_cls = context
        head_config = head.get("config", {}) or {}
        use_pre_resolved_v2pa_factor = getattr(
            self,
            "_use_pre_resolved_v2pa_factor",
            False,
        )
        if use_pre_resolved_v2pa_factor:
            self._use_pre_resolved_v2pa_factor = False
        needs_v2pa_resolution = not (
            use_pre_resolved_v2pa_factor and self.v2pa_factor is not None
        )
        if needs_v2pa_resolution and getattr(
            self.data_struct,
            "wav_calibration_metadata_authoritative",
            False,
        ):
            self.v2pa_factor = resolve_imported_wav_v2pa_factor(
                self.data_struct,
                head_config.get("analysis_channel", 0),
                warn_callback=lambda message: MessageBox.warning(self, translate("提示"), message),
            )
        elif needs_v2pa_resolution:
            try:
                self.v2pa_factor = resolve_analysis_v2pa_factor_for_channel(
                    head_config.get("analysis_channel", 0),
                    warn_callback=lambda message: MessageBox.warning(self, translate("提示"), message),
                )
            except Exception as exc:
                MessageBox.warning(self, translate("提示"), str(exc))
                return None

        pd_result, peak_indices = self._execute_pd(pd_cls, head)

        if not peak_indices:
            # no peak is also a valid result: no matching needed, the peak number and matching number are both 0
            self._render_plots(pd_result, recorded_signal, sample_rate, peak_indices, [])
            self._update_table(sample_rate, [])
            return self._summarize_and_notify([], cfg.get("pass_condition", {}))

        pm_cfg = tail.get("config", {})
        seg_len, left_point, right_point = self._compute_segment_window(cfg, pm_cfg)

        results = self._execute_pm(
            pm_cls=pm_cls,
            sample_rate=sample_rate,
            recorded_signal=recorded_signal,
            peak_indices=peak_indices,
            seg_len=seg_len,
            left_point=left_point,
            right_point=right_point,
            pm_cfg=pm_cfg,
        )

        self._render_plots(pd_result, recorded_signal, sample_rate, peak_indices, results)
        self._update_table(sample_rate, results)

        return self._summarize_and_notify(results, cfg.get("pass_condition", {}))


class FrequencyBandAnalysis(AnalysisGraphWidget):
    """
    频段能量分析 (Frequency Band Analysis) 窗口。

    将音频频谱按指定策略拆分为有限个频段，计算各频段声压级，
    以柱状图形式展示，并可与阈值比较。
    """

    STRATEGY_LABELS = {
        "1/1 倍频程": ("octave", {"fraction": 1}),
        "1/3 倍频程": ("octave", {"fraction": 3}),
        "1/6 倍频程": ("octave", {"fraction": 6}),
        "1/12 倍频程": ("octave", {"fraction": 12}),
        "Bark": ("bark", {}),
        "等宽": ("equal_width", {}),
        "自定义": ("custom", {}),
    }
    plot_view_allow_y = True

    def __init__(self, title_name):
        super().__init__()
        self._fba_tick_labels = []
        self._fba_ticks_dirty = False
        self._fba_tick_timer = QTimer(self)
        self._fba_tick_timer.setSingleShot(True)
        self._fba_tick_timer.timeout.connect(self._refresh_fba_view)
        self._fba_hover_data = None
        self._fba_pointer_pos = None
        self._fba_viewport = self.analysis_plot.viewport()
        self._fba_tooltip = QLabel(
            self._fba_viewport,
            Qt.ToolTip | Qt.FramelessWindowHint | Qt.WindowTransparentForInput | Qt.WindowDoesNotAcceptFocus,
        )
        self._fba_tooltip.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._fba_tooltip.setAttribute(Qt.WA_ShowWithoutActivating)
        self._fba_tooltip.setTextFormat(Qt.PlainText)
        self._fba_tooltip.setWordWrap(True)
        self._fba_tooltip.setForegroundRole(QPalette.ToolTipText)
        self._fba_tooltip.setBackgroundRole(QPalette.ToolTipBase)
        self._fba_tooltip.setAutoFillBackground(True)
        self._fba_tooltip.setFrameShape(QLabel.Box)
        self._fba_tooltip.setMargin(3)
        self._fba_tooltip.hide()

        view = self.analysis_plot.getViewBox()
        self._fba_menu = view.getMenu(None)
        self._fba_viewport.installEventFilter(self)
        if self._fba_menu is not None:
            self._fba_menu.installEventFilter(self)
        view.sigResized.connect(self._queue_fba_axis_ticks)
        view.sigXRangeChanged.connect(self._queue_fba_axis_ticks)
        view.sigYRangeChanged.connect(self._queue_fba_hover)
        self.analysis_plot.getAxis("bottom").geometryChanged.connect(self._queue_fba_axis_ticks)

        self.data_struct = DataDealStruct()
        self.v2pa_factor = None
        self.analysis_config = None
        self.result = {}
        self.title_name = title_name
        self.setWindowTitle(title_name)

    def _queue_fba_axis_ticks(self, *_args):
        self._fba_ticks_dirty = True
        self._queue_fba_hover()

    def _queue_fba_hover(self, *_args):
        self._fba_tick_timer.start(0)

    def _refresh_fba_view(self):
        if self._fba_ticks_dirty:
            self._fba_ticks_dirty = False
            self._update_fba_axis_ticks()
        self._update_fba_hover()

    def _update_fba_axis_ticks(self):
        axis = self.analysis_plot.getAxis("bottom")
        view = self.analysis_plot.getViewBox()
        candidates = []
        if self._fba_tick_labels and view.width() > 0 and axis.width() > 0:
            xmin, xmax = view.viewRange()[0]
            picture = QPicture()
            painter = QPainter(picture)
            try:
                tick_font = axis.style["tickFont"]
                if tick_font is not None:
                    painter.setFont(tick_font)
                # Match AxisItem's text bounds, which can exceed the glyph advance.
                bounds = QRectF(0, 0, 100, 100)
                for index, label in enumerate(self._fba_tick_labels):
                    if not xmin <= index <= xmax:
                        continue
                    center = axis.mapFromScene(view.mapViewToScene(QPointF(index, 0))).x()
                    half_width = painter.boundingRect(bounds, Qt.AlignCenter, label).width() / 2
                    left, right = center - half_width, center + half_width
                    if 0 <= left and right <= axis.width():
                        candidates.append((left, right, index, label))
            finally:
                painter.end()

        candidates.sort(key=lambda candidate: candidate[0] + candidate[1])
        ticks = []
        if candidates:
            gap = 12
            _, previous_right, index, label = candidates[0]
            ticks.append((index, label))
            last_left, _, last_index, last_label = candidates[-1]
            reserve_last = len(candidates) > 1 and last_left >= previous_right + gap
            middle = candidates[1:-1] if reserve_last else candidates[1:]
            for left, right, index, label in middle:
                if left < previous_right + gap:
                    continue
                if reserve_last and right + gap > last_left:
                    continue
                ticks.append((index, label))
                previous_right = right
            if reserve_last:
                ticks.append((last_index, last_label))
        axis.setTicks([ticks])

    def eventFilter(self, watched, event):
        event_type = event.type()
        if watched is self._fba_viewport:
            if event_type in (QEvent.MouseMove, QEvent.MouseButtonRelease):
                menu_open = QApplication.activePopupWidget() is not None or (
                    self._fba_menu is not None and self._fba_menu.isVisible()
                )
                can_hover = event.buttons() == Qt.NoButton and not menu_open
                if event_type == QEvent.MouseMove:
                    self._fba_pointer_pos = event.globalPos() if can_hover else None
                    self._update_fba_hover()
                elif can_hover:
                    self._fba_pointer_pos = event.globalPos()
                    self._queue_fba_hover()
            elif event_type in (
                QEvent.Leave,
                QEvent.Hide,
                QEvent.MouseButtonPress,
                QEvent.ContextMenu,
                QEvent.WindowDeactivate,
            ):
                self._clear_fba_hover()
        elif watched is self._fba_menu and event_type == QEvent.Show:
            # A queued mouse move can arrive before Qt registers the active popup.
            self._clear_fba_hover()
        return super().eventFilter(watched, event)

    def _clear_fba_hover(self):
        self._fba_pointer_pos = None
        self._fba_tooltip.hide()

    def _update_fba_hover(self):
        tooltip = self._fba_tooltip
        if self._fba_pointer_pos is None or self._fba_hover_data is None:
            tooltip.hide()
            return

        plot = self.analysis_plot
        view = plot.getViewBox()
        viewport = self._fba_viewport
        local_pos = viewport.mapFromGlobal(self._fba_pointer_pos)
        scene_pos = plot.mapToScene(local_pos)
        if not viewport.rect().contains(local_pos) or not view.sceneBoundingRect().contains(scene_pos):
            tooltip.hide()
            return

        position = view.mapSceneToView(scene_pos)
        bands, heights, width = self._fba_hover_data
        index = int(np.floor(position.x() + 0.5))
        if not 0 <= index < len(bands) or abs(position.x() - index) > width / 2:
            tooltip.hide()
            return

        height = heights[index]
        if height == 0 or not min(0, height) <= position.y() <= max(0, height):
            tooltip.hide()
            return

        text = f"{bands[index].f_center:.12g} Hz"
        if tooltip.text() != text:
            tooltip.setText(text)

        pointer = self._fba_pointer_pos
        screen = QApplication.screenAt(pointer) or viewport.screen()
        available = screen.availableGeometry()
        tooltip_width = min(tooltip.sizeHint().width(), available.width())
        tooltip_height = tooltip.heightForWidth(tooltip_width)
        tooltip.resize(tooltip_width, tooltip_height)
        offset = 12
        max_x = available.right() + 1 - tooltip_width
        max_y = available.bottom() + 1 - tooltip_height
        x = pointer.x() + offset
        y = pointer.y() + offset
        if x > max_x:
            x = pointer.x() - tooltip_width - offset
        if y > max_y:
            y = pointer.y() - tooltip_height - offset
        tooltip.move(
            max(available.left(), min(x, max_x)),
            max(available.top(), min(y, max_y)),
        )
        tooltip.show()

    def calculate_fba(self):
        """执行频段能量分析并绘图"""
        config = self.analysis_config or {}
        try:
            recorded_signal = resolve_analysis_channel_signal(self.data_struct, self.analysis_config, self.title_name)
        except Exception as e:
            MessageBox.warning(self, translate("提示"), str(e))
            return False
        sample_rate = self.data_struct.sample_rate
        if sample_rate is None:
            return False
        if not self._resolve_v2pa_factor_for_analysis():
            return False

        strategy_label = config.get("band_strategy", "1/3 倍频程")
        strategy_info = self.STRATEGY_LABELS.get(strategy_label)
        if not strategy_info:
            strategy_name, strategy_kwargs = "octave", {"fraction": 3}
        else:
            strategy_name, strategy_kwargs = strategy_info

        weighting = config.get("weighting", "A")
        if weighting in ("None", "Z（None）"):
            weighting = "Z"
        f_min = config.get("f_min", 20)
        f_max = config.get("f_max", 20000)
        n_bands = config.get("n_bands", 40)
        bandwidth = config.get("bandwidth", 100)
        custom_bands_text = config.get("custom_bands_text", "")
        custom_edges = None
        if strategy_label == "自定义":
            try:
                custom_edges = self._parse_custom_bands_text(custom_bands_text)
            except Exception as e:
                MessageBox.warning(self, translate("提示"), translate("自定义频段解析失败: {0}").format(str(e)[:200]))
                return False

        try:
            analyzer = FrequencyBandAnalyzer(
                strategy=strategy_name,
                weighting=weighting,
                f_min=f_min,
                f_max=f_max,
                fraction=strategy_kwargs.get("fraction", 3),
                n_bands=n_bands,
                bandwidth=bandwidth,
                custom_edges=custom_edges,
            )
            analysis_result = analyzer.analyze(
                recorded_signal,
                fs=int(sample_rate),
                v2pa_factor=self.v2pa_factor or 1.0,
            )
        except Exception as e:
            MessageBox.warning(self, translate("提示"), translate("频段能量分析失败: {0}").format(str(e)[:200]))
            return False

        limit_checked = config.get("limit_checked", False)
        limit_mode = str(config.get("limit_mode", "csv") or "csv").lower()
        upper_limits = None
        lower_limits = None

        if limit_checked:
            levels = np.asarray(analysis_result.band_levels_weighted_db, dtype=np.float64)
            n = int(levels.size)
            centers = np.array([b.f_center for b in analysis_result.bands], dtype=np.float64)

            if limit_mode == "manual":
                upper_ok = bool(config.get("manual_upper_enabled", True))
                lower_ok = bool(config.get("manual_lower_enabled", False))
                upper = float(config.get("manual_upper", 0.0) or 0.0)
                lower = float(config.get("manual_lower", 0.0) or 0.0)
                upper_limits = np.full(n, upper, dtype=np.float64) if upper_ok else np.full(n, np.nan, dtype=np.float64)
                lower_limits = np.full(n, lower, dtype=np.float64) if lower_ok else np.full(n, np.nan, dtype=np.float64)
            else:
                limit_data = config.get("limit_data", None)
                if not limit_data:
                    MessageBox.warning(self, translate("提示"), translate("已启用阈值，但未加载 CSV 配置文件。"))
                    return False
                csv_x_list, csv_upper_list, csv_lower_list = limit_data
                csv_x = np.asarray(csv_x_list, dtype=np.float64)
                csv_u = np.asarray(csv_upper_list, dtype=np.float64)
                csv_l = np.asarray(csv_lower_list, dtype=np.float64)

                sort_idx = np.argsort(csv_x)
                csv_x = csv_x[sort_idx]
                csv_u = csv_u[sort_idx]
                csv_l = csv_l[sort_idx]

                upper_limits = (
                    np.interp(centers, csv_x, csv_u, left=csv_u[0], right=csv_u[-1])
                    if csv_x.size
                    else np.full(n, np.nan)
                )
                # lower 可能是全 NaN（仅上限），保持 NaN 即可
                if np.all(np.isnan(csv_l)) or (not np.any(np.isfinite(csv_l))):
                    lower_limits = np.full(n, np.nan, dtype=np.float64)
                else:
                    # 对 lower 的 NaN 先用最近的有限值填充后再插值，避免整段变 NaN
                    finite = np.isfinite(csv_l)
                    if np.any(finite):
                        filled = np.interp(csv_x, csv_x[finite], csv_l[finite])
                        lower_limits = np.interp(centers, csv_x, filled, left=filled[0], right=filled[-1])
                    else:
                        lower_limits = np.full(n, np.nan, dtype=np.float64)

            # 用公共逻辑计算 OK/NG 与偏差
            out_mask, deviation, is_ok = LimitPlotUtils.compare_with_limits(
                levels,
                np.asarray(upper_limits, dtype=np.float64),
                np.asarray(lower_limits, dtype=np.float64),
                valid_mask=np.isfinite(levels),
            )
            analysis_result.exceeded_bands = np.where(out_mask)[0].astype(int).tolist()
            self.data_struct.analysis_result_dict[self.title_name] = (bool(is_ok), float(deviation))

        self._plot_bar_chart(analysis_result, weighting, upper_limits=upper_limits, lower_limits=lower_limits)

        self.result = {
            "bands": [b.label for b in analysis_result.bands],
            "band_centers": [b.f_center for b in analysis_result.bands],
            "band_levels_db": analysis_result.band_levels_db.tolist(),
            "band_levels_weighted_db": analysis_result.band_levels_weighted_db.tolist(),
            "overall_db": analysis_result.overall_db,
            "overall_weighted_db": analysis_result.overall_weighted_db,
            "weighting": analysis_result.weighting,
            "exceeded_bands": analysis_result.exceeded_bands,
        }
        return self.result

    @staticmethod
    def _parse_custom_bands_text(text: str):
        edges = []
        for raw in (text or "").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue

            if "," in line:
                parts = [p.strip() for p in line.split(",") if p.strip()]
            else:
                parts = [p.strip() for p in line.replace("\t", " ").split(" ") if p.strip()]

            label = None
            if len(parts) == 1 and "-" in parts[0]:
                a, b = [p.strip() for p in parts[0].split("-", 1)]
                fl, fh = float(a), float(b)
            elif len(parts) >= 2:
                fl, fh = float(parts[0]), float(parts[1])
                if len(parts) >= 3:
                    label = " ".join(parts[2:]).strip() or None
            else:
                raise ValueError(translate("无法解析行: {0!r}").format(raw))

            if not (fl > 0 and fh > 0):
                raise ValueError(translate("频率必须为正数: {0!r}").format(raw))
            if not (fh > fl):
                raise ValueError(translate("频段上限必须大于下限: {0!r}").format(raw))
            edges.append((fl, fh, label))

        edges.sort(key=lambda x: x[0])
        if not edges:
            raise ValueError(translate("请至少输入一个频段。"))
        for i in range(1, len(edges)):
            if edges[i][0] < edges[i - 1][1]:
                raise ValueError(translate("自定义频段不允许重叠，请检查相邻频段边界。"))
        return edges

    def _plot_bar_chart(
        self,
        result: BandAnalysisResult,
        weighting: str,
        *,
        upper_limits: np.ndarray | None = None,
        lower_limits: np.ndarray | None = None,
    ):
        """使用 pyqtgraph 绘制频段能量柱状图"""
        self._clear_fba_hover()
        self._fba_hover_data = None
        self.analysis_plot.clear()

        levels = np.asarray(result.band_levels_weighted_db, dtype=np.float64)
        labels = [b.label for b in result.bands]
        self._fba_tick_labels = labels
        n = len(labels)
        if n == 0:
            self._update_fba_axis_ticks()
            return

        x = np.arange(n)
        bar_width = 0.7

        normal_color = (76, 175, 80)
        exceed_color = (244, 67, 54)
        missing_color = (189, 189, 189)

        finite_mask = np.isfinite(levels)
        if not np.all(finite_mask):
            # pyqtgraph 对 NaN/inf 的柱高兼容性不稳定，这里统一降级成 0 并用灰色标记缺失段
            levels = levels.copy()
            levels[~finite_mask] = 0.0

        brushes = [pg.mkBrush(normal_color) for _ in range(n)]
        for i in range(n):
            if not finite_mask[i]:
                brushes[i] = pg.mkBrush(missing_color)
        for idx in result.exceeded_bands:
            if 0 <= int(idx) < n and finite_mask[int(idx)]:
                brushes[int(idx)] = pg.mkBrush(exceed_color)

        bar_item = pg.BarGraphItem(
            x=x,
            height=levels,
            width=bar_width,
            brushes=brushes,
            pen=pg.mkPen("w", width=0.5),
        )
        self.analysis_plot.addItem(bar_item)
        self._fba_hover_data = (result.bands, levels, bar_width)

        if upper_limits is not None:
            u = np.asarray(upper_limits, dtype=np.float64)
            if u.size == n and np.any(np.isfinite(u)):
                self.analysis_plot.plot(
                    x,
                    u,
                    pen=mkPen(color=(0, 188, 212), width=2),
                    symbol="o",
                    symbolSize=4,
                    symbolBrush=(0, 188, 212),
                    name="Upper Limit",
                )
        if lower_limits is not None:
            l = np.asarray(lower_limits, dtype=np.float64)
            if l.size == n and np.any(np.isfinite(l)):
                self.analysis_plot.plot(
                    x,
                    l,
                    pen=mkPen(color=(63, 81, 181), width=2),
                    symbol="t",
                    symbolSize=6,
                    symbolBrush=(63, 81, 181),
                    name="Lower Limit",
                )

        # 超限标注（仅提示超上限的幅度；下限超限同样标红柱子）
        if result.exceeded_bands:
            for idx in result.exceeded_bands:
                if 0 <= int(idx) < n and np.isfinite(levels[int(idx)]):
                    text = pg.TextItem("NG", color=exceed_color, anchor=(0.5, 1.0))
                    text.setPos(int(idx), levels[int(idx)])
                    self.analysis_plot.addItem(text)

        self._queue_fba_axis_ticks()

        weight_label = f"dB({weighting})" if weighting != "Z" else "dB"
        self.analysis_plot.setLabel("left", f"Sound Pressure Level [{weight_label}]")
        self.analysis_plot.setLabel("bottom", "Frequency (Hz)")

        overall = result.overall_weighted_db if weighting != "Z" else result.overall_db
        self.analysis_plot.setTitle(f"Overall: {overall:.1f} {weight_label} [SPL]", size="14px", color="k")

        self.analysis_plot.showGrid(x=False, y=True)


if __name__ == "__main__":
    stimulus, sr = librosa.load("../audio_data/analysis_samples/stimulus.wav", sr=44100)
    recorded, _ = librosa.load("../audio_data/analysis_samples/recording.wav", sr=44100)
    signal_info = {"stimulus_signal": stimulus, "recorded_signal": recorded, "sample_rate": sr}
    app = QApplication(sys.argv)
    # window = Spl(signal_info)
    # window = AnalyseWindow()
    window = AI()
    window.show()
    app.exec_()


def _load_default_analysis_item_config(item_type: str) -> dict:
    default_config_path = os.path.join(DEFAULT_DIR, "ui/ui_config/analysis_default_config.json")
    try:
        with open(default_config_path, "r", encoding="utf-8") as file:
            defaults = json.load(file)
    except Exception:
        return {}
    item_cfg = defaults.get(item_type, {})
    return copy.deepcopy(item_cfg) if isinstance(item_cfg, dict) else {}


def _merge_loudness_config_with_defaults(loud_cfg: dict) -> dict:
    merged = _load_default_analysis_item_config("LOUD")
    source = copy.deepcopy(loud_cfg) if isinstance(loud_cfg, dict) else {}
    for section in ("display", "save", "advanced"):
        section_defaults = dict(merged.get(section, {}) or {})
        section_source = source.pop(section, {}) or {}
        if isinstance(section_source, dict):
            section_defaults.update(section_source)
        merged[section] = section_defaults
    merged.update(source)
    merged.pop("type", None)
    return merged


class LoudnessAnalysis(AnalysisGraphWidget):
    """LOUD analysis window backed by the sound-quality loudness service."""

    def __init__(self, title_name):
        super().__init__()
        self.data_struct = DataDealStruct()
        self.v2pa_factor = None
        self.analysis_config = None
        self.recorded_path = None
        self.result = {}
        self.export_detail = {}
        self.specific_loudness_widget = None
        self.specific_loudness_colorbar = None
        self.specific_loudness_profile_widget = None
        self.sharpness_plot = None
        self.roughness_plot = None
        self.title_name = title_name
        self.setWindowTitle(title_name)

    def calculate_loudness(self):
        config = self.analysis_config or {}
        try:
            recorded_signal = resolve_analysis_channel_signal(self.data_struct, config, self.title_name)
        except ValueError as exc:
            MessageBox.warning(self, translate("提示"), translate("响度分析失败：{0}").format(exc))
            return False
        sample_rate = self.data_struct.sample_rate

        if recorded_signal is None or sample_rate is None:
            MessageBox.warning(self, translate("提示"), translate("响度分析失败：没有可用录音数据。"))
            return False

        if not self._resolve_v2pa_factor_for_analysis():
            return False

        sq_config = self._build_sq_config(config)
        run_result = run_sound_quality(
            np.asarray(recorded_signal, dtype=np.float64),
            int(sample_rate),
            project_v2pa_factor=float(self.v2pa_factor or 1.0),
            sq_config=sq_config,
        )
        loud_result = run_result.loudness
        if loud_result is None or not loud_result.enabled or loud_result.raw_result is None:
            reason = getattr(loud_result, "skipped_reason", None) or run_result.skipped_reason or "unknown"
            MessageBox.warning(self, translate("提示"), translate("响度分析跳过：{0}").format(reason))
            return False

        summary = loud_result.summary or {}
        self._plot_loudness_curve(loud_result, config)
        self._apply_loudness_limits(loud_result, config)

        raw = loud_result.raw_result
        self.result = {
            "summary": summary,
            "time_s": self._loudness_display_time_axis(raw).tolist(),
            "loudness_sone": np.asarray(raw.loudness_sone, dtype=np.float64).tolist(),
            "loudness_level_phon": np.asarray(raw.loudness_level_phon, dtype=np.float64).tolist(),
            "metadata": dict(raw.metadata or {}),
        }
        self.export_detail = {
            "specific_loudness_sum_sone": summary.get("specific_loudness_sum_sone"),
            "specific_loudness_summed_exceedance": summary.get("specific_loudness_summed_exceedance"),
            "steady_state_average_sone": summary.get("steady_state_average_sone"),
            "steady_state_average_phon": summary.get("steady_state_average_phon"),
            "max_transient_sone": summary.get("max_transient_sone"),
            "max_transient_phon": summary.get("max_transient_phon"),
            "nmax_sone": summary.get("nmax_sone"),
            "lnmax_phon": summary.get("lnmax_phon"),
            "mean_sone": summary.get("mean_sone"),
            "mean_phon": summary.get("mean_phon"),
        }
        return self.result

    @staticmethod
    def _build_sq_config(config: dict) -> dict:
        display_cfg = config.get("display", {}) or {}
        save_cfg = config.get("save", {}) or {}
        advanced_cfg = config.get("advanced", {}) or {}
        return {
            "enabled": True,
            "shared": {"field_type": config.get("field_type", "free")},
            "items": {
                "LOUD": {
                    "enabled": bool(config.get("enabled", True)),
                    "method": config.get("method", "time_varying_iso532_1"),
                    "display": display_cfg,
                    "save": save_cfg,
                    "advanced": advanced_cfg,
                },
                "SHRP": {"enabled": False},
                "ROUGH": {"enabled": False},
                "FLUC": {"enabled": False},
                "TON": {"enabled": False},
                "PR": {"enabled": False},
                "TNR": {"enabled": False},
            },
        }

    @staticmethod
    def _loudness_display_time_axis(raw) -> np.ndarray:
        time_s = np.asarray(raw.time_s, dtype=np.float64)
        metadata = dict(getattr(raw, "metadata", None) or {})
        if not metadata.get("analysis_time_range_enabled", False):
            return time_s
        try:
            source_start_s = float(metadata.get("analysis_source_start_s", 0.0) or 0.0)
        except (TypeError, ValueError):
            return time_s
        if not np.isfinite(source_start_s) or source_start_s <= 0.0:
            return time_s
        return time_s + source_start_s

    def _plot_loudness_curve(self, loud_result, config=None):
        raw = loud_result.raw_result
        advanced_cfg = (config or {}).get("advanced", {}) or {}
        metadata = dict(getattr(raw, "metadata", None) or {})
        plot_start_s = 0.0
        if metadata.get("analysis_time_range_enabled", False):
            try:
                plot_start_s = max(0.0, float(metadata.get("analysis_source_start_s", 0.0) or 0.0))
            except (TypeError, ValueError):
                plot_start_s = 0.0
        time_s = self._loudness_display_time_axis(raw)
        curve_y_unit = str(advanced_cfg.get("curve_y_unit", "sone") or "sone").lower()
        if curve_y_unit == "phon":
            loudness = np.asarray(raw.loudness_level_phon, dtype=np.float64)
            y_label = translate("响度级 (phon)")
        else:
            loudness = np.asarray(raw.loudness_sone, dtype=np.float64)
            y_label = translate("响度 (sone)")

        plot_time_s = time_s
        plot_loudness = loudness
        method = str((config or {}).get("method", "") or "").lower()
        if (
            method == "per_segment"
            and time_s.size
            and loudness.size
            and np.isfinite(time_s[0])
            and np.isfinite(loudness[0])
            and time_s[0] > 0.0
        ):
            if time_s.size > 1 and loudness.size > 1 and np.isfinite(loudness[1]):
                plot_time_s = np.insert(time_s[1:], 0, plot_start_s)
                plot_loudness = np.insert(loudness[1:], 0, loudness[1])
            else:
                plot_time_s = np.insert(time_s, 0, plot_start_s)
                plot_loudness = np.insert(loudness, 0, loudness[0])
            end_time_s = None
            if metadata.get("analysis_time_range_enabled", False):
                try:
                    end_time_s = float(metadata.get("analysis_source_end_s"))
                except (TypeError, ValueError):
                    end_time_s = None
            sample_rate = getattr(self.data_struct, "sample_rate", None)
            recorded_signal = getattr(self.data_struct, "store_wave_data", None)
            try:
                if end_time_s is None and sample_rate and recorded_signal is not None:
                    end_time_s = len(recorded_signal) / float(sample_rate)
            except (TypeError, ValueError, ZeroDivisionError):
                end_time_s = None
            if end_time_s is None:
                try:
                    frame_duration_s = float(metadata.get("frame_duration_s"))
                    end_time_s = float(time_s[-1]) + frame_duration_s / 2.0
                except (TypeError, ValueError):
                    end_time_s = None
            if (
                end_time_s is not None
                and np.isfinite(end_time_s)
                and plot_time_s.size
                and end_time_s > float(plot_time_s[-1])
            ):
                plot_time_s = np.append(plot_time_s, float(end_time_s))
                plot_loudness = np.append(plot_loudness, float(plot_loudness[-1]))

        self.analysis_plot.clear()
        if plot_time_s.size and plot_loudness.size:
            self.analysis_plot.plot(
                plot_time_s,
                plot_loudness,
                pen=mkPen(color=(51, 196, 77), width=2),
                name="Loudness",
            )
            self._apply_loudness_y_axis(loudness, advanced_cfg, curve_y_unit)
        self.analysis_plot.setLabel("left", y_label)
        self.analysis_plot.setLabel("bottom", translate("时间 (s)"))
        self.analysis_plot.showGrid(x=True, y=True)

        payload = loud_result.display_payload or {}
        title_parts = []
        for card in payload.get("summary_cards", []) or []:
            # The summed exceedance is shown on the N'(z) profile plot (in cSones),
            # so keep it off the loudness-time curve title to avoid duplication.
            if card.get("key") == "specific_loudness_summed_exceedance":
                continue
            value = card.get("value")
            try:
                finite_value = value is not None and np.isfinite(float(value))
            except (TypeError, ValueError):
                finite_value = False
            if finite_value:
                title_parts.append(f"{card.get('label', card.get('key'))}: {float(value):.3g} {card.get('unit', '')}")
        if title_parts:
            self.analysis_plot.setTitle(" | ".join(title_parts), size="14px", color="k")

        if config:
            self._draw_loudness_limit_lines(self.analysis_plot, config)

        self._plot_specific_loudness_profile(loud_result, config or {})
        self._plot_specific_loudness_heatmap(loud_result, config or {})

    def _apply_loudness_y_axis(self, loudness: np.ndarray, advanced_cfg: dict, curve_y_unit: str):
        finite = np.asarray(loudness, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        y_max = float(np.max(finite))
        if y_max <= 0.0:
            return
        unit = str(curve_y_unit or "sone").lower()
        min_y_range = max(5.0, y_max * 0.08) if unit == "phon" else max(2.0, y_max * 0.12)
        self.analysis_plot.getViewBox().setLimits(minYRange=min_y_range)
        if not bool(advanced_cfg.get("curve_y_axis_zero_based", True)):
            return
        upper = y_max * 1.03
        if upper <= y_max:
            upper = y_max + 1.0
        self.analysis_plot.getViewBox().setYRange(0.0, upper, padding=0.0)

    def _apply_sharpness_y_axis(self, plot_widget, sharpness: np.ndarray):
        finite = np.asarray(sharpness, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        y_max = float(np.max(finite))
        upper = max(2.0, y_max * 1.3)
        view_box = plot_widget.getViewBox()
        view_box.setYRange(0.0, upper, padding=0.0)

    def _apply_roughness_y_axis(self, plot_widget, roughness: np.ndarray):
        finite = np.asarray(roughness, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            return
        y_max = float(np.max(finite))
        upper = max(0.5, y_max * 1.3)
        view_box = plot_widget.getViewBox()
        view_box.setYRange(0.0, upper, padding=0.0)

    def _plot_specific_loudness_profile(self, loud_result, config=None):
        self._remove_specific_loudness_profile()

        curves = (loud_result.display_payload or {}).get("curves", []) or []
        curve = next((item for item in curves if item.get("key") == "specific_loudness_profile"), None)
        if not curve:
            return

        bark_axis = np.asarray(curve.get("x"), dtype=np.float64)
        profile = np.asarray(curve.get("y"), dtype=np.float64)
        if bark_axis.size == 0 or profile.size == 0:
            return

        plot_widget = pg.PlotWidget(background="white")
        legend = plot_widget.addLegend(offset=(-10, 10))
        legend.setParentItem(plot_widget.getPlotItem().getViewBox())
        legend.anchor(itemPos=(1, 0), parentPos=(1, 0), offset=(-10, 10))
        plot_widget.plot(
            bark_axis,
            profile,
            pen=mkPen(color=(238, 126, 33), width=2),
            name="N'(z) measured",
        )
        ref_curve = self._draw_specific_loudness_ref_line(plot_widget, bark_axis, profile, config or {})
        mode = str(curve.get("profile_mode", "steady_average") or "steady_average")
        title = translate("特征响度曲线 N'(z)")
        if mode == "max_loudness":
            title += translate(" - 最大响度时刻")
        else:
            title += translate(" - 稳态平均")
        exceedance_csones = self._specific_loudness_exceedance_csones(loud_result)
        if exceedance_csones is not None:
            title += translate("  |  超限总量: {0:.2f} cSones").format(exceedance_csones)
        plot_widget.setTitle(title, size="14px", color="k")
        plot_widget.setLabel("left", "N' (sone/Bark)")
        plot_widget.setLabel("bottom", "Bark")
        self.apply_plot_font_style(plot_widget, 20)
        plot_widget.showGrid(x=True, y=True)
        finite = profile[np.isfinite(profile)]
        candidates = [float(np.max(finite))] if finite.size else []
        if ref_curve is not None and ref_curve.size:
            ref_finite = ref_curve[np.isfinite(ref_curve)]
            if ref_finite.size:
                candidates.append(float(np.max(ref_finite)))
        if candidates:
            y_max = max(candidates)
            plot_widget.getViewBox().setYRange(0.0, max(0.1, y_max * 1.15), padding=0.0)
        self.specific_loudness_profile_widget = plot_widget
        self.layout().addWidget(plot_widget)

    @staticmethod
    def _specific_loudness_exceedance_csones(loud_result):
        """Return the summed specific-loudness exceedance in cSones (0.01 sone), or None.

        The value is computed by the service layer in sone; centi-sones makes the
        small exceedance numbers easier to read on the plot title.
        """
        payload = loud_result.display_payload or {}
        for card in payload.get("summary_cards", []) or []:
            if card.get("key") != "specific_loudness_summed_exceedance":
                continue
            value = card.get("value")
            try:
                value_sone = float(value)
            except (TypeError, ValueError):
                return None
            if not np.isfinite(value_sone):
                return None
            return value_sone * 100.0
        return None

    @staticmethod
    def _draw_specific_loudness_ref_line(plot_widget, bark_axis, profile, config):
        advanced_cfg = (config or {}).get("advanced", {}) or {}
        ref_key = str(advanced_cfg.get("specific_loudness_exceedance_ref_line", "") or "").lower()
        try:
            from base.core_algorithm.sound_quality.psychoacoustic_constants import (
                SSTS_SPECIFIC_LOUDNESS_REF_LINES,
            )
            from base.core_algorithm.sound_quality.service import interpolate_ref_line
        except ImportError:
            return None
        if ref_key not in SSTS_SPECIFIC_LOUDNESS_REF_LINES:
            return None
        ref_curve = interpolate_ref_line(bark_axis, SSTS_SPECIFIC_LOUDNESS_REF_LINES[ref_key])
        ref_label = f"Ref {ref_key[-1]} limit"
        plot_widget.plot(
            bark_axis,
            ref_curve,
            pen=mkPen(color=(214, 39, 40), width=2, style=Qt.DashLine),
            name=ref_label,
        )
        excess = np.maximum(profile - ref_curve, 0.0)
        if np.any(excess > 0.0):
            fill_top = pg.PlotDataItem(bark_axis, np.maximum(profile, ref_curve))
            fill_bottom = pg.PlotDataItem(bark_axis, ref_curve)
            fill = pg.FillBetweenItem(fill_top, fill_bottom, brush=(214, 39, 40, 70))
            plot_widget.addItem(fill)
        return ref_curve

    def _remove_specific_loudness_profile(self):
        if self.specific_loudness_profile_widget is None:
            return
        try:
            self.layout().removeWidget(self.specific_loudness_profile_widget)
            self.specific_loudness_profile_widget.deleteLater()
        finally:
            self.specific_loudness_profile_widget = None

    def _plot_specific_loudness_heatmap(self, loud_result, config: dict):
        self._remove_specific_loudness_heatmap()

        heatmaps = (loud_result.display_payload or {}).get("heatmaps", []) or []
        heatmap = next((item for item in heatmaps if item.get("key") == "specific_loudness"), None)
        if not heatmap:
            return

        time_s = np.asarray(heatmap.get("x"), dtype=np.float64)
        bark_axis = np.asarray(heatmap.get("y"), dtype=np.float64)
        specific = np.asarray(heatmap.get("z"), dtype=np.float64)
        if time_s.size < 2 or bark_axis.size < 2 or specific.size == 0:
            return

        advanced_cfg = config.get("advanced", {}) or {}
        colormap = str(advanced_cfg.get("specific_loudness_colormap", "viridis") or "viridis")
        z = specific.T if specific.shape[0] == bark_axis.size else specific
        self.specific_loudness_widget, self.specific_loudness_colorbar = plot_2d_image(
            x=time_s,
            y=bark_axis,
            z=z,
            title=translate("特征响度 N'(z, t) [sone/Bark]"),
            xlabel=translate("时间 (s)"),
            ylabel="Bark",
            colormap=colormap,
            x_range=(float(time_s.min()), float(time_s.max())),
            y_range=(float(bark_axis.min()), float(bark_axis.max())),
            background_color="white",
        )
        heatmap_plot = self.specific_loudness_widget.findChild(pg.PlotWidget)
        if heatmap_plot is not None:
            heatmap_plot.setTitle(translate("特征响度 N'(z, t) [sone/Bark]"), size="14px", color="k")
            self.apply_plot_font_style(heatmap_plot, 20)
        self.layout().addWidget(self.specific_loudness_widget)

    def _remove_specific_loudness_heatmap(self):
        if self.specific_loudness_widget is None:
            return
        try:
            self.layout().removeWidget(self.specific_loudness_widget)
            self.specific_loudness_widget.deleteLater()
        finally:
            self.specific_loudness_widget = None
            self.specific_loudness_colorbar = None

    def _apply_loudness_limits(self, loud_result, config: dict):
        if not bool(config.get("limit_checked", False)):
            return

        raw = getattr(loud_result, "raw_result", None)
        if raw is None:
            self.data_struct.analysis_result_dict[self.title_name] = (False, float("nan"))
            return

        advanced_cfg = (config or {}).get("advanced", {}) or {}
        limit_metric = str(config.get("limit_metric", "curve_y") or "curve_y").lower()

        if limit_metric == "steady_state_average":
            self._apply_loudness_scalar_limit(loud_result, config, metric="steady_state_average")
        elif limit_metric == "max_transient":
            self._apply_loudness_scalar_limit(loud_result, config, metric="max_transient")
        elif limit_metric == "specific_loudness_summed_exceedance":
            self._apply_loudness_scalar_limit(loud_result, config, metric="specific_loudness_summed_exceedance")
        else:
            self._apply_loudness_curve_limit(raw, config, advanced_cfg)

    def _apply_loudness_scalar_limit(self, loud_result, config: dict, metric: str):
        """Apply limit check on a single scalar metric value."""
        summary = getattr(loud_result, "summary", None) or {}
        if metric == "steady_state_average":
            value = summary.get("steady_state_average_sone",
                    summary.get("steady_state_average_phon",
                    summary.get("mean_sone", summary.get("mean_phon"))))
        elif metric == "max_transient":
            value = summary.get("max_transient_sone",
                    summary.get("max_transient_phon",
                    summary.get("nmax_sone")))
        elif metric == "specific_loudness_summed_exceedance":
            value = summary.get("specific_loudness_summed_exceedance")
        else:
            value = None

        if value is None or not np.isfinite(float(value)):
            self.data_struct.analysis_result_dict[self.title_name] = (False, float("nan"))
            return

        value = float(value)
        upper_enabled = bool(config.get("curve_upper_enabled", False))
        upper_limit = float(config.get("curve_upper_value", 0.0) or 0.0)
        lower_enabled = bool(config.get("curve_lower_enabled", False))
        lower_limit = float(config.get("curve_lower_value", 0.0) or 0.0)

        deviations = []
        if upper_enabled and value > upper_limit:
            deviations.append(value - upper_limit)
        if lower_enabled and value < lower_limit:
            deviations.append(lower_limit - value)

        deviation = float(max(deviations)) if deviations else 0.0
        self._merge_analysis_limit_result(deviation == 0.0, deviation)

    def _apply_loudness_curve_limit(self, raw, config: dict, advanced_cfg: dict):
        """Apply per-point limit check on the loudness time curve."""
        curve_y_unit = str(advanced_cfg.get("curve_y_unit", config.get("curve_limit_unit", "sone")) or "sone").lower()
        if curve_y_unit == "phon":
            values = np.asarray(raw.loudness_level_phon, dtype=np.float64)
        else:
            values = np.asarray(raw.loudness_sone, dtype=np.float64)
        values = values[np.isfinite(values)]
        if values.size == 0:
            self.data_struct.analysis_result_dict[self.title_name] = (False, float("nan"))
            return

        upper_enabled = bool(
            config.get(
                "curve_upper_enabled",
                config.get("mean_upper_enabled", config.get("nmax_upper_enabled", False)),
            )
        )
        upper_limit = float(
            config.get(
                "curve_upper_value",
                config.get("mean_upper_sone", config.get("nmax_upper_sone", 0.0)),
            )
            or 0.0
        )
        lower_enabled = bool(
            config.get(
                "curve_lower_enabled",
                config.get("mean_lower_enabled", config.get("nmax_lower_enabled", False)),
            )
        )
        lower_limit = float(
            config.get(
                "curve_lower_value",
                config.get("mean_lower_sone", config.get("nmax_lower_sone", 0.0)),
            )
            or 0.0
        )

        deviations = []
        if upper_enabled:
            upper_deviation = float(np.max(values - upper_limit))
            if upper_deviation > 0.0:
                deviations.append(upper_deviation)
        if lower_enabled:
            lower_deviation = float(np.max(lower_limit - values))
            if lower_deviation > 0.0:
                deviations.append(lower_deviation)

        deviation = float(max(deviations)) if deviations else 0.0
        self._merge_analysis_limit_result(deviation == 0.0, deviation)

    def _apply_curve_limits(self, values: np.ndarray, config: dict):
        if not bool(config.get("limit_checked", False)):
            return

        finite = np.asarray(values, dtype=np.float64)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            self._merge_analysis_limit_result(False, float("nan"))
            return

        upper_enabled = bool(config.get("curve_upper_enabled", False))
        upper_limit = float(config.get("curve_upper_value", 0.0) or 0.0)
        lower_enabled = bool(config.get("curve_lower_enabled", False))
        lower_limit = float(config.get("curve_lower_value", 0.0) or 0.0)

        deviations = []
        if upper_enabled:
            upper_deviation = float(np.max(finite - upper_limit))
            if upper_deviation > 0.0:
                deviations.append(upper_deviation)
        if lower_enabled:
            lower_deviation = float(np.max(lower_limit - finite))
            if lower_deviation > 0.0:
                deviations.append(lower_deviation)

        deviation = float(max(deviations)) if deviations else 0.0
        self._merge_analysis_limit_result(deviation == 0.0, deviation)

    @staticmethod
    def _draw_limit_lines(plot_widget, config: dict, x_range=None):
        """Draw horizontal limit lines on a plot if configured."""
        if not bool(config.get("limit_checked", False)):
            return
        upper_enabled = bool(config.get("curve_upper_enabled", False))
        lower_enabled = bool(config.get("curve_lower_enabled", False))
        dashed_pen = mkPen(color=(128, 0, 128), width=2, style=Qt.DashLine)
        if upper_enabled:
            val = float(config.get("curve_upper_value", 0.0) or 0.0)
            plot_widget.addLine(y=val, pen=dashed_pen)
        if lower_enabled:
            val = float(config.get("curve_lower_value", 0.0) or 0.0)
            plot_widget.addLine(y=val, pen=dashed_pen)

    @staticmethod
    def _draw_loudness_limit_lines(plot_widget, config: dict):
        """Draw horizontal limit lines for loudness plot."""
        if not bool(config.get("limit_checked", False)):
            return
        upper_enabled = bool(
            config.get("curve_upper_enabled",
                        config.get("mean_upper_enabled", config.get("nmax_upper_enabled", False)))
        )
        lower_enabled = bool(
            config.get("curve_lower_enabled",
                        config.get("mean_lower_enabled", config.get("nmax_lower_enabled", False)))
        )
        dashed_pen = mkPen(color=(128, 0, 128), width=2, style=Qt.DashLine)
        if upper_enabled:
            val = float(
                config.get("curve_upper_value",
                            config.get("mean_upper_sone", config.get("nmax_upper_sone", 0.0))) or 0.0
            )
            plot_widget.addLine(y=val, pen=dashed_pen)
        if lower_enabled:
            val = float(
                config.get("curve_lower_value",
                            config.get("mean_lower_sone", config.get("nmax_lower_sone", 0.0))) or 0.0
            )
            plot_widget.addLine(y=val, pen=dashed_pen)

    def _merge_analysis_limit_result(self, is_ok: bool, deviation: float):
        existing = self.data_struct.analysis_result_dict.get(self.title_name)
        if not isinstance(existing, (tuple, list)) or len(existing) < 2:
            self.data_struct.analysis_result_dict[self.title_name] = (bool(is_ok), float(deviation))
            return

        existing_ok = bool(existing[0])
        try:
            existing_deviation = float(existing[1])
        except (TypeError, ValueError):
            existing_deviation = float("nan")

        if np.isfinite(existing_deviation) and np.isfinite(float(deviation)):
            merged_deviation = max(existing_deviation, float(deviation))
        elif np.isfinite(existing_deviation):
            merged_deviation = existing_deviation
        else:
            merged_deviation = float(deviation)
        self.data_struct.analysis_result_dict[self.title_name] = (existing_ok and bool(is_ok), merged_deviation)
