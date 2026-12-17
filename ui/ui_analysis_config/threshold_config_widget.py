"""
通用阈值曲线配置组件

该组件可以嵌入到任意分析配置对话框中，提供阈值曲线配置功能。
支持 CSV 阈值曲线和手动设置；启用固定值能力时，手动方式可在编辑曲线与固定值之间切换。
"""

import os
import numpy as np

from PyQt5.QtCore import QEvent, Qt, pyqtSignal
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (
    QWidget,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QVBoxLayout,
    QHeaderView,
    QTableWidgetItem,
    QSizePolicy,
    QLayout,
    QApplication,
)
from pyqtgraph import PlotWidget, ViewBox, mkPen

from ui.i18n import tr
from consts.running_consts import DEFAULT_DIR
from consts.acoustic_analysis.common_consts import LIMIT_VALUE_SEMANTICS_BOUNDS, SOUND_QUALITY_ANALYSES
from consts.acoustic_analysis.curve_style_consts import (
    LOWER_LIMIT_COLOR,
    UPPER_LIMIT_COLOR,
)
from ui.config_dialog_base import ConfigDialogBase
from ui.dialog_enter_policy import install_dialog_enter_policy
from ui.curve_style import (
    normalize_curve_color,
    resolve_curve_colors,
)
from ui.custom_ui_widget.widgets import (
    CheckBox,
    ComboBox,
    DoubleSpinBox,
    GroupBox,
    Label,
    LineEdit,
    Menu,
    MessageBox,
    PushButton,
    RadioButton,
    TableWidget,
)
from ui.ui_analysis_config.manual_limit_segments import (
    ManualLimitValidationError,
    validate_constant_limit_config,
    validate_manual_limit_config,
)
from ui.ui_analysis_config.threshold_csv_manual import (
    ThresholdCsvManualError,
    load_threshold_csv,
    manual_config_from_limit_data,
    manual_config_has_complete_segments,
    validate_duplicate_x_limit_order,
    validate_limit_data_values,
    write_manual_config_csv,
)

class _ManualTableValidationError(ValueError):
    pass


class _OffsetDoubleSpinBox(DoubleSpinBox):
    """Show direction for non-zero offsets while keeping zero neutral."""

    def textFromValue(self, value):
        text = super().textFromValue(value)
        return f"+{text}" if value > 0 else text


def _copy_limit_data(limit_data):
    if not limit_data:
        return limit_data
    x_values, upper_values, lower_values = limit_data
    return list(x_values), list(upper_values), list(lower_values)


def apply_csv_limit_offsets(
    source_limit_data,
    enabled: bool,
    upper_offset: float,
    lower_offset: float,
):
    """Derive effective CSV bounds without mutating the imported source data."""
    copied = _copy_limit_data(source_limit_data)
    if not copied or not enabled:
        return copied

    x_values, upper_values, lower_values = copied

    def offset_side(values, offset):
        return [
            value if np.isnan(value) else value + offset
            for value in values
        ]

    return (
        x_values,
        offset_side(upper_values, float(upper_offset)),
        offset_side(lower_values, float(lower_offset)),
    )


def _configure_limit_graph_style(plot_widget: PlotWidget) -> None:
    plot_widget.setBackground("#FBFCFE")
    plot_widget.getViewBox().setBorder(mkPen("#D6DEE8", width=1))
    supports_tick_pen = True
    for axis_name in ("left", "bottom"):
        axis = plot_widget.getAxis(axis_name)
        axis.setPen("#8A96A3")
        set_tick_pen = getattr(axis, "setTickPen", None)
        if callable(set_tick_pen):
            set_tick_pen("#D8DEE6")
        else:
            supports_tick_pen = False
        axis.setTextPen("#263445")
    plot_widget.showGrid(True, True, 1.0 if supports_tick_pen else 0.25)


def _set_graph_label_until(plot_widget: PlotWidget, model_type: str) -> None:
    model_type = model_type or ""
    if model_type in SOUND_QUALITY_ANALYSES:
        unit = SOUND_QUALITY_ANALYSES[model_type]["unit"]
        plot_widget.setLabel("left", f"{model_type} ({unit})")
        plot_widget.setLabel("bottom", "Time (s)")
    elif "LOUD" in model_type:
        loudness_unit = "phon" if "PHON" in model_type.upper() else "sone"
        plot_widget.setLabel("left", f"Loudness ({loudness_unit})")
        plot_widget.setLabel("bottom", "Time (s)")
    elif "SPLF" in model_type:
        plot_widget.setLabel("left", "SPLF (dB)")
        plot_widget.setLabel("bottom", "Frequency (Hz)")
    elif "SPL" in model_type:
        plot_widget.setLabel("left", "SPL (dB)")
        plot_widget.setLabel("bottom", "Time (s)")
    elif "FR" in model_type:
        plot_widget.setLabel("left", "Amplitude (dB)")
        plot_widget.setLabel("bottom", "Frequency (Hz)")
    elif "FFT" in model_type:
        plot_widget.setLabel("left", "FFT Spectrum (dB)")
        plot_widget.setLabel("bottom", "Frequency (Hz)")
    elif "FBA" in model_type:
        plot_widget.setLabel("left", "SPL (dB)")
        plot_widget.setLabel("bottom", "Frequency (Hz)")
    elif "PRB" in model_type:
        plot_widget.setLabel("left", "phon")
        plot_widget.setLabel("bottom", "Frequency (Hz)")
    elif "RB" in model_type or "HD" in model_type:
        plot_widget.setLabel("left", "Distortion (%)")
        plot_widget.setLabel("bottom", "Frequency (Hz)")


def _draw_limit_curve(plot_widget: PlotWidget, result_data: tuple, curve_colors=None) -> None:
    plot_widget.clear()
    if not result_data:
        return
    colors = resolve_curve_colors({})
    if curve_colors:
        for key, fallback in colors.items():
            colors[key] = normalize_curve_color(curve_colors.get(key), fallback)
    duration, upper_limit, lower_limit = result_data
    if upper_limit is not None and not np.all(np.isnan(upper_limit)):
        upper_pen = mkPen(color=colors[UPPER_LIMIT_COLOR], width=2, style=Qt.DashLine)
        plot_widget.plot(duration, upper_limit, pen=upper_pen, name="Upper Limit")
    if lower_limit is not None and not np.all(np.isnan(lower_limit)):
        lower_pen = mkPen(color=colors[LOWER_LIMIT_COLOR], width=2, style=Qt.DashLine)
        plot_widget.plot(duration, lower_limit, pen=lower_pen, name="Lower Limit")


class _ManualLimitEditorWidget(QWidget):
    MANUAL_SEGMENT_KEYS = ("start_x", "start_y", "end_x", "end_y")
    MANUAL_SEGMENT_ROW_LABELS = ("起始X", "起始Y", "截止X", "截止Y")
    MANUAL_SEGMENT_COLUMN_WIDTH = 80
    MANUAL_SEGMENT_STRETCH_COLUMN_LIMIT = 7
    MANUAL_SEGMENT_STRETCH_MINIMUM_SECTION_SIZE = 0
    MANUAL_SEGMENT_HIGHLIGHT_COLOR = (255, 193, 7)
    MANUAL_SEGMENT_HIGHLIGHT_WIDTH = 4

    config_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._syncing_manual_table = False
        self._active_manual_table = None

        self.manual_upper_check = CheckBox(tr('上限'), self)
        self.manual_lower_check = CheckBox(tr('下限'), self)
        self.manual_upper_table = self._create_manual_segment_table()
        self.manual_lower_table = self._create_manual_segment_table()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        upper_row = QHBoxLayout()
        upper_row.addWidget(self.manual_upper_check)
        upper_row.addStretch()
        layout.addLayout(upper_row)
        layout.addWidget(self.manual_upper_table)

        lower_row = QHBoxLayout()
        lower_row.addWidget(self.manual_lower_check)
        lower_row.addStretch()
        layout.addLayout(lower_row)
        layout.addWidget(self.manual_lower_table)

        self.manual_upper_check.stateChanged.connect(self._on_manual_check_changed)
        self.manual_lower_check.stateChanged.connect(self._on_manual_check_changed)

    def load_manual_config(self, config: dict) -> None:
        config = config or {}
        self._syncing_manual_table = True
        try:
            self.manual_upper_check.setChecked(bool(config.get("manual_upper_enabled", True)))
            self.manual_lower_check.setChecked(bool(config.get("manual_lower_enabled", False)))
            self._load_manual_segments(self.manual_upper_table, config.get("manual_upper_segments", []))
            self._load_manual_segments(self.manual_lower_table, config.get("manual_lower_segments", []))
        finally:
            self._syncing_manual_table = False
        self._sync_table_visibility()

    def editable_manual_config(self) -> dict:
        return {
            "manual_upper_enabled": self.manual_upper_check.isChecked(),
            "manual_lower_enabled": self.manual_lower_check.isChecked(),
            "manual_upper_segments": self._manual_table_raw_segments(self.manual_upper_table),
            "manual_lower_segments": self._manual_table_raw_segments(self.manual_lower_table),
        }

    def manual_config(self) -> dict:
        return {
            "manual_upper_enabled": self.manual_upper_check.isChecked(),
            "manual_lower_enabled": self.manual_lower_check.isChecked(),
            "manual_upper_segments": self._complete_manual_table_segments(self.manual_upper_table),
            "manual_lower_segments": self._complete_manual_table_segments(self.manual_lower_table),
        }

    def manual_config_for_validation(self) -> dict:
        upper_enabled = self.manual_upper_check.isChecked()
        lower_enabled = self.manual_lower_check.isChecked()
        return {
            "manual_upper_enabled": upper_enabled,
            "manual_lower_enabled": lower_enabled,
            "manual_upper_segments": (
                self._manual_table_segments_for_validation(self.manual_upper_table, tr('上限')) if upper_enabled else []
            ),
            "manual_lower_segments": (
                self._manual_table_segments_for_validation(self.manual_lower_table, tr('下限')) if lower_enabled else []
            ),
        }

    def manual_limit_preview_data(self):
        upper_enabled = bool(self.manual_upper_check.isChecked())
        lower_enabled = bool(self.manual_lower_check.isChecked())
        upper_segments = self._complete_manual_table_segments(self.manual_upper_table) if upper_enabled else []
        lower_segments = self._complete_manual_table_segments(self.manual_lower_table) if lower_enabled else []
        x_values, upper_values, lower_values = [], [], []

        def append_gap_if_needed():
            if x_values:
                x_values.append(np.nan)
                upper_values.append(np.nan)
                lower_values.append(np.nan)

        for segment in upper_segments:
            append_gap_if_needed()
            x_values.extend([segment["start_x"], segment["end_x"]])
            upper_values.extend([segment["start_y"], segment["end_y"]])
            lower_values.extend([np.nan, np.nan])

        for segment in lower_segments:
            append_gap_if_needed()
            x_values.extend([segment["start_x"], segment["end_x"]])
            upper_values.extend([np.nan, np.nan])
            lower_values.extend([segment["start_y"], segment["end_y"]])

        if not x_values:
            return ([0.0], [np.nan], [np.nan])
        return (x_values, upper_values, lower_values)

    def selected_manual_limit_preview_segments(self) -> list[tuple[list[float], list[float]]]:
        table = self._focused_manual_table() or self._active_manual_table
        if table is self.manual_upper_table:
            if not self.manual_upper_check.isChecked():
                return []
        elif table is self.manual_lower_table:
            if not self.manual_lower_check.isChecked():
                return []
        else:
            return []

        current_column = table.currentColumn()
        if current_column < 0 or current_column >= table.columnCount():
            return []
        state, segment = self._manual_table_column_state(table, current_column)
        if state != "complete" or segment is None:
            return []
        return [([segment["start_x"], segment["end_x"]], [segment["start_y"], segment["end_y"]])]

    def _create_manual_segment_table(self) -> TableWidget:
        table = TableWidget(self)
        table.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        table.setRowCount(len(self.MANUAL_SEGMENT_ROW_LABELS))
        table.setColumnCount(1)
        table.setSelectionMode(table.SingleSelection)
        table.setSelectionBehavior(table.SelectItems)
        table.setVerticalHeaderLabels([tr(label) for label in self.MANUAL_SEGMENT_ROW_LABELS])
        self._configure_manual_table_columns(table)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        table.setMinimumWidth(360)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        table.setContextMenuPolicy(Qt.CustomContextMenu)
        self._ensure_manual_table_items(table)
        self._update_manual_table_headers(table)
        table.horizontalScrollBar().rangeChanged.connect(
            lambda _minimum, _maximum, current_table=table: self._fit_manual_table_height(current_table)
        )
        self._fit_manual_table_height(table)
        table.itemChanged.connect(lambda _item, current_table=table: self._on_manual_table_item_changed(current_table))
        table.customContextMenuRequested.connect(
            lambda pos, current_table=table: self._show_manual_table_context_menu(current_table, pos)
        )
        table.currentCellChanged.connect(
            lambda _current_row, _current_column, _previous_row, _previous_column, current_table=table: (
                self._on_manual_table_current_cell_changed(current_table)
            )
        )
        table.itemSelectionChanged.connect(
            lambda current_table=table: self._on_manual_table_selection_changed(current_table)
        )
        table.installEventFilter(self)
        table.viewport().installEventFilter(self)
        return table

    def eventFilter(self, watched, event):
        if event.type() == QEvent.FocusIn:
            for table in self._manual_tables():
                if watched is table or watched is table.viewport() or table.isAncestorOf(watched):
                    self._on_manual_table_focus_in(table)
                    break
        return super().eventFilter(watched, event)

    def _fit_manual_table_height(self, table: TableWidget) -> None:
        table.resizeRowsToContents()
        height = (
            table.horizontalHeader().height()
            + sum(table.rowHeight(row) for row in range(table.rowCount()))
            + table.frameWidth() * 2
        )
        scroll_bar = table.horizontalScrollBar()
        if scroll_bar.maximum() > scroll_bar.minimum():
            height += scroll_bar.sizeHint().height()
        table.setFixedHeight(height)

    def _configure_manual_table_columns(self, table: TableWidget) -> None:
        header = table.horizontalHeader()
        if table.columnCount() <= self.MANUAL_SEGMENT_STRETCH_COLUMN_LIMIT:
            header.setMinimumSectionSize(self.MANUAL_SEGMENT_STRETCH_MINIMUM_SECTION_SIZE)
            header.setSectionResizeMode(QHeaderView.Stretch)
            return

        header.setSectionResizeMode(QHeaderView.Interactive)
        header.setMinimumSectionSize(self.MANUAL_SEGMENT_COLUMN_WIDTH)
        header.setDefaultSectionSize(self.MANUAL_SEGMENT_COLUMN_WIDTH)
        for column in range(table.columnCount()):
            if table.columnWidth(column) < self.MANUAL_SEGMENT_COLUMN_WIDTH:
                table.setColumnWidth(column, self.MANUAL_SEGMENT_COLUMN_WIDTH)

    def _load_manual_segments(self, table: TableWidget, raw_segments) -> None:
        segments = raw_segments if isinstance(raw_segments, list) else []
        column_count = max(len(segments) + 1, 1)
        previous_syncing = self._syncing_manual_table
        self._syncing_manual_table = True
        try:
            table.setColumnCount(column_count)
            self._ensure_manual_table_items(table)
            for row in range(table.rowCount()):
                for column in range(table.columnCount()):
                    table.item(row, column).setText("")
            for column, segment in enumerate(segments):
                if not isinstance(segment, dict):
                    continue
                for row, key in enumerate(self.MANUAL_SEGMENT_KEYS):
                    value = segment.get(key, "")
                    table.item(row, column).setText("" if value is None else str(value))
            self._update_manual_table_headers(table)
            self._configure_manual_table_columns(table)
            self._fit_manual_table_height(table)
        finally:
            self._syncing_manual_table = previous_syncing

    def _ensure_manual_table_items(self, table: TableWidget) -> None:
        for row in range(table.rowCount()):
            for column in range(table.columnCount()):
                if table.item(row, column) is None:
                    table.setItem(row, column, QTableWidgetItem(""))

    def _update_manual_table_headers(self, table: TableWidget) -> None:
        table.setHorizontalHeaderLabels([str(index + 1) for index in range(table.columnCount())])

    def _clear_manual_table_data(self, table: TableWidget) -> None:
        previous_syncing = self._syncing_manual_table
        self._syncing_manual_table = True
        try:
            table.setColumnCount(1)
            self._ensure_manual_table_items(table)
            for row in range(table.rowCount()):
                table.item(row, 0).setText("")
            self._refresh_manual_table_shape(table)
        finally:
            self._syncing_manual_table = previous_syncing
        self._remember_active_manual_table(table)
        self.config_changed.emit()

    def _clear_manual_table_column(self, table: TableWidget, column: int) -> None:
        if column < 0 or column >= table.columnCount():
            return
        previous_syncing = self._syncing_manual_table
        self._syncing_manual_table = True
        try:
            self._ensure_manual_table_items(table)
            for row in range(table.rowCount()):
                table.item(row, column).setText("")
            self._refresh_manual_table_shape(table)
        finally:
            self._syncing_manual_table = previous_syncing
        self._remember_active_manual_table(table)
        self.config_changed.emit()

    def _manual_tables(self) -> tuple[TableWidget, ...]:
        return tuple(
            table
            for table in (getattr(self, "manual_upper_table", None), getattr(self, "manual_lower_table", None))
            if table is not None
        )

    def _remember_active_manual_table(self, table: TableWidget) -> None:
        if table in self._manual_tables():
            self._active_manual_table = table

    def _manual_table_has_focus(self, table: TableWidget) -> bool:
        focus_widget = QApplication.focusWidget()
        if focus_widget is None:
            return False
        return focus_widget is table or focus_widget is table.viewport() or table.isAncestorOf(focus_widget)

    def _focused_manual_table(self) -> TableWidget | None:
        if self._manual_table_has_focus(self.manual_upper_table):
            return self.manual_upper_table
        if self._manual_table_has_focus(self.manual_lower_table):
            return self.manual_lower_table
        return None

    def _manual_table_columns_for_delete(self, table: TableWidget, clicked_column: int) -> list[int]:
        if clicked_column < 0 or clicked_column >= table.columnCount():
            return []
        return [clicked_column]

    def _delete_manual_table_columns(self, table: TableWidget, clicked_column: int) -> None:
        columns = self._manual_table_columns_for_delete(table, clicked_column)
        if not columns:
            return
        previous_syncing = self._syncing_manual_table
        self._syncing_manual_table = True
        try:
            for column in columns:
                if 0 <= column < table.columnCount():
                    table.removeColumn(column)
            if table.columnCount() == 0:
                table.setColumnCount(1)
            self._refresh_manual_table_shape(table)
        finally:
            self._syncing_manual_table = previous_syncing
        self._remember_active_manual_table(table)
        self.config_changed.emit()

    def _delete_manual_table_column(self, table: TableWidget, column: int) -> None:
        self._delete_manual_table_columns(table, clicked_column=column)

    def _insert_manual_table_column_after(self, table: TableWidget, column: int) -> None:
        if column < 0 or column >= table.columnCount():
            return
        previous_syncing = self._syncing_manual_table
        self._syncing_manual_table = True
        try:
            table.insertColumn(column + 1)
            self._refresh_manual_table_shape(table)
        finally:
            self._syncing_manual_table = previous_syncing
        self._remember_active_manual_table(table)
        self.config_changed.emit()

    def _refresh_manual_table_shape(self, table: TableWidget) -> None:
        self._ensure_manual_table_items(table)
        last_nonblank_column = None
        for column in range(table.columnCount()):
            if not self._manual_table_column_is_blank(table, column):
                last_nonblank_column = column

        desired_column_count = 1 if last_nonblank_column is None else last_nonblank_column + 2
        if table.columnCount() != desired_column_count:
            table.setColumnCount(desired_column_count)
            self._ensure_manual_table_items(table)

        self._update_manual_table_headers(table)
        self._configure_manual_table_columns(table)
        self._fit_manual_table_height(table)

    def _manual_table_column_is_blank(self, table: TableWidget, column: int) -> bool:
        if column < 0 or column >= table.columnCount():
            return True
        state, _segment = self._manual_table_column_state(table, column)
        return state == "blank"

    def _activate_manual_table_column(self, table: TableWidget, row: int, column: int) -> None:
        if column < 0 or column >= table.columnCount():
            return
        if row < 0 or row >= table.rowCount():
            row = table.currentRow()
        if row < 0 or row >= table.rowCount():
            row = 0

        previous_table = self._active_manual_table
        previous_row = table.currentRow()
        previous_column = table.currentColumn()
        self._remember_active_manual_table(table)
        table.setFocus()
        if previous_row != row or previous_column != column:
            table.setCurrentCell(row, column)
            return
        if previous_table is not table:
            self.config_changed.emit()

    def _show_manual_table_context_menu(self, table: TableWidget, pos) -> None:
        column = table.columnAt(pos.x())
        if column < 0 or column >= table.columnCount():
            return

        row = table.rowAt(pos.y())
        self._activate_manual_table_column(table, row, column)

        menu = Menu(self)
        clear_table_action = menu.addAction(tr('清空表格数据'))
        delete_column_action = menu.addAction(tr('删除列'))
        insert_column_action = menu.addAction(tr('添加列'))

        delete_column_action.setEnabled(True)

        clear_table_action.triggered.connect(
            lambda _checked=False, current_table=table: self._clear_manual_table_data(current_table)
        )
        delete_column_action.triggered.connect(
            lambda _checked=False, current_table=table, current_column=column: self._delete_manual_table_columns(
                current_table, clicked_column=current_column
            )
        )
        insert_column_action.triggered.connect(
            lambda _checked=False, current_table=table, current_column=column: self._insert_manual_table_column_after(
                current_table, current_column
            )
        )
        menu.exec_(table.viewport().mapToGlobal(pos))

    def _on_manual_table_item_changed(self, table: TableWidget) -> None:
        if self._syncing_manual_table:
            return
        self._syncing_manual_table = True
        try:
            self._ensure_trailing_blank_manual_column(table)
        finally:
            self._syncing_manual_table = False
        self._remember_active_manual_table(table)
        self.config_changed.emit()

    def _ensure_trailing_blank_manual_column(self, table: TableWidget) -> None:
        if table.columnCount() == 0:
            table.setColumnCount(1)
            self._ensure_manual_table_items(table)
            self._update_manual_table_headers(table)
            self._configure_manual_table_columns(table)
            self._fit_manual_table_height(table)
            return
        state, _segment = self._manual_table_column_state(table, table.columnCount() - 1)
        if state == "complete":
            table.insertColumn(table.columnCount())
            self._ensure_manual_table_items(table)
            self._update_manual_table_headers(table)
            self._configure_manual_table_columns(table)
            self._fit_manual_table_height(table)

    def _on_manual_table_current_cell_changed(self, table: TableWidget) -> None:
        if self._syncing_manual_table:
            return
        self._remember_active_manual_table(table)
        self.config_changed.emit()

    def _on_manual_table_selection_changed(self, table: TableWidget) -> None:
        if self._syncing_manual_table:
            return
        self._remember_active_manual_table(table)
        self.config_changed.emit()

    def _on_manual_table_focus_in(self, table: TableWidget) -> None:
        if self._syncing_manual_table:
            return
        if self._active_manual_table is table:
            return
        self._remember_active_manual_table(table)
        self.config_changed.emit()

    def _on_manual_check_changed(self, *args) -> None:
        if self._syncing_manual_table:
            return
        self._sync_table_visibility()
        self.config_changed.emit()

    def _sync_table_visibility(self) -> None:
        self.manual_upper_table.setVisible(self.manual_upper_check.isChecked())
        self.manual_lower_table.setVisible(self.manual_lower_check.isChecked())

    def _manual_table_column_texts(self, table: TableWidget, column: int) -> list[str]:
        values = []
        for row in range(len(self.MANUAL_SEGMENT_KEYS)):
            item = table.item(row, column)
            values.append(item.text().strip() if item is not None else "")
        return values

    def _manual_table_column_state(self, table: TableWidget, column: int) -> tuple[str, dict[str, float] | None]:
        values = self._manual_table_column_texts(table, column)
        if all(value == "" for value in values):
            return "blank", None
        if any(value == "" for value in values):
            return "partial", None
        try:
            numeric_values = [float(value) for value in values]
        except ValueError:
            return "invalid", None
        if not np.all(np.isfinite(numeric_values)):
            return "invalid", None
        return "complete", dict(zip(self.MANUAL_SEGMENT_KEYS, numeric_values))

    def _manual_table_has_nonblank_column_after(self, table: TableWidget, column: int) -> bool:
        for later_column in range(column + 1, table.columnCount()):
            state, _segment = self._manual_table_column_state(table, later_column)
            if state != "blank":
                return True
        return False

    def _manual_table_segments_for_validation(self, table: TableWidget, label: str) -> list[dict[str, float]]:
        segments = []
        for column in range(table.columnCount()):
            state, segment = self._manual_table_column_state(table, column)
            column_label = column + 1
            if state == "blank":
                if self._manual_table_has_nonblank_column_after(table, column):
                    raise _ManualTableValidationError(tr('{value0}第{value1}列为空，但后续列存在数据').format(value0=label, value1=column_label))
                continue
            if state == "partial":
                raise _ManualTableValidationError(tr('{value0}第{value1}列未填写完整').format(value0=label, value1=column_label))
            if state == "invalid":
                raise _ManualTableValidationError(tr('{value0}第{value1}列必须填写有限数字').format(value0=label, value1=column_label))
            segments.append(segment)
        return segments

    def _complete_manual_table_segments(self, table: TableWidget) -> list[dict[str, float]]:
        segments = []
        for column in range(table.columnCount()):
            state, segment = self._manual_table_column_state(table, column)
            if state == "complete":
                segments.append(segment)
        return segments

    def _manual_table_raw_segments(self, table: TableWidget) -> list[dict[str, str]]:
        segments = []
        for column in range(table.columnCount()):
            values = self._manual_table_column_texts(table, column)
            if all(value == "" for value in values):
                continue
            segments.append(dict(zip(self.MANUAL_SEGMENT_KEYS, values)))
        return segments


class _ManualLimitEditorDialog(ConfigDialogBase):
    def __init__(
        self,
        parent,
        manual_config: dict,
        model_type: str,
        value_semantics: str = LIMIT_VALUE_SEMANTICS_BOUNDS,
    ):
        super().__init__(parent)
        self._accepted_manual_config = {}
        self.value_semantics = value_semantics
        self.setWindowTitle(tr('编辑上下限'))
        self.setModal(True)

        self.editor = _ManualLimitEditorWidget(self)
        self.editor.load_manual_config(manual_config)

        self.limit_graph = PlotWidget()
        _configure_limit_graph_style(self.limit_graph)
        self.limit_graph.setMinimumSize(180, 180)
        _set_graph_label_until(self.limit_graph, model_type)

        self.export_button = PushButton(tr('导出CSV'), self)
        self.export_button.clicked.connect(self._on_export_clicked)
        self.confirm_button = PushButton(tr('确定'), self)
        self.confirm_button.clicked.connect(self._on_confirm_clicked)

        button_layout = QHBoxLayout()
        button_layout.addStretch()
        button_layout.addWidget(self.export_button)
        button_layout.addWidget(self.confirm_button)

        layout = QVBoxLayout(self)
        layout.addWidget(self.editor)
        layout.addWidget(self.limit_graph)
        layout.addLayout(button_layout)

        install_dialog_enter_policy(self, self.confirm_button)
        self.editor.config_changed.connect(self._refresh_preview)
        self._refresh_preview()

    def _refresh_preview(self) -> None:
        _draw_limit_curve(self.limit_graph, self.editor.manual_limit_preview_data())
        highlight_pen = mkPen(
            color=_ManualLimitEditorWidget.MANUAL_SEGMENT_HIGHLIGHT_COLOR,
            width=_ManualLimitEditorWidget.MANUAL_SEGMENT_HIGHLIGHT_WIDTH,
        )
        for x_values, y_values in self.editor.selected_manual_limit_preview_segments():
            self.limit_graph.plot(x_values, y_values, pen=highlight_pen)

    def _on_confirm_clicked(self) -> None:
        try:
            validate_manual_limit_config(
                self.editor.manual_config_for_validation(),
                value_semantics=self.value_semantics,
            )
        except (_ManualTableValidationError, ManualLimitValidationError) as exc:
            MessageBox.warning(self, tr('提示'), str(exc))
            return
        self._accepted_manual_config = self.editor.manual_config()
        self.accept()

    def _on_export_clicked(self) -> None:
        try:
            validate_manual_limit_config(
                self.editor.manual_config_for_validation(),
                value_semantics=self.value_semantics,
            )
        except (_ManualTableValidationError, ManualLimitValidationError) as exc:
            MessageBox.warning(self, tr('提示'), str(exc))
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            tr('导出阈值CSV'),
            DEFAULT_DIR + "ui/ui_config",
            tr('CSV 文件 (*.csv)'),
        )
        if not file_path:
            return

        try:
            write_manual_config_csv(
                self.editor.manual_config(),
                file_path,
                value_semantics=self.value_semantics,
            )
        except ThresholdCsvManualError as exc:
            MessageBox.warning(self, tr('提示'), str(exc))
        except OSError as exc:
            MessageBox.warning(self, tr('提示'), tr('导出CSV失败：{value0}').format(value0=exc))

    def manual_config(self) -> dict:
        return dict(self._accepted_manual_config)


class ThresholdConfigWidget(QWidget):
    """
    可复用的阈值曲线配置组件

    Attributes:
        config_changed: 配置变更信号
    """

    MANUAL_SEGMENT_KEYS = ("start_x", "start_y", "end_x", "end_y")
    MANUAL_SEGMENT_ROW_LABELS = ("起始X", "起始Y", "截止X", "截止Y")

    config_changed = pyqtSignal()

    def __init__(
        self,
        parent=None,
        load_config: dict = None,
        csv_validator=None,
        model_type: str = None,
        allow_manual_limits: bool = False,
        allow_constant_limits: bool = False,
        constant_limit_unit: str = "dB",
        limit_value_semantics_provider=None,
        allow_csv_limit_offsets: bool = False,
    ):
        """
        初始化阈值配置组件

        Args:
            parent: 父组件
            load_config: 已保存的配置字典
            csv_validator: CSV 文件验证函数，接收文件路径，返回验证结果或 None
            model_type: 模型类型,用于阈值曲线的展示
        """
        super().__init__(parent)
        self.load_config = load_config or {}
        self.csv_validator = csv_validator
        loaded_limit_data = self.load_config.get("limit_data", None)
        self.model_type = model_type
        self.allow_manual_limits = bool(allow_manual_limits)
        self.allow_constant_limits = bool(
            allow_manual_limits and allow_constant_limits
        )
        self.allow_csv_limit_offsets = bool(allow_csv_limit_offsets)
        self.constant_limit_unit = str(constant_limit_unit or "").strip()
        self.limit_value_semantics_provider = limit_value_semantics_provider
        self._curve_color_widget = None

        self.csv_source_limit_data = None
        self._csv_limit_offset_enabled = False
        self._csv_upper_offset = 0.0
        self._csv_lower_offset = 0.0
        if self.allow_csv_limit_offsets:
            self.csv_source_limit_data = _copy_limit_data(
                self.load_config.get("csv_source_limit_data", loaded_limit_data)
            )
            self._csv_limit_offset_enabled = bool(
                self.load_config.get("csv_limit_offset_enabled", False)
            )
            self._csv_upper_offset = float(
                self.load_config.get("csv_upper_offset", 0.0) or 0.0
            )
            self._csv_lower_offset = float(
                self.load_config.get("csv_lower_offset", 0.0) or 0.0
            )
            self.limit_data = apply_csv_limit_offsets(
                self.csv_source_limit_data,
                self._csv_limit_offset_enabled,
                self._csv_upper_offset,
                self._csv_lower_offset,
            )
        else:
            self.limit_data = loaded_limit_data

        self._init_ui()

    def _init_ui(self):
        """初始化 UI 组件"""
        self
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        # 创建阈值复选框
        self.limit_checkbox = CheckBox(tr('阈值'), self)
        self.limit_checkbox.setChecked(self.load_config.get("limit_checked", False))
        self.limit_checkbox.stateChanged.connect(self._on_limit_checkbox_changed)

        # 创建阈值选项组
        self.limit_group_box = GroupBox(tr('选择阈值'), self)
        self.limit_group_box.setMinimumWidth(400)
        self.limit_group_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)

        # 配置数据展示
        self.limit_graph = PlotWidget()
        _configure_limit_graph_style(self.limit_graph)
        self.set_graph_label_until(self.model_type)
        self.draw_limit_curve(self.limit_data)
        self.limit_graph.setMinimumSize(180, 180)

        # 文件选择
        self._create_config_dir()

        self.csv_limit_offset_widget = None
        self.csv_limit_offset_fields_widget = None
        self.csv_limit_offset_fields_layout = None
        self.csv_limit_offset_check = None
        self.csv_upper_offset_spin = None
        self.csv_lower_offset_spin = None
        if self.allow_csv_limit_offsets:
            self._create_csv_limit_offset_controls()

        self.manual_widget = None
        self._pending_manual_seed_data = None
        if self.allow_manual_limits:
            self._create_manual_limit_controls()
            if self.limit_data and not manual_config_has_complete_segments(self.load_config):
                self._pending_manual_seed_data = self.limit_data
            self._seed_manual_from_pending_limit_data_if_needed()

        # 组合布局
        group_layout = QVBoxLayout()
        group_layout.setSizeConstraint(QLayout.SetMinimumSize)
        if self.allow_manual_limits:
            mode_layout = QHBoxLayout()
            mode_layout.addWidget(self.csv_mode_radio)
            mode_layout.addWidget(self.manual_mode_radio)
            mode_layout.addStretch()
            group_layout.addLayout(mode_layout)
        group_layout.addWidget(self.config_dir_box)
        if self.csv_limit_offset_widget is not None:
            group_layout.addWidget(self.csv_limit_offset_widget)
        if self.manual_widget is not None:
            group_layout.addWidget(self.manual_widget)
        group_layout.addSpacing(10)
        group_layout.addWidget(self.limit_graph)
        self.limit_group_box.setLayout(group_layout)

        main_layout = QVBoxLayout()
        main_layout.addWidget(self.limit_checkbox)
        main_layout.addWidget(self.limit_group_box)
        main_layout.setSpacing(10)
        main_layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(main_layout)
        self._sync_limit_mode_controls()

    def _create_config_dir(self) -> None:
        """创建配置文件选择布局"""
        self.config_dir_box = LineEdit()
        self.config_dir_box.setReadOnly(True)
        self.config_dir_box.textChanged.connect(self.config_changed.emit)

        icon_path = DEFAULT_DIR + "ui/ui_pic/folder/folder-s.png"
        config_dir_icon = QIcon(icon_path)
        config_dir_action = self.config_dir_box.addAction(config_dir_icon, LineEdit.TrailingPosition)
        config_dir_action.setToolTip(tr('选择配置文件'))
        config_dir_action.triggered.connect(self._on_config_dir_btn_clicked)

        if self.load_config.get("limit_data", None):
            self.config_dir_box.setText(tr('已加载'))

    def _create_csv_limit_offset_controls(self) -> None:
        self.csv_limit_offset_widget = QWidget(self.limit_group_box)
        layout = QVBoxLayout(self.csv_limit_offset_widget)
        layout.setContentsMargins(0, 4, 0, 0)

        self.csv_limit_offset_check = CheckBox(
            tr('启用整体偏移'),
            self.csv_limit_offset_widget,
        )
        self.csv_limit_offset_check.setChecked(self._csv_limit_offset_enabled)
        layout.addWidget(self.csv_limit_offset_check)

        self.csv_limit_offset_fields_widget = QWidget(
            self.csv_limit_offset_widget
        )
        self.csv_limit_offset_fields_layout = QHBoxLayout(
            self.csv_limit_offset_fields_widget
        )
        self.csv_limit_offset_fields_layout.setContentsMargins(18, 0, 0, 0)

        self.csv_upper_offset_spin = self._create_csv_limit_offset_spinbox(
            self._csv_upper_offset,
            self.csv_limit_offset_fields_widget,
        )
        self.csv_upper_offset_label = Label(
            tr('上限：'),
            self.csv_limit_offset_fields_widget,
        )
        self.csv_limit_offset_fields_layout.addWidget(
            self.csv_upper_offset_label
        )
        self.csv_limit_offset_fields_layout.addWidget(
            self.csv_upper_offset_spin
        )
        self.csv_limit_offset_fields_layout.addSpacing(12)

        self.csv_lower_offset_spin = self._create_csv_limit_offset_spinbox(
            self._csv_lower_offset,
            self.csv_limit_offset_fields_widget,
        )
        self.csv_lower_offset_label = Label(
            tr('下限：'),
            self.csv_limit_offset_fields_widget,
        )
        self.csv_limit_offset_fields_layout.addWidget(
            self.csv_lower_offset_label
        )
        self.csv_limit_offset_fields_layout.addWidget(
            self.csv_lower_offset_spin
        )
        self.csv_limit_offset_fields_layout.addStretch()
        layout.addWidget(self.csv_limit_offset_fields_widget)

        self.csv_limit_offset_check.stateChanged.connect(
            self._on_csv_limit_offset_enabled_changed
        )
        self.csv_upper_offset_spin.valueChanged.connect(
            self._on_csv_limit_offset_value_changed
        )
        self.csv_lower_offset_spin.valueChanged.connect(
            self._on_csv_limit_offset_value_changed
        )
        # QDoubleSpinBox normalizes loaded values to its precision and range.
        # Rebuild the effective curve from those same displayed values.
        self._refresh_effective_csv_limit_data()
        self._refresh_current_limit_preview()
        self._sync_csv_limit_offset_controls()

    def _create_csv_limit_offset_spinbox(self, value, parent) -> DoubleSpinBox:
        spinbox = _OffsetDoubleSpinBox(parent)
        spinbox.setRange(-10000.0, 10000.0)
        spinbox.setDecimals(1)
        spinbox.setSingleStep(0.1)
        spinbox.setSuffix(self._limit_unit_suffix())
        spinbox.setMinimumWidth(120)
        spinbox.setMaximumWidth(145)
        spinbox.setValue(float(value))
        return spinbox

    def _limit_unit_suffix(self) -> str:
        return f" {self.constant_limit_unit}" if self.constant_limit_unit else ""

    def _create_manual_limit_controls(self) -> None:
        limit_mode = str(self.load_config.get("limit_mode", "csv") or "csv").lower()
        self.csv_mode_radio = RadioButton(tr('CSV阈值曲线'))
        self.manual_mode_radio = RadioButton(tr('手动设置'))
        if limit_mode == "manual":
            self.manual_mode_radio.setChecked(True)
        else:
            self.csv_mode_radio.setChecked(True)
        self.csv_mode_radio.toggled.connect(self._on_limit_mode_changed)
        self.manual_mode_radio.toggled.connect(self._on_limit_mode_changed)

        self._manual_state_editor = _ManualLimitEditorWidget(self)
        self._manual_state_editor.hide()
        self._manual_state_editor.load_manual_config(self.load_config)

        self.manual_widget = QWidget(self)
        self.manual_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        manual_layout = QVBoxLayout(self.manual_widget)
        manual_layout.setContentsMargins(0, 0, 0, 0)

        self.manual_input_label = None
        self.manual_input_combo = None
        self.constant_widget = None
        self.manual_edit_button = PushButton(tr('编辑上下限'), self.manual_widget)
        self.manual_edit_button.clicked.connect(self._on_manual_edit_clicked)
        if self.allow_constant_limits:
            input_mode = str(
                self.load_config.get("manual_input_mode", "segments")
                or "segments"
            ).lower()
            self.manual_input_label = Label(tr('手动方式：'), self.manual_widget)
            self.manual_input_combo = ComboBox(self.manual_widget)
            self.manual_input_combo.addItem(tr('编辑曲线'), "segments")
            self.manual_input_combo.addItem(tr('固定值'), "constant")
            input_mode_index = self.manual_input_combo.findData(input_mode)
            if input_mode_index < 0:
                input_mode_index = self.manual_input_combo.findData("segments")
            self.manual_input_combo.setCurrentIndex(input_mode_index)
            self.manual_input_combo.setMinimumWidth(140)
            self.manual_input_combo.currentIndexChanged.connect(
                self._on_manual_input_mode_changed
            )

            input_mode_layout = QHBoxLayout()
            input_mode_layout.addWidget(self.manual_input_label)
            input_mode_layout.addWidget(self.manual_input_combo)
            input_mode_layout.addWidget(self.manual_edit_button)
            input_mode_layout.addStretch()
            manual_layout.addLayout(input_mode_layout)

            self.constant_widget = self._create_constant_limit_widget()
            manual_layout.addWidget(self.constant_widget)
        else:
            edit_layout = QHBoxLayout()
            edit_layout.addWidget(self.manual_edit_button)
            edit_layout.addStretch()
            manual_layout.addLayout(edit_layout)

    def _create_constant_limit_widget(self) -> QWidget:
        widget = QWidget(self.manual_widget)
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(0, 0, 0, 0)

        self.constant_upper_check = CheckBox(tr('上限'), widget)
        self.constant_upper_check.setChecked(
            bool(self.load_config.get("constant_upper_enabled", True))
        )
        self.constant_upper_spin = self._create_constant_limit_spinbox(
            self.load_config.get("constant_upper_value", 100.0),
            widget,
        )
        upper_layout = QHBoxLayout()
        upper_layout.addWidget(self.constant_upper_check)
        upper_layout.addWidget(Label(tr('固定值：'), widget))
        upper_layout.addWidget(self.constant_upper_spin)
        upper_layout.addStretch()
        layout.addLayout(upper_layout)

        self.constant_lower_check = CheckBox(tr('下限'), widget)
        self.constant_lower_check.setChecked(
            bool(self.load_config.get("constant_lower_enabled", False))
        )
        self.constant_lower_spin = self._create_constant_limit_spinbox(
            self.load_config.get("constant_lower_value", 0.0),
            widget,
        )
        lower_layout = QHBoxLayout()
        lower_layout.addWidget(self.constant_lower_check)
        lower_layout.addWidget(Label(tr('固定值：'), widget))
        lower_layout.addWidget(self.constant_lower_spin)
        lower_layout.addStretch()
        layout.addLayout(lower_layout)

        self.constant_upper_check.stateChanged.connect(
            self._on_constant_limit_changed
        )
        self.constant_lower_check.stateChanged.connect(
            self._on_constant_limit_changed
        )
        self.constant_upper_spin.valueChanged.connect(
            self._on_constant_limit_changed
        )
        self.constant_lower_spin.valueChanged.connect(
            self._on_constant_limit_changed
        )
        self._sync_constant_limit_controls()
        return widget

    def _create_constant_limit_spinbox(self, value, parent) -> DoubleSpinBox:
        spinbox = DoubleSpinBox(parent)
        spinbox.setRange(-10000.0, 10000.0)
        spinbox.setDecimals(3)
        spinbox.setSuffix(
            f" {self.constant_limit_unit}"
            if self.constant_limit_unit
            else ""
        )
        spinbox.setMinimumWidth(160)
        spinbox.setValue(float(value))
        return spinbox

    def set_constant_limit_unit(self, unit: str) -> None:
        self.constant_limit_unit = str(unit or "").strip()
        suffix = self._limit_unit_suffix()
        if getattr(self, "constant_upper_spin", None) is not None:
            self.constant_upper_spin.setSuffix(suffix)
            self.constant_lower_spin.setSuffix(suffix)
        if self.csv_upper_offset_spin is not None:
            self.csv_upper_offset_spin.setSuffix(suffix)
            self.csv_lower_offset_spin.setSuffix(suffix)
        if "LOUD" in str(self.model_type or ""):
            self.model_type = f"LOUD_{(self.constant_limit_unit or 'sone').upper()}"
            self.limit_graph.setLabel(
                "left",
                f"Loudness ({self.constant_limit_unit or 'sone'})",
            )

    def _on_manual_input_mode_changed(self, _index=None) -> None:
        self._sync_limit_mode_controls()
        self.config_changed.emit()

    def _on_constant_limit_changed(self, *args) -> None:
        self._sync_constant_limit_controls()
        self._refresh_current_limit_preview()
        self.config_changed.emit()

    def _sync_constant_limit_controls(self) -> None:
        self.constant_upper_spin.setEnabled(
            self.constant_upper_check.isChecked()
        )
        self.constant_lower_spin.setEnabled(
            self.constant_lower_check.isChecked()
        )

    def _on_csv_limit_offset_enabled_changed(self, _state) -> None:
        self._refresh_effective_csv_limit_data()
        self._sync_csv_limit_offset_controls()
        self._refresh_current_limit_preview()
        self._auto_range_csv_limit_y()
        self._refresh_parent_scroll_layout()
        self.config_changed.emit()

    def _on_csv_limit_offset_value_changed(self, _value) -> None:
        self._refresh_effective_csv_limit_data()
        self._refresh_current_limit_preview()
        self._auto_range_csv_limit_y()
        self.config_changed.emit()

    def _auto_range_csv_limit_y(self) -> None:
        view_box = self.limit_graph.getViewBox()
        view_box.enableAutoRange(axis=ViewBox.YAxis, enable=True)
        view_box.updateAutoRange()

    def _refresh_effective_csv_limit_data(self) -> None:
        if not self.allow_csv_limit_offsets:
            return
        self.limit_data = apply_csv_limit_offsets(
            self.csv_source_limit_data,
            self.csv_limit_offset_check.isChecked(),
            self.csv_upper_offset_spin.value(),
            self.csv_lower_offset_spin.value(),
        )
        if getattr(self, "_pending_manual_seed_data", None) is not None:
            self._pending_manual_seed_data = _copy_limit_data(self.limit_data)

    def _csv_limit_side_available(self, side_index: int) -> bool:
        if not self.csv_source_limit_data:
            return False
        values = self.csv_source_limit_data[side_index]
        return values is not None and any(not np.isnan(value) for value in values)

    def _sync_csv_limit_offset_controls(self) -> None:
        if self.csv_limit_offset_widget is None:
            return
        csv_mode = (
            self.limit_checkbox.isChecked()
            and self.current_limit_mode() == "csv"
        )
        upper_available = self._csv_limit_side_available(1)
        lower_available = self._csv_limit_side_available(2)
        source_available = upper_available or lower_available
        offset_enabled = csv_mode and self.csv_limit_offset_check.isChecked()

        self.csv_limit_offset_widget.setVisible(csv_mode and source_available)
        self.csv_limit_offset_fields_widget.setVisible(
            offset_enabled and source_available
        )
        self.csv_limit_offset_check.setEnabled(source_available)
        self.csv_upper_offset_spin.setEnabled(offset_enabled and upper_available)
        self.csv_lower_offset_spin.setEnabled(offset_enabled and lower_available)

        upper_tip = (
            tr('应用到 CSV 中已有的上限值。')
            if upper_available
            else tr('当前 CSV 未提供上限，此偏移不生效。')
        )
        lower_tip = (
            tr('应用到 CSV 中已有的下限值。')
            if lower_available
            else tr('当前 CSV 未提供下限，此偏移不生效。')
        )
        self.csv_upper_offset_label.setToolTip(upper_tip)
        self.csv_upper_offset_spin.setToolTip(upper_tip)
        self.csv_lower_offset_label.setToolTip(lower_tip)
        self.csv_lower_offset_spin.setToolTip(lower_tip)

    def _on_limit_checkbox_changed(self, state):
        """阈值复选框状态变更处理"""
        self.config_changed.emit()
        self._sync_limit_mode_controls()

    def _on_limit_mode_changed(self, checked=True):
        if checked is False:
            return
        self._seed_manual_from_pending_limit_data_if_needed()
        self._sync_limit_mode_controls()
        self.config_changed.emit()

    def _accepted_manual_config(self) -> dict:
        return self._manual_state_editor.editable_manual_config()

    def _create_manual_limit_dialog(self) -> _ManualLimitEditorDialog:
        return _ManualLimitEditorDialog(
            self,
            self._accepted_manual_config(),
            self.model_type,
            self.current_limit_value_semantics(),
        )

    def current_limit_value_semantics(self) -> str:
        if self.limit_value_semantics_provider is None:
            return LIMIT_VALUE_SEMANTICS_BOUNDS
        return self.limit_value_semantics_provider()

    def _on_manual_edit_clicked(self) -> None:
        dialog = self._create_manual_limit_dialog()
        if dialog.exec_() != QDialog.Accepted:
            return
        self._manual_state_editor.load_manual_config(dialog.manual_config())
        self._pending_manual_seed_data = None
        self.config_changed.emit()
        self._sync_limit_mode_controls()

    def current_limit_mode(self) -> str:
        if self.allow_manual_limits and hasattr(self, "manual_mode_radio") and self.manual_mode_radio.isChecked():
            return "manual"
        return "csv"

    def current_manual_input_mode(self) -> str:
        if self.allow_constant_limits and self.manual_input_combo is not None:
            input_mode = str(
                self.manual_input_combo.currentData() or "segments"
            ).lower()
            if input_mode in {"constant", "segments"}:
                return input_mode
        return "segments"

    def _sync_limit_mode_controls(self) -> None:
        enabled = self.limit_checkbox.isChecked()
        self.limit_group_box.setEnabled(True)
        self.config_dir_box.setEnabled(True)
        self.limit_group_box.setVisible(enabled)
        self.limit_graph.setVisible(enabled)
        if not self.allow_manual_limits:
            self.config_dir_box.setVisible(enabled)
            self._sync_csv_limit_offset_controls()
            self._refresh_parent_scroll_layout()
            return

        manual = enabled and self.current_limit_mode() == "manual"
        csv = enabled and not manual
        self.csv_mode_radio.setVisible(enabled)
        self.manual_mode_radio.setVisible(enabled)
        self.config_dir_box.setVisible(csv)
        if self.manual_widget is not None:
            self.manual_widget.setEnabled(True)
            self.manual_widget.setVisible(manual)
        if self.allow_constant_limits:
            constant = manual and self.current_manual_input_mode() == "constant"
            self.constant_widget.setVisible(constant)
            self.manual_edit_button.setVisible(manual and not constant)
        else:
            self.manual_edit_button.setVisible(manual)
        self._sync_csv_limit_offset_controls()
        self._refresh_current_limit_preview()
        self._refresh_parent_scroll_layout()

    def _refresh_parent_scroll_layout(self) -> None:
        self.updateGeometry()
        parent = self.parentWidget()
        while parent is not None:
            parent.updateGeometry()
            refresh = getattr(parent, "_refresh_section_container_minimum_height", None)
            if callable(refresh):
                refresh()
                return
            parent = parent.parentWidget()

    def _manual_limit_preview_data(self):
        return self._manual_state_editor.manual_limit_preview_data()

    def _constant_limit_config(self) -> dict:
        return {
            "constant_upper_enabled": self.constant_upper_check.isChecked(),
            "constant_lower_enabled": self.constant_lower_check.isChecked(),
            "constant_upper_value": self.constant_upper_spin.value(),
            "constant_lower_value": self.constant_lower_spin.value(),
        }

    def _constant_limit_preview_data(self):
        config = self._constant_limit_config()
        x_values = [0.0, 1.0]
        upper_values = (
            [config["constant_upper_value"]] * 2
            if config["constant_upper_enabled"]
            else [np.nan, np.nan]
        )
        lower_values = (
            [config["constant_lower_value"]] * 2
            if config["constant_lower_enabled"]
            else [np.nan, np.nan]
        )
        return x_values, upper_values, lower_values

    def _on_config_dir_btn_clicked(self):
        """配置文件选择按钮点击处理"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, tr('选择配置文件路径'), DEFAULT_DIR + "ui/ui_config", filter=tr('CSV 文件 (*.csv)')
        )
        if file_path:
            # 如果提供了验证函数，则进行验证
            if self.csv_validator is not None:
                result = self.csv_validator(file_path)
            else:
                result = ThresholdConfigWidget.load_excel_limit(
                    file_path,
                    value_semantics=self.current_limit_value_semantics(),
                )
            if result:
                if self.allow_csv_limit_offsets:
                    self.csv_source_limit_data = _copy_limit_data(result)
                    self.csv_limit_offset_check.setChecked(False)
                    self._refresh_effective_csv_limit_data()
                    self._sync_csv_limit_offset_controls()
                    self._refresh_parent_scroll_layout()
                else:
                    self.limit_data = result
                self._pending_manual_seed_data = result if self.allow_manual_limits else None
                self._refresh_current_limit_preview()
                self.config_dir_box.setText(tr('已加载'))

    def _seed_manual_from_pending_limit_data_if_needed(self) -> None:
        if not self.allow_manual_limits or self.current_limit_mode() != "manual":
            return
        if not self._pending_manual_seed_data:
            return
        try:
            manual_config = manual_config_from_limit_data(
                self._pending_manual_seed_data,
                value_semantics=self.current_limit_value_semantics(),
            )
        except ThresholdCsvManualError as exc:
            MessageBox.warning(self, tr('提示'), tr('CSV阈值无法自动转换为手动分段：{value0}').format(value0=exc))
            return
        self._manual_state_editor.load_manual_config(manual_config)
        if self.allow_constant_limits:
            segments_index = self.manual_input_combo.findData("segments")
            self.manual_input_combo.setCurrentIndex(segments_index)
        self._pending_manual_seed_data = None

    def set_graph_label_until(self, model_type: str):
        """
        设置阈值曲线图的标签

        Args:
            model_type: 模型类型
        """
        self.model_type = model_type
        _set_graph_label_until(self.limit_graph, model_type)

    def _refresh_current_limit_preview(self) -> None:
        if self.allow_manual_limits and self.current_limit_mode() == "manual":
            if (
                self.allow_constant_limits
                and self.current_manual_input_mode() == "constant"
            ):
                self.draw_limit_curve(self._constant_limit_preview_data())
            else:
                self.draw_limit_curve(self._manual_limit_preview_data())
            return
        self.draw_limit_curve(self.limit_data)

    def draw_limit_curve(self, result_data: tuple):
        """
        绘制阈值曲线

        Args:
            result_data: 包含横坐标、上限和下限数据的元组
        """
        _draw_limit_curve(self.limit_graph, result_data, self._curve_colors())

    def bind_curve_color_widget(self, color_widget):
        """Bind shared curve colors to this threshold preview and config output."""
        self._curve_color_widget = color_widget
        color_widget.colors_changed.connect(self._on_curve_colors_changed)
        self._refresh_current_limit_preview()

    def _on_curve_colors_changed(self, colors):
        self._refresh_current_limit_preview()

    def _curve_colors(self):
        if self._curve_color_widget is not None:
            return self._curve_color_widget.colors()
        return resolve_curve_colors(self.load_config)

    def get_config(self) -> dict:
        """
        获取阈值配置

        Returns:
            dict: 包含阈值配置的字典
        """
        config = {
            "limit_checked": self.limit_checkbox.isChecked(),
            "limit_data": self.limit_data,
        }
        if self.allow_csv_limit_offsets:
            config.update(
                {
                    "csv_source_limit_data": _copy_limit_data(
                        self.csv_source_limit_data
                    ),
                    "csv_limit_offset_enabled": (
                        self.csv_limit_offset_check.isChecked()
                    ),
                    "csv_upper_offset": self.csv_upper_offset_spin.value(),
                    "csv_lower_offset": self.csv_lower_offset_spin.value(),
                }
            )
        config.update(self._manual_limit_config())
        if self._curve_color_widget is not None:
            config.update(self._curve_color_widget.get_config())
        return config

    def _manual_limit_config(self) -> dict:
        if not self.allow_manual_limits:
            return {}
        config = {
            "limit_mode": self.current_limit_mode(),
            **self._manual_state_editor.manual_config(),
        }
        if self.allow_constant_limits:
            config.update(
                {
                    "manual_input_mode": self.current_manual_input_mode(),
                    **self._constant_limit_config(),
                }
            )
        return config

    def _manual_limit_config_for_validation(self) -> dict:
        return self._manual_state_editor.manual_config_for_validation()

    def validate(self) -> bool:
        """
        验证配置是否有效

        Returns:
            bool: 配置是否有效
        """
        if self.limit_checkbox.isChecked():
            if self.allow_manual_limits and self.current_limit_mode() == "manual":
                try:
                    if (
                        self.allow_constant_limits
                        and self.current_manual_input_mode() == "constant"
                    ):
                        validate_constant_limit_config(
                            self._constant_limit_config()
                        )
                    else:
                        validate_manual_limit_config(
                            self._manual_limit_config_for_validation(),
                            value_semantics=self.current_limit_value_semantics(),
                        )
                except (_ManualTableValidationError, ManualLimitValidationError) as exc:
                    MessageBox.warning(self, tr('提示'), str(exc))
                    return False
            elif not self.limit_data:
                MessageBox.warning(self, tr('提示'), tr('请先选择 CSV 配置文件！'))
                return False
            else:
                try:
                    validate_limit_data_values(
                        self.limit_data,
                        value_semantics=self.current_limit_value_semantics(),
                    )
                    if (
                        self.allow_csv_limit_offsets
                        and self.csv_limit_offset_check.isChecked()
                    ):
                        validate_duplicate_x_limit_order(
                            self.limit_data,
                            value_semantics=(
                                self.current_limit_value_semantics()
                            ),
                        )
                except ThresholdCsvManualError as exc:
                    MessageBox.warning(self, tr('提示'), str(exc))
                    return False
        return True

    def set_csv_validator(self, validator):
        """
        设置 CSV 文件验证函数

        Args:
            validator: 验证函数，接收文件路径，返回验证结果或 None
        """
        self.csv_validator = validator

    @staticmethod
    def load_excel_limit(
        excel_path,
        *,
        value_semantics: str = LIMIT_VALUE_SEMANTICS_BOUNDS,
    ):
        if not excel_path:
            MessageBox.warning(None, tr('提示'), tr('未选择配置文件，请选择一个配置文件！'))
            return None
        ext = os.path.splitext(excel_path)[1].lower()
        if ext == ".csv":
            try:
                return load_threshold_csv(
                    excel_path,
                    value_semantics=value_semantics,
                )
            except ThresholdCsvManualError as exc:
                MessageBox.warning(None, tr('提示'), str(exc))
                return None
        else:
            MessageBox.warning(None, tr('提示'), tr('不支持对这种Excel格式的分析:\n{value0}').format(value0=excel_path))
            return None
