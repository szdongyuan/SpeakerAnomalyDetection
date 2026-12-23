"""Read-only view of saved CSV curves, summaries and historical images."""

from ui.i18n import tr
from ui.i18n.saved_analysis import saved_condition, saved_item_name, saved_message, saved_segment
from ui.appearance.typography import stylesheet
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer, QUrl
from PyQt5.QtGui import QColor, QDesktopServices, QPainter, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView, QComboBox, QFrame, QGraphicsScene, QGraphicsView, QHBoxLayout, QHeaderView, QLabel,
    QMessageBox, QPushButton, QScrollArea, QSizePolicy, QStackedWidget, QStyle, QVBoxLayout,
    QStyledItemDelegate, QTableWidget, QTableWidgetItem, QWidget,
)

from base.ai.result_summary import AI_HEADER, archived_score_and_condition
from base.audio_analysis_result_source import item_channels
from base.analysis_display_format import format_analysis_measurement
from base.saved_analysis_models import SAVED_SOUND_QUALITY_ANALYSES as SOUND_QUALITY_ANALYSES
from ui.audio_analysis_result_loader import AudioAnalysisResultLoader
from ui.config_dialog_base import ConfigDialogBase
from ui.dialog_enter_policy import install_dialog_enter_policy
from ui.saved_analysis_plot_view import SavedAnalysisPlotView


class AnalysisImageView(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHint(QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(self.AnchorUnderMouse)
        self.setDragMode(self.ScrollHandDrag)
        self.setBackgroundBrush(Qt.white)
        self.fitting = True

    def set_image(self, image):
        self.scene().clear()
        item = self.scene().addPixmap(QPixmap.fromImage(image))
        self.scene().setSceneRect(item.boundingRect())
        self.fit_image()

    def clear_image(self):
        self.scene().clear()

    def fit_image(self):
        self.fitting = True
        if self.scene().items():
            self.fitInView(self.sceneRect(), Qt.KeepAspectRatio)

    def original_size(self):
        self.fitting = False
        self.resetTransform()

    def wheelEvent(self, event):
        if not self.scene().items():
            return
        self.fitting = False
        current = self.transform().m11()
        target = min(8.0, max(0.1, current * (1.2 if event.angleDelta().y() > 0 else 1 / 1.2)))
        self.scale(target / current, target / current)
        event.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.fitting:
            self.fit_image()


class SegmentSummaryDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        # Draw this read-only summary explicitly so the shared table theme cannot
        # override the saved judgement colours or the subtle heading background.
        painter.save()
        background = index.data(Qt.BackgroundRole)
        if background is not None:
            painter.fillRect(option.rect, background)
        foreground = index.data(Qt.ForegroundRole)
        painter.setPen(foreground.color() if foreground is not None else QColor("#26364a"))
        painter.setFont(option.font)
        rect = option.rect.adjusted(10, 0, -10, 0)
        text = option.fontMetrics.elidedText(index.data(), Qt.ElideRight, rect.width())
        painter.drawText(rect, index.data(Qt.TextAlignmentRole), text)
        painter.setPen(QColor("#d5dfe9"))
        if index.row() < index.model().rowCount() - 1:
            painter.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())
        if index.column() < index.model().columnCount() - 1:
            painter.drawLine(option.rect.topRight(), option.rect.bottomRight())
        painter.restore()


class SegmentSummaryTable(QTableWidget):
    """Compact scalar or segment summary; extra segments scroll horizontally."""

    def __init__(self, parent=None):
        super().__init__(3, 0, parent)
        self.setObjectName("segmentSummaryTable")
        self.setFrameShape(QFrame.NoFrame)
        self.horizontalHeader().hide()
        self.verticalHeader().hide()
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.horizontalHeader().setMinimumSectionSize(0)
        self.verticalHeader().setMinimumSectionSize(0)
        self.verticalHeader().setDefaultSectionSize(26)
        self.setShowGrid(False)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.NoSelection)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setItemDelegate(SegmentSummaryDelegate(self))
        self.setStyleSheet(stylesheet("""
            QTableWidget#segmentSummaryTable {
                background: transparent; border: none; color: #26364a;
                font-family: "Microsoft YaHei"; font-size: 14px;
            }
        """))
        self._column_minimums = []
        self._horizontal_summary = False

    def set_summary(self, rows, *, horizontal=False):
        self.clearContents()
        self._horizontal_summary = horizontal
        self.setRowCount(len(rows))
        self.setColumnCount(len(rows[0]))
        metrics = self.fontMetrics()
        if horizontal:
            self._column_minimums = [max(92, max(metrics.horizontalAdvance(text) for text in column) + 24)
                                     for column in zip(*rows)]
        else:
            label_width = max(metrics.horizontalAdvance(row[0]) for row in rows) + 24
            value_width = max(92, max(metrics.horizontalAdvance(text)
                                     for row in rows for text in row[1:]) + 24)
            self._column_minimums = [label_width] + [value_width] * (self.columnCount() - 1)
        for row, texts in enumerate(rows):
            for column, text in enumerate(texts):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                item.setTextAlignment((Qt.AlignLeft if column == 0 and not horizontal else Qt.AlignHCenter) | Qt.AlignVCenter)
                if row == 0:
                    item.setBackground(QColor("#e8eff8"))
                if row == len(rows) - 1 and (horizontal or column > 0) and text in ("OK", "NG"):
                    item.setForeground(QColor("#27804b" if text == "OK" else "#bc3535"))
                self.setItem(row, column, item)
        self.horizontalScrollBar().setValue(0)
        self._fit_columns()

    def _fit_columns(self):
        if not self._column_minimums:
            return
        first_stretched = 0 if self._horizontal_summary else 1
        extra = max(0, self.viewport().width() - sum(self._column_minimums))
        width, remainder = divmod(extra, self.columnCount() - first_stretched)
        for column, minimum in enumerate(self._column_minimums):
            stretch = width + (column - first_stretched < remainder) if column >= first_stretched else 0
            self.setColumnWidth(column, minimum + stretch)
        overflow = self.viewport().width() < sum(self._column_minimums)
        height = sum(self.rowHeight(row) for row in range(self.rowCount()))
        if overflow:
            height += self.style().pixelMetric(QStyle.PM_ScrollBarExtent)
        self.setFixedHeight(min(150, height))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_columns()


class ArchiveAudioAnalysisDialog(ConfigDialogBase):
    _MAX_SCALAR_HEIGHT = 100

    def __init__(self, wav_path, parent=None, *, waveform_colors=None):
        super().__init__(parent)
        self.wav_path = str(wav_path)
        self.results = None
        self._loaded_data = {}
        self.scalars = ()
        self.scalar_issues = ()
        self.channel_issues = ()
        self.images = ()
        self.image_index = 0
        self._request_id = 0
        self._closing = False
        self._preferred_channel = None
        self._selection = None
        self._plot_style = None
        self._style_context = None
        self._selection_error = ""
        self.loader = AudioAnalysisResultLoader()
        self.loader.completed.connect(self._loaded)
        self.destroyed.connect(self.loader.cancel)
        self.destroyed.connect(self._loaded_data.clear)
        self.setWindowTitle(tr("分析结果"))
        self.setWindowModality(Qt.WindowModal)
        self.resize(960, 680)
        screen = self.screen().availableGeometry()
        self.resize(min(self.width(), screen.width() - 40), min(self.height(), screen.height() - 60))
        self._build_ui(waveform_colors)
        install_dialog_enter_policy(self, None)
        QTimer.singleShot(0, self._discover)

    def _build_ui(self, waveform_colors):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        self.file_label = QLabel()
        self.file_label.setTextFormat(Qt.PlainText)
        self.file_label.setToolTip(self.wav_path)
        self.file_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        layout.addWidget(self.file_label)
        layout.addSpacing(18)
        selectors = QHBoxLayout()
        self.item_combo = QComboBox()
        self.channel_combo = QComboBox()
        for title, combo in ((tr('分析项'), self.item_combo), (tr('通道'), self.channel_combo)):
            selectors.addWidget(QLabel(title))
            selectors.addWidget(combo, 1)
            combo.setEnabled(False)
            combo.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        layout.addLayout(selectors)
        sources = QHBoxLayout()
        self.source_combo = QComboBox()
        self.source_combo.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Preferred)
        self.source_combo.setMinimumContentsLength(8)
        self.source_label = QLabel()
        self.source_label.setTextFormat(Qt.PlainText)
        self.source_label.setWordWrap(True)
        self.source_label.hide()
        sources.addWidget(self.source_label, 1)
        sources.addWidget(self.source_combo)
        self.source_combo.hide()
        layout.addLayout(sources)
        self.stack = QStackedWidget()
        self.status_label = QLabel(tr('正在加载…'))
        self.status_label.setTextFormat(Qt.PlainText)
        self.status_label.setAlignment(Qt.AlignCenter)
        self.status_label.setWordWrap(True)
        self.image_view = AnalysisImageView()
        self.stack.addWidget(self.status_label)
        self.stack.addWidget(self.image_view)
        self.plot_view = SavedAnalysisPlotView(waveform_colors=waveform_colors)
        self.stack.addWidget(self.plot_view)
        self.ai_page = QWidget()
        ai_layout = QVBoxLayout(self.ai_page)
        ai_layout.setContentsMargins(0, 0, 0, 0)
        self.ai_table = SegmentSummaryTable()
        ai_layout.addWidget(self.ai_table)
        self.ai_error = QLabel()
        self.ai_error.setTextFormat(Qt.PlainText)
        self.ai_error.setWordWrap(True)
        ai_layout.addWidget(self.ai_error)
        ai_layout.addStretch()
        self.stack.addWidget(self.ai_page)
        layout.addWidget(self.stack, 1)
        self.scalar_label = QLabel()
        self.scalar_label.setContentsMargins(6, 4, 6, 4)
        self.scalar_label.setTextFormat(Qt.PlainText)
        self.scalar_label.setWordWrap(True)
        self.scalar_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.scalar_area = QScrollArea()
        self.scalar_area.setWidgetResizable(True)
        self.scalar_area.setWidget(self.scalar_label)
        self.scalar_area.setFrameShape(QFrame.NoFrame)
        self.scalar_area.setStyleSheet(stylesheet("QScrollArea { background: transparent; border: none; }"))
        self.scalar_area.viewport().setAutoFillBackground(False)
        self.scalar_label.setAutoFillBackground(False)
        self.scalar_area.setMaximumHeight(self._MAX_SCALAR_HEIGHT)
        self.scalar_area.hide()
        layout.addWidget(self.scalar_area)
        self.scalar_table = SegmentSummaryTable()
        self.scalar_table.hide()
        layout.addWidget(self.scalar_table)
        self.issue_label = QLabel()
        self.issue_label.setTextFormat(Qt.PlainText)
        self.issue_label.setWordWrap(True)
        self.issue_label.hide()
        layout.addWidget(self.issue_label)
        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        # Add to the outer layout's 12 px gap, separating results from actions.
        buttons.setContentsMargins(0, 20, 0, 0)
        self.previous_button = QPushButton(tr("上一张"))
        self.next_button = QPushButton(tr("下一张"))
        self.image_counter = QLabel()
        self.folder_button = QPushButton(tr("打开目录"))
        self.fit_button = QPushButton(tr("适应窗口"))
        self.original_button = QPushButton(tr("原图"))
        self.restore_button = QPushButton(tr("恢复全图"))
        self.restore_button.setAutoDefault(False)
        self.limits_check = self.plot_view.limits_check
        self.restore_button.hide()
        self.limits_check.hide()
        for widget in (self.previous_button, self.image_counter, self.next_button):
            buttons.addWidget(widget)
            widget.hide()
        buttons.addStretch()
        buttons.addWidget(self.restore_button)
        for button in (self.folder_button, self.fit_button, self.original_button):
            button.setAutoDefault(False)
            button.setEnabled(False)
            buttons.addWidget(button)
            if button is self.folder_button:
                buttons.addSpacing(16)
        self.previous_button.setAutoDefault(False)
        self.next_button.setAutoDefault(False)
        layout.addLayout(buttons)
        self.item_combo.currentIndexChanged.connect(self._item_changed)
        self.channel_combo.currentIndexChanged.connect(self._channel_changed)
        self.source_combo.currentIndexChanged.connect(self._source_changed)
        self.restore_button.clicked.connect(self.plot_view.restore_view)
        self.fit_button.clicked.connect(self.image_view.fit_image)
        self.original_button.clicked.connect(self.image_view.original_size)
        self.folder_button.clicked.connect(self._open_folder)
        self.previous_button.clicked.connect(lambda: self._change_image(-1))
        self.next_button.clicked.connect(lambda: self._change_image(1))
        self._update_file_label()

    def _update_file_label(self):
        name = Path(self.wav_path).name
        self.file_label.setText(self.file_label.fontMetrics().elidedText(
            name, Qt.ElideMiddle, max(1, self.file_label.width())))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "file_label"):
            self._update_file_label()

    def _discover(self):
        if not self._closing:
            self._request("discover", self.wav_path)

    def _request(self, kind, payload):
        self._request_id = self.loader.submit(kind, payload)

    def _show_status(self, text):
        self.image_view.clear_image()
        self.status_label.setText(text)
        self.stack.setCurrentWidget(self.status_label)
        self.fit_button.setEnabled(False)
        self.original_button.setEnabled(False)
        self.restore_button.hide()
        self.limits_check.hide()

    def _show_issues(self, issues):
        issues = tuple(saved_message(issue) for issue in dict.fromkeys(issues))
        self.issue_label.setText(issues[0] + (tr('（共{value0}项，悬停查看）').format(value0=len(issues)) if len(issues) > 1 else "") if issues else "")
        self.issue_label.setToolTip("\n".join(issues))
        self.issue_label.setVisible(bool(issues))

    def _loaded(self, request_id, kind, result, error):
        if self._closing or request_id != self._request_id:
            return
        if kind == "discover":
            if error:
                self._show_status(tr('结果读取失败：{value0}').format(value0=saved_message(error)))
                return
            self.results = result
            self.folder_button.setEnabled(bool(result.directories))
            if not result.items:
                self._show_issues(())
                issues = [saved_message(issue) for issue in result.issues]
                self._show_status(issues[0] if issues else tr('暂无已保存的分析结果'))
                self.status_label.setToolTip("\n".join(issues))
                return
            self._show_issues(result.issues)
            self.item_combo.blockSignals(True)
            for item in result.items:
                self.item_combo.addItem(saved_item_name(item.name, item.analysis_type), item)
            self.item_combo.blockSignals(False)
            if result.items[0].waveform is not None:
                # With only waveforms available, wait for an explicit choice before decoding.
                self.item_combo.setPlaceholderText(tr("请选择波形"))
                self.item_combo.setCurrentIndex(-1)
                self.item_combo.setEnabled(True)
                self._show_status(tr("请选择波形"))
                return
            self.item_combo.setEnabled(len(result.items) > 1)
            self._item_changed()
        elif kind == "selection":
            self._selection = result
            self._selection_error = error
            self.scalars = result.metrics if result else ()
            self.scalar_issues = (error,) if error else result.issues
            self._show_scalars(self.scalars)
            self._show_issues(self.results.issues + self.scalar_issues + self.channel_issues)
            self.source_combo.setEnabled(True)
            self._show_selected_source()
        elif kind == "image":
            if error:
                self._show_status(saved_message(error))
            else:
                self.stack.setCurrentWidget(self.image_view)
                self.image_view.set_image(result)
                self.fit_button.setEnabled(True)
                self.original_button.setEnabled(True)

    def _item_changed(self, *_):
        item = self.item_combo.currentData()
        if item is None:
            return
        self._preferred_channel = self.channel_combo.currentData()
        channels, self.channel_issues = item_channels(item)
        self.channel_combo.blockSignals(True)
        self.channel_combo.clear()
        for channel, label in channels or (("", "未记录通道"),):
            self.channel_combo.addItem(tr("未记录通道") if label == "未记录通道" else label, channel)
        preferred = self.channel_combo.findData(self._preferred_channel)
        if preferred >= 0:
            self.channel_combo.setCurrentIndex(preferred)
        self.channel_combo.blockSignals(False)
        self.channel_combo.setEnabled(len(channels) > 1)
        self._channel_changed()

    def _channel_changed(self, *_):
        item = self.item_combo.currentData()
        channel = self.channel_combo.currentData()
        style = item.plot_style
        if style is not None and channel not in {f'CH{number}' for number, _ in style.channel_styles}:
            style = None
        context = (item.key, style is not None)
        if context != self._style_context:
            visible = style.show_limits if style is not None else True
            self.limits_check.setChecked(visible)
            self.plot_view.set_limits_visible(visible)
        self._style_context, self._plot_style = context, style
        note = item.style_note if style is not None or item.plot_style is None else '当前配置未匹配此 WAV 通道，使用默认绘图样式'
        self.limits_check.setToolTip(saved_message(note))
        self.images = tuple(image for image in item.images if image.channel_id == channel)
        self.image_index = 0
        self._selection = None
        self._selection_error = ""
        self.scalars = ()
        self.scalar_issues = ()
        self.plot_view.clear_result()
        self.scalar_area.hide()
        self.scalar_table.hide()
        self._show_issues(self.results.issues + self.channel_issues)
        artifacts = tuple(a for a in item.artifacts if not a.channel_id or a.channel_id == channel)
        self.source_combo.blockSignals(True)
        self.source_combo.clear()
        if item.waveform:
            self.source_combo.addItem(tr("时域波形"), "wav")
        elif artifacts:
            self.source_combo.addItem(tr("CSV 结果"), "csv")
        if self.images:
            self.source_combo.addItem(tr("历史图片"), "image")
        # Existing scalar-only records keep their saved picture as the main view.
        if self.images and not any(a.role == "curve" for a in artifacts):
            self.source_combo.setCurrentIndex(self.source_combo.findData("image"))
        self.source_combo.blockSignals(False)
        self.source_combo.setVisible(self.source_combo.count() > 1)
        self._update_navigation()
        self.source_label.hide()
        self._show_status(tr("正在加载…"))
        if artifacts or item.waveform:
            self.source_combo.setEnabled(False)
            self._request("selection", (item, channel))
        else:
            self.source_combo.setEnabled(True)
            self._show_selected_source()

    def _source_changed(self, *_):
        self._request_id = self.loader.invalidate()
        self._show_selected_source()

    def _show_selected_source(self):
        image_mode = self.source_combo.currentData() == "image"
        self.source_label.setVisible(image_mode)
        self.fit_button.setVisible(image_mode)
        self.original_button.setVisible(image_mode)
        self._update_navigation()
        ai = bool(self.scalars and getattr(self.scalars[0], "judgement_scope", "") == "AI 判定")
        if image_mode:
            self.source_label.setText(tr("历史图片 · 下方摘要来自 CSV") if self.scalars and not ai else tr("历史图片"))
            self._load_image()
            return
        if ai:
            self.image_view.clear_image()
            self.restore_button.hide()
            self.limits_check.hide()
            self.stack.setCurrentWidget(self.ai_page)
            return
        if self._selection is not None and self._selection.curves:
            if self.item_combo.currentData().analysis_type == "VIBRATION_RMS" or (
                    self.item_combo.currentData().waveform and self.scalars):
                self.source_label.setText(f"{tr('振动时域波形')} · {tr('整条录音')}")
                self.source_label.show()
            if self.plot_view.result is not self._selection:
                self.plot_view.set_result(self._selection, self._plot_style)
            self.image_view.clear_image()
            self.stack.setCurrentWidget(self.plot_view)
            self.restore_button.show()
            self.limits_check.setVisible(self.item_combo.currentData().waveform is None)
            self.limits_check.setEnabled(bool(self.plot_view.limit_items))
        else:
            fallback = tr("未保存可用曲线，请查看读取提示") if self.scalar_issues else tr("未保存曲线")
            if self.item_combo.currentData().waveform:
                fallback = tr("无法显示波形")
            self._show_status(saved_message(self._selection_error) or fallback)

    @staticmethod
    def _display_scalar_value(value):
        if value.value == "数值不可用":
            return tr("数值不可用")
        analysis_type = {"vacil": "FLUC", "m/s²": "VIBRATION_RMS"}.get(value.unit, "")
        return format_analysis_measurement(float(value.value), analysis_type)

    def _show_scalars(self, values):
        if values and getattr(values[0], "judgement_scope", "") == "AI 判定":
            self.scalar_area.hide()
            self.scalar_table.hide()
            self.ai_table.set_summary([tuple(map(tr, AI_HEADER)), self._ai_summary_row(values)], horizontal=True)
            reason = next((v.value for v in values if v.metric == "错误原因"), "")
            self.ai_error.setText(saved_message(reason))
            self.ai_error.setVisible(bool(reason))
            return
        segmented = (
            len(values) > 1 and any(value.segment_label for value in values)
            and len({(value.metric, value.unit) for value in values}) == 1
        )
        single = (len(values) == 1 and not values[0].segment_label and bool(values[0].metric)
                  and not (values[0].unit == "vacil" and values[0].limit_metric))
        self.scalar_area.setVisible(bool(values) and not (segmented or single))
        self.scalar_table.setVisible(segmented or single)
        if segmented or single:
            rows = self._segment_summary_rows(values)
            if single:
                window = getattr(values[0], "analysis_window", None)
                if window is not None:
                    rows[0] = [tr("RMS 分析时段"), f"{window[0]:.10g}–{window[1]:.10g} s"]
                else:
                    rows = rows[1:]
            self.scalar_table.set_summary(list(zip(*rows)) if single else rows, horizontal=single)
        else:
            self.scalar_label.setText(self._scalar_lines(values))
            height = len(self.scalar_label.text().splitlines()) * self.scalar_label.fontMetrics().lineSpacing() + 8
            self.scalar_area.setFixedHeight(min(self._MAX_SCALAR_HEIGHT, max(32, height)))

    @staticmethod
    def _ai_summary_row(values):
        fields = {v.metric: v.value for v in values}
        score, condition = "—", "—"
        if "分数" in fields:
            score, condition = archived_score_and_condition(fields["分数"], fields["通过条件"])
        return (values[0].channel_id, values[0].judgement or tr("未判定"),
                fields.get("模型名称", "—"), score, saved_condition(condition))

    def _scalar_lines(self, values):
        lines = []
        summaries = {}
        for value in values:
            if not value.metric:
                summaries.setdefault((value.source_path, value.segment_label), value)
                continue
            title = tr(value.metric)
            if value.segment_label:
                title = f"{saved_segment(value.segment_label)} · {title}"
            display_value = self._display_scalar_value(value)
            text = tr("{label}：{value}").format(label=title, value=display_value)
            text += " " + (value.unit or tr("单位未记录"))
            scope = getattr(value, 'judgement_scope', '')
            if scope:
                summaries.setdefault((value.source_path, value.segment_label), value)
            elif value.judgement != '未启用':
                text += "  " + tr(value.judgement or "未记录")
            lines.append(text)
        metric_names = {'curve_y': '曲线', 'overall_spl': '总体声压级',
                        'steady_state_average': '稳态平均响度', 'max_transient': '最大瞬态响度',
                        'specific_loudness_summed_exceedance': '特征响度超限总量'}
        for spec in SOUND_QUALITY_ANALYSES.values():
            metric_names.update(spec['metrics'])
        for value in summaries.values():
            if value.judgement == '未启用':
                continue
            prefix = f"{saved_segment(value.segment_label)} · " if value.segment_label else ""
            text = prefix + tr("{label}：{value}").format(
                label=tr(value.judgement_scope), value=tr(value.judgement or "未记录"))
            limit_metric = value.limit_metric
            if limit_metric:
                text += "  " + tr("判定指标：{metric}").format(metric=tr(metric_names.get(limit_metric, limit_metric)))
            bounds = [(name, getattr(value, field, None)) for name, field in (("下限", "lower"), ("上限", "upper"))]
            for name, bound in bounds:
                if bound is not None:
                    text += "  " + tr("{label}：{value}").format(label=tr(name), value=f"{bound:g}")
                    text += " " + (value.limit_unit or tr("单位未记录"))
            lines.append(text)
        return "\n".join(lines)

    def _segment_summary_rows(self, values):
        prefix = next((name for name in ("输出负载", "时间")
                       if all(value.segment_label.startswith(name) for value in values)), "")
        heading = tr('时间范围') if prefix == "时间" else tr(prefix or '分段')
        first = values[0]
        title = tr(first.metric) + (tr("（{unit}）").format(unit=first.unit) if first.unit else "")
        scope = getattr(first, 'judgement_scope', '') or "判定"
        has_bounds = any(getattr(value, 'lower', None) is not None or getattr(value, 'upper', None) is not None for value in values)
        rows = [[heading], [title]]
        if has_bounds:
            limit_units = {value.limit_unit or tr('单位未记录') for value in values
                           if value.lower is not None or value.upper is not None}
            common_limit_unit = next(iter(limit_units)) if len(limit_units) == 1 else None
            rows.extend([[tr(name) + (tr("（{unit}）").format(unit=common_limit_unit) if common_limit_unit else "")]
                         for name in ("上限", "下限")])
        show_judgement = getattr(first, "analysis_window", None) is not None or any(
            value.judgement != "未启用" for value in values
        )
        if show_judgement:
            rows.append([tr(scope)])
        for value in values:
            segment = value.segment_label[len(prefix):] if prefix else value.segment_label
            if prefix == "输出负载" and segment.endswith("A"):
                segment = segment[:-1].strip() + " A"
            cells = [segment or tr("整条录音"), self._display_scalar_value(value)]
            if has_bounds:
                # Mixed-unit historical segments retain units beside each value.
                suffix = "" if common_limit_unit else " " + (value.limit_unit or tr("单位未记录"))
                cells.extend(f"{bound:g}{suffix}" if bound is not None else "—"
                             for bound in (value.upper, value.lower))
            if show_judgement:
                missing = tr("未记录") if getattr(value, 'judgement_scope', '') else "—"
                cells.append(tr(value.judgement) if value.judgement else missing)
            for row, text in zip(rows, cells):
                row.append(text)
        return rows

    def _update_navigation(self):
        for widget in (self.previous_button, self.next_button, self.image_counter):
            widget.setVisible(len(self.images) > 1 and self.source_combo.currentData() == "image")
        self.previous_button.setEnabled(self.image_index > 0)
        self.next_button.setEnabled(self.image_index + 1 < len(self.images))
        self.image_counter.setText(f"{self.image_index + 1}/{len(self.images)}" if self.images else "")

    def _change_image(self, offset):
        self.image_index += offset
        self._load_image()

    def _load_image(self):
        self._update_navigation()
        if not self.images:
            # Invalidate an in-flight image when switching to a channel without one.
            self._request_id = self.loader.invalidate()
            self._show_status(tr('未保存分析图片'))
            return
        self._show_status(tr('正在加载…'))
        self._request("image", self.images[self.image_index].path)

    def _open_folder(self):
        if self.images and self.source_combo.currentData() == "image":
            self._open_directory(str(Path(self.images[self.image_index].path).parent))
            return
        item = self.item_combo.currentData()
        if item is not None and item.csv_files:
            self._open_directory(str(Path(item.csv_files[0][1]).parent))
            return
        # Empty or unsupported results still allow inspecting the recording's
        # known directory, without inventing another recording's location.
        directories = dict(self.results.directories)
        self._open_directory(directories.get("分析数据") or next(iter(directories.values())))

    def _open_directory(self, path):
        if not Path(path).is_dir() or not QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
            QMessageBox.warning(self, tr('提示'), tr('无法打开结果文件夹。'))

    def done(self, result):
        if not self._closing:
            self._closing = True
            self.plot_view.dispose()
            self._selection = None
            self.scalars = ()
            self.loader.cancel()
        super().done(result)

    @property
    def _selection(self):
        return self._loaded_data.get('selection')

    @_selection.setter
    def _selection(self, value):
        self._loaded_data['selection'] = value

    @property
    def scalars(self):
        return self._loaded_data.get('scalars', ())

    @scalars.setter
    def scalars(self, value):
        self._loaded_data['scalars'] = value

    def closeEvent(self, event):
        self.reject()
        event.accept()
