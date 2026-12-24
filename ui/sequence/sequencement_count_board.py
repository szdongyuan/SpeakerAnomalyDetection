import json
from datetime import datetime

from PyQt5.QtCore import Qt, QSize, pyqtSignal
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QVBoxLayout, QHBoxLayout, QFrame, QWidget, QStackedWidget, QSizePolicy, QProgressBar

from base.language_manager import translate
from base.save_data import ensure_test_result_file
from consts import ui_style_const
from consts.running_consts import DEFAULT_DIR
from ui.custom_ui_widget.widgets import PushButton, LineEdit, Label, MarkPushButton, MessageBox
from ui.ui_src import ui_resources
from ui.industrial_theme import BOARD


class SequenceCountBoard(QWidget):
    collapsed_changed = pyqtSignal(bool)

    def __init__(self, analysis_config, parent=None):
        super(SequenceCountBoard, self).__init__(parent)

        self.btn_height = ui_style_const.scale_size_px(80)
        self.btn_width = ui_style_const.scale_size_px(180)
        self._minimum_content_width = self.btn_width + ui_style_const.scale_size_px(20)
        self.label_width = ui_style_const.scale_size_px(100)
        self.lineedit_width = max(ui_style_const.scale_size_px(80), self._minimum_content_width - self.label_width)
        self.lineedit_height = ui_style_const.scale_size_px(35)
        self.mode_label_width = ui_style_const.scale_size_px(68)
        self.mode_button_width = max(
            ui_style_const.scale_size_px(64),
            int((self._minimum_content_width - self.mode_label_width) / 2),
        )
        self.icon_size = ui_style_const.scale_size_px(24)

        self.analysis_config = analysis_config
        self.mode = str()
        self._test_available = True
        self._test_unavailable_reason = ""
        self._collapsed = False
        self._compact_resize_enabled = False
        self._content_inset = ui_style_const.scale_size_px(16)
        self._collapse_bar_width = ui_style_const.scale_size_px(30)
        self._splitter_gap_width = ui_style_const.scale_size_px(5)

        self.test_btn = PushButton(translate("测试"))
        self.mark_btn = PushButton(translate("标记"))
        self.test_btn.setObjectName("TestBtn")
        self.mark_btn.setObjectName("MarkBtn")
        self.total_line_edit = LineEdit()
        self.ok_line_edit = LineEdit()
        self.ng_line_edit = LineEdit()
        self.yield_line_edit = LineEdit()
        self.datatime_line_edit = LineEdit()
        self.mark_total_edit = LineEdit("0")
        self.mark_ok_edit = LineEdit("0")
        self.mark_ng_edit = LineEdit("0")
        self.ok_btn = MarkPushButton(" OK ")
        self.ng_btn = MarkPushButton(" NG ")
        self.ok_btn.setObjectName("OkBtn")
        self.ng_btn.setObjectName("NgBtn")
        self.reset_btn = PushButton(translate("重置统计"))
        self.reset_btn.setObjectName("ResrtBtn")
        self.collapse_toggle_btn = PushButton("<<")
        self.collapse_toggle_btn.setObjectName("CollapseToggleBtn")
        self.collapse_toggle_btn.setFixedWidth(self._collapse_bar_width)
        self.collapse_toggle_btn.setToolTip(translate("折叠计数板"))
        self.collapse_toggle_btn.setStyleSheet(
            """
            #CollapseToggleBtn {
                background-color: transparent;
                border: none;
            }
            #CollapseToggleBtn:hover {
                background-color: transparent;
            }
            #CollapseToggleBtn:pressed {
                background-color: transparent;
            }
            """
        )
        self.collapse_toggle_btn.clicked.connect(self.toggle_collapsed)

        self.set_lineedit()
        self.set_btn()

        self.init_ui()

        self.on_mark_btn_clicked()
        # Do NOT force switch to test mode during init.

    def init_ui(self):
        self.setObjectName("SequenceCountBoard")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet(BOARD)
        self.verdict = Label()
        self.verdict.setObjectName("CurrentVerdict")
        self.verdict.setAccessibleName(translate("本次判定"))
        self.verdict.setAlignment(Qt.AlignCenter)
        self.verdict.setMinimumHeight(68)
        self.verdict.setMaximumHeight(132)
        self.verdict.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.set_verdict()
        mode_btn_layout = self.create_mode_btn_layout()

        separator_line = QFrame()
        separator_line.setFrameShape(QFrame.HLine)
        separator_line.setStyleSheet("border: none; background: #dce4ef;")
        separator_line.setFixedHeight(1)

        test_widget = self.set_test_widget()
        mark_widget = self.set_mark_widget()

        self.stacked_widget = QStackedWidget()
        self.stacked_widget.addWidget(test_widget)
        self.stacked_widget.addWidget(mark_widget)

        layout = QVBoxLayout()
        layout.addLayout(mode_btn_layout)
        layout.addWidget(separator_line)
        layout.addWidget(self.stacked_widget)
        layout.setContentsMargins(0, 0, 0, 0)

        self.content_widget = QWidget()
        self.content_widget.setLayout(layout)
        self.content_widget.setObjectName("SequenceCountBoardContent")
        self.content_widget.setMinimumWidth(0)
        self.content_widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        collapse_bar_layout = QVBoxLayout()
        collapse_bar_layout.addWidget(self.collapse_toggle_btn)
        collapse_bar_layout.addStretch()
        collapse_bar_layout.setContentsMargins(0, 0, 0, 0)
        collapse_bar_layout.setSpacing(0)

        collapse_bar_widget = QWidget()
        collapse_bar_widget.setObjectName("SequenceCountBoardCollapseBar")
        collapse_bar_widget.setFixedWidth(self._collapse_bar_width)
        collapse_bar_widget.setLayout(collapse_bar_layout)

        layout_main = QHBoxLayout()
        layout_main.addWidget(self.content_widget, stretch=1)
        layout_main.addWidget(collapse_bar_widget)
        layout_main.setSpacing(0)
        layout_main.setContentsMargins(self._content_inset, 14, self._splitter_gap_width, 14)

        self.setLayout(layout_main)
        self._refresh_minimum_width()

        self.set_test_text()
        self.set_mark_text()

    def is_collapsed(self):
        return self._collapsed

    def set_collapsed(self, collapsed: bool) -> None:
        collapsed = bool(collapsed)
        if self._collapsed == collapsed:
            return

        self._collapsed = collapsed
        self.layout().setContentsMargins(0 if collapsed else self._content_inset, 14, self._splitter_gap_width, 14)
        self.content_widget.setVisible(not collapsed)
        self.collapse_toggle_btn.setText(">>" if collapsed else "<<")
        self.collapse_toggle_btn.setToolTip(translate("展开计数板") if collapsed else translate("折叠计数板"))
        self._refresh_minimum_width()
        self.updateGeometry()
        self.collapsed_changed.emit(collapsed)

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self.is_collapsed())

    def set_compact_resize_enabled(self, enabled: bool) -> None:
        self._compact_resize_enabled = bool(enabled)
        self._refresh_minimum_width()
        self.updateGeometry()

    def expanded_width_hint(self) -> int:
        layout = self.layout()
        margins = layout.contentsMargins()
        spacing = max(0, layout.spacing())
        expanded_layout_width = (
            max(self._minimum_content_width, self.content_widget.minimumSizeHint().width())
            + self._collapse_bar_width
            + spacing
            + self._content_inset
            + margins.right()
        )
        return expanded_layout_width

    def collapsed_width_hint(self) -> int:
        return self._collapse_bar_width + self._splitter_gap_width

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        if self._collapsed or self._compact_resize_enabled:
            hint.setWidth(self.collapsed_width_hint())
        else:
            hint.setWidth(self.expanded_width_hint())
        return hint

    def _refresh_minimum_width(self) -> None:
        if self._collapsed or self._compact_resize_enabled:
            self.setMinimumWidth(self.collapsed_width_hint())
        else:
            self.setMinimumWidth(self.expanded_width_hint())

    def create_horizontal_layout(self, label_str, item):
        label = Label(label_str)
        label.setFixedWidth(self.label_width)

        layout = QHBoxLayout()
        layout.addWidget(label)
        layout.addWidget(item, stretch=1)
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)

        return layout

    def set_lineedit(self):
        line_edits = (
            self.total_line_edit,
            self.ok_line_edit,
            self.ng_line_edit,
            self.yield_line_edit,
            self.datatime_line_edit,
            self.mark_total_edit,
            self.mark_ok_edit,
            self.mark_ng_edit,
        )
        for edit in (self.ok_line_edit, self.mark_ok_edit, self.yield_line_edit):
            edit.setProperty("kind", "ok")
        for edit in (self.ng_line_edit, self.mark_ng_edit):
            edit.setProperty("kind", "ng")
        self.datatime_line_edit.setProperty("kind", "date")
        for line_edit in line_edits:
            line_edit.setDisabled(True)
            line_edit.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            line_edit.setFixedHeight(self.lineedit_height)
            line_edit.setMinimumWidth(self.lineedit_width)
            line_edit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_btn(self):
        self.ok_btn.setIcon(QIcon(":/ui/icon/green_circle.png"))
        self.ok_btn.setFixedSize(self.btn_width, self.btn_height)
        self.ok_btn.setIconSize(QSize(self.icon_size, self.icon_size))
        self.ng_btn.setIcon(QIcon(":/ui/icon/red_circle.png"))
        self.ng_btn.setFixedSize(self.btn_width, self.btn_height)
        self.ng_btn.setIconSize(QSize(self.icon_size, self.icon_size))

    def create_mode_btn_layout(self):
        mode_label = Label(translate("工作模式"))
        mode_label.setFixedWidth(self.mode_label_width)
        self.test_btn.setFixedSize(self.mode_button_width, self.lineedit_height)
        self.mark_btn.setFixedSize(self.mode_button_width, self.lineedit_height)
        self.test_btn.clicked.connect(self.on_test_btn_clicked)
        self.mark_btn.clicked.connect(self.on_mark_btn_clicked)

        model_button_layout = QHBoxLayout()
        model_button_layout.addWidget(mode_label)
        model_button_layout.addStretch()
        model_button_layout.addWidget(self.test_btn)
        model_button_layout.addWidget(self.mark_btn)
        model_button_layout.setSpacing(0)
        model_button_layout.setContentsMargins(0, 0, 0, 0)

        return model_button_layout

    def _add_counts(self, layout, total, ok, ng):
        layout.addLayout(self.create_horizontal_layout(translate("总数"), total))
        columns = QHBoxLayout()
        columns.setSpacing(0)
        for title, edit in ((translate("OK 数"), ok), (translate("NG 数"), ng)):
            column = QVBoxLayout()
            column.setSpacing(0)
            column.addWidget(Label(title))
            edit.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
            edit.setMinimumWidth(self._minimum_content_width // 2)
            column.addWidget(edit)
            columns.addLayout(column, 1)
        layout.addLayout(columns)
        layout.addWidget(self._ratio_bar(total, ok))

    def set_test_widget(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(ui_style_const.scale_size_px(7))
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.verdict, 2)
        self._add_counts(layout, self.total_line_edit, self.ok_line_edit, self.ng_line_edit)
        layout.addLayout(self.create_horizontal_layout(translate("合格率"), self.yield_line_edit))
        layout.addLayout(self.create_horizontal_layout(translate("录制日期"), self.datatime_line_edit))
        layout.addStretch(1)
        layout.addWidget(self.reset_btn)
        return widget

    def set_mark_widget(self):
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(ui_style_const.scale_size_px(7))
        layout.setContentsMargins(0, 0, 0, 0)
        self._add_counts(layout, self.mark_total_edit, self.mark_ok_edit, self.mark_ng_edit)
        heading = Label(translate("手动标记"))
        heading.setAlignment(Qt.AlignCenter)
        layout.addWidget(heading)
        layout.addWidget(self.ok_btn, 0, Qt.AlignHCenter)
        layout.addWidget(self.ng_btn, 0, Qt.AlignHCenter)
        layout.addStretch()
        return widget

    @staticmethod
    def _ratio_bar(total_edit, ok_edit):
        bar = QProgressBar()
        bar.setFixedHeight(6)
        bar.setTextVisible(False)
        bar.setRange(0, 1000)

        def refresh():
            try:
                total, passed = int(total_edit.text()), int(ok_edit.text())
            except ValueError:
                total = passed = 0
            bar.setValue(min(1000, round(1000 * passed / total)) if total > 0 else 0)
            if bar.property("empty") != (total == 0):
                bar.setProperty("empty", total == 0)
                bar.style().unpolish(bar)
                bar.style().polish(bar)

        total_edit.textChanged.connect(refresh)
        ok_edit.textChanged.connect(refresh)
        refresh()
        return bar

    def set_verdict(self, label=""):
        self.verdict.setText(label or translate("等待检测"))
        self.verdict.setProperty("state", label)
        self.verdict.style().unpolish(self.verdict)
        self.verdict.style().polish(self.verdict)

    def on_test_btn_clicked(self):
        if not self._test_available:
            MessageBox.information(self, translate("提示"), self._test_unavailable_reason or translate("当前配置无法进入测试模式"))
            self.on_mark_btn_clicked()
            return
        self.test_btn.setEnabled(False)
        self.mark_btn.setEnabled(True)
        self.stacked_widget.setCurrentIndex(0)
        self.mode = "test"

    def on_mark_btn_clicked(self):
        self.set_verdict()
        self.stacked_widget.setCurrentIndex(1)
        self.mode = "mark"
        self.mark_btn.setEnabled(False)
        self.test_btn.setEnabled(bool(self._test_available))

    def set_test_available(self, available: bool, reason: str = ""):
        """
        Control whether test mode can be entered.
        """
        self._test_available = bool(available)
        self._test_unavailable_reason = str(reason or "")
        try:
            self.test_btn.setProperty("available", "true" if self._test_available else "false")
            self.test_btn.style().unpolish(self.test_btn)
            self.test_btn.style().polish(self.test_btn)
            self.test_btn.update()
            self.test_btn.setEnabled(bool(self._test_available) and self.mode != "test")
            self.test_btn.setToolTip(self._test_unavailable_reason if not self._test_available else "")
        except Exception:
            pass
        if (not self._test_available) and self.mode == "test":
            self.on_mark_btn_clicked()

    @staticmethod
    def _parse_test_log(lines):
        kv = {}
        for line in lines or []:
            if ":" not in str(line):
                continue
            k, v = str(line).split(":", 1)
            kv[k.strip().lower()] = v.strip()
        return kv

    def set_test_text(self):
        current_time = datetime.now().strftime("%Y-%m-%d")
        ensure_test_result_file(self.analysis_config)
        test_result_path = DEFAULT_DIR + f"log/test_result_log/{current_time}.dat"
        with open(test_result_path, "r") as f:
            lines = f.readlines()
            kv = self._parse_test_log(lines)
            total = kv.get("total", "0")
            ok = kv.get("ok", "0")
            ng = kv.get("ng", "0")
            ok_percent = kv.get("ok_percent", "0%")
            if ok_percent and (not ok_percent.endswith("%")):
                ok_percent = f"{ok_percent}%"
            datatime = kv.get("datatime", current_time)
            self.total_line_edit.setText(str(total))
            self.ok_line_edit.setText(str(ok))
            self.ng_line_edit.setText(str(ng))
            self.yield_line_edit.setText(str(ok_percent))
            self.datatime_line_edit.setText(str(datatime))

    def set_mark_text(self):
        mark_result_path = DEFAULT_DIR + "ui/ui_config/mark_result.json"
        with open(mark_result_path, "r") as f:
            data = json.load(f)
            self.mark_total_edit.setText(str(data["total"]))
            self.mark_ok_edit.setText(str(data["ok"]))
            self.mark_ng_edit.setText(str(data["ng"]))

    def set_test_result_file(self, params):
        current_time = datetime.now().strftime("%Y-%m-%d")
        ensure_test_result_file(self.analysis_config)
        test_result_path = DEFAULT_DIR + f"log/test_result_log/{current_time}.dat"
        lines = list()
        total = int(self.total_line_edit.text())
        ok = int(self.ok_line_edit.text())
        ng = int(self.ng_line_edit.text())

        if params == "OK":
            ok += 1
        elif params == "NG":
            ng += 1
        total += 1
        lines.append(f"total: {total}\n")
        lines.append(f"ok: {ok}\n")
        lines.append(f"ng: {ng}\n")
        ok_percent = round(ok / total * 100, 2) if total > 0 else 0
        lines.append(f"ok_percent: {ok_percent}%\n")
        lines.append(f"datatime: {current_time}\n")
        with open(test_result_path, "w") as f:
            f.writelines(lines)
        self.set_verdict(params)

    def set_mark_result_file(self, params):
        mark_result_path = DEFAULT_DIR + "ui/ui_config/mark_result.json"
        datatime = datetime.now().strftime("%Y-%m-%d")
        total = int(self.mark_total_edit.text())
        ok = int(self.mark_ok_edit.text())
        ng = int(self.mark_ng_edit.text())
        data = dict()
        total = total + 1
        if params == "OK":
            ok = ok + 1
        elif params == "NG":
            ng = ng + 1
        data["total"] = total
        data["ng"] = ng
        data["ok"] = ok
        data["datatime"] = datatime
        with open(mark_result_path, "w") as f:
            json.dump(data, f, indent=4)
