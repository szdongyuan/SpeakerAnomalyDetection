"""Persistent, non-modal status indicator for the latest workbench CSV save failure."""

from html import escape

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QPushButton, QToolTip

from ui.i18n import tr


class CsvSaveWarning(QPushButton):
    def __init__(self, parent):
        super().__init__(tr("CSV 保存异常  ×"), parent)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAutoDefault(False)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet("""
            QPushButton {
                background: #FFDBAC; color: #803800; border: 1px solid #ED922D;
                border-radius: 3px; font-size: 13px; font-weight: bold; padding: 0 8px;
            }
            QPushButton:hover { background: #FFC578; }
        """)
        self.clicked.connect(self.clear_warning)
        self.hide()

    def clear_warning(self):
        if self.toolTip() and QToolTip.text() == self.toolTip():
            QToolTip.hideText()
        self.setToolTip("")
        self.hide()

    def show_failure(self, event, item, error):
        # Use the task snapshot even when a later recording has already started.
        started = event.get("recorded_at")
        detail = tr(
            "最近一次分析 CSV 保存失败\n"
            "轮次开始时间：{time}\n工位：{station}  工况：{condition}\n"
            "分析项：{item}\n原因：{reason}\n点击清除提示，详细信息请查看日志。"
        ).format(
            time=started.strftime("%Y-%m-%d %H:%M:%S") if started else "—",
            station=event.get("station_ordinal", "—"),
            condition=event.get("condition_name") or event.get("condition_id", "—"),
            item=item.get("config_key") or item.get("analysis_type", "—"),
            reason=error["message"],
        )
        tooltip = "<qt>" + escape(detail).replace("\n", "<br>") + "</qt>"
        if self.toolTip() and QToolTip.text() == self.toolTip():
            QToolTip.showText(self.mapToGlobal(self.rect().topLeft()), tooltip, self)
        self.setToolTip(tooltip)
        self.show()
