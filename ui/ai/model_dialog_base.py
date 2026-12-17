"""Shared project-themed widgets for model registry presentation only."""

from ui.appearance.typography import font_family, stylesheet
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)

from consts import ui_style_const as theme

MODEL_FONT_FAMILY = "Microsoft YaHei UI"

MODEL_DIALOG_STYLE = f"""
QDialog#aiModelDialog {{ background: #F5F7FA; }}
QDialog#aiModelDialog QWidget {{
    font-family: '{MODEL_FONT_FAMILY}'; font-size: 13px;
    color: {theme.COLOR_TEXT};
}}
QWidget#aiModelHeading {{
    background: white;
    border-bottom: 1px solid #DFE4EB;
}}
QDialog#aiModelDialog QLabel#aiModelEyebrow {{ font-size: 12px; color: {theme.COLOR_TEXT_MUTED}; }}
QDialog#aiModelDialog QLabel#aiModelTitle {{ font-size: 21px; font-weight: 600; }}
QDialog#aiModelDialog QLabel#aiModelMuted {{ color: {theme.COLOR_TEXT_MUTED}; font-size: 12px; }}
QDialog#aiModelDialog QLabel#aiModelError {{ color: #B42318; font-size: 13px; padding: 8px; background: #FFF0ED; border-radius: 4px; }}
QWidget#aiModelToolbar, QWidget#aiModelFooter {{
    background: white;
}}
QWidget#aiModelToolbar {{ border-bottom: 1px solid #DFE4EB; }}
QWidget#aiModelFooter {{ border-top: 1px solid #DFE4EB; }}
QDialog#aiModelDialog QPushButton {{
    min-height: 24px; padding: 4px 12px;
    border: 1px solid #CDD5DF; border-radius: 4px;
    background: white;
}}
QDialog#aiModelDialog QPushButton:hover {{ background: {theme.COLOR_CONTROL_HOVER}; }}
QDialog#aiModelDialog QPushButton:disabled {{
    background: {theme.COLOR_DISABLED_BG}; color: {theme.COLOR_DISABLED_TEXT};
}}
QDialog#aiModelDialog QPushButton#aiModelPrimary {{
    background: {theme.COLOR_PRIMARY}; color: white; border-color: {theme.COLOR_PRIMARY};
}}
QDialog#aiModelDialog QPushButton#aiModelPrimary:hover {{
    background: {theme.COLOR_PRIMARY_HOVER};
}}
QDialog#aiModelDialog QPushButton#aiModelPrimary:disabled {{
    background: {theme.COLOR_DISABLED_BG}; color: {theme.COLOR_DISABLED_TEXT};
    border-color: {theme.COLOR_BORDER_STRONG};
}}
QDialog#aiModelDialog QPushButton#aiModelDetails {{
    border: none; background: transparent; color: {theme.COLOR_PRIMARY}; padding: 2px 8px;
}}
QDialog#aiModelDialog QPushButton#aiModelDetails:hover {{
    background: {theme.COLOR_CONTROL_HOVER};
}}
QDialog#aiModelDialog QPushButton[modelRowAction="true"] {{
    border: none; background: transparent; color: {theme.COLOR_PRIMARY}; padding: 2px 6px;
}}
QDialog#aiModelDialog QPushButton[modelRowAction="true"]:hover {{
    background: {theme.COLOR_CONTROL_HOVER};
}}
QDialog#aiModelDialog QPushButton[modelRowAction="true"][destructive="true"] {{
    color: #B42318;
}}
QDialog#aiModelDialog QPushButton[modelRowAction="true"][destructive="true"]:hover {{
    background: #FFF0ED;
}}
QDialog#aiModelDialog QPushButton[modelRowAction="true"]:disabled {{
    color: {theme.COLOR_DISABLED_TEXT}; background: transparent;
}}
QDialog#aiModelDialog QTableWidget#aiModelTable {{
    background: white; border: 1px solid #DFE4EB;
    border-radius: 0px; selection-background-color: #EDF3FC;
    selection-color: {theme.COLOR_TEXT};
}}
QDialog#aiModelDialog QTableWidget#aiModelTable::item {{ padding: 6px 10px; border-bottom: 1px solid #EEF1F5; }}
QDialog#aiModelDialog QTableWidget#aiModelTable::item:selected {{
    background: #EDF3FC; color: {theme.COLOR_TEXT};
}}
QDialog#aiModelDialog QTableWidget#aiModelTable QHeaderView::section {{
    background: {theme.COLOR_TOOLBAR_BG}; border: none;
    border-bottom: 1px solid {theme.COLOR_BORDER};
    color: {theme.COLOR_TEXT_MUTED}; padding: 10px 8px; font-weight: normal;
}}
QDialog#aiModelDialog QWidget#aiModelDetailsBody,
QDialog#aiModelDialog QScrollArea#aiModelDetailsScroll {{
    background: {theme.COLOR_PANEL_BG}; border: none;
}}
QDialog#aiModelDialog QLabel#aiModelMetric {{ font-size: 24px; font-weight: 600; }}
QDialog#aiModelDialog QLabel#aiSectionTitle {{ font-size: 14px; font-weight: 600; }}
QDialog#aiModelDialog QWidget#aiSummary {{ background: white; border: 1px solid #DFE4EB; border-radius: 4px; }}
QDialog#aiModelDialog QLabel#aiStatus {{ padding: 3px 8px; border-radius: 3px; background: #EDF2F7; color: #526174; }}
QDialog#aiModelDialog QLabel#aiStatus[state="ready"] {{ color: #157347; background: #EAF6EF; }}
QDialog#aiModelDialog QLabel#aiStatus[state="warning"] {{ color: #9A5B00; background: #FFF4DF; }}
QDialog#aiModelDialog QPushButton#aiDanger {{ color: #B42318; border-color: #E3AAA5; background: white; }}
QDialog#aiModelDialog QPushButton#aiDanger:hover {{ background: #FFF0ED; }}
QDialog#aiModelDialog QPushButton#aiDanger:disabled {{ color: {theme.COLOR_DISABLED_TEXT}; border-color: #DFE4EB; background: {theme.COLOR_DISABLED_BG}; }}
QDialog#aiModelDialog QLineEdit, QDialog#aiModelDialog QComboBox {{ background: white; border: 1px solid #CDD5DF; border-radius: 4px; padding: 6px 10px; min-height: 20px; }}
QDialog#aiModelDialog QLineEdit:focus {{ border-color: {theme.COLOR_PRIMARY}; }}
QDialog#aiModelDialog QProgressBar {{ border: none; background: #E7EDF4; border-radius: 2px; min-height: 4px; max-height: 4px; }}
QDialog#aiModelDialog QProgressBar::chunk {{ background: {theme.COLOR_PRIMARY}; border-radius: 2px; }}
QDialog#aiModelDialog QSplitter::handle {{ background: #DFE4EB; }}
"""


MODEL_HEADER_STYLE = f"""
QHeaderView::section {{
    font-family: '{MODEL_FONT_FAMILY}'; font-size: 12px; font-weight: normal;
    color: {theme.COLOR_TEXT_MUTED}; background: #F8FAFC;
    border: none; border-bottom: 1px solid #DFE4EB; padding: 8px 10px;
}}
"""


def model_button(text, parent, *, primary=False):
    button = QPushButton(text, parent)
    button.setAutoDefault(False)
    if primary:
        button.setObjectName("aiModelPrimary")
    return button


def model_table(headers, parent):
    table = QTableWidget(0, len(headers), parent)
    table.setObjectName("aiModelTable")
    table.setFrameShape(QTableWidget.NoFrame)
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectRows)
    table.setSelectionMode(QAbstractItemView.SingleSelection)
    table.setShowGrid(False)
    table.setWordWrap(False)
    table.verticalHeader().hide()
    table.verticalHeader().setDefaultSectionSize(64)
    header = table.horizontalHeader()
    header.setHighlightSections(False)
    header.setStyleSheet(stylesheet(MODEL_HEADER_STYLE))
    header.setFixedHeight(40)
    header.setDefaultAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    header.setSectionResizeMode(QHeaderView.ResizeToContents)
    header.setSectionResizeMode(0, QHeaderView.Stretch)
    header.setMinimumSectionSize(72)
    return table


class AiModelDialogBase(QDialog):
    def __init__(self, title, parent=None):
        super().__init__(parent)
        self.setObjectName("aiModelDialog")
        self.setWindowTitle(title)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setWindowFlag(Qt.WindowMinimizeButtonHint, True)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        # Reuse project tokens without inheriting configuration-form sizing.
        font = QFont(font_family(MODEL_FONT_FAMILY))
        font.setPixelSize(13)
        self.setFont(font)
        self.setStyleSheet(stylesheet(MODEL_DIALOG_STYLE))
        self.root_layout = QVBoxLayout(self)
        self.root_layout.setContentsMargins(0, 0, 0, 0)
        self.root_layout.setSpacing(0)

    def add_heading(self, title, subtitle=""):
        heading = QWidget(self)
        heading.setObjectName("aiModelHeading")
        layout = QHBoxLayout(heading)
        layout.setContentsMargins(20, 14, 20, 14)
        titles = QVBoxLayout()
        titles.setSpacing(5)
        label = QLabel(title, heading)
        label.setObjectName("aiModelTitle")
        titles.addWidget(label)
        if subtitle:
            eyebrow = QLabel(subtitle, heading)
            eyebrow.setObjectName("aiModelEyebrow")
            titles.addWidget(eyebrow)
        layout.addLayout(titles)
        layout.addStretch()
        self.root_layout.addWidget(heading)
        return layout

    def add_footer(self):
        footer = QWidget(self)
        footer.setObjectName("aiModelFooter")
        layout = QHBoxLayout(footer)
        layout.setContentsMargins(24, 10, 24, 10)
        self.root_layout.addWidget(footer)
        return layout
