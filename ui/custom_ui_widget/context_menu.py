"""Context menus for the inspection workspace and its editors."""

from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PyQt5.QtWidgets import QMenu


class ContextMenu(QMenu):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setMinimumWidth(154)
        self.setStyleSheet("""
            QMenu {
                background: white; color: #1b304e; font: 16px "Microsoft YaHei UI";
                border: 1px solid #cbd8ea; border-radius: 8px; padding: 5px;
            }
            QMenu::item { padding: 8px 22px 8px 22px; border-radius: 5px; background: transparent; }
            QMenu::icon { left: 6px; }
            QMenu::item:selected { background: #e4efff; color: #175fdd; }
            QMenu::item:disabled { color: #96a5ba; }
            QMenu::separator { height: 1px; background: #e0e8f3; margin: 5px 8px; }
        """)


def queue_icon(name):
    """Draw the folder, pencil and trash can on a 16px grid."""
    strokes = {
        "open": [
            [(1, 13), (1, 3), (6, 3), (8, 5), (13, 5), (13, 7)],
            [(1, 13), (3, 7), (15, 7), (13, 13), (1, 13)],
        ],
        "rename": [
            [(2, 14), (3, 10), (11, 2), (14, 5), (6, 13), (2, 14)],
            [(9, 4), (12, 7)],
        ],
        "delete": [
            [(2, 4), (14, 4)], [(6, 2), (10, 2)],
            [(3, 4), (4, 14), (12, 14), (13, 4)],
            [(6.5, 7), (6.5, 11)], [(9.5, 7), (9.5, 11)],
        ],
    }
    pixmap = QPixmap(32, 32)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    color = QColor("#c73146" if name == "delete" else "#3968a6")
    painter.setPen(QPen(color, 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    for stroke in strokes[name]:
        painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in stroke]))
    painter.end()
    return QIcon(pixmap)
