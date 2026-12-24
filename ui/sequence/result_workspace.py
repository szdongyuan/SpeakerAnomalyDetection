"""Tabbed and split result views for the sequence screen."""

import hashlib
import json
import logging
import os
from itertools import zip_longest

from PyQt5.QtCore import QPoint, QRect, QSize, Qt, QTimer
from PyQt5.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PyQt5.QtWidgets import (
    QApplication, QFrame, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QShortcut, QSizePolicy, QSplitter, QStackedWidget, QTabBar, QToolButton,
    QVBoxLayout, QWidget,
)

from base.deployment.state import atomic_json
from base.language_manager import translate
from consts.app_paths import user_root
from ui.custom_ui_widget.context_menu import ContextMenu
from ui.industrial_theme import DialogTitleBar, RESULT, title_bar
from ui.sequence.result_layout import WAVE, SUMMARY, group, groups, preset, reconcile, split


STYLE = """
QFrame#ResultTools, QFrame#ResultPane {
    background: white; border: 1px solid #d3dfef; border-radius: 8px;
}
QLabel#ResultHeading { font: bold 14px "Microsoft YaHei UI"; color: #193453; }
QToolButton[resultAction="true"] {
    background: transparent; color: #205abc; border: none; border-radius: 5px;
    font: 14px "Microsoft YaHei UI"; padding: 0 5px;
}
QToolButton[resultAction="true"]:hover, QToolButton[resultAction="true"]:checked {
    background: #e6efff; color: #145de0;
}
QToolButton[resultAction="true"]:pressed { background: #d5e5fd; }
QTabBar#ResultTabs { font: 14px "Microsoft YaHei UI"; color: #415877; }
QTabBar#ResultTabs::tab {
    background: transparent;
    border: none; padding: 4px 10px; margin-right: 2px; border-radius: 5px;
}
QTabBar#ResultTabs::tab:hover { background: #f0f5fd; }
QTabBar#ResultTabs::tab:selected { color: #1259cc; background: #e6efff; }
QSplitter#ResultSplit::handle { background: transparent; }
QSplitter#ResultSplit::handle:hover { background: #9cbdf4; }
QListWidget#ResultList {
    background: white; border: none; font: 14px "Microsoft YaHei UI";
    color: #243f64; outline: none;
}
QListWidget#ResultList::item { padding: 5px; border-radius: 5px; }
QListWidget#ResultList::item:hover { background: #f3f7fc; }
QListWidget#ResultList::item:selected { background: #e6efff; color: #1457bd; }
"""


def _icon(name):
    pix = QPixmap(36, 36)
    pix.setDevicePixelRatio(2)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(QPen(QColor("#205dcc" if name == "save" else "#405c80"), 1.4, Qt.SolidLine, Qt.RoundCap))
    if name == "float":
        for line in [(3, 4, 8, 4), (3, 4, 3, 15), (3, 15, 14, 15), (14, 15, 14, 10),
                     (8, 10, 15, 3), (10, 3, 15, 3), (15, 3, 15, 8)]:
            p.drawLine(*line)
    elif name == "save":
        p.drawRoundedRect(2, 2, 14, 14, 2, 2)
        p.drawRect(5, 2, 7, 5)
        p.drawRect(5, 10, 8, 6)
    elif name == "close":
        p.drawLine(5, 5, 13, 13)
        p.drawLine(5, 13, 13, 5)
    else:
        p.drawRoundedRect(2, 3, 14, 12, 1, 1)
        if name in ("h", "grid"):
            p.drawLine(9, 3, 9, 15)
        if name in ("v", "grid"):
            p.drawLine(2, 9, 16, 9)
        if name == "merge":
            p.drawLine(2, 7, 16, 7)
            p.drawLine(7, 3, 7, 7)
    p.end()
    return QIcon(pix)


def _button(layout, label, callback, icon=None, text=False):
    button = QToolButton()
    button.setProperty("resultAction", True)
    button.setAccessibleName(label)
    button.setToolTip(label)
    button.setCursor(Qt.PointingHandCursor)
    button.setFocusPolicy(Qt.NoFocus)
    button.setFixedHeight(30)
    if icon:
        button.setIcon(_icon(icon))
        button.setIconSize(QSize(18, 18))
    if text:
        button.setText(label)
        button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    else:
        button.setFixedWidth(32)
    button.clicked.connect(lambda: callback())
    layout.addWidget(button)
    return button


class _Tabs(QTabBar):
    def __init__(self, pane):
        super().__init__(pane)
        self.pane = pane
        self.setObjectName("ResultTabs")
        self.setDrawBase(False)
        self.setExpanding(False)
        self.setElideMode(Qt.ElideRight)
        self.setUsesScrollButtons(True)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.start = None
        self.dragging = False
        self.tabBarDoubleClicked.connect(self._zoom)

    def tabSizeHint(self, index):
        size = super().tabSizeHint(index)
        return QSize(min(240, size.width() + 4), max(30, size.height()))

    def _zoom(self, index):
        self.start = None
        if index >= 0:
            self.pane.owner.zoom(self.pane)

    def mousePressEvent(self, event):
        self.start = None
        if event.button() == Qt.LeftButton and self.tabAt(event.pos()) >= 0:
            self.start = event.globalPos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.start is not None and event.buttons() & Qt.LeftButton:
            if (event.globalPos() - self.start).manhattanLength() >= QApplication.startDragDistance():
                self.dragging = True
            if self.dragging:
                self.pane.owner.drag(self.pane, event.globalPos())
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        super().mouseReleaseEvent(event)
        self.start = None
        if self.dragging:
            self.dragging = False
            self.pane.owner.drag(self.pane, event.globalPos(), finish=True)

    def contextMenuEvent(self, event):
        index = self.tabAt(event.pos())
        if index < 0:
            return
        self.setCurrentIndex(index)
        pane, owner = self.pane, self.pane.owner
        menu = ContextMenu(self)
        if pane.floating:
            menu.addAction(translate("移回主界面"), lambda: owner.move_tab(pane, owner.panes[0], "center"))
        elif self.count() > 1:
            menu.addAction(translate("向右拆分"), lambda: owner.move_tab(pane, pane, "right"))
            menu.addAction(translate("向下拆分"), lambda: owner.move_tab(pane, pane, "bottom"))
        if pane.can_remove and (not pane.floating or self.count() > 1):
            menu.addAction(translate("分离为浮窗"), lambda: owner.move_tab(pane, None, "float"))
        menu.addAction(translate("全部合并"), lambda: owner.arrange("merge"))
        if pane.can_remove:
            menu.addSeparator()
            menu.addAction(translate("隐藏标签"), lambda: owner.move_tab(pane, None, "hide"))
        # A hardware trigger can replace the pane while this menu is open.
        menu.setAttribute(Qt.WA_DeleteOnClose)
        menu.popup(event.globalPos())


class _Pane(QFrame):
    def __init__(self, owner, node, floating=False):
        super().__init__()
        self.owner = owner
        self.node = node
        self.floating = floating
        self.setObjectName("ResultPane")
        self.setMinimumSize(185, 128)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 4, 5, 5)
        layout.setSpacing(3)
        row = QHBoxLayout()
        row.setSpacing(1)
        layout.addLayout(row)
        self.bar = _Tabs(self)
        row.addWidget(self.bar, 1)
        self.can_remove = floating or len(node["tabs"]) > 1 or "children" in owner.state["root"]
        if self.can_remove and not floating:
            _button(row, translate("分离为浮窗"), lambda: owner.move_tab(self, None, "float"), "float")
        if self.can_remove:
            _button(row, translate("隐藏标签"), lambda: owner.move_tab(self, None, "hide"), "close")
        self.stack = QStackedWidget()
        self.stack.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        layout.addWidget(self.stack, 1)
        for key in node["tabs"]:
            self.stack.addWidget(owner.pages[key])
            title = owner.titles[key]
            i = self.bar.addTab(title.replace("&", "&&"))
            self.bar.setTabToolTip(i, title)
            if key in owner.verdicts:
                self.bar.setTabTextColor(i, owner.color(key))
        self.bar.currentChanged.connect(self.select)
        index = node["tabs"].index(node["active"])
        self.bar.setCurrentIndex(index)
        self.select(index)

    def select(self, index):
        if index < 0:
            return
        key = self.node["tabs"][index]
        self.node["active"] = key
        self.stack.setCurrentIndex(index)
        if self.floating:
            self.window().setWindowTitle(self.owner.titles[key])
        self.owner.highlight(key)


class _Float(QWidget):
    def __init__(self, owner, node):
        super().__init__(owner, Qt.Window)
        self.owner = owner
        self.node = node
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setStyleSheet(RESULT + STYLE)
        self.setWindowTitle(owner.titles[node["active"]])
        layout = QVBoxLayout(self)
        layout.setContentsMargins(5, 5, 5, 5)
        header = title_bar(self, minimize=True, maximize=True)
        header.setFixedHeight(46)
        self.pane = _Pane(owner, node, True)
        layout.addWidget(self.pane)
        self.setGeometry(QRect(*node["rect"]))

    def closeEvent(self, event):
        event.accept()
        if self in self.owner.floats and self.owner.isVisible():
            self.owner.recall(self.node)


class ResultWorkspace(QWidget):
    """Own live pages and rebuild only the containers on layout changes."""

    def __init__(self, waveform, board, parent=None):
        super().__init__(parent)
        self.setStyleSheet(STYLE)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.setMinimumSize(1, 1)
        self.pages = {WAVE: waveform}
        self.panes = []
        self.floats = []
        self.splitters = []
        self.root = None
        self.zoomed = None
        self.indicator = None
        self.state = None
        self.sessions = {}
        self.path = None
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(0, 0, 0, 0)
        self.column.setSpacing(6)
        self.tools = QFrame()
        self.tools.setObjectName("ResultTools")
        row = QHBoxLayout(self.tools)
        row.setContentsMargins(10, 3, 6, 3)
        row.setSpacing(3)
        row.addWidget(QLabel(translate("测试结果"), objectName="ResultHeading"))
        row.addSpacing(5)
        self.buttons = {}
        for name, label in (("merge", translate("全部合并")), ("h", translate("左右")),
                            ("v", translate("上下")), ("grid", translate("四格"))):
            self.buttons[name] = _button(row, label, lambda n=name: self.arrange(n), name)
        row.addStretch()
        self.save_button = _button(row, translate("保存布局"), self.save, "save", True)
        self.save_timer = QTimer(self)
        self.save_timer.setSingleShot(True)
        self.save_timer.timeout.connect(lambda: self.save_button.setText(translate("保存布局")))
        self.column.addWidget(self.tools)
        self.column.addWidget(waveform, 1)
        self.tools.hide()
        self._navigation(board)
        QShortcut(Qt.Key_Escape, self, activated=self.unzoom)

    def _navigation(self, board):
        self.nav = QWidget()
        self.nav.setStyleSheet(STYLE)
        col = QVBoxLayout(self.nav)
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(3)
        row = QHBoxLayout()
        self.heading = QLabel(objectName="ResultHeading")
        row.addWidget(self.heading, 1)
        self.ng = _button(row, translate("仅看 NG"), self.filter_items, text=True)
        self.ng.setCheckable(True)
        col.addLayout(row)
        self.items = QListWidget(objectName="ResultList")
        self.items.setMinimumHeight(30)
        self.items.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.items.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.items.itemClicked.connect(lambda item: self.reveal(item.data(Qt.UserRole)))
        col.addWidget(self.items, 1)
        self.nav.setMaximumHeight(320)
        board.content_widget.layout().addWidget(self.nav, 1)
        self.nav.hide()

    def filter_items(self):
        for i in range(self.items.count()):
            item = self.items.item(i)
            item.setHidden(self.ng.isChecked() and self.verdicts.get(item.data(Qt.UserRole)) is not False)

    def highlight(self, key):
        if key in self.rows:
            self.items.setCurrentRow(self.rows[key])

    def color(self, key):
        return QColor("#00815c" if self.verdicts[key] else "#c83142")

    def _fill_navigation(self):
        self.items.clear()
        self.rows = {}
        for key, title in self.titles.items():
            item = QListWidgetItem(title)
            item.setToolTip(title)
            item.setData(Qt.UserRole, key)
            if key in self.verdicts:
                item.setForeground(self.color(key))
                item.setText(("OK   " if self.verdicts[key] else "NG   ") + title)
            self.rows[key] = self.items.count()
            self.items.addItem(item)
        n = sum(not value for value in self.verdicts.values())
        self.heading.setText(translate("结果导航") + (f"   ·   {n} NG" if n else ""))
        self.ng.setVisible(bool(n))
        if not n:
            self.ng.setChecked(False)
        self.filter_items()

    def _snapshot(self):
        for splitter, node in self.splitters:
            sizes = splitter.sizes()
            if all(sizes):
                node["sizes"] = sizes
        for window in self.floats:
            rect = window.normalGeometry() if window.isMaximized() or window.isMinimized() else window.geometry()
            if rect.isValid():
                window.node["rect"] = list(rect.getRect())

    def save(self):
        if not self.state:
            return
        self._snapshot()
        try:
            atomic_json(self.path, self.state)
            self.save_button.setText(translate("已保存"))
        except OSError:
            logging.exception("Saving the result layout failed")
            self.save_button.setText(translate("保存失败"))
        self.save_timer.start(1800)

    def _dispose_containers(self):
        self.zoomed = None
        self.indicator = None
        for page in self.pages.values():
            page.hide()
            page.setParent(self, Qt.Widget)
        for window in self.floats:
            window.hide()
            window.deleteLater()
        if self.root is not None:
            self.root.hide()
            self.column.removeWidget(self.root)
            self.root.deleteLater()
        self.root = None
        self.floats.clear()
        self.panes.clear()
        self.splitters.clear()

    def clear_results(self):
        if self.state is None:
            return
        self._snapshot()
        self.sessions[self.path] = self.state
        self.state = None
        self._dispose_containers()
        for key in list(self.pages):
            if key != WAVE:
                self.pages.pop(key).deleteLater()
        self.nav.hide()
        self.tools.hide()
        self.column.addWidget(self.pages[WAVE], 1)
        self.pages[WAVE].show()

    def present(self, windows, results, config, user):
        self.clear_results()
        if not windows:
            return
        identity = json.dumps([user, os.path.normcase(os.path.abspath(config or "."))])
        self.path = user_root() / "result-layouts" / (hashlib.sha256(identity.encode()).hexdigest() + ".json")
        self.titles = {WAVE: translate("时域波形")}
        self.verdicts = {}
        for key, page in windows.items():
            self.pages[key] = page
            self.titles[key] = page.windowTitle() or key
            value = results.get(self.titles[key], results.get(key))
            if value is not None:
                self.verdicts[key] = bool(value[0])
            page.setParent(self, Qt.Widget)
            header = page.layout().menuBar() if page.layout() else None
            if isinstance(header, DialogTitleBar):
                page.removeEventFilter(header)
                header.grip.hide()
                header.hide()
                header.setFixedHeight(0)
                page.setContentsMargins(0, 0, 0, 0)
                page.layout().setContentsMargins(0, 0, 0, 0)
                page.setStyleSheet(RESULT + 'QWidget[analysisResult="true"] {background:white; border:none;}')
        self._fill_navigation()
        self.nav.show()
        self.tools.show()
        initial = next((key for key in windows if self.verdicts.get(key) is False), next(iter(windows)))
        state = self.sessions.get(self.path)
        if state is None:
            try:
                state = json.loads(self.path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                pass
            except (ValueError, OSError, RecursionError):
                logging.warning("Could not read saved layout. Using merged tabs.")
        self.state = reconcile(state, list(self.pages), initial)
        self._render()

    def _build(self, node):
        if "tabs" in node:
            pane = _Pane(self, node)
            self.panes.append(pane)
            return pane
        splitter = QSplitter(Qt.Horizontal if node["axis"] == "h" else Qt.Vertical)
        splitter.setObjectName("ResultSplit")
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(6)
        for child in node["children"]:
            splitter.addWidget(self._build(child))
        splitter.setSizes(node["sizes"])
        self.splitters.append((splitter, node))
        return splitter

    def _render(self):
        self.setUpdatesEnabled(False)
        try:
            self._dispose_containers()
            self.state = reconcile(self.state, list(self.pages), WAVE)
            for node in list(self.state["floats"]):
                rect = QRect(*node["rect"])
                if not any(screen.availableGeometry().contains(rect.topLeft()) for screen in QApplication.screens()):
                    next(groups(self.state["root"]))["tabs"].extend(node["tabs"])
                    self.state["floats"].remove(node)
            self.root = self._build(self.state["root"])
            self.column.addWidget(self.root, 1)
            self.root.show()
            for node in self.state["floats"]:
                window = _Float(self, node)
                self.floats.append(window)
                self.panes.append(window.pane)
                window.show()
            self.highlight(self.panes[0].node["active"])
        finally:
            self.setUpdatesEnabled(True)

    def arrange(self, mode):
        # Invert the round-robin distribution so a second click keeps the same charts.
        rows = zip_longest(*(pane.node["tabs"] for pane in self.panes))
        keys = [key for row in rows for key in row if key is not None]
        # Prefer analysis charts over the waveform and summary for comparisons.
        if mode != "merge":
            keys.sort(key=lambda key: key in (WAVE, SUMMARY))
        root = preset(mode, keys)
        if mode == "merge":
            root["active"] = self.panes[0].node["active"]
        self.state.update(root=root, floats=[])
        self._render()

    def reveal(self, key):
        self.unzoom()
        if key in self.state["hidden"]:
            self._snapshot()
            self.state["hidden"].remove(key)
            node = self.panes[0].node
            node["tabs"].append(key)
            node["active"] = key
            self._render()
            return
        for pane in self.panes:
            if key in pane.node["tabs"]:
                pane.bar.setCurrentIndex(pane.node["tabs"].index(key))
                if pane.floating:
                    window = pane.window()
                    if window.isMinimized():
                        window.showNormal()
                    window.raise_()
                    window.activateWindow()
                return

    def recall(self, node):
        self._snapshot()
        self.state["floats"].remove(node)
        target = self.panes[0].node
        target["tabs"].extend(node["tabs"])
        target["active"] = node["active"]
        self._render()

    def unzoom(self):
        if self.zoomed:
            for splitter, node in self.splitters:
                splitter.widget(0).show()
                splitter.widget(1).show()
                splitter.setSizes(node["sizes"])
            self.zoomed = None

    def zoom(self, pane):
        if pane.floating:
            window = pane.window()
            window.showNormal() if window.isMaximized() else window.showMaximized()
        elif self.zoomed:
            self.unzoom()
        elif self.splitters:
            self._snapshot()
            self.zoomed = pane
            child = pane
            while child is not self.root:
                parent = child.parentWidget()
                parent.widget(1 - parent.indexOf(child)).hide()
                child = parent

    def move_tab(self, source, target, side, index=None, pos=None):
        if source not in self.panes:
            return
        node = source.node
        key = node["active"]
        if not source.can_remove and (side in ("hide", "float") or target.floating):
            return
        if source is target and len(node["tabs"]) == 1:
            return
        self._snapshot()
        old = node["tabs"].index(key)
        node["tabs"].remove(key)
        if node["tabs"]:
            node["active"] = node["tabs"][min(old, len(node["tabs"]) - 1)]
        if side == "float":
            rect = QRect(pos or self.mapToGlobal(QPoint(32, 48)), QSize(680, 500))
            screen = QApplication.screenAt(rect.topLeft()) or self.screen()
            area = screen.availableGeometry()
            rect.setSize(rect.size().boundedTo(area.size()))
            rect.moveLeft(max(area.left(), min(rect.left(), area.right() - rect.width() + 1)))
            rect.moveTop(max(area.top(), min(rect.top(), area.bottom() - rect.height() + 1)))
            self.state["floats"].append(dict(group([key]), rect=list(rect.getRect())))
        elif side == "hide":
            self.state["hidden"].append(key)
        elif side == "center":
            tabs = target.node["tabs"]
            if index is None:
                index = len(tabs)
            elif source is target and old < index:
                index -= 1
            tabs.insert(index, key)
            target.node["active"] = key
        else:
            children = [dict(target.node), group([key])]
            if side in ("left", "top"):
                children.reverse()
            target.node.clear()
            target.node.update(split("h" if side in ("left", "right") else "v", *children))
        self._render()

    def _drop_zone(self, source, pos):
        for pane in reversed(self.panes):
            if not pane.isVisible() or pane.window().isMinimized():
                continue
            if pane is source and source.floating and source.bar.count() == 1:
                continue
            point = pane.mapFromGlobal(pos)
            rect = pane.rect()
            if not rect.contains(point):
                continue
            bar = pane.bar
            local = bar.mapFromGlobal(pos)
            if bar.rect().contains(local):
                index = bar.tabAt(local)
                if index < 0:
                    index = bar.count()
                elif local.x() > bar.tabRect(index).center().x():
                    index += 1
                x = bar.tabRect(index).left() if index < bar.count() else bar.tabRect(index - 1).right()
                return pane, "center", index, QRect(bar.x() + x, bar.y(), 4, bar.height())
            side = "center"
            if not pane.floating and (source is not pane or bar.count() > 1):
                x, y = point.x() / rect.width(), point.y() / rect.height()
                distance, edge = min((x, "left"), (1-x, "right"), (y, "top"), (1-y, "bottom"))
                if distance < 0.25:
                    side = edge
                    if side in ("left", "right"):
                        rect.setWidth(rect.width() // 2)
                        if side == "right":
                            rect.moveRight(pane.width() - 1)
                    else:
                        rect.setHeight(rect.height() // 2)
                        if side == "bottom":
                            rect.moveBottom(pane.height() - 1)
            return pane, side, None, rect
        return None, "float", None, None

    def drag(self, source, pos, finish=False):
        if source not in self.panes:
            return
        if self.indicator:
            self.indicator.hide()
        target, side, index, rect = self._drop_zone(source, pos)
        if source.floating and source.bar.count() == 1:
            source.window().setWindowOpacity(1.0 if finish else 0.24)
        if finish:
            self.move_tab(source, target, side, index, pos)
        elif target:
            if self.indicator is None:
                self.indicator = QFrame(target)
                self.indicator.setAttribute(Qt.WA_TransparentForMouseEvents)
                self.indicator.setStyleSheet("background: rgba(40,112,235,40); border: 2px solid #397eee;")
            self.indicator.setParent(target)
            self.indicator.setGeometry(rect)
            self.indicator.raise_()
            self.indicator.show()
