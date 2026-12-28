"""Station mappings editor. Mutates only the dialog's unsaved draft."""
from PyQt5.QtWidgets import QStyle, QStyleOptionComboBox
from ui.appearance.typography import stylesheet
from PyQt5.QtCore import Qt, QSize, QSignalBlocker, pyqtSignal
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QSpinBox, QPushButton,
    QTableWidget, QTableWidgetItem, QLineEdit, QComboBox, QHeaderView, QMessageBox, QToolButton, QListView,
)
from ui.i18n import tr
from ui.i18n.display import hardware_channel_label
from ui.i18n.recording import recording_message
from base.product_test.config_model import input_bindings, new_channel, resize_stations, SIGNAL_TYPES
from consts.running_consts import DEFAULT_DIR
from consts.vkinging_consts import VE_BACKEND, VE_RANGE_INDEX_CONFIG_KEY, VE_RANGE_LABELS
from ui.product_test.station_selector import _PortSelectorBar, _PortTabScrollArea
from ui.product_test.style import CONTROL_STYLE, SELECTOR_STYLE, REMOVE_BUTTON_STYLE, TABLE_STYLE
from ui.confirmation_message_box import ConfirmationMessageBox


class StationEditor(QWidget):
    changed = pyqtSignal()

    def __init__(self, hardware_provider, parent=None):
        super().__init__(parent)
        self.hardware_provider = hardware_provider
        self.project = None
        self.loading = False
        self.count = QSpinBox()
        self.count.setRange(1, 9999)
        self.count.setMinimumWidth(120)
        self.tabs = _PortSelectorBar()
        self.tabs.setObjectName("productProjectPortTabs")
        self.tabs.setMinimumHeight(36)
        self.scroll = _PortTabScrollArea(self.tabs)
        self.scroll.setObjectName("productProjectPortScrollArea")
        self.title = QLabel(tr("通道映射"))
        self.add_button = QPushButton(tr("+ 添加通道"))
        self.current_device_label = QLabel()
        self.current_device_label.setWordWrap(True)
        self.hardware_hint = QLabel()
        self.hardware_hint.setTextFormat(Qt.PlainText)
        self.hardware_hint.setWordWrap(True)
        self.hardware_hint.setStyleSheet("color: #9A6700;")
        self.hardware_hint.hide()
        self.table = QTableWidget(0, 6)
        self.table.setObjectName("productProgramTable")
        self.table.setStyleSheet(stylesheet(TABLE_STYLE))
        self.table.setAlternatingRowColors(True)
        self.table.setHorizontalHeaderLabels([tr('WAV通道'), tr('通道名称'), tr('信号类型'), tr('硬件通道'), tr('输入量程'), ""])
        self.table.horizontalHeaderItem(5).setToolTip(tr('移除通道'))
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Fixed)
        self.table.setColumnWidth(5, 46)
        self.table.setColumnWidth(4, 140)
        self.table.setColumnHidden(4, True)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setColumnWidth(2, 180)
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(44)
        self.table.horizontalHeader().setMinimumHeight(38)
        self.table.setColumnWidth(1, 150)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 4, 12, 4)
        layout.setSpacing(9)
        bar = QHBoxLayout()
        bar.setSpacing(10)
        bar.addWidget(QLabel(tr('工位数量：')))
        bar.addWidget(self.count)
        bar.addWidget(self.scroll, 1)
        layout.addLayout(bar)
        tools = QHBoxLayout()
        tools.addWidget(self.title)
        tools.addStretch()
        tools.addWidget(self.add_button)
        layout.addLayout(tools)
        layout.addWidget(self.current_device_label)
        layout.addWidget(self.hardware_hint)
        layout.addWidget(self.table)
        self.count.valueChanged.connect(self._resize)
        self.tabs.currentChanged.connect(self._show_station)
        self.tabs.tabTextEdited.connect(self._rename)
        self.add_button.clicked.connect(self._add)

    def set_project(self, project):
        self.loading = True
        self.project = project
        while self.tabs.count():
            self.tabs.removeTab(self.tabs.count() - 1)
        for station in project["stations"]:
            self.tabs.addTab(station["station_name"])
        self.count.setValue(len(project["stations"]))
        self.loading = False
        self.scroll.sync_content_width()
        self.tabs.setCurrentIndex(0)
        self._show_station(0)

    def _resize(self, count):
        if self.loading or self.project is None:
            return
        old = len(self.project["stations"])
        if count < old and QMessageBox.question(
                self, tr('减少工位'), tr('移除最后 {value0} 个工位及其通道映射，并清理工况中的工位引用。工况本身保留。').format(value0=old - count),
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            self.count.blockSignals(True)
            self.count.setValue(old)
            self.count.blockSignals(False)
            return
        resize_stations(self.project, count)
        for number, station in enumerate(self.project["stations"][old:], start=old + 1):
            station["station_name"] = tr('工位{value0}').format(value0=number)
        self.set_project(self.project)
        self.changed.emit()

    def _rename(self, index, name):
        if self.loading or self.project["stations"][index]["station_name"] == name:
            return
        self.project["stations"][index]["station_name"] = name
        self.tabs.setTabText(index, name)
        if index == self.tabs.currentIndex():
            self._set_mapping_title(name)
        self._refresh_hardware_choices()
        self.changed.emit()

    def _set_mapping_title(self, name):
        self.title.setText(tr('{value0} · 通道映射').format(value0=name))

    def _show_station(self, index):
        if self.loading or self.project is None or index < 0:
            return
        station = self.project["stations"][index]
        self._set_mapping_title(station['station_name'])
        self.table.setRowCount(0)
        self._hardware_state = self.hardware_provider()
        for row, channel in enumerate(station["channels"]):
            self.table.insertRow(row)
            item = QTableWidgetItem(tr('第 {value0} 通道').format(value0=row + 1))
            item.setFlags(item.flags() & ~Qt.ItemIsEditable)
            self.table.setItem(row, 0, item)
            name = QLineEdit(channel["channel_name"])
            name.setStyleSheet(stylesheet(CONTROL_STYLE))
            name.textEdited.connect(lambda value, c=channel: self._set(c, "channel_name", value))
            self._set_cell_control(row, 1, name)
            signal = QComboBox()
            signal.setStyleSheet(stylesheet(SELECTOR_STYLE))
            signal.addItem(tr('请选择信号类型'), "")
            for key, label in SIGNAL_TYPES.items():
                signal.addItem(tr(label), key)
            signal.setCurrentIndex(signal.findData(channel["signal_type"]))
            signal.currentIndexChanged.connect(lambda _, c=channel, combo=signal: self._set(c, "signal_type", combo.currentData()))
            self._set_cell_control(row, 2, signal)
            hardware = QComboBox()
            hardware.setView(QListView())
            hardware.setStyleSheet(stylesheet(
                SELECTOR_STYLE + "QComboBox QAbstractItemView::item { min-height: 28px; padding: 2px 8px; }"
            ))
            hardware.activated[int].connect(
                lambda _, c=channel, combo=hardware: self._set(c, "hardware_channel", combo.currentData().copy())
            )
            hardware.currentIndexChanged.connect(lambda _, combo=hardware: combo.setToolTip(combo.currentData(Qt.ToolTipRole) or ""))
            self._set_cell_control(row, 3, hardware)
            voltage = QComboBox()
            voltage.setStyleSheet(stylesheet(SELECTOR_STYLE))
            for index, label in enumerate(VE_RANGE_LABELS):
                voltage.addItem(label, index)
            voltage.setCurrentIndex(voltage.findData(channel.get(VE_RANGE_INDEX_CONFIG_KEY, 0)))
            voltage.currentIndexChanged.connect(
                lambda _, c=channel, combo=voltage: self._set(c, VE_RANGE_INDEX_CONFIG_KEY, combo.currentData())
            )
            self._set_cell_control(row, 4, voltage)
            remove = QToolButton()
            remove.setIcon(QIcon(DEFAULT_DIR + "ui/ui_pic/main_window_pic/close.svg"))
            remove.setIconSize(QSize(12, 12))
            remove.setFixedWidth(28)
            remove.setToolTip(tr('移除此通道：WAV 第 {value0} 通道').format(value0=row + 1))
            if len(station["channels"]) == 1:
                remove.setEnabled(False)
                remove.setToolTip(tr('每个工位至少保留一个通道'))
            remove.setAccessibleName(tr('移除 WAV 第 {value0} 通道').format(value0=row + 1))
            remove.setStyleSheet(stylesheet(REMOVE_BUTTON_STYLE))
            remove.clicked.connect(lambda _, r=row: self._remove(r))
            self._set_cell_control(row, 5, remove)
        self._refresh_hardware_choices()
        self._refresh_ranges()
        self._update_hardware_hint()
        visible_rows = min(4, max(1, self.table.rowCount()))
        self.table.setFixedHeight(
            self.table.horizontalHeader().minimumHeight()
            + visible_rows * self.table.verticalHeader().defaultSectionSize()
            + 2 * self.table.frameWidth()
        )
        self._fit_signal_type_column()

    def showEvent(self, event):
        super().showEvent(event)
        self._fit_signal_type_column()

    def _fit_signal_type_column(self):
        # Measure after the parent theme is applied, including the arrow and padding.
        width = 180
        for row in range(self.table.rowCount()):
            cell = self.table.cellWidget(row, 2)
            combo = cell.findChild(QComboBox)
            combo.ensurePolished()
            option = QStyleOptionComboBox()
            combo.initStyleOption(option)
            text_rect = combo.style().subControlRect(
                QStyle.CC_ComboBox, option, QStyle.SC_ComboBoxEditField, combo)
            text_width = max(combo.fontMetrics().horizontalAdvance(combo.itemText(i))
                             for i in range(combo.count()))
            margins = cell.layout().contentsMargins()
            cell_inset = max(0, self.table.columnWidth(2) - cell.width())
            width = max(width, text_width + combo.width() - text_rect.width()
                        + margins.left() + margins.right() + cell_inset + 2)
        self.table.setColumnWidth(2, width)

    def _set_cell_control(self, row, column, control):
        cell = QWidget()
        layout = QHBoxLayout(cell)
        layout.setContentsMargins(4, 0, 4, 0)
        control.setFixedHeight(30)
        layout.addWidget(control)
        layout.setAlignment(control, Qt.AlignVCenter)
        self.table.setCellWidget(row, column, cell)

    def _refresh_ranges(self):
        current = self._hardware_state.device_ref or ""
        station = self.project["stations"][self.tabs.currentIndex()]
        visible = current.startswith(VE_BACKEND + ":")
        for row, channel in enumerate(station["channels"]):
            ref = channel["hardware_channel"]["device_ref"]
            bound_vk = ref.startswith(VE_BACKEND + ":")
            visible = visible or (not current and bound_vk)
            cell = self.table.cellWidget(row, 4)
            combo = cell.findChild(QComboBox)
            with QSignalBlocker(combo):
                combo.setCurrentIndex(combo.findData(channel.get(VE_RANGE_INDEX_CONFIG_KEY, 0)))
            cell.setEnabled(bound_vk and (not current or current == ref))
        self.table.setColumnHidden(4, not visible)

    def _set(self, channel, key, value):
        channel[key] = value
        if key == "hardware_channel":
            if value["device_ref"].startswith(VE_BACKEND + ":"):
                channel.setdefault(VE_RANGE_INDEX_CONFIG_KEY, 0)
            else:
                channel.pop(VE_RANGE_INDEX_CONFIG_KEY, None)
            self._refresh_hardware_choices()
            self._refresh_ranges()
        if key in ("hardware_channel", "channel_name"):
            self._update_hardware_hint()
        self.changed.emit()

    def _update_hardware_hint(self):
        station = self.project["stations"][self.tabs.currentIndex()]
        state = self._hardware_state
        status = {"ready": tr("就绪"), "preparing": tr("正在准备"), "unavailable": tr("设备不可用"),
                  "unselected": tr("未选择输入设备"), "closed": tr("应用正在退出")}[state.status]
        self.current_device_label.setText(tr('当前录制设备：{device}（{status}）').format(device=state.device_name or '—', status=status))
        self.current_device_label.setToolTip(recording_message(state.detail))
        affected = []
        reasons = set()
        for row, channel in enumerate(station["channels"], 1):
            reason = state.binding_status(channel["hardware_channel"])
            if reason:
                affected.append(channel["channel_name"].strip() or tr("WAV 第 {row} 通道").format(row=row))
                reasons.add(reason)
        self.hardware_hint.setVisible(bool(affected))
        if not affected:
            return
        names = tr("、").join(affected[:3])
        if len(affected) > 3:
            names += tr(" 等 {count} 个通道").format(count=len(affected))
        if state.status != "ready":
            message = tr("{names} 的硬件通道暂时无法确认。").format(names=names)
        else:
            if reasons == {"未选用"}:
                message = tr("{names} 绑定了其他设备。").format(names=names)
            elif reasons == {"通道未勾选或不可用"}:
                message = tr("{names} 绑定的输入通道当前不可用。").format(names=names)
            else:
                message = tr("{names} 的硬件通道需要重新确认。").format(names=names)
            if state.channels:
                message += tr("请在下表的“硬件通道”列重新选择输入。")
            else:
                message += tr("当前设备没有可选输入。")
        self.hardware_hint.setText(message)

    def _refresh_hardware_choices(self):
        stations = self.project["stations"]
        occupied = {index: (name, number) for ref, index, name, number in input_bindings(stations)
                    if self._hardware_state.matches(ref)}
        for row, channel in enumerate(stations[self.tabs.currentIndex()]["channels"]):
            combo = self.table.cellWidget(row, 3).findChild(QComboBox)
            self._populate_hardware(combo, channel, occupied)

    def _populate_hardware(self, combo, channel, occupied):
        # Device events update only this selector, never the unsaved channel mapping.
        hw = channel["hardware_channel"]
        current = hw["physical_channel_index"] if self._hardware_state.matches(hw["device_ref"]) else None
        with QSignalBlocker(combo):
            combo.hidePopup()
            combo.clear()
            combo.addItem(tr("请选择硬件通道"), {"device_ref": "", "physical_channel_index": 0})
            for entry in self._hardware_state.hardware_channels():
                index = entry["physical_channel_index"]
                taken = index != current and index in occupied
                if taken:
                    name, number = occupied[index]
                    label = tr("In{number}（{station} · CH{channel} 已使用）").format(
                        number=index + 1, station=name, channel=number)
                elif entry.get("device_name"):
                    label = hardware_channel_label(entry["label"], index)
                else:
                    label = tr("{device} / 输入通道 {number}").format(
                        device=tr("设备名称未提供"), number=index + 1)
                combo.addItem(label, {key: value for key, value in entry.items() if key != "label"})
                combo.setItemData(combo.count() - 1, label, Qt.ToolTipRole)
                if taken:
                    combo.model().item(combo.count() - 1).setEnabled(False)
            selected = 0 if not hw["device_ref"] else -1
            if current is not None:
                selected = next((i for i in range(1, combo.count())
                                 if combo.itemData(i)["physical_channel_index"] == hw["physical_channel_index"]), -1)
            if selected < 0:
                name = hw.get("device_name", tr("设备名称未保存"))
                status = self._hardware_state.binding_status(hw)
                label = tr("{device} / 输入通道 {number}").format(
                    device=name, number=hw["physical_channel_index"] + 1)
                if status:
                    label = tr("{label}（{status}）").format(label=label, status=tr(status))
                combo.addItem(label, hw.copy())
                selected = combo.count() - 1
                combo.model().item(selected).setEnabled(False)
                combo.setItemData(selected, combo.itemText(selected), Qt.ToolTipRole)
            combo.setCurrentIndex(selected)
            combo.setToolTip(combo.currentData(Qt.ToolTipRole) or "")

    def refresh_hardware_state(self):
        if self.project is None or self.loading:
            return
        state = self.hardware_provider()
        if state == self._hardware_state:
            return
        self._hardware_state = state
        self._refresh_hardware_choices()
        self._refresh_ranges()
        self._update_hardware_hint()

    def _add(self):
        index = self.tabs.currentIndex()
        channels = self.project["stations"][index]["channels"]
        channels.append(new_channel(len(channels) + 1))
        self._show_station(index)
        self.changed.emit()

    def _remove(self, row):
        index = self.tabs.currentIndex()
        station = self.project["stations"][index]
        if len(station["channels"]) <= 1:
            return
        has_queue = any(station["station_id"] in c["applicable_station_ids"] and c["test_queue"]
                        for c in self.project["conditions"])
        channel = station["channels"][row]
        message = tr('移除“{value0}”的 {value1}（WAV 第 {value2} 通道）？').format(value0=station['station_name'], value1=channel['channel_name'], value2=row + 1)
        if row == len(station["channels"]) - 1:
            impact = ""
        else:
            impact = tr('后续 WAV 通道序号将前移一位。')
        if has_queue:
            impact = (impact + "\n" if impact else "") + tr('移除后，请检查测试队列的通道选择。')
        prompt = ConfirmationMessageBox(
            self, tr('移除通道'), message, QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        prompt.setTextFormat(Qt.PlainText)
        prompt.setInformativeText(impact)
        prompt.button(QMessageBox.Yes).setText(tr('移除通道'))
        result = prompt.exec_()
        prompt.deleteLater()
        if result != QMessageBox.Yes:
            return
        del station["channels"][row]
        self._show_station(index)
        self.changed.emit()
