
import os
import sqlite3
import time
import sys
import textwrap
import wave
from datetime import datetime
from pathlib import Path

from base.workbench_audio_paths import UNLABELED, classified_audio_root
from base.workbench_recording_relocation import checked_recording_path, relocation_journal

from PyQt5.QtCore import QEvent, QItemSelectionModel, Qt, QTimer
from PyQt5.QtGui import QStandardItem
from PyQt5.QtWidgets import (
    QPushButton,
    QProgressDialog,
    QMessageBox,
    QFileDialog,
    QApplication,
    QLabel,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QHeaderView,
    QAbstractItemView,
    QComboBox,
    QStyledItemDelegate,
    QStyleOptionComboBox,
    QStyle,
)
from scipy.io import wavfile as scipy_wavfile

from ui.i18n import tr
from ui.i18n.recording import archive_error, deletion_error
from base.audio_record_delete import (
    count_audio_deletion_files, delete_audio_recordings, deletion_wav_path, plan_audio_record_deletion,
)
from base.audio_record_filter import filter_audio_records, parse_archive_audio_filter_metadata
from base.audio_record_package import (
    audio_record_mutation_paths, collect_audio_package_files, package_input_names, select_audio_package_files,
)
from base.log_manager import LogManager
from base.manual_audio_label import change_audio_label, recover_manual_audio_labels
from base.audio_label_repository import AudioLabelUpdate
from base.workbench_recording_relocation import WavRelocation
from base.playback_controller import PlaybackController
from base.recording_management import RecordingManager
from consts import error_code, model_consts
from consts.running_consts import DEFAULT_DIR
from ui.archive_audio_delete_dialog import ArchiveAudioDeleteDialog
from ui.archive_audio_filter_dialog import ArchiveAudioFilterDialog
from ui.archive_audio_package_dialog import ArchiveAudioPackageDialog
from ui.archive_audio_analysis_dialog import ArchiveAudioAnalysisDialog
from ui.audio_package_thread import AudioPackageThread
from ui.config_dialog_base import ConfigDialogBase
from ui.dialog_enter_policy import install_dialog_enter_policy
from ui.custom_ui_widget.audio_data_manage_dialog import (
    AudioDataManageDialog,
    extract_audio_file_name,
)


class _LabelDelegate(QStyledItemDelegate):
    """Draw a dropdown without creating a widget for every recording."""

    def __init__(self, view, combo):
        super().__init__(view)
        self._combo = combo

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        size.setWidth(self._combo.sizeHint().width() + 4)
        return size

    def paint(self, painter, option, index):
        combo = self._combo
        box = QStyleOptionComboBox()
        combo.initStyleOption(box)
        box.rect = option.rect.adjusted(2, 1, -2, -1)
        box.state = QStyle.State_Enabled
        box.currentText = str(index.data() or "")
        painter.save()
        painter.setFont(combo.font())
        combo.style().drawComplexControl(QStyle.CC_ComboBox, box, painter, combo)
        combo.style().drawControl(QStyle.CE_ComboBoxLabel, box, painter, combo)
        painter.restore()


class _LabelComboBox(QComboBox):
    def hidePopup(self):
        super().hidePopup()
        self.hide()


class _AudioPackageProgressDialog(QProgressDialog):
    """Keep progress visible until its owner observes the worker finish."""

    def reject(self):
        pass

    def closeEvent(self, event):
        event.ignore()


def confirm_audio_manager_open(parent, incomplete: bool) -> bool:
    dialog = ConfigDialogBase(parent)
    dialog.setWindowTitle(tr("音频数据管理"))
    dialog.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
    dialog.apply_config_dialog_theme("QLabel, QPushButton { font-size: 16px; }")
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(22, 20, 22, 16)
    layout.setSpacing(18)
    question = (tr("本轮测试尚未完成，打开期间无法启动测试，是否继续？") if incomplete
                else tr("打开期间无法启动测试，是否继续？"))
    layout.addWidget(QLabel(question))
    buttons = QHBoxLayout()
    buttons.addStretch()
    cancel = QPushButton(tr("取消"))
    proceed = QPushButton(tr("继续打开"))
    buttons.addWidget(cancel)
    buttons.addWidget(proceed)
    layout.addLayout(buttons)
    cancel.clicked.connect(dialog.reject)
    proceed.clicked.connect(dialog.accept)
    cancel.setDefault(True)
    cancel.setFocus()
    dialog.setFixedSize(dialog.sizeHint())
    try:
        return dialog.exec_() == dialog.Accepted
    finally:
        dialog.deleteLater()


class ArchiveAudioDataDialog(AudioDataManageDialog):

    def __init__(self, logger: LogManager, *, raw_audio_csv_service=None, recording_service=None,
                 is_relocating=None, is_saving=None, label_changed=None, waveform_colors=None):
        self._waveform_colors = waveform_colors
        # Standalone managers explicitly have no application recording/CSV owner.
        self.raw_audio_csv_service = raw_audio_csv_service
        self.recording_service = recording_service
        self._is_relocating = is_relocating
        self._is_saving = is_saving
        self._label_changed = label_changed
        self._audio_filter_cache = {}
        self._package_thread = None
        self._package_mutation_permit = None
        self._wav_play_permit = None
        self._barcode_col = 3
        self._barcode_column_width = 200
        self._play_btn_col = 7
        self._analysis_btn_col = 8
        self._analysis_dialog = None
        self._play_text = tr('播放')
        self._stop_text = tr('停止')
        self._is_desc_order = False
        self._play_col_debounce_ms = 250
        self._play_col_last_action_ts = 0.0
        self._current_playing_row = None
        self._current_playing_file = None
        self._audio_duration_cache = dict()
        self._playback_started_monotonic = None
        self._current_playing_total_sec = 0.0
        self._last_remaining_display_sec = None
        self._status_row_widget = None
        # Base __init__ will trigger load_audio_data_to_view(), which may reset this label.
        # Create it early to avoid attribute access before init_ui() runs.
        self.remaining_time_label = QLabel()
        self._is_switching_playback = False
        self._playback_poll_timer = None
        self.playback_controller = PlaybackController()
        # Hover hand cursor only; no hover color logic.
        super(ArchiveAudioDataDialog, self).__init__(logger)
        self._playback_poll_timer = QTimer(self)
        self._playback_poll_timer.setInterval(150)
        self._playback_poll_timer.timeout.connect(self._on_playback_poll_timeout)
        # removed blink/flash logic for play column
        self.order_btn = QPushButton(tr(' 倒  序 '))
        self.package_btn = QPushButton(tr(' 打  包 '))
        self.delete_btn = QPushButton(tr(' 删  除 '))

        self.set_h_header([
            "", tr('文件名称'), tr('产品型号'), tr('条形码'), tr('音频标签'),
            tr('采样率'), tr('录音时间'), tr('播放'), tr('分析结果'),
        ])
        self.horizontalHeader().setSectionsClickable(False)
        self.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.horizontalHeader().setSectionResizeMode(2, QHeaderView.Fixed)
        self.data_view.setColumnWidth(2, 120)
        self.horizontalHeader().setSectionResizeMode(self._barcode_col, QHeaderView.Fixed)
        self.data_view.setColumnWidth(self._barcode_col, self._barcode_column_width)
        self.data_view.setWordWrap(False)
        self.data_view.setTextElideMode(Qt.ElideRight)

        # 而是在模型里放“播放/停止”文本项，并用 view.clicked 响应点击。
        self.data_view.clicked.connect(self._on_data_view_clicked)
        self._label_combo = _LabelComboBox(self.data_view.viewport())
        arrow = DEFAULT_DIR + "ui/ui_analysis_config/assets/combobox_down_arrow.svg"
        self._label_combo.setStyleSheet(
            "QComboBox { font: 16px 'Segoe UI'; padding: 0 2px; }"
            "QComboBox::drop-down { width: 14px; }"
            f'QComboBox::down-arrow {{ image: url("{arrow}"); }}'
        )
        self._label_combo.addItems(("OK", "NG", UNLABELED))
        self._label_delegate = _LabelDelegate(self.data_view, self._label_combo)
        self.data_view.setItemDelegateForColumn(4, self._label_delegate)
        self.data_view.resizeColumnToContents(4)
        self._label_combo.hide()
        self._label_combo.activated[str].connect(self._apply_selected_label)
        self._label_record_id = None
        self.data_view.setMouseTracking(True)
        self.data_view.viewport().installEventFilter(self)

        self._update_order_button_text()
        self.init_ui()
        install_dialog_enter_policy(self, None)

    def init_base_ui(self):
        # The base initializer reads the library and builds the table once.
        try:
            recover_manual_audio_labels(self.recording_manager.db_path, application_root=DEFAULT_DIR)
        except (OSError, sqlite3.Error, ValueError) as error:
            QMessageBox.warning(self, tr("录音恢复失败"), tr('请检查录音文件和数据库：{error}').format(error=archive_error(error)))
        super().init_base_ui()

    def _refresh_audio_filter_metadata(self):
        previous = self._audio_filter_cache
        current = {}
        for row in self.all_audio_data:
            cached = previous.get(row[0])
            metadata = (
                cached[1] if cached is not None and cached[0] == row[1]
                else parse_archive_audio_filter_metadata(row[1])
            )
            current[row[0]] = (row[1], metadata)
        self._audio_filter_cache = current
        return {identifier: entry[1] for identifier, entry in current.items()}

    def load_all_audio_data(self):
        super().load_all_audio_data()
        self._refresh_audio_filter_metadata()

    def create_filter_dialog(self, filter_config):
        return ArchiveAudioFilterDialog(
            self.all_audio_data, self._refresh_audio_filter_metadata(),
            filter_config, parent=self,
        )

    def filter_audio_data_at_filter_config(self, filter_config):
        self.filter_audio_data = filter_audio_records(
            self.all_audio_data, self._refresh_audio_filter_metadata(), filter_config,
        )

    def apply_wav_relocation(self, job):
        self._apply_archive_update(job.record, job.new_db_path)

    def apply_audio_label_update(self, update):
        self._apply_archive_update(update, None)

    def _apply_archive_update(self, update, new_path):
        """Apply a committed label without reloading or interrupting visible audio."""
        for position, record in enumerate(self.all_audio_data):
            if record[0] == update.audio_data_id:
                break
        else:
            return

        def normalized_path(path):
            absolute = path if os.path.isabs(path) else os.path.join(DEFAULT_DIR, path)
            return os.path.normcase(RecordingManager.normalize_audio_path_for_db(absolute))

        if normalized_path(record[1]) != normalized_path(update.file_path):
            return

        if new_path is None:
            new_path = record[1]
        previous_rows = list(self.filter_audio_data if self.is_filter_flag else self.all_audio_data)
        self.all_audio_data[position] = record[:1] + (new_path,) + record[2:5] + (update.label,) + record[6:]
        self.filter_audio_data_at_filter_config(self.filter_config)
        rows = self.filter_audio_data if self.is_filter_flag else self.all_audio_data
        previous_ids = [row[0] for row in previous_rows]
        row_by_id = {row[0]: i for i, row in enumerate(rows)}
        checked_ids = {row[0] for row in self.select_wave_data.values()}
        playing_id = (previous_rows[self._current_playing_row][0]
                      if self._current_playing_row is not None else None)

        if previous_ids != [row[0] for row in rows]:
            self._sync_audio_label_rows(previous_ids, rows, checked_ids)
        elif update.audio_data_id in row_by_id:
            row = row_by_id[update.audio_data_id]
            self.model().item(row, 4).setText(update.label)
            self.model().item(row, self._analysis_btn_col).setData((update.audio_data_id, new_path), Qt.UserRole)

        self.select_wave_data = {str(i): row for i, row in enumerate(rows) if row[0] in checked_ids}
        self.all_select_flag = bool(rows) and len(self.select_wave_data) == len(rows)
        self.all_selected_checkbox.setChecked(self.all_select_flag)
        self.set_select_wave_num_text(len(self.select_wave_data))
        if playing_id is not None:
            if playing_id not in row_by_id:
                self._stop_playback_if_needed()
            else:
                self._current_playing_row = row_by_id[playing_id]
                self._set_play_cell_text(self._current_playing_row, True)

    def _sync_audio_label_rows(self, previous_ids, rows, checked_ids):
        """Keep retained items and restore view coordinates after a filter delta."""
        view, model = self.data_view, self.model()
        selection = view.selectionModel()
        selected_cells = [(previous_ids[index.row()], index.column())
                          for index in selection.selectedIndexes()]
        current = view.currentIndex()
        current_cell = ((previous_ids[current.row()], current.column()) if current.isValid() else None)
        top = view.rowAt(0)
        anchor = previous_ids[top] if top >= 0 else None
        offset = view.visualRect(model.index(top, 0)).top() if top >= 0 else 0
        horizontal_scroll = view.horizontalScrollBar().value()
        row_by_id = {row[0]: i for i, row in enumerate(rows)}

        retained_ids = list(previous_ids)
        for i in range(len(retained_ids) - 1, -1, -1):
            if retained_ids[i] not in row_by_id:
                model.removeRow(i)
                del retained_ids[i]
        for i, record in enumerate(rows):
            if i >= len(retained_ids) or retained_ids[i] != record[0]:
                model.insertRow(i, self._audio_row_items(record))
                retained_ids.insert(i, record[0])
                view.resizeRowToContents(i)

        send_signal = view.is_send_signal
        view.is_send_signal = False
        try:
            for i, record in enumerate(rows):
                checkbox = model.item(i, 0)
                state = Qt.Checked if record[0] in checked_ids else Qt.Unchecked
                if checkbox.checkState() != state:
                    checkbox.setCheckState(state)
        finally:
            view.is_send_signal = send_signal

        selection.clearSelection()
        if current_cell is not None and current_cell[0] in row_by_id:
            selection.setCurrentIndex(model.index(row_by_id[current_cell[0]], current_cell[1]),
                                      QItemSelectionModel.NoUpdate)
        else:
            selection.clearCurrentIndex()
        for identifier, column in selected_cells:
            if identifier in row_by_id:
                selection.select(model.index(row_by_id[identifier], column), QItemSelectionModel.Select)
        view.doItemsLayout()
        if anchor in row_by_id:
            view.scrollTo(model.index(row_by_id[anchor], 0), QAbstractItemView.PositionAtTop)
            if view.verticalScrollMode() == QAbstractItemView.ScrollPerPixel:
                view.verticalScrollBar().setValue(view.verticalScrollBar().value() - offset)
        view.horizontalScrollBar().setValue(horizontal_scroll)

    def delete_audio_data_with_id(self, id_list):
        super().delete_audio_data_with_id(id_list)
        self._refresh_audio_filter_metadata()

    def _on_data_view_clicked(self, index):
        if not index.isValid():
            return
        if index.column() == 4:
            self._choose_audio_label(index)
            return
        if index.column() == self._analysis_btn_col:
            self._show_saved_analysis(index)
            return
        if index.column() != self._play_btn_col:
            return
        self._on_play_button_clicked(index.row())

    def _choose_audio_label(self, index):
        rows = self.filter_audio_data if self.is_filter_flag else self.all_audio_data
        if index.row() >= len(rows):
            return
        record = rows[index.row()]
        self._label_record_id = record[0]
        self._label_combo.setCurrentIndex(self._label_combo.findText(str(record[5])))
        self._label_combo.setGeometry(self.data_view.visualRect(index).adjusted(2, 1, -2, -1))
        self._label_combo.show()
        self._label_combo.showPopup()

    def _apply_selected_label(self, label):
        self._label_combo.hide()
        record = next((row for row in self.all_audio_data if row[0] == self._label_record_id), None)
        self._label_record_id = None
        if record is None or label == record[5]:
            return
        source = Path(os.path.abspath(Path(DEFAULT_DIR) / record[1]))
        if self._analysis_dialog is not None or self._package_thread is not None:
            QMessageBox.information(self, tr("提示"), tr("请先关闭分析结果或等待打包完成，再修改标签。"))
            return
        if self._current_playing_file and Path(os.path.abspath(self._current_playing_file)) == source:
            QMessageBox.information(self, tr("提示"), tr("请先停止播放，再修改标签。"))
            return
        if ((self._is_relocating and self._is_relocating(record[0]))
                or self._archive_path_problem(record[0], source)
                or self._is_saving is not None and self._is_saving(source)):
            QMessageBox.information(self, tr("提示"), tr("录音正在保存或归档，请稍后修改标签。"))
            return
        audio = classified_audio_root(source) or source.parent
        target = audio / label / source.name
        ownership = self.raw_audio_csv_service
        permit = ownership.try_acquire_mutation((str(source), str(target))) if ownership else None
        if ownership and permit is None:
            QMessageBox.information(self, tr("提示"), tr("录音文件正在使用，请稍后修改标签。"))
            return
        try:
            new_path = change_audio_label(self.recording_manager.db_path, record[0], record[1], record[5], label,
                                          application_root=DEFAULT_DIR)
            job = WavRelocation(AudioLabelUpdate(record[0], record[1], label), source, target, new_path)
            if self._label_changed is not None:
                self._label_changed(job)
            else:
                self.apply_wav_relocation(job)
        except (OSError, sqlite3.Error, ValueError) as error:
            QMessageBox.warning(self, tr("修改音频标签失败"), archive_error(error))
        finally:
            if permit is not None:
                ownership.release_mutation(permit)

    @staticmethod
    def _has_relocation_journal(record_id, wav):
        audio = classified_audio_root(wav)
        return (audio is not None and wav.parent.name == UNLABELED
                and relocation_journal(audio, record_id).exists())

    def _warn_if_wav_moved_during_archive(self, record_id, wav):
        if not wav.is_file() and ((self._is_relocating and self._is_relocating(record_id))
                                  or self._has_relocation_journal(record_id, wav)):
            problem = tr("这条录音的文件位置尚未更新，请稍后重试。")
        else:
            problem = self._archive_path_problem(record_id, wav)
        if problem:
            QMessageBox.information(self, tr("提示"), problem)
            return True
        return False

    def _archive_path_problem(self, record_id, wav):
        if self._has_relocation_journal(record_id, wav):
            try:
                current = checked_recording_path(record_id, wav, self.recording_manager.db_path)
            except (OSError, ValueError) as error:
                return tr("{label}：{value}").format(label=wav.name, value=archive_error(error))
            if Path(DEFAULT_DIR) / current != wav:
                return tr("{file} 的路径已更新，请刷新列表。").format(file=wav.name)
        return ""

    def _show_saved_analysis(self, index):
        if self._package_thread is not None:
            return
        if self._analysis_dialog is not None:
            self._analysis_dialog.raise_()
            self._analysis_dialog.activateWindow()
            return
        record_id, wav_path = index.data(Qt.UserRole)
        source = Path(DEFAULT_DIR) / wav_path
        if self._warn_if_wav_moved_during_archive(record_id, source):
            return
        ownership = self.raw_audio_csv_service
        permit = None
        if ownership is not None and source.parent.name == UNLABELED and classified_audio_root(source):
            permit = ownership.try_acquire_mutation((str(source),))
            if permit is None:
                QMessageBox.information(self, tr("提示"), tr("录音文件正在使用，请稍后查看分析结果。"))
                return
        try:
            dialog = ArchiveAudioAnalysisDialog(wav_path, self, waveform_colors=self._waveform_colors)
        except Exception:
            if permit is not None:
                ownership.release_mutation(permit)
            raise
        if permit is not None:
            dialog.loader.released.connect(lambda: ownership.release_mutation(permit))
        self._analysis_dialog = dialog
        dialog.setAttribute(Qt.WA_DeleteOnClose)
        dialog.finished.connect(self._analysis_view_finished)
        dialog.open()

    def _analysis_view_finished(self, _result):
        self._analysis_dialog = None

    def init_ui(self):
        self.setWindowTitle(tr('音频数据管理'))
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)

        self.set_bottom_layout()
        self._setup_status_row_with_remaining_label()
        self._set_remaining_label_idle()
        screen = self.screen().availableGeometry()
        self.resize(min(1300, screen.width() - 40), min(520, screen.height() - 60))

    def show_test_interlock_notice(self):
        notice = QLabel(tr("请先关闭音频数据管理窗口，再启动测试。"), self)
        self.layout().insertWidget(0, notice)

    def mousePressEvent(self, a0):
        print(self.size())

    def load_audio_data_to_view(self):
        self._stop_playback_if_needed()
        super().load_audio_data_to_view()
        self._rebuild_play_buttons()

    def show_all_wave(self):
        self._stop_playback_if_needed()
        super().show_all_wave()
        self._rebuild_play_buttons()

    def load_audio_data_to_model(self, audio_data, stimulus_name):
        self.setRowCount(0)
        if not audio_data:
            return set(), set()

        product_model_set = set()
        record_date_set = set()
        for item in audio_data:
            product_model_set.add(item[2])
            record_date_set.add(item[4])
            self.model().appendRow(self._audio_row_items(item, with_actions=False))

        self.resizeColumnsToContents()
        self.data_view.setColumnWidth(2, 120)
        # Long barcodes stay complete in the model without pushing actions off screen.
        self.data_view.setColumnWidth(self._barcode_col, self._barcode_column_width)
        self.resizeRowsToContents()
        return product_model_set, record_date_set

    def _audio_row_items(self, record, *, with_actions=True):
        file_name = extract_audio_file_name(record[1])
        barcode = record[6] or ""
        values = [None, file_name, record[2], barcode, record[5], record[3], record[4],
                  self._play_text if with_actions else None, tr('查看') if with_actions else None]
        items = []
        for column, value in enumerate(values):
            item = QStandardItem() if value is None else QStandardItem(str(value))
            if column in self.data_view.set_checkable_column:
                item.setCheckable(True)
            if column in self.column_alignment_list:
                item.setTextAlignment(self.column_alignment[str(column)])
            items.append(item)
        items[1].setToolTip(file_name)
        items[self._barcode_col].setToolTip(textwrap.fill(
            barcode, width=64, break_on_hyphens=False,
            replace_whitespace=False, drop_whitespace=False,
        ))
        for column in (self._play_btn_col, self._analysis_btn_col):
            items[column].setTextAlignment(Qt.AlignCenter)
            self._apply_play_action_item_style(items[column])
        items[self._analysis_btn_col].setData((record[0], record[1]), Qt.UserRole)
        return items

    def set_bottom_layout(self):
        all_show_btn = QPushButton(tr('全部显示'))

        all_show_btn.clicked.connect(self.show_all_wave)
        self.order_btn.clicked.connect(self.on_clicked_order_btn)
        self.package_btn.clicked.connect(self.on_clicked_package_btn)
        self.delete_btn.clicked.connect(self.on_clicked_delete_btn)

        self.bottom_layout.addWidget(all_show_btn)
        self.bottom_layout.addWidget(self.order_btn)
        self.bottom_layout.addStretch()
        self.bottom_layout.addWidget(self.package_btn)
        self.bottom_layout.addWidget(self.delete_btn)

    def _setup_status_row_with_remaining_label(self):
        root_layout = self.layout()
        if root_layout is None:
            return
        if self._status_row_widget is not None:
            return

        select_label_index = -1
        for idx in range(root_layout.count()):
            item = root_layout.itemAt(idx)
            if item is not None and item.widget() is self.select_data_num:
                select_label_index = idx
                root_layout.takeAt(idx)
                break

        self._status_row_widget = QWidget(self)
        status_row_layout = QHBoxLayout(self._status_row_widget)
        status_row_layout.setContentsMargins(0, 0, 0, 0)
        status_row_layout.addWidget(self.select_data_num, alignment=Qt.AlignLeft)
        status_row_layout.addStretch()
        status_row_layout.addWidget(self.remaining_time_label, alignment=Qt.AlignRight)

        if select_label_index >= 0:
            root_layout.insertWidget(select_label_index, self._status_row_widget)
        else:
            root_layout.addWidget(self._status_row_widget)

    def _set_remaining_label_idle(self):
        self.remaining_time_label.clear()
        self.remaining_time_label.hide()

    def _set_remaining_label_seconds(self, seconds: int):
        self.remaining_time_label.setText(tr('正在播放-剩余时长：{value0}').format(value0=self._format_hhmmss(seconds)))
        self.remaining_time_label.show()

    def _update_order_button_text(self):
        self.order_btn.setText(tr(' 正  序 ') if self._is_desc_order else tr(' 倒  序 '))

    def on_clicked_order_btn(self):
        self._stop_playback_if_needed()
        self.all_audio_data.reverse()
        self.filter_audio_data.reverse()
        self.load_audio_data_to_view()
        self.all_selected_checkbox.setChecked(False)
        self.all_select_flag = False
        self.set_select_wave_num_text(0)
        self._is_desc_order = not self._is_desc_order
        self._update_order_button_text()

    @staticmethod
    def _play_btn_style():
        return (
            "QPushButton {"
            " background-color: #eaf4ff;"
            " border: 1px solid #b7d3f1;"
            " border-bottom: 2px solid #79aee8;"
            " color: #1f3f63;"
            " border-radius: 2px;"
            " padding: 2px 8px;"
            " }"
            "QPushButton:hover {"
            " background-color: #d6ebff;"
            " border-color: #8fb9e8;"
            " border-bottom-color: #4f8fd4;"
            " }"
            "QPushButton:pressed {"
            " background-color: #c6e2ff;"
            " border-bottom-color: #3f7fc8;"
            " }"
            "QPushButton:disabled {"
            " background-color: #f0f7ff;"
            " color: #9a9a9a;"
            " }"
        )

    @staticmethod
    def _play_btn_blink_style():
        return """
            QPushButton {
                background-color: #ffe9e4;
                border: 1px solid #f2a897;
                border-bottom: 2px solid #e07e66;
                color: #7a2e1f;
                border-radius: 2px;
                padding: 2px 8px;
            }
            QPushButton:hover {
                background-color: #ffd9d0;
                border-color: #ea8d78;
                border-bottom-color: #d26f56;
            }
            QPushButton:pressed {
                background-color: #ffcbbf;
                border-bottom-color: #c85e47;
            }
            QPushButton:disabled {
                background-color: #ffe9e4;
                color: #9a9a9a;
            }
        """

    def _apply_play_action_item_style(self, item: QStandardItem):
        font = item.font()
        font.setUnderline(True)
        font.setBold(False)
        item.setFont(font)
        item.setToolTip("")
        item.setData(None, Qt.ForegroundRole)
        item.setData(None, Qt.BackgroundRole)

    def _resolve_row_file_path(self, row):
        audio_data = self.filter_audio_data if self.is_filter_flag else self.all_audio_data
        if row < 0 or row >= len(audio_data):
            return None
        raw_path = audio_data[row][1]
        if not raw_path:
            return None
        if os.path.isabs(raw_path):
            return os.path.abspath(raw_path)
        return os.path.abspath(os.path.join(DEFAULT_DIR, raw_path))

    @staticmethod
    def _format_hhmmss(seconds: int) -> str:
        total_seconds = max(0, int(seconds))
        hours = total_seconds // 3600
        minutes = (total_seconds % 3600) // 60
        secs = total_seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"

    def _get_audio_total_seconds(self, abs_path: str) -> float:
        if not abs_path:
            return 0.0
        normalized_path = os.path.abspath(abs_path)
        if normalized_path in self._audio_duration_cache:
            return float(self._audio_duration_cache.get(normalized_path, 0.0) or 0.0)
        duration = 0.0
        try:
            with wave.open(normalized_path, "rb") as wav_file:
                frames = wav_file.getnframes()
                rate = wav_file.getframerate()
                if rate > 0:
                    duration = float(frames) / float(rate)
        except Exception:
            # Some WAV files are IEEE float (format=3), which wave.open cannot parse.
            # Fall back to scipy header/data parsing.
            try:
                sample_rate, audio_data = scipy_wavfile.read(normalized_path, mmap=True)
                if sample_rate > 0:
                    duration = float(audio_data.shape[0]) / float(sample_rate)
            except Exception:
                duration = 0.0
        self._audio_duration_cache[normalized_path] = duration
        return duration

    def _get_current_remaining_seconds(self) -> int:
        if self._current_playing_total_sec <= 0:
            return 0
        if self._playback_started_monotonic is None:
            return int(max(0.0, self._current_playing_total_sec))
        elapsed = max(0.0, time.monotonic() - float(self._playback_started_monotonic))
        remaining = max(0.0, float(self._current_playing_total_sec) - elapsed)
        return int(remaining)

    def _set_play_cell_text(self, row: int, is_current: bool) -> None:
        model = self.model()
        if model is None:
            return
        if model.columnCount() <= self._play_btn_col:
            return
        if row < 0 or row >= model.rowCount():
            return
        item = model.item(row, self._play_btn_col)
        if item is None:
            item = QStandardItem()
            model.setItem(row, self._play_btn_col, item)

        item.setText(self._stop_text if is_current else self._play_text)
        item.setTextAlignment(Qt.AlignCenter)
        self._apply_play_action_item_style(item)

    def _update_current_playing_remaining_text(self) -> None:
        if self._current_playing_row is None:
            return
        remaining_seconds = self._get_current_remaining_seconds()
        if self._last_remaining_display_sec == remaining_seconds:
            return
        self._last_remaining_display_sec = remaining_seconds
        self._set_remaining_label_seconds(remaining_seconds)

    def _rebuild_play_buttons(self):
        model = self.model()
        if model is None:
            return
        if model.columnCount() <= self._play_btn_col:
            return
        row_count = model.rowCount()

        for row in range(row_count):
            self._set_play_cell_text(row, False)
        self._refresh_play_button_states()

    def _refresh_play_button_states(self):
        model = self.model()
        if model is None:
            return
        if model.columnCount() <= self._play_btn_col:
            return
        row_count = model.rowCount()
        playing = self.playback_controller.is_audio_playing()
        for row in range(row_count):
            is_current = bool(playing and row == self._current_playing_row)
            self._set_play_cell_text(row, is_current)
        rows = self.filter_audio_data if self.is_filter_flag else self.all_audio_data
        for row, record in enumerate(rows):
            item = model.item(row, self._analysis_btn_col)
            if item is None:
                item = QStandardItem(tr('查看'))
                model.setItem(row, self._analysis_btn_col, item)
            item.setText(tr('查看'))
            item.setTextAlignment(Qt.AlignCenter)
            item.setData((record[0], record[1]), Qt.UserRole)
            self._apply_play_action_item_style(item)
        model.setHeaderData(self._analysis_btn_col, Qt.Horizontal, tr('分析结果'))
        self.data_view.resizeColumnToContents(self._analysis_btn_col)

    def eventFilter(self, watched, event):
        if watched is self.data_view.viewport():
            if event.type() == QEvent.MouseMove:
                index = self.data_view.indexAt(event.pos())
                if index.isValid() and index.column() in (self._play_btn_col, self._analysis_btn_col):
                    self.data_view.viewport().setCursor(Qt.PointingHandCursor)
                else:
                    self.data_view.viewport().unsetCursor()

            elif event.type() == QEvent.Leave:
                self.data_view.viewport().unsetCursor()

        return super().eventFilter(watched, event)

    def _show_switch_playback_blocked_popup(self):
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle(tr('提示'))
        msg_box.setText(tr('当前有音频正在播放，请先停止后再播放其他音频。'))
        msg_box.setIcon(QMessageBox.NoIcon)
        msg_box.addButton(tr('确定'), QMessageBox.AcceptRole)
        msg_box.exec_()

    def _clear_playing_state(self):
        if getattr(self, "_wav_play_permit", None) is not None:
            self.raw_audio_csv_service.release_mutation(self._wav_play_permit)
            self._wav_play_permit = None
        self._current_playing_row = None
        self._current_playing_file = None
        self._playback_started_monotonic = None
        self._current_playing_total_sec = 0.0
        self._last_remaining_display_sec = None
        self._set_remaining_label_idle()
        if self._playback_poll_timer is not None:
            self._playback_poll_timer.stop()
        self._refresh_play_button_states()

    def _stop_playback_if_needed(self):
        if self.playback_controller.is_audio_playing() or self._current_playing_row is not None:
            self.playback_controller.stop_audio_playback()
        self._clear_playing_state()

    def _on_play_button_clicked(self, row):
        now = time.monotonic()
        if now - float(self._play_col_last_action_ts or 0.0) < (float(self._play_col_debounce_ms) / 1000.0):
            return
        self._play_col_last_action_ts = now

        if self._is_switching_playback:
            return

        self._is_switching_playback = True
        try:
            row_path = self._resolve_row_file_path(row)
            if not row_path:
                QMessageBox.warning(self, tr('提示'), tr('未找到该行对应音频文件路径'))
                self._clear_playing_state()
                return

            if self.playback_controller.is_audio_playing() and row == self._current_playing_row:
                self.playback_controller.stop_audio_playback()
                self._clear_playing_state()
                return

            if self.playback_controller.is_audio_playing() and row != self._current_playing_row:
                self._show_switch_playback_blocked_popup()
                return

            if not self.playback_controller.is_audio_playing() and self._current_playing_row is not None:
                self._clear_playing_state()

            rows = self.filter_audio_data if self.is_filter_flag else self.all_audio_data
            wav = Path(row_path)
            if self._warn_if_wav_moved_during_archive(rows[row][0], wav):
                return
            if self.raw_audio_csv_service is not None and classified_audio_root(wav):
                self._wav_play_permit = self.raw_audio_csv_service.try_acquire_mutation((row_path,))
                if self._wav_play_permit is None:
                    QMessageBox.information(self, tr("提示"), tr("录音文件正在使用，请稍后播放。"))
                    return
            code, msg = self.playback_controller.start_audio_playback(row_path)
            if code != error_code.OK:
                QMessageBox.warning(self, tr('提示'), msg)
                self._clear_playing_state()
                return

            self._current_playing_row = row
            self._current_playing_file = row_path
            self._playback_started_monotonic = time.monotonic()
            self._current_playing_total_sec = self._get_audio_total_seconds(row_path)
            self._last_remaining_display_sec = None
            self._set_remaining_label_seconds(self._get_current_remaining_seconds())
            if self._playback_poll_timer is not None and not self._playback_poll_timer.isActive():
                self._playback_poll_timer.start()
            self._refresh_play_button_states()
        except Exception:
            self._stop_playback_if_needed()
            self.logger.exception("播放录音失败")
        finally:
            self._is_switching_playback = False

    def _on_playback_poll_timeout(self):
        if not self.playback_controller.is_audio_playing():
            self._clear_playing_state()
            return

        playing_file = self.playback_controller.get_current_playing_file()
        if not playing_file:
            self._clear_playing_state()
            return

        if self._current_playing_file and os.path.abspath(playing_file) != os.path.abspath(self._current_playing_file):
            self._clear_playing_state()
            return

        self._update_current_playing_remaining_text()

    def _warn_cannot_close_while_playing(self):
        QMessageBox.warning(self, tr('提示'), tr('正在播放，请先停止播放后再退出'))

    def _check_package_relocations(self, selected):
        for record_id, path in selected.items():
            wav = Path(DEFAULT_DIR) / path
            if self._is_relocating is not None and self._is_relocating(record_id):
                QMessageBox.warning(self, tr("暂不能打包"), tr('录音 {filename} 正在归档，本次未打包。请稍后重试。').format(filename=wav.name))
                return False
            problem = self._archive_path_problem(record_id, wav)
            if problem:
                QMessageBox.warning(self, tr("暂不能打包"), problem)
                return False
        return True

    def on_clicked_package_btn(self):
        if self._package_thread is not None:
            return
        self._stop_playback_if_needed()
        selected = {row[0]: row[1] for row in self.select_wave_data.values()}
        package_files = ()
        if not self.select_wave_data:
            msg_box = QMessageBox(self)
            msg_box.setWindowTitle(tr('提示'))
            msg_box.setText(tr('您未选择任何音频进行导出，程序将仅导出数据库，是否确定？'))
            confirm_btn = msg_box.addButton(tr(' 确  认 '), QMessageBox.AcceptRole)
            cancel_btn = msg_box.addButton(tr(' 取  消 '), QMessageBox.RejectRole)
            msg_box.exec_()
            if msg_box.clickedButton() != confirm_btn:
                return
        else:
            try:
                if not self._check_package_relocations(selected):
                    return
                grouped = collect_audio_package_files(selected.values())
                selected_wavs = {
                    os.path.normcase(os.path.abspath(os.path.join(DEFAULT_DIR, path)))
                    for path in selected.values()
                }
                available_wavs = {os.path.normcase(entry.source) for entry in grouped["wav"]}
                dialog = ArchiveAudioPackageDialog(
                    {kind: len(files) for kind, files in grouped.items()},
                    len(selected), parent=self,
                    missing_wav_count=len(selected_wavs - available_wavs),
                )
                if dialog.exec() != dialog.Accepted:
                    return
                selected_kinds = dialog.selected_kinds()
                confirmed_files = package_input_names(grouped, selected_kinds)
            except (OSError, ValueError) as error:
                self.logger.error(f"failed to collect audio package files: {error}")
                QMessageBox.warning(self, tr('打包失败'), tr('无法收集打包文件：{value0}').format(value0=archive_error(error)))
                return

        file_name = "audio_data_export_%s" % datetime.now().strftime("%Y%m%d")
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            tr('选择保存位置'),
            os.path.join(model_consts.STORED_PACKAGE_PATH, file_name),
            tr('压缩文件 (*.zip)'),
        )

        if not file_path:
            return

        if not file_path.endswith(".zip"):
            file_path += ".zip"

        permit = None
        try:
            if selected:
                current = {row[0]: row[1] for row in self.all_audio_data if row[0] in selected}
                if not self._check_package_relocations(current):
                    return
                if current != selected:
                    QMessageBox.warning(self, tr("暂不能打包"), tr("所选录音已更新，本次未打包。请重新确认。"))
                    return
                paths = audio_record_mutation_paths(selected.values())
                if self.raw_audio_csv_service is not None:
                    permit = self.raw_audio_csv_service.try_acquire_mutation(paths)
                    if permit is None:
                        QMessageBox.warning(self, tr('暂不能打包'), tr('录音或 CSV 文件正在保存/压缩，请稍后重试。'))
                        return
                if self.recording_service is not None and any(
                        self.recording_service.is_path_leased(path) for path in paths):
                    QMessageBox.warning(self, tr('暂不能打包'), tr('录音文件尚未释放，请稍后重试。'))
                    return
                grouped = collect_audio_package_files(selected.values())
                current_files = package_input_names(grouped, selected_kinds)
                if current_files != confirmed_files:
                    missing = confirmed_files - current_files
                    detail = (tr("找不到已选文件 {file}").format(file=Path(min(missing)).name) if missing
                              else tr("所选文件清单已更新"))
                    QMessageBox.warning(self, tr("暂不能打包"), tr('{detail}，本次未打包。请重新确认。').format(detail=detail))
                    return
                package_files = select_audio_package_files(grouped, selected_kinds)
            file_path_list = [entry.source for entry in package_files]
            archive_names = {entry.source: entry.archive_name for entry in package_files}
            database_path = os.path.abspath(self.recording_manager.db_path)
            file_path_list.append(database_path)
            archive_names[database_path] = "audio_data.db"
            # Opening the output ZIP truncates it before any source is read.
            # Keep this check inside the input permit, including hardlink aliases.
            output_key = os.path.normcase(os.path.abspath(file_path))
            for source in file_path_list:
                source_path = os.path.abspath(os.path.join(DEFAULT_DIR, source))
                if (output_key == os.path.normcase(source_path)
                        or (os.path.exists(file_path) and os.path.exists(source_path)
                            and os.path.samefile(file_path, source_path))):
                    raise ValueError(tr('输出压缩文件不能与待打包文件相同，请选择其他保存位置。'))
            self._start_audio_package(file_path_list, file_path, archive_names, database_path=database_path)
            # Qt finished delivery is queued, so ownership transfers before it runs.
            self._package_mutation_permit = permit
            permit = None
        except (OSError, ValueError, RuntimeError) as error:
            self.logger.error(f"failed to start audio package: {error}")
            QMessageBox.warning(self, tr('打包失败'), tr('无法打包文件：{value0}').format(value0=archive_error(error)))
        finally:
            if permit is not None:
                self.raw_audio_csv_service.release_mutation(permit)

    def _start_audio_package(self, file_paths, output_path, archive_names, *, database_path):
        thread = AudioPackageThread(file_paths, output_path, archive_names, self, database_path=database_path)
        progress = None
        try:
            # Qt object creation/setup and QThread launch can fail before any
            # finished signal exists; dispose those objects and restore admission.
            progress = _AudioPackageProgressDialog(
                tr('正在打包...'), None, 0, len(file_paths), self,
            )
            progress.setWindowTitle(tr('打包进度'))
            progress.setWindowModality(Qt.WindowModal)
            progress.setWindowFlags(progress.windowFlags() & ~Qt.WindowCloseButtonHint)
            progress.setAutoClose(False)
            progress.setAutoReset(False)
            progress.show()
            thread.progress.connect(self.update_packaging_progress, Qt.QueuedConnection)
            thread.finished.connect(self._on_package_finished, Qt.QueuedConnection)
            self._package_thread = thread
            self.packaging_progress = progress
            self.package_btn.setEnabled(False)
            thread.start()
        except RuntimeError:
            self._package_thread = None
            thread.deleteLater()
            if progress is not None:
                progress.hide()
                progress.deleteLater()
            self.packaging_progress = None
            self.package_btn.setEnabled(True)
            raise

    def _on_package_finished(self):
        thread = self._package_thread
        # finished is already emitted; join final thread cleanup before allowing
        # the dialog (and its child QThread) to be destroyed.
        thread.wait()
        error = thread.error_message
        permit = self._package_mutation_permit
        self._package_mutation_permit = None
        if permit is not None:
            self.raw_audio_csv_service.release_mutation(permit)
        self._package_thread = None
        thread.deleteLater()
        self.packaging_progress.hide()
        self.packaging_progress.deleteLater()
        self.packaging_progress = None
        self.package_btn.setEnabled(True)
        if error is not None:
            self.logger.error(f"failed to package audio data: {error}")
            QMessageBox.warning(self, tr('打包失败'), tr('音频数据打包失败：{value0}').format(value0=archive_error(error)))
            return
        self.set_all_checkboxes_checked([0], False)

    def _may_delete(self, rows):
        try:
            for row in rows:
                path = Path(DEFAULT_DIR) / row[1]
                if self._is_relocating is not None and self._is_relocating(row[0]):
                    QMessageBox.warning(self, tr("暂不能删除"), tr('录音 {filename} 正在归档，请稍后重新删除。').format(filename=path.name))
                    return False
                if self._is_saving is not None and self._is_saving(path):
                    QMessageBox.warning(self, tr("暂不能删除"), tr('录音的结果正在保存，请稍后重新删除：{filename}').format(filename=path.name))
                    return False
        except (OSError, sqlite3.Error, ValueError) as error:
            QMessageBox.warning(self, tr("暂不能删除"), tr('无法核对录音待办，请稍后重试：{error}').format(error=archive_error(error)))
            return False
        return True

    def on_clicked_delete_btn(self):
        if self._package_thread is not None:
            return
        selected_rows = tuple(self.select_wave_data.values())
        if not selected_rows:
            QMessageBox.information(self, tr('提示'), tr('请先勾选需要删除的录音。'))
            return
        if not self._may_delete(selected_rows):
            return
        try:
            selected_paths = tuple(
                (row[0], deletion_wav_path(row[0], row[1], self.recording_manager.db_path))
                for row in selected_rows
            )
            plans = plan_audio_record_deletion(selected_paths)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, tr('无法删除'), tr('无法确认待删除文件：{value0}').format(value0=archive_error(error)))
            return
        dialog = ArchiveAudioDeleteDialog(count_audio_deletion_files(plans), len(plans), self)
        if dialog.exec() != dialog.Accepted:
            return
        if not self._may_delete(selected_rows):
            return

        selected_ids = {row[0] for row in selected_rows}
        current_rows = tuple(row for row in self.all_audio_data if row[0] in selected_ids)
        if {(r[0], r[1]) for r in current_rows} != {(r[0], r[1]) for r in selected_rows}:
            QMessageBox.information(self, tr("提示"), tr("录音路径已更新，请重新确认删除。"))
            return
        paths = tuple(set(audio_record_mutation_paths(path for _, path in selected_paths)) | {
            path for plan in plans for files in plan.files.values() for path in files})
        csv_service = self.raw_audio_csv_service
        permit = csv_service.try_acquire_mutation(paths) if csv_service is not None else None
        if csv_service is not None and permit is None:
            QMessageBox.warning(self, tr('暂不能删除'), tr('录音或 CSV 文件正在保存，请稍后重试。'))
            return
        try:
            # Main recording startup holds the same CSV permit before obtaining
            # its recording lease. Existing leases may outlive CSV completion.
            if self.recording_service is not None and any(
                    self.recording_service.is_path_leased(path) for path in paths):
                QMessageBox.warning(self, tr('暂不能删除'), tr('录音文件尚未释放，请稍后重试。'))
                return
            try:
                current_plans = plan_audio_record_deletion(selected_paths)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, tr('无法删除'), tr('无法确认待删除文件：{value0}').format(value0=archive_error(error)))
                return
            if any(old != new and classified_audio_root(Path(old.wav_path))
                   for old, new in zip(plans, current_plans)):
                QMessageBox.information(self, tr("提示"), tr("录音文件已更新，请重新确认删除。"))
                return
            self._stop_playback_if_needed()
            deleted_ids, errors = delete_audio_recordings(current_plans, self.recording_manager)
        finally:
            if permit is not None:
                csv_service.release_mutation(permit)
        for plan in plans:
            self._audio_duration_cache.pop(plan.wav_path, None)
        self.delete_audio_data_with_id(deleted_ids)
        self.product_model_set = {row[2] for row in self.all_audio_data}
        self.record_date_set = {row[4] for row in self.all_audio_data}
        if not self.all_audio_data:
            self.filter_config.clear()
            self.is_filter_flag = False
        self.load_audio_data_to_view()
        self.all_selected_checkbox.setChecked(False)
        self.all_select_flag = False
        self.set_select_wave_num_text(0)
        if errors:
            message = QMessageBox(self)
            message.setWindowTitle(tr('部分录音未删除完成'))
            message.setIcon(QMessageBox.Warning)
            summary = tr("已完整删除 {deleted} 条录音，{failed} 条未完成。").format(
                deleted=len(deleted_ids), failed=len(errors))
            errors = [deletion_error(error) for error in errors]
            message.setText(f"{summary}\n{errors[0]}")
            message.setDetailedText("\n".join(errors))
            message.exec_()

    def closeEvent(self, event):
        if self._package_thread is not None:
            event.ignore()
            return
        if self.playback_controller.is_audio_playing():
            self._warn_cannot_close_while_playing()
            event.ignore()
            return
        if self._playback_poll_timer is not None:
            self._playback_poll_timer.stop()
        super().closeEvent(event)

    def reject(self):
        if self._package_thread is not None:
            return
        if self.playback_controller.is_audio_playing():
            self._warn_cannot_close_while_playing()
            return
        if self._playback_poll_timer is not None:
            self._playback_poll_timer.stop()
        super().reject()

    def done(self, result):
        if self._package_thread is None:
            super().done(result)


if __name__ == "__main__":
    from base.motor_workbench_config import MotorWorkbenchConfigRepository

    app = QApplication(sys.argv)
    dialog = ArchiveAudioDataDialog(LogManager.set_log_handler("core"),
                                    waveform_colors=MotorWorkbenchConfigRepository().load_waveform_colors())
    dialog.exec()
