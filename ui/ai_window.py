from contextlib import redirect_stdout
import locale
from lzma import LZMAError
import os
from pathlib import Path
from pickle import UnpicklingError
from struct import error as StructError
import sys
from zipfile import BadZipFile
from zlib import error as ZlibError

from base.qt_runtime import preload_system_msvcp

preload_system_msvcp()

from PyQt5.QtCore import QEventLoop, QIODevice, QSaveFile, QSignalBlocker, QThread, QTimer, Qt, pyqtSignal
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QWidget,
    QHBoxLayout,
    QVBoxLayout,
    QTextEdit,
)

from yaml import YAMLError

from base.evaluate_model import evaluate, evaluate_with_data
from base.file_ops import FileOps
from base.language_manager import translate
from ui.industrial_theme import EDITOR, scrollable_editor, size_editor, title_bar
from base.log_manager import LogManager
from base.model_config import init_model_from_config
from base.onnx_audio import OnnxAudioPredictor, is_onnx
from base.training_model import train_with_dir, train_with_data, save_trained_model
from base.training_model_management import TrainingModelManagement
from consts import error_code, ui_style_const, model_consts
from consts.app_paths import resolve_data_path
from consts.running_consts import DEFAULT_DIR
from ui.custom_ui_widget.widgets import PushButton, GroupBox, Label, LineEdit, ComboBox, RadioButton, MessageBox
from ui.model_manager_widget import ModelInfoList
from ui.onnx_results import OnnxResultsDialog
from ui.ai_select_audio_data import SelectAudioDataView

default_log = LogManager.set_log_handler("train")


def _read_path_preference(owner, filename):
    path = Path(DEFAULT_DIR) / "ui/ui_config" / filename
    try:
        value = path.read_text().strip()
        if any(character in value for character in ("\x00", "\n", "\r")):
            raise ValueError("Expected a single path")
        return resolve_data_path(value, DEFAULT_DIR) if value else ""
    except FileNotFoundError:
        return ""
    except (OSError, ValueError) as exc:
        owner.logger.error(f"Cannot read AI path preference {path}: {exc}")
        MessageBox.warning(owner, translate("提示"), translate("无法读取路径设置，请重新选择。"))
        return ""


def _save_path_preference(owner, filename, value):
    path = Path(DEFAULT_DIR) / "ui/ui_config" / filename
    try:
        content = value.encode(locale.getpreferredencoding(False))
        FileOps.ensure_directory_exists(path)
        output = QSaveFile(str(path))
        if not output.open(QIODevice.WriteOnly):
            raise OSError(output.errorString())
        if output.write(content) != len(content):
            output.cancelWriting()
            raise OSError(output.errorString())
        if not output.commit():
            raise OSError(output.errorString())
    except (OSError, UnicodeEncodeError) as exc:
        owner.logger.error(f"Cannot save AI path preference {path}: {exc}")
        MessageBox.warning(owner, translate("保存失败"), translate("无法保存路径设置，请检查权限后重试。"))
        return False
    return True


class AiWindow(QDialog):
    def __init__(self, logger=default_log):
        """
        Initialization function, responsible for setting up training and testing directories,
        loading the model path, initializing the UI, and setting up the thread.
        """
        super().__init__()
        self.logger = logger
        self.train_dir = _read_path_preference(self, "train_data_path.txt")
        self.test_dir = _read_path_preference(self, "evaluate_data_path.txt")

        self.train_audio_data = dict()
        self.train_model_with_dir: bool = True
        self.evaluate_audio_data = dict()
        self.evaluate_model_with_dir: bool = True
        self.train_select_data_label = Label()
        self.test_select_data_label = Label()
        self.train_select_num = (0, 0)
        self.test_select_num = (0, 0)

        self.train_select_dir_btn = PushButton(translate(" 选择路径 "))
        self.test_select_dir_btn = PushButton(translate(" 选择路径 "))

        self.init_ui()

    def init_ui(self):
        """
        Initialize the user interface.
        Set the window icon, title, and layout.
        Create and configure widgets for training and evaluation.
        Connect signals and slots.
        """
        self.setObjectName("AiWindow")
        self.setWindowTitle(translate("AI 模型训练与推理"))
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        window_width = ui_style_const.scale_size_px(730)
        self.setMinimumWidth(window_width)

        self.base_model = BaseModel(self.logger)

        train_group_box = self.create_train_group_box()
        evaluate_group_box = self.create_evaluate_group_box()
        self.base_model.onnx_selected.connect(train_group_box.setDisabled)
        self.base_model.onnx_selected.connect(train_group_box.setHidden)
        self.base_model.onnx_selected.connect(self.base_model.predict_btn.setVisible)
        self.base_model.predict_btn.clicked.connect(self.predict_files)
        self.base_model.onnx_selected.emit(is_onnx(self.model_path))

        btn_function_layout = QVBoxLayout()
        btn_function_layout.addWidget(self.base_model)
        btn_function_layout.addWidget(train_group_box)
        btn_function_layout.addWidget(evaluate_group_box)
        btn_function_layout.addStretch()

        self.train_btn.setProperty("primary", True)
        self.evaluate_btn.setProperty("primary", True)
        btn_function_layout.setContentsMargins(16, 14, 16, 14)
        btn_function_layout.setSpacing(12)
        self.setMinimumHeight(430)
        scrollable_editor(self, btn_function_layout)
        size_editor(self, 860, 818)

    @property
    def model_path(self):
        return self.base_model.model_path

    def set_label_text(self, label, ok_num, ng_num):
        text = translate("当前选择：OK: %s, NG: %s， 总数：%s") % (ok_num, ng_num, ok_num + ng_num)
        label.setText(text)

    def create_train_group_box(self):
        train_layout = self.set_train_layout()
        train_group_box = GroupBox(translate("训练"))
        train_group_box.setLayout(train_layout)

        return train_group_box

    def set_train_layout(self):
        self.select_train_audio_data_btn = PushButton(translate(" 选择音频 "))
        self.select_train_audio_data_btn.setDisabled(True)
        self.select_train_audio_data_btn.clicked.connect(lambda: self.select_audio_data_btn_clicked("train"))

        self.set_select_train_path_layout()
        trian_with_dir_radio_btn_layout = self.set_trian_with_dir_radio_btn_layout()
        trian_with_data_radio_btn_layout = self.set_trian_with_data_radio_btn_layout()

        train_btn_and_label_layout = self.set_train_btn_and_label_layout()

        train_layout = QVBoxLayout()
        train_layout.addLayout(trian_with_dir_radio_btn_layout)
        train_layout.addWidget(self.train_dir_lineedit)
        train_layout.addSpacing(15)
        train_layout.addLayout(trian_with_data_radio_btn_layout)
        train_layout.addSpacing(10)
        train_layout.addLayout(train_btn_and_label_layout)

        return train_layout

    def set_trian_with_dir_radio_btn_layout(self):
        trian_with_dir_radio_btn = RadioButton(translate("根据路径训练"))
        trian_with_dir_radio_btn.toggled.connect(self.train_with_dir_radio_btn_toggled)
        trian_with_dir_radio_btn.setChecked(True)

        self.train_select_dir_btn.clicked.connect(self.train_dir_btn_clicked)

        select_train_path_layout = QHBoxLayout()

        select_train_path_layout.addWidget(trian_with_dir_radio_btn)
        select_train_path_layout.addWidget(self.train_select_dir_btn, alignment=Qt.AlignRight)

        return select_train_path_layout

    def set_trian_with_data_radio_btn_layout(self):
        trian_with_data_radio_btn = RadioButton(translate("根据音频训练"))
        trian_with_data_radio_btn.toggled.connect(self.trian_with_data_radio_btn_toggled)

        trian_with_data_radio_btn_layout = QHBoxLayout()
        trian_with_data_radio_btn_layout.addWidget(trian_with_data_radio_btn)
        trian_with_data_radio_btn_layout.addWidget(self.select_train_audio_data_btn, alignment=Qt.AlignRight)

        return trian_with_data_radio_btn_layout

    def set_select_train_path_layout(self):
        self.train_dir_lineedit = LineEdit()
        self.train_dir_lineedit.setPlaceholderText(translate("请选择训练数据路径"))
        self.train_dir_lineedit.setText(self.train_dir)
        self.train_dir_lineedit.setReadOnly(True)

    def set_train_btn_and_label_layout(self):
        self.train_btn = PushButton(translate(" 开始训练 "))
        self.train_btn.clicked.connect(self.train_btn_clicked)

        layout = QHBoxLayout()
        layout.addWidget(self.train_select_data_label)
        layout.addWidget(self.train_btn, alignment=Qt.AlignRight)

        return layout

    def train_with_dir_radio_btn_toggled(self):
        if self.sender().isChecked():
            self.train_model_with_dir = True
            self.select_train_audio_data_btn.setDisabled(True)
            self.train_dir_lineedit.setDisabled(False)
            self.show_directory_status(self.train_select_data_label, self.train_dir)

    def trian_with_data_radio_btn_toggled(self):
        if self.sender().isChecked():
            self.train_model_with_dir = False
            self.select_train_audio_data_btn.setDisabled(False)
            self.train_dir_lineedit.setDisabled(True)
            self.set_label_text(self.train_select_data_label, self.train_select_num[0], self.train_select_num[1])

    def select_audio_data_btn_clicked(self, label):
        if "train" == label:
            audio_data_view = SelectAudioDataView(LogManager().set_log_handler("core"), self.train_audio_data, True)
            ret = audio_data_view.exec()
            if ret:
                self.train_audio_data, self.train_select_num = ret
            self.set_label_text(self.train_select_data_label, self.train_select_num[0], self.train_select_num[1])

        elif "evaluate" == label:
            audio_data_view = SelectAudioDataView(LogManager().set_log_handler("core"), self.evaluate_audio_data, True)
            ret = audio_data_view.exec()
            if ret:
                self.evaluate_audio_data, self.test_select_num = ret
            self.set_label_text(self.test_select_data_label, self.test_select_num[0], self.test_select_num[1])

    def create_evaluate_group_box(self):
        evaluate_layout = self.set_evaluete_layout()
        evaluate_group_box = GroupBox(translate("评估"))
        evaluate_group_box.setLayout(evaluate_layout)

        return evaluate_group_box

    def set_evaluete_layout(self):
        self.select_evaluate_audio_data_btn = PushButton(translate(" 选择音频 "))
        self.select_evaluate_audio_data_btn.setDisabled(True)
        self.select_evaluate_audio_data_btn.clicked.connect(lambda: self.select_audio_data_btn_clicked("evaluate"))

        self.set_select_evaluete_path_layout()
        evaluete_with_dir_radio_btn_layout = self.set_evaluete_with_dir_radio_btn_layout()
        evaluete_with_data_radio_btn_layout = self.set_evaluete_with_data_radio_btn_layout()

        evaluete_btn_and_label_layout = self.set_evaluete_btn_and_label_layout()

        train_layout = QVBoxLayout()
        train_layout.addLayout(evaluete_with_dir_radio_btn_layout)
        train_layout.addWidget(self.evaluate_dir_lineedit)
        train_layout.addSpacing(20)
        train_layout.addLayout(evaluete_with_data_radio_btn_layout)
        train_layout.addSpacing(10)
        train_layout.addLayout(evaluete_btn_and_label_layout)

        return train_layout

    def set_evaluete_btn_and_label_layout(self):
        self.evaluate_btn = PushButton(translate(" 开始评估 "))
        self.evaluate_btn.clicked.connect(self.evaluate_btn_clicked)

        layout = QHBoxLayout()
        layout.addWidget(self.test_select_data_label)
        layout.addWidget(self.evaluate_btn, alignment=Qt.AlignRight)

        return layout

    def set_evaluete_with_dir_radio_btn_layout(self):
        evaluete_with_dir_radio_btn = RadioButton(translate("根据路径评估"))
        evaluete_with_dir_radio_btn.toggled.connect(self.evaluete_with_dir_radio_btn_toggled)
        evaluete_with_dir_radio_btn.setChecked(True)

        self.test_select_dir_btn.clicked.connect(self.evaluate_dir_btn_clicked)

        select_evaluete_path_layout = QHBoxLayout()

        select_evaluete_path_layout.addWidget(evaluete_with_dir_radio_btn)
        select_evaluete_path_layout.addWidget(self.test_select_dir_btn, alignment=Qt.AlignRight)

        return select_evaluete_path_layout

    def set_evaluete_with_data_radio_btn_layout(self):
        evaluete_with_data_radio_btn = RadioButton(translate("根据音频评估"))
        evaluete_with_data_radio_btn.toggled.connect(self.evaluete_with_data_radio_btn_toggled)

        trian_with_data_radio_btn_layout = QHBoxLayout()
        trian_with_data_radio_btn_layout.addWidget(evaluete_with_data_radio_btn)
        trian_with_data_radio_btn_layout.addWidget(self.select_evaluate_audio_data_btn, alignment=Qt.AlignRight)

        return trian_with_data_radio_btn_layout

    def evaluete_with_dir_radio_btn_toggled(self):
        if self.sender().isChecked():
            self.evaluate_model_with_dir = True
            self.select_evaluate_audio_data_btn.setDisabled(True)
            self.evaluate_dir_lineedit.setDisabled(False)
            self.test_select_dir_btn.setDisabled(False)
            self.show_directory_status(self.test_select_data_label, self.test_dir)

    def evaluete_with_data_radio_btn_toggled(self):
        if self.sender().isChecked():
            self.evaluate_model_with_dir = False
            self.select_evaluate_audio_data_btn.setDisabled(False)
            self.evaluate_dir_lineedit.setDisabled(True)
            self.test_select_dir_btn.setDisabled(True)
            self.set_label_text(self.test_select_data_label, self.test_select_num[0], self.test_select_num[1])

    def set_select_evaluete_path_layout(self):
        self.evaluate_dir_lineedit = LineEdit()
        self.evaluate_dir_lineedit.setReadOnly(True)
        self.evaluate_dir_lineedit.setPlaceholderText(translate("请选择测试数据路径"))
        self.evaluate_dir_lineedit.setText(self.test_dir)

    def inspect_directory(self, path):
        if not path:
            return None, translate("请选择数据目录。")

        root = Path(resolve_data_path(path, DEFAULT_DIR))
        counts = []
        try:
            if not root.is_dir():
                return None, translate("数据目录已失效，请重新选择。")
            for label in (model_consts.POSITIVE_SAMPLE_LABEL, model_consts.NEGATIVE_SAMPLE_LABEL):
                with os.scandir(root / label) as entries:
                    counts.append(sum(entry.is_file() for entry in entries))
        except (FileNotFoundError, NotADirectoryError):
            return None, translate("请选择包含 OK 和 NG 子目录的数据目录。")
        except OSError as exc:
            self.logger.error(f"Cannot inspect AI sample directory {root}: {exc}")
            return None, translate("无法读取数据目录，请检查权限或重新选择。")
        return tuple(counts), ""

    def show_directory_status(self, label, path):
        counts, error = self.inspect_directory(path)
        if error:
            label.setText(error)
        else:
            self.set_label_text(label, *counts)
        return counts, error

    def select_directory(self, title, filename, path_edit, label):
        path = QFileDialog.getExistingDirectory(self, title, DEFAULT_DIR + "audio_data")
        if not path:
            return None
        counts, error = self.inspect_directory(path)
        if error:
            MessageBox.warning(self, translate("提示"), error)
            return None
        if not _save_path_preference(self, filename, path):
            return None

        path = resolve_data_path(path, DEFAULT_DIR)
        path_edit.setText(path)
        self.set_label_text(label, *counts)
        return path

    def train_dir_btn_clicked(self):
        path = self.select_directory(
            translate("选择训练数据目录"), "train_data_path.txt", self.train_dir_lineedit, self.train_select_data_label,
        )
        if path is not None:
            self.train_dir = path

    def evaluate_dir_btn_clicked(self):
        path = self.select_directory(
            translate("选择评估数据目录"), "evaluate_data_path.txt", self.evaluate_dir_lineedit, self.test_select_data_label,
        )
        if path is not None:
            self.test_dir = path

    @staticmethod
    def on_update_text(text, process_edit: QTextEdit):
        cursor = process_edit.model_structure_texteditor.textCursor()
        cursor.movePosition(QTextCursor.End)
        if text == "\n":
            cursor.insertText("\r")
        elif text.startswith("\n"):
            content = text.lstrip("\n")
            cursor.movePosition(QTextCursor.StartOfLine)
            cursor.movePosition(QTextCursor.EndOfLine, QTextCursor.KeepAnchor)
            cursor.removeSelectedText()
            cursor.insertText(content)
        elif not "\r" in text:
            cursor.insertText(text)
        process_edit.model_structure_texteditor.setTextCursor(cursor)
        process_edit.model_structure_texteditor.ensureCursorVisible()

    def validate_dataset(self, directory, selection, use_directory, label, selection_prompt):
        if use_directory:
            counts, message = self.show_directory_status(label, directory)
            if counts and not sum(counts):
                message = translate("数据目录没有样本，请添加样本或重新选择目录。")
        else:
            for path in selection:
                if not path:
                    continue
                try:
                    if Path(resolve_data_path(path, DEFAULT_DIR)).is_file():
                        return True
                except (OSError, ValueError) as exc:
                    self.logger.error(f"Cannot inspect selected AI audio file {path}: {exc}")
            message = selection_prompt
        if message:
            MessageBox.warning(self, translate("提示"), message)
            return False
        return True

    def predict_files(self):
        paths = self.base_model.current_model_paths()
        if not paths or not is_onnx(paths[0]):
            return
        files, _ = QFileDialog.getOpenFileNames(
            self, translate("选择音频"), self.test_dir, "Audio (*.wav *.flac *.mp3)"
        )
        if not files:
            return
        dialog = OnnxResultsDialog(self.base_model.model_name, paths, files, self)
        dialog.worker.start()
        dialog.exec_()
        dialog.deleteLater()

    def train_or_evaluate_model(self, mode: str, action_str: str):
        model_paths = self.base_model.current_model_paths()
        if model_paths is None:
            return
        if mode == "train" and is_onnx(model_paths[0]):
            MessageBox.warning(self, translate("提示"), translate("ONNX 模型仅支持推理和评估。"))
            return
        if mode == "train" and not self.validate_dataset(
            self.train_dir, self.train_audio_data, self.train_model_with_dir,
            self.train_select_data_label, translate("请选择训练数据"),
        ):
            return
        if not self.validate_dataset(
            self.test_dir, self.evaluate_audio_data, self.evaluate_model_with_dir,
            self.test_select_data_label, translate("请选择评估数据"),
        ):
            return

        model_path, config_path = model_paths
        process = Process_Widget(parent=self)
        t = TrainEvaluateThread(
            train_data=self.train_dir if self.train_model_with_dir else self.train_audio_data,
            test_data=self.test_dir if self.evaluate_model_with_dir else self.evaluate_audio_data,
            model_path=model_path,
            config_path=config_path,
            mode=mode,
            trian_with_dir=self.train_model_with_dir,
            test_with_dir=self.evaluate_model_with_dir,
        )
        process.current_thread = t
        t.signalForText.connect(lambda text: self.on_update_text(text, process))
        with redirect_stdout(t):
            print(action_str)
            t.start()
            process.show_widget()
            process.exec()

        loop = QEventLoop()
        QTimer.singleShot(2000, loop.quit)
        loop.exec_()
        process.deleteLater()

    def train_btn_clicked(self):
        self.train_or_evaluate_model("train", "start training model...")

    def evaluate_btn_clicked(self):
        self.train_or_evaluate_model("evaluate", "start evaluating model...")


class BaseModel(QWidget):
    onnx_selected = pyqtSignal(bool)

    def __init__(self, logger):
        """
        Initialize the class constructor.
        loads the model name from the database, initializes the model path as an empty string,
        and finally calls the method to initialize the user interface.
        """
        super().__init__()
        self.logger = logger
        self.clear_selection()
        self.init_ui()

    def init_ui(self):
        """
            Initialize the user interface.

            This function is responsible for setting up the window layout, including creating and adding the model
        layout to the main layout.
        """
        base_model_layout = QVBoxLayout()
        base_model_box = self.create_model_box()
        base_model_layout.addWidget(base_model_box)
        base_model_layout.setContentsMargins(0, 0, 0, 0)
        self.setLayout(base_model_layout)

    def clear_selection(self):
        self.model_name = ""
        self.model_path = ""
        self.summary_text = None
        self.onnx_selected.emit(False)

    def update_base_model_combobox(self):
        path = _read_path_preference(self, "model_path.txt")
        combo = self.base_model_combobox
        query_code, rows = TrainingModelManagement().get_all_model_info_from_db()
        if query_code != error_code.OK:
            rows = []

        previous_name = self.model_name
        self.clear_selection()
        combo.setToolTip("")
        with QSignalBlocker(combo):
            combo.clear()
            combo.addItems([row[0] for row in rows])
            combo.setCurrentIndex(-1)
            if path:
                saved_path = Path(os.path.normpath(path))

                def matches_saved_path(row):
                    _, _, _, _, _, _, model = row
                    return isinstance(model, str) and bool(model) and (
                        Path(os.path.normpath(resolve_data_path(model, DEFAULT_DIR))) == saved_path
                    )

                # Aliases only recover paths without an exact registration.
                exact_rows = [row for row in rows if matches_saved_path(row)]
                candidates = sorted(exact_rows or rows, key=lambda row: row[0] != previous_name)
                for name, _, _, _, _, config, model in candidates:
                    paths = self.usable_model_paths(model, config, path)
                    if paths is not None:
                        if self.load_model_selection(name, *paths):
                            combo.setCurrentText(name)
                            return
                        break
                else:
                    self.logger.error(f"Cannot restore a registered AI model from {path}")
                combo.setToolTip(translate("模型不存在，请重新选择！"))

    def create_model_box(self):
        """
        Create the model layout

        This method generates a layout containing model selection and related controls.
        It includes a combo box for selecting a model, a button for creating a new model,
        and a text edit area for displaying model information.
        """
        base_model_box = GroupBox(translate("模型"))
        base_model_box_width = ui_style_const.scale_size_px(350)
        base_model_box.setMinimumWidth(base_model_box_width)
        combobox_layout = self.create_model_combobox_layout()
        button_layout = self.create_btn_layout()

        model_layout = QVBoxLayout()
        model_layout.addLayout(combobox_layout)
        model_layout.addSpacing(13)
        model_layout.addLayout(button_layout)
        model_layout.addSpacing(13)
        base_model_box.setLayout(model_layout)

        return base_model_box

    def create_model_combobox_layout(self):
        base_model_label = Label(translate("基础模型:"))
        self.base_model_combobox = ComboBox(self)
        self.base_model_combobox.setSizeAdjustPolicy(ComboBox.AdjustToMinimumContentsLengthWithIcon)
        combobox_width = ui_style_const.scale_size_px(350)
        self.base_model_combobox.setMinimumWidth(combobox_width)
        self.base_model_combobox.setPlaceholderText(translate("请选择模型"))
        self.update_base_model_combobox()
        self.base_model_combobox.currentIndexChanged.connect(self.combobox_clicked)

        model_structure_btn = PushButton(translate(" 模型结构 "))
        model_structure_btn.clicked.connect(self.on_model_structure_btn_clicked)

        base_model_combo_layout = QHBoxLayout()

        base_model_combo_layout.addWidget(base_model_label)
        base_model_combo_layout.addSpacing(50)
        base_model_combo_layout.addWidget(self.base_model_combobox)
        base_model_combo_layout.addStretch()
        base_model_combo_layout.addWidget(model_structure_btn)

        base_model_combo_layout.setSpacing(20)
        return base_model_combo_layout

    def create_btn_layout(self):
        self.predict_btn = PushButton(translate("ONNX 音频推理"))
        self.predict_btn.setProperty("primary", True)
        model_manage_btn = PushButton(translate(" 模型管理 "))
        model_manage_btn.clicked.connect(self.on_model_manage_btn_clicked)

        base_btn_layout = QHBoxLayout()
        base_btn_layout.addStretch()
        base_btn_layout.addWidget(self.predict_btn)
        base_btn_layout.addWidget(model_manage_btn)

        return base_btn_layout

    def on_model_structure_btn_clicked(self):
        model_structure = AiBrainModelStructure(
            model_structure=self.summary_text, model_name=self.base_model_combobox.currentText()
        )
        model_structure.exec()

    def on_model_manage_btn_clicked(self):
        model_info_list = ModelInfoList(self.logger)
        model_info_list.exec()
        self.update_base_model_combobox()

    def combobox_clicked(self, index):
        if index < 0:
            return

        combo = self.base_model_combobox
        name = combo.itemText(index)
        paths = self.available_model_paths(name)
        if paths is not None and self.load_model_selection(name, *paths, save=True):
            combo.setToolTip("")
            return
        if paths is None:
            MessageBox.warning(self, translate("警告"), translate("模型不存在，请重新选择！"))
        with QSignalBlocker(combo):
            combo.setCurrentIndex(combo.findText(self.model_name))

    def current_model_paths(self):
        if not self.model_path:
            MessageBox.warning(self, translate("提示"), translate("请选择模型"))
            return None
        combo = self.base_model_combobox
        paths = self.available_model_paths(self.model_name, self.model_path)
        if paths is None:
            self.clear_selection()
            with QSignalBlocker(combo):
                combo.setCurrentIndex(-1)
            MessageBox.warning(self, translate("警告"), translate("模型不存在，请重新选择！"))
        return paths

    def available_model_paths(self, name, expected_model_path=None):
        query_code, rows = TrainingModelManagement().get_model_path_from_db(name)
        if query_code != error_code.OK or not rows:
            self.logger.error(f"Cannot find registered AI model {name}: {rows}")
            return None
        model, config = rows[0]
        paths = self.usable_model_paths(model, config, expected_model_path)
        if paths is None:
            self.logger.error(
                f"AI model {name} is unavailable: model={model}, config={config}, expected={expected_model_path}"
            )
        return paths

    def usable_model_paths(self, model, config, expected_model_path=None):
        if not isinstance(model, str) or not model or not isinstance(config, str) or not config:
            return None
        model_path = resolve_data_path(model, DEFAULT_DIR)
        config_path = resolve_data_path(config, DEFAULT_DIR)
        try:
            if not Path(model_path).is_file():
                return None
            if expected_model_path and not Path(model_path).samefile(expected_model_path):
                return None
            if Path(config_path).is_file():
                return expected_model_path or model_path, config_path
        except (FileNotFoundError, NotADirectoryError):
            return None
        except (OSError, ValueError) as exc:
            self.logger.error(f"Cannot inspect model {model_path} or configuration {config_path}: {exc}")
        return None

    def load_model_selection(self, name, model_path, config_path, save=False):
        lines = []
        try:
            if is_onnx(model_path):
                lines.append(OnnxAudioPredictor(model_path, config_path).summary())
            else:
                model = init_model_from_config(config_path=config_path)
                model.load_model(model_path)
                summary = getattr(getattr(model, "model", None), "summary", None)
                if callable(summary):
                    summary(print_fn=lines.append)
        except (
            OSError, ValueError, TypeError, AttributeError, KeyError, IndexError, YAMLError,
            BadZipFile, EOFError, UnpicklingError, StructError, ZlibError, LZMAError,
        ) as exc:
            self.logger.error(f"Cannot load AI model {name} from {model_path} with configuration {config_path}: {exc}")
            message = translate("无法加载模型，请重新选择。")
            MessageBox.warning(self, translate("警告"), f"{message}\n{exc}" if is_onnx(model_path) else message)
            return False

        if save:
            # Keep the registered path so a junction cannot change which configuration is restored.
            registered_path = Path(os.path.normpath(model_path))
            try:
                value = registered_path.relative_to(Path(os.path.normpath(DEFAULT_DIR)))
            except ValueError:
                value = registered_path
            if not _save_path_preference(self, "model_path.txt", value.as_posix()):
                return False
            model_path = registered_path.as_posix()

        self.model_name = name
        self.model_path = model_path
        self.summary_text = "\n".join(lines) if lines else None
        self.onnx_selected.emit(is_onnx(model_path))
        return True


class TrainEvaluateThread(QThread):
    # Define a signal to emit text
    signalForText = pyqtSignal(str)

    def __init__(
        self,
        parent=None,
        train_data=None,
        test_data=None,
        model_path=None,
        config_path=None,
        mode="train",
        trian_with_dir=True,
        test_with_dir=True,
    ):
        """
        Initialize the class instance

        Parameters:
        data: Dataset used for training or testing
        parent: Parent class for inheritance
        train_dir: Directory or path for training data, used to load training data
        test_dir: Directory for test data, used to load test data
        model_path: Path to the model, used to save a trained model or load an existing model
        config_path: Path to the configuration file, used to load the configuration file
        mode: Mode, default is "train", indicating training mode
        """
        super().__init__(parent)
        self.train_data = train_data
        self.test_dir = test_data
        self.model_path = model_path
        self.kwargs = {"config_path": config_path}
        self.mode = mode
        self.trian_with_dir = trian_with_dir
        self.test_with_dir = test_with_dir

    def write(self, text):
        """
        Emit text signal.

        This method converts the given text to a string and emits it through the `signalForText` signal.
        This is useful for passing text data to other components or functions connected to this signal.

        Parameters:
        text (any): The text to be sent. Can be any type of data, but should be convertible to a string.
        """
        self.signalForText.emit(str(text))  # emit the signal

    def flush(self):
        """
        Emit a carriage return signal.

        This function sends a carriage return signal to update the text position on the user interface.
        It is useful for displaying program status in real-time on the interface.
        """
        self.signalForText.emit("\r")

    def run(self):
        """
           Run the training or evaluation process based on the mode.

           This function attempts to execute the corresponding operation based on the instance's mode (self.mode):
           - If the mode is "train", it initiates the training process.
           - If the mode is "evaluate", it initiates the evaluation process.

           This function does not accept any parameters and does not return any values. It is primarily used to control
        the program's execution flow,
           and it can handle exceptions that may occur during execution to ensure the robustness of the program.
        """
        try:
            save_config_path = self.kwargs.get("config_path", model_consts.CONFIG_PATH)
            if self.mode == "train":
                if is_onnx(self.model_path):
                    raise ValueError(translate("ONNX 模型仅支持推理和评估。"))
                model = None
                if self.trian_with_dir:
                    model, signals = train_with_dir(self.train_data, self.model_path, **self.kwargs)
                else:
                    model, signals = train_with_data(self.train_data, self.model_path, **self.kwargs)
                evaluate_kwargs = {"config_path": save_config_path, "verbose": 2}
                if self.test_with_dir:
                    ret_str = evaluate(self.test_dir, model=model, **evaluate_kwargs)
                else:
                    ret_str = evaluate_with_data(self.test_dir, model=model, **evaluate_kwargs)
                save_trained_model(model, signals, self.model_path, save_config_path, ret_str)
            elif self.mode == "evaluate":
                if self.test_with_dir:
                    ret_str = evaluate(self.test_dir, self.model_path, verbose=7, **self.kwargs)
                else:
                    ret_str = evaluate_with_data(self.test_dir, self.model_path, verbose=7, **self.kwargs)
        except Exception as e:
            print(e)


def _setup_model_text_dialog(dialog, title, editor):
    dialog.setWindowTitle(title)
    dialog.setStyleSheet(EDITOR)
    dialog.setMinimumSize(460, 300)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(16, 14, 16, 14)
    title_bar(dialog, maximize=True)
    editor.setReadOnly(True)
    editor.setLineWrapMode(QTextEdit.NoWrap)
    editor.setStyleSheet("""
        QTextEdit {
            font: 15px "Consolas", "Microsoft YaHei UI"; color: #1b304e;
            background: white; border: 1px solid #d8e1ed; border-radius: 8px;
            padding: 10px; selection-background-color: #175fdd;
        }
    """)
    layout.addWidget(editor)
    size_editor(dialog, 860, 560)


class AiBrainModelStructure(QDialog):
    def __init__(self, parent=None, model_structure=None, model_name: str = None):
        super().__init__(parent)
        self.model_structure = model_structure

        self.init_ui()

    def init_ui(self):
        editor = QTextEdit()
        _setup_model_text_dialog(self, translate("AI模型结构"), editor)
        self.set_text_data(editor)

    def set_text_data(self, text_edit: QTextEdit):
        if self.model_structure is None:
            text_edit.setPlainText(translate("模型结构为空"))
        else:
            text_edit.setPlainText(self.model_structure)


class Process_Widget(QDialog):
    def __init__(self, thread: TrainEvaluateThread = None, parent=None):
        super().__init__(parent)

        self.model_structure_texteditor = QTextEdit()
        self.current_thread = thread

        self.init_ui()

    def init_ui(self):
        _setup_model_text_dialog(self, translate("训练评估"), self.model_structure_texteditor)

    def closeEvent(self, close_event):
        if self.current_thread:
            if self.current_thread.isRunning():
                MessageBox.warning(self, translate("警告"), translate("请等待模型训练结束!"))
                close_event.ignore()
            else:
                close_event.accept()
        else:
            close_event.accept()

    def show_widget(self):
        self.setWindowModality(Qt.WindowModal)
        self.show()

    def exec(self):
        super().exec()
        return True


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AiWindow()
    window.show()
    window.exec()
