"""Explicit folder-to-label mapping for offline evaluation samples."""

from PyQt5.QtWidgets import (
    QComboBox, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QMessageBox, QSpinBox, QWidget,
)

from base.ai.sample_import import collect_labeled_folders, labeled_subfolders
from ui.ai.model_dialog_base import AiModelDialogBase, model_button
from ui.ai import tr


class AiFolderImportDialog(AiModelDialogBase):
    def __init__(self, parent=None, *, mixdown=False):
        super().__init__(tr('从文件夹添加音频'), parent)
        self.resize(620, 330)
        self.entries = []
        self.add_heading(tr('从文件夹添加音频'), tr('按文件夹指定人工标签，包含子文件夹中的 WAV'))
        panel = QWidget(self)
        form = QFormLayout(panel)
        form.setContentsMargins(24, 18, 24, 18)
        form.setSpacing(12)
        self.mode = QComboBox(panel)
        self.mode.addItems([tr('总目录下包含 OK / NG'), tr('分别指定 OK / NG 文件夹')])
        form.addRow(tr('导入方式'), self.mode)
        self.paths = {}
        self.path_rows = {}
        for key, label in (("root", tr('总目录')), ("OK", tr('OK 文件夹')), ("NG", tr('NG 文件夹'))):
            row = QWidget(panel)
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            edit = QLineEdit(row)
            edit.setPlaceholderText(tr('请选择文件夹'))
            button = model_button(tr('选择'), row)
            button.clicked.connect(lambda checked=False, field=edit: self._choose(field))
            layout.addWidget(edit, 1)
            layout.addWidget(button)
            form.addRow(label, row)
            self.paths[key] = edit
            self.path_rows[key] = (form.labelForField(row), row)
        self.channel = QSpinBox(panel)
        self.channel.setRange(1, 256)
        self.channel.setEnabled(not mixdown)
        self.channel.setVisible(not mixdown)
        form.addRow(tr('WAV 通道'), QLabel(tr('按模型配置混合全部通道')) if mixdown else self.channel)
        self.root_layout.addWidget(panel)
        self.mode.currentIndexChanged.connect(self._switch_mode)
        self._switch_mode()
        footer = self.add_footer()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        buttons.button(QDialogButtonBox.Ok).setText(tr('确认导入'))
        buttons.button(QDialogButtonBox.Cancel).setText(tr('取消'))
        buttons.accepted.connect(self._import)
        buttons.rejected.connect(self.reject)
        footer.addStretch()
        footer.addWidget(buttons)

    def _switch_mode(self):
        for key, widgets in self.path_rows.items():
            for widget in widgets:
                widget.setVisible((key == "root") == (self.mode.currentIndex() == 0))

    def _choose(self, field):
        path = QFileDialog.getExistingDirectory(self, tr('选择音频文件夹'), field.text())
        if path:
            field.setText(path)
            field.setToolTip(path)

    def _import(self):
        try:
            keys = ["root"] if self.mode.currentIndex() == 0 else ["OK", "NG"]
            if any(not self.paths[key].text().strip() for key in keys):
                raise ValueError(tr('请先选择文件夹'))
            folders = (labeled_subfolders(self.paths["root"].text()) if keys == ["root"] else
                       [(self.paths[key].text(), key) for key in keys])
            entries = collect_labeled_folders(folders)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, tr('文件夹无法导入'), str(error))
            return
        ok = sum(label == "OK" for _, label in entries)
        message = tr('将添加 OK {ok} 条、NG {ng} 条。\n请确认文件夹分类正确，这些标签将用于评估准确率。').format(ok=ok, ng=len(entries) - ok)
        if QMessageBox.question(self, tr('确认样本标签'), message) == QMessageBox.Yes:
            self.entries = entries
            self.accept()
