from pathlib import Path
import sqlite3
from unittest.mock import Mock

import numpy as np
import pytest
import soundfile as sf
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QMessageBox, QLineEdit, QMenu, QPushButton

from base.ai.model_catalog import ModelRecord
from base.ai.ai_model_contract import AiModelError
from base.ai.model_service import AiModelService
from base.ai.sample_import import collect_labeled_folders, labeled_subfolders
from ui.ai.folder_import_dialog import AiFolderImportDialog
from ui.ai.model_evaluation_dialog import AiModelEvaluationDialog
from ui.ai.model_manager_dialog import AiModelManagerDialog
from ui.ai.result_presentation import score_text
from ui.ai.sample_dialog import AiLibrarySelection, AiSampleSettings
from ui.archive_audio_data_dialog import ArchiveAudioDataDialog
from ui.archive_audio_filter_dialog import ArchiveAudioFilterDialog
from base.recording_management import RecordingManager
from consts import error_code
from unit_test.ui.test_ai_management_jobs import wait_channels, wait_finished


def record():
    return ModelRecord('a', '电机检测', 'a/model.onnx', 'a/config.yml', '12', 1,
                       None, '', '', True, True, channel_policy='mixdown')


@pytest.mark.parametrize('mixdown', [True, False])
def test_sample_settings_show_only_relevant_inputs(ui_qapp, mixdown, tmp_path):
    path = tmp_path / 'stereo.wav'
    sf.write(path, np.zeros((16, 2)), 8000)
    dialog = AiSampleSettings(initial={'channel': 1, 'label': 'NG'}, mixdown=mixdown, paths=[path])
    try:
        dialog.show()
        wait_channels(dialog)
        assert dialog.windowTitle() == '通道与标签'
        assert dialog.channel.isVisible()
        assert {'确定', '取消'} <= {button.text() for button in dialog.findChildren(QPushButton)}
        assert dialog.values()['label'] == 'NG'
        assert dialog.values()['channel_policy'] == ('mixdown' if mixdown else 'selected')
        dialog.channel.setCurrentText('CH2')
        assert dialog.values()['channel'] == 1
        assert dialog.values()['channel_policy'] == 'selected'
    finally:
        dialog.close()


def test_context_menu_preserves_batch_selection_and_resets_changed_results(ui_qapp, tmp_path, monkeypatch):
    service = AiModelService(tmp_path / 'models.db', tmp_path)
    dialog = AiModelEvaluationDialog(record(), service=service)
    samples = [dict(path=str(tmp_path / f'{i}.wav'), channel=0, start=0, end=0,
                    label='NG', label_source='human_confirmed', source='local_file') for i in range(3)]
    for item in samples:
        sf.write(item['path'], np.zeros(16), 8000)
    dialog._append_samples(samples)
    dialog.show()
    ui_qapp.processEvents()
    try:
        from PyQt5.QtCore import QItemSelectionModel
        selection = dialog.result_table.selectionModel()
        for row in (0, 1):
            selection.select(dialog.result_table.model().index(row, 0),
                             QItemSelectionModel.Select | QItemSelectionModel.Rows)
        def change(settings):
            wait_channels(settings)
            assert settings.label.currentData() == 'keep'
            assert settings.channel.currentData() == 'keep'
            settings.label.setCurrentIndex(settings.label.findData('OK'))
            return settings.Accepted
        monkeypatch.setattr(AiSampleSettings, 'exec', change)
        monkeypatch.setattr(QMenu, 'exec', lambda menu, position: menu.actions()[0].trigger())
        assert not any(button.text() == '设置所选样本' for button in dialog.findChildren(QPushButton))
        dialog.metric_labels['accuracy'].setText('50.00%')
        position = dialog.result_table.visualRect(dialog.result_table.model().index(0, 0)).center()
        dialog._show_sample_menu(position)
        assert [sample['label'] for sample in dialog.samples] == ['OK', 'OK', 'NG']
        assert all(value.text() == '—' for value in dialog.metric_labels.values())
        # Right-clicking an unselected row targets that row; cancelling keeps results.
        def cancel(settings):
            assert settings.label.currentData() == 'NG'
            return settings.Rejected
        monkeypatch.setattr(AiSampleSettings, 'exec', cancel)
        dialog.metric_labels['accuracy'].setText('50.00%')
        position = dialog.result_table.visualRect(dialog.result_table.model().index(2, 0)).center()
        dialog._show_sample_menu(position)
        assert {index.row() for index in dialog.result_table.selectedIndexes()} == {2}
        assert dialog.metric_labels['accuracy'].text() == '50.00%'
        monkeypatch.setattr(dialog, "job", Mock(busy=True))
        edit = Mock()
        monkeypatch.setattr(AiSampleSettings, 'exec', edit)
        dialog._show_sample_menu(position)
        dialog.edit_samples()
        edit.assert_not_called()
        dialog.job.busy = False
    finally:
        dialog.close()


@pytest.fixture
def library_rows(monkeypatch, tmp_path):
    monkeypatch.setattr("consts.model_consts.DATABASE_PATH", str(tmp_path / "audio_data.db"))
    rows = [
        ('a', str(tmp_path / '项目甲/audio/2026-12-03_10-00-00_工位1_正转_型号甲.wav'), '型号甲', 44100, '2026-12-03', 'OK', 'SN001', None),
        ('b', str(tmp_path / '项目乙/audio/2026-12-03_10-00-01_工位2_反转_型号乙.wav'), '型号乙', 48000, '2026-12-03', 'NG', 'SN002', None),
    ]
    monkeypatch.setattr(RecordingManager, 'get_record_audio_data', lambda self: (error_code.OK, rows))
    monkeypatch.setattr(RecordingManager, 'query_stimulus_name_and_id', lambda self: (error_code.OK, {}))
    return rows


def test_library_picker_reuses_current_archive_view_and_filter(ui_qapp, library_rows):
    picker = AiLibrarySelection()
    archive = ArchiveAudioDataDialog(Mock())
    try:
        picker.show()
        ui_qapp.processEvents()
        assert [picker.model().headerData(i, Qt.Horizontal) for i in range(picker.model().columnCount())] == [
            archive.model().headerData(i, Qt.Horizontal) for i in range(archive.model().columnCount())]
        assert picker.model().item(0, 3).text() == 'SN001'
        filters = picker.create_filter_dialog({})
        assert isinstance(filters, ArchiveAudioFilterDialog)
        filters.close()
        assert not picker.delete_btn.isVisible() and not picker.package_btn.isVisible()
        assert picker.order_btn.isVisible()
        picker.filter_audio_data_at_filter_config({'select_product_model': '型号乙'})
        picker.is_filter_flag = True
        picker.load_audio_data_to_view()
        picker.model().item(0, 0).setCheckState(Qt.Checked)
        assert list(picker.select_wave_data.values()) == [library_rows[1]]
        picker.show_all_wave()
        assert picker.model().rowCount() == 2 and not picker.select_wave_data
    finally:
        picker.close()
        archive.close()


def test_library_selection_keeps_labels_for_manual_confirmation(ui_qapp, library_rows, tmp_path, monkeypatch):
    path = Path(library_rows[1][1])
    path.parent.mkdir(parents=True)
    sf.write(path, np.zeros((16, 2)), 8000)
    service = AiModelService(tmp_path / 'models.db', tmp_path)
    evaluation = AiModelEvaluationDialog(record(), service=service)
    def select_one(dialog):
        dialog.model().item(1, 0).setCheckState(Qt.Checked)
        dialog.accept()
        return dialog.Accepted
    monkeypatch.setattr(AiLibrarySelection, 'exec', select_one)
    def choose_second(settings):
        wait_channels(settings)
        settings.channel.setCurrentText('CH2')
        return settings.Accepted
    monkeypatch.setattr(AiSampleSettings, 'exec', choose_second)
    try:
        evaluation.select_library()
        assert len(evaluation.samples) == 1
        sample = evaluation.samples[0]
        assert sample['path'] == str(Path(library_rows[1][1]).resolve())
        assert sample['source'] == 'audio_library'
        assert sample['channel'] == 1 and sample['channel_policy'] == 'selected'
        assert evaluation.result_table.item(0, 1).text() == 'CH2'
        assert sample['label'] is None and sample['label_source'] == 'unlabeled'
    finally:
        evaluation.close()


def test_folder_and_library_evaluate_selected_channel(ui_qapp, library_rows, tmp_path, monkeypatch):
    from base.ai.ai_model_contract import read_json, write_json
    from unit_test.ai_model_cases import make_package

    source = make_package(tmp_path / 'source')
    manifest = read_json(source / 'manifest.json')
    manifest['audio']['channel_policy'] = 'mixdown'
    write_json(source / 'manifest.json', manifest)
    # CH1 and the mix predict OK. Only CH2 predicts NG.
    root = tmp_path / 'batch'
    stereo = np.tile([0.75, -0.25], (16, 1))
    for path in (root / 'NG/stereo.wav', Path(library_rows[1][1]), root / 'OK/mono.wav'):
        path.parent.mkdir(parents=True)
        sf.write(path, stereo[:, 0] if path.name == 'mono.wav' else stereo, 8000)

    def import_folder(dialog):
        dialog.paths['root'].setText(str(root))
        wait_channels(dialog)
        assert dialog.channel.count() == 3
        dialog.channel.setCurrentIndex(dialog.channel.findData(1))
        assert dialog.channel.currentText() == 'CH2（1/2 条可用）'
        dialog._import()
        return dialog.result()

    def select_library(dialog):
        dialog.model().item(1, 0).setCheckState(Qt.Checked)
        dialog.accept()
        return dialog.result()

    def select_channel(dialog):
        wait_channels(dialog)
        assert dialog.channel.findText('CH3') == -1
        dialog.channel.setCurrentText('CH2')
        return dialog.Accepted

    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.Yes)
    monkeypatch.setattr(AiFolderImportDialog, 'exec', import_folder)
    monkeypatch.setattr(AiLibrarySelection, 'exec', select_library)
    monkeypatch.setattr(AiSampleSettings, 'exec', select_channel)
    service = AiModelService(tmp_path / 'app/db.sqlite', tmp_path / 'app')
    manager = AiModelManagerDialog(service.catalog, service=service)
    try:
        manager._start('import', {'source': str(source)})
        wait_finished(ui_qapp, manager.job)
        assert len(manager.records) == 1, manager.error_label.text()
        evaluation = AiModelEvaluationDialog(manager.records[0], service=service)
        try:
            evaluation.select_folders()
            evaluation.select_library()
            assert len(evaluation.samples) == 3
            evaluation.start_evaluation()
            wait_finished(ui_qapp, evaluation.job)
            table = evaluation.result_table
            for row in range(3):
                assert table.item(row, 1).text() == 'CH2'
                if table.item(row, 0).text() == 'mono.wav':
                    assert table.item(row, 3).text() == '执行失败'
                    assert '通道不存在' in table.item(row, 5).toolTip()
                else:
                    assert table.item(row, 3).text() == 'NG'
            assert '推理成功 2 条，失败 1 条' in evaluation.status_label.text()
            assert evaluation.metric_labels['accuracy'].text() == '100.00%'
        finally:
            evaluation.job.shutdown()
            evaluation.close()
    finally:
        manager.job.shutdown()
        manager.close()


def test_confirming_library_selection_stops_preview(ui_qapp, library_rows, monkeypatch):
    picker = AiLibrarySelection()
    try:
        playing = [True]
        monkeypatch.setattr(picker.playback_controller, 'is_audio_playing', lambda: playing[0])
        stopped = Mock(side_effect=lambda: playing.__setitem__(0, False))
        monkeypatch.setattr(picker.playback_controller, 'stop_audio_playback', stopped)
        picker._playback_poll_timer.start()
        picker.accept()
        stopped.assert_called_once()
        assert not picker._playback_poll_timer.isActive()
        assert picker.result() == picker.Accepted
    finally:
        picker.close()


def test_folder_import_recurses_case_insensitively_and_rejects_conflicts(tmp_path):
    for folder, file in [('ok/batch', 'good.WAV'), ('NG', 'bad.wav')]:
        path = tmp_path / folder / file
        path.parent.mkdir(parents=True)
        path.touch()
    (tmp_path / 'ignored.wav').touch()
    pairs = collect_labeled_folders(labeled_subfolders(tmp_path))
    assert [(Path(path).name, label) for path, label in pairs] == [('good.WAV', 'OK'), ('bad.wav', 'NG')]
    assert collect_labeled_folders([(tmp_path / 'ok', 'OK'), (tmp_path / 'NG', 'NG')]) == pairs
    with pytest.raises(ValueError, match='同一条音频'):
        collect_labeled_folders([(tmp_path, 'OK'), (tmp_path / 'NG', 'NG')])
    (tmp_path / 'empty').mkdir()
    with pytest.raises(ValueError, match='没有 WAV'):
        collect_labeled_folders([(tmp_path / 'empty', 'OK')])
    with pytest.raises(FileNotFoundError):
        collect_labeled_folders([(tmp_path / 'missing', 'NG')])


@pytest.mark.parametrize('score,expected', [(0, '0.00%'), (9.23872e-7, '<0.01%'),
                                         (0.5, '50.00%'), (0.999999, '>99.99%'), (1, '100.00%')])
def test_probability_display_does_not_change_value(score, expected):
    prediction = dict(score=score, score_kind='probability')
    assert score_text(prediction) == expected
    assert prediction['score'] == score


@pytest.mark.parametrize('score,expected', [
    (0.4999998, '<50.00%'), (0.5, '50.00%'), (0.5000002, '>50.00%'),
])
def test_evaluation_score_near_threshold(score, expected):
    assert score_text(dict(score=score, score_kind='probability', threshold=0.5)) == expected


def test_non_probability_scores_are_not_percentages():
    assert score_text(dict(score=7, score_kind='vote_count')) == '7 票'
    assert score_text(dict(score=-0.234567, score_kind='decision')) == '-0.2346'


def test_folder_dialog_requires_explicit_label_confirmation(ui_qapp, tmp_path, monkeypatch):
    for name in ['OK', 'NG']:
        (tmp_path / name).mkdir()
        sf.write(tmp_path / name / 'sample.wav', np.zeros(16), 8000)
    dialog = AiFolderImportDialog(mixdown=True)
    dialog.paths['root'].setText(str(tmp_path))
    wait_channels(dialog)
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.No)
    dialog._import()
    assert not dialog.entries
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.Yes)
    dialog._import()
    assert len(dialog.entries) == 2
    assert dialog.channel.count() == 1 and dialog.channel.currentText() == 'CH1'
    dialog.close()
    separate = AiFolderImportDialog()
    separate.mode.setCurrentIndex(1)
    separate.paths['OK'].setText(str(tmp_path / 'OK'))
    separate.paths['NG'].setText(str(tmp_path / 'NG'))
    wait_channels(separate)
    separate._import()
    assert separate.entries == dialog.entries
    separate.close()


@pytest.mark.parametrize('mixdown', [False, True])
def test_folder_channel_visibility_matches_model_policy(ui_qapp, mixdown, tmp_path):
    dialog = AiFolderImportDialog(mixdown=mixdown)
    try:
        assert not dialog.channel.isEnabled() and dialog.channel.count() == 0
        for name in ('OK', 'NG'):
            (tmp_path / name).mkdir()
            sf.write(tmp_path / name / 'sample.wav', np.zeros((16, 2)), 8000)
            dialog.paths[name].setText(str(tmp_path / name))
        dialog.paths['root'].setText(str(tmp_path))
        for mode in (0, 1, 0):
            dialog.mode.setCurrentIndex(mode)
            dialog.show()
            wait_channels(dialog)
            assert dialog.channel.count() == 2 + int(mixdown)
            assert dialog.channel.isVisible() and dialog.channel.isEnabled()
            assert (dialog.channel.findData('mixdown') >= 0) == mixdown
            dialog.channel.setCurrentText('CH2')
            assert dialog.channel.selection() == dict(channel=1, channel_policy='selected')
            assert dialog.channel.geometry().top() > dialog.mode.geometry().bottom()
            dialog.hide()
    finally:
        dialog.close()


def test_folder_scan_reports_unreadable_directory(tmp_path, monkeypatch):
    def denied(*args, **kwargs):
        kwargs['onerror'](PermissionError('access denied'))
        return []
    monkeypatch.setattr('base.ai.sample_import.os.walk', denied)
    with pytest.raises(PermissionError, match='access denied'):
        collect_labeled_folders([(tmp_path, 'OK')])


def test_folder_change_clears_previous_channels_and_unreadable_files(ui_qapp, tmp_path):
    for name in ('OK', 'NG'):
        for folder, size in [('stereo', 2), ('mono', 1), ('invalid', 0)]:
            path = tmp_path / folder / name / 'test.wav'
            path.parent.mkdir(parents=True)
            if size:
                sf.write(path, np.zeros((16, size)), 8000)
            else:
                path.touch()
    dialog = AiFolderImportDialog(mixdown=True)
    try:
        root = dialog.paths['root']
        root.setText(str(tmp_path / 'stereo'))
        wait_channels(dialog)
        dialog.channel.setCurrentText('CH2')
        root.setText(str(tmp_path / 'mono'))
        assert not dialog.channel.isEnabled() and not dialog.channel.entries
        wait_channels(dialog)
        assert dialog.channel.count() == 1 and dialog.channel.currentText() == 'CH1'
        root.setText(str(tmp_path / 'invalid'))
        for _ in range(100):
            if '无法读取' in dialog.channel.placeholderText():
                break
            QTest.qWait(30)
        assert '无法读取' in dialog.channel.placeholderText()
        assert dialog.channel.count() == 0 and not dialog.channel.isEnabled()
        assert not dialog.channel.entries
    finally:
        dialog.close()


def test_mono_mixdown_is_ch1_for_import_and_batch_edit(ui_qapp, tmp_path, monkeypatch):
    mono, stereo = tmp_path / 'mono.wav', tmp_path / 'stereo.wav'
    sf.write(mono, np.zeros(16), 8000)
    sf.write(stereo, np.zeros((16, 2)), 8000)
    dialog = AiModelEvaluationDialog(record(), service=AiModelService(tmp_path / 'models.db', tmp_path))
    warnings = []
    monkeypatch.setattr(QMessageBox, 'warning', lambda parent, title, text: warnings.append(title))

    def choose(settings):
        wait_channels(settings)
        settings.channel.setCurrentIndex(settings.channel.findData(policy))
        settings.label.setCurrentIndex(settings.label.findData(label))
        return settings.Accepted

    monkeypatch.setattr(AiSampleSettings, 'exec', choose)
    try:
        policy, label = 0, 'OK'
        dialog.add_paths([mono], 'local_file')
        policy, label = 'mixdown', 'NG'
        dialog.add_paths([stereo, mono], 'local_file')
        assert warnings == ['样本标签冲突'] and len(dialog.samples) == 1
        label = 'OK'
        dialog.add_paths([stereo, mono], 'local_file')
        assert [s['channel_policy'] for s in dialog.samples] == ['selected', 'mixdown']
        dialog.result_table.selectAll()
        dialog.edit_samples()
        assert [s['channel_policy'] for s in dialog.samples] == ['selected', 'mixdown']
        policy = 0
        dialog.add_paths([mono, stereo], 'local_file')
        assert [s['channel_policy'] for s in dialog.samples] == ['selected', 'mixdown', 'selected']
    finally:
        dialog.close()


def test_folder_mixdown_deduplicates_mono_added_later_as_ch1(ui_qapp, tmp_path, monkeypatch):
    mono, stereo = tmp_path / 'OK/mono.wav', tmp_path / 'NG/stereo.wav'
    for path, channels in ((mono, 1), (stereo, 2)):
        path.parent.mkdir()
        sf.write(path, np.zeros((16, channels)), 8000)
    dialog = AiModelEvaluationDialog(record(), service=AiModelService(tmp_path / 'models.db', tmp_path))

    def import_folder(settings):
        settings.paths['root'].setText(str(tmp_path))
        wait_channels(settings)
        assert settings.channel.currentData() == 'mixdown'
        settings._import()
        return settings.result()

    def choose_mono(settings):
        wait_channels(settings)
        settings.label.setCurrentIndex(settings.label.findData('OK'))
        return settings.Accepted

    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.Yes)
    monkeypatch.setattr(AiFolderImportDialog, 'exec', import_folder)
    monkeypatch.setattr(AiSampleSettings, 'exec', choose_mono)
    try:
        dialog.select_folders()
        dialog.add_paths([mono], 'audio_library')
        assert [(s['label'], s['channel_policy']) for s in dialog.samples] == [('OK', 'selected'), ('NG', 'mixdown')]
    finally:
        dialog.close()


def test_sample_conflict_is_atomic_and_duplicates_keep_metrics(ui_qapp, tmp_path, monkeypatch):
    dialog = AiModelEvaluationDialog(record())
    sample = dict(path=str(tmp_path / 'a.wav'), channel=0, start=0, end=0,
                  label='OK', label_source='human_confirmed', source='labeled_folder')
    dialog._append_samples([sample])
    dialog.metric_labels['accuracy'].setText('100.00%')
    dialog._append_samples([sample])
    assert len(dialog.samples) == 1
    assert dialog.metric_labels['accuracy'].text() == '100.00%'
    warning = Mock()
    monkeypatch.setattr(QMessageBox, 'warning', warning)
    dialog._append_samples([dict(sample, path=str(tmp_path / 'b.wav')), dict(sample, label='NG')])
    assert len(dialog.samples) == 1
    assert dialog.samples[0]['label'] == 'OK'
    warning.assert_called_once()
    dialog.close()


def test_evaluation_colors_scores_errors_and_raw_precision(ui_qapp, tmp_path):
    dialog = AiModelEvaluationDialog(record())
    dialog._append_samples([dict(path=str(tmp_path / 'a.wav'), channel=0, start=0, end=0,
                                label='NG', label_source='human_confirmed', source='labeled_folder')])
    prediction = dict(label='OK', score=0.5000000001, score_kind='probability', threshold=0.5, comparison='ge')
    dialog._progress(dict(sample=dialog.samples[0], prediction=prediction, error=None))
    table = dialog.result_table
    assert table.columnCount() == 6
    assert table.item(0, 1).text() == '混合全部通道'
    assert table.item(0, 4).text() == '50.00%'
    assert '0.5000000001' in table.item(0, 4).toolTip()
    assert table.item(0, 5).text() == '误判'
    assert table.item(0, 2).foreground().color() != table.item(0, 3).foreground().color()
    assert table.item(0, 0).text() == 'a.wav'
    assert '混合全部通道' in table.item(0, 0).toolTip()
    assert dialog.status_label.text() == '已处理 1 / 1'
    dialog._reset_results()
    dialog._progress(dict(sample=dialog.samples[0], prediction=None, error={'message': '文件无法读取'}))
    assert dialog.status_label.text() == '已处理 1 / 1'
    assert table.item(0, 5).text() == '失败'
    assert table.item(0, 5).toolTip() == '文件无法读取'
    dialog.close()


def test_rename_changes_only_registry_name(tmp_path):
    service = AiModelService(tmp_path / 'models.db', tmp_path)
    with sqlite3.connect(service.database_path) as db:
        db.execute('CREATE TABLE training_model_table (model_id TEXT PRIMARY KEY, model_name TEXT)')
        db.executemany('INSERT INTO training_model_table VALUES (?, ?)', [('a', 'old'), ('b', 'other')])
    service.get_record = Mock(return_value=record())
    service.usage = Mock(return_value=[])
    package = tmp_path / 'config.yml'
    package.write_text('original package', encoding='utf-8')
    service.rename_model('a', ' 新名称 ')
    with sqlite3.connect(service.database_path) as db:
        assert db.execute('SELECT model_name FROM training_model_table WHERE model_id="a"').fetchone()[0] == '新名称'
    assert package.read_text(encoding='utf-8') == 'original package'
    for name in ['', '   ', 'other', 'x\ny', 'x' * 121]:
        with pytest.raises(AiModelError):
            service.rename_model('a', name)
    service.usage.return_value = ['queue']
    with pytest.raises(AiModelError, match='引用'):
        service.rename_model('a', 'blocked')


def test_inline_rename_saves_and_escape_cancels(ui_qapp):
    source = Mock(list_records=Mock(return_value=(record(),)))
    service = Mock()
    dialog = AiModelManagerDialog(source, service=service)
    dialog.show()
    ui_qapp.processEvents()
    item = dialog.table.item(0, 0)
    assert item.flags() & Qt.ItemIsEditable
    assert not dialog.table.item(0, 1).flags() & Qt.ItemIsEditable
    dialog.table.editItem(item)
    editor = dialog.table.findChild(QLineEdit)
    editor.setText('新名称')
    QTest.keyClick(editor, Qt.Key_Return)
    ui_qapp.processEvents()
    service.rename_model.assert_called_once_with('a', '新名称')
    assert dialog.selected_record().model_name == '新名称'
    assert dialog.table.item(0, 0).text() == '新名称'
    dialog.table.editItem(item)
    editor = next(e for e in dialog.table.findChildren(QLineEdit) if e.isVisible())
    editor.setText('取消修改')
    QTest.keyClick(editor, Qt.Key_Escape)
    ui_qapp.processEvents()
    assert dialog.table.item(0, 0).text() == '新名称'
    assert service.rename_model.call_count == 1
    dialog.close()


def test_inline_rename_failure_keeps_old_name(ui_qapp, monkeypatch):
    service = Mock()
    service.rename_model.side_effect = AiModelError('registry_write', '已存在同名模型')
    monkeypatch.setattr(QMessageBox, 'warning', Mock())
    dialog = AiModelManagerDialog(Mock(list_records=lambda: (record(),)), service=service)
    dialog.show()
    dialog.table.editItem(dialog.table.item(0, 0))
    editor = dialog.table.findChild(QLineEdit)
    editor.setText('重复名称')
    QTest.keyClick(editor, Qt.Key_Return)
    ui_qapp.processEvents()
    assert dialog.table.item(0, 0).text() == record().model_name
    assert dialog.selected_record().model_name == record().model_name
    dialog.close()
