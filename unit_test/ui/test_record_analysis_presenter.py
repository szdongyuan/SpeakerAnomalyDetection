"""Selection renders memory results only and releases old data."""

from copy import deepcopy
from dataclasses import replace
from datetime import datetime

import pytest
from PyQt5.QtCore import QEvent

from base.analysis.contracts import AnalysisInstance
from base.analysis.executor import execute_task
from base.record_analysis_request import RecordAnalysisItem
from base.motor_daily_wav_records import DailyWavRecord
from ui.sequence.record_analysis_dialog import RecordAnalysisDialog
from ui.sequence.record_analysis_presenter import RecordAnalysisPresenter
from ui.sequence.record_analysis_results import build_record_analysis_results
from unit_test.ui.test_record_analysis_results import real_results
from unit_test.ui.test_record_analysis_view_layout import text as label_text


@pytest.mark.parametrize('kind,metric,label', [
    ('SPL', 'overall_spl', '总体声压级'), ('SPL', 'curve_y', '声压级时间曲线'),
    ('FFT', 'curve_y', '频谱曲线'), ('FBA', 'curve_y', '各频段声级'),
    ('LOUD', 'curve_y', '响度时间曲线'), ('LOUD', 'steady_state_average', '稳态平均响度'),
    ('LOUD', 'max_transient', '最大瞬态响度'),
    ('SHRP', 's_max_acum', '最大尖锐度'), ('SHRP', 's_mean_acum', '平均尖锐度'),
    ('SHRP', 's_stationary_acum', '稳态尖锐度'), ('SHRP', 'curve_y', '尖锐度时间曲线'),
    ('ROUGH', 'r_mean_asper', '平均粗糙度'), ('ROUGH', 'r_max_asper', '最大粗糙度'),
    ('ROUGH', 'curve_y', '粗糙度时间曲线'),
])
def test_detail_states_judgement_even_when_outputs_are_hidden(qt_app, real_results, kind, metric, label):
    task, _, _ = real_results
    params = dict(limit_checked=True, limit_metric=metric, weighting='A', show_overall_spl=False,
                  display=dict(show_threshold_lines=False, curves=[], heatmaps=[], summary_metrics=[]),
                  advanced=dict(curve_y_unit='sone'), curve_limit_unit='phon',
                  limit_mode='manual', manual_input_mode='constant',
                  scalar_upper_enabled=True, scalar_upper_value=0.01,
                  constant_upper_enabled=True, constant_upper_value=0.01)
    item = RecordAnalysisItem(kind, kind, (0,), params)
    source = execute_task(replace(task, instances=(AnalysisInstance(kind, kind, 0, params),)))
    instance, = source['instance_results']
    assert instance['judgement_status'] == 'completed', instance.get('error')
    dialog = RecordAnalysisDialog()
    presenter = RecordAnalysisPresenter(dialog)
    try:
        presenter.set_items((item,))
        presenter.show_result(build_record_analysis_results((item,), source))
        assert label_text(dialog.current_result) == '判定结果：' + instance['judgement']
        summary, = dialog.content.summary_labels
        unit = {'SPL': 'dB(A)', 'FFT': 'dB(A)', 'FBA': 'dB(A)', 'LOUD': 'phon',
                'SHRP': 'acum', 'ROUGH': 'asper'}[kind]
        assert '判定指标' not in summary.text() and '最大超限' not in summary.text()
        assert f'上限：0.01 {unit}' in summary.text()
        assert '下限：' not in summary.text()
        if metric == 'overall_spl':
            assert f"总体声压级：{instance['metrics']['overall_spl']:.2f} {unit}" in summary.text()
        elif metric != 'curve_y':
            key = f'{metric}_phon' if kind == 'LOUD' else metric
            measured = summary.text().split(label + '：')[1].split()[0]
            assert measured == f"{instance['metrics'][key]:.2f}"
        assert all(curve.record_role not in ('upper', 'lower') for curve in dialog.content.curves)
        if kind == 'LOUD':
            assert not dialog.content.plots and not dialog.content.card_labels
        if kind == 'SPL' and metric == 'curve_y':
            assert '总体声压级：' not in summary.text()
    finally:
        presenter.dispose()
        dialog.close()


@pytest.mark.parametrize('kind,params,status,reason', [
    ('SPL', {'limit_checked': False, 'show_overall_spl': True}, '未判定', ''),
    ('Spec', {}, '未判定', ''),
    ('FFT', {'limit_checked': True, 'limit_mode': 'csv'}, '判定失败', 'CSV'),
    ('AI', {'analyse_model_name': 'example'}, '未判定', '确认模型版本'),
    ('RSC', {}, '未判定', '不支持'), ('LP', {}, '未判定', '不支持'),
])
def test_detail_without_completed_judgement(qt_app, real_results, kind, params, status, reason):
    task, _, _ = real_results
    item = RecordAnalysisItem(kind, kind, (0,), params)
    source = execute_task(replace(task, instances=(AnalysisInstance(kind, kind, 0, params),)))
    dialog = RecordAnalysisDialog()
    presenter = RecordAnalysisPresenter(dialog)
    try:
        presenter.set_items((item,))
        presenter.show_result(build_record_analysis_results((item,), source))
        assert label_text(dialog.current_result) == '判定结果：' + status
        if reason:
            assert reason in dialog.content.diagnostic_text()
        summary = '\n'.join(widget.text() for widget in dialog.content.summary_labels)
        assert '上限：' not in summary and '下限：' not in summary
        if kind == 'Spec':
            assert len(dialog.content.images) == 1
    finally:
        presenter.dispose()
        dialog.close()


def test_default_selection_switching_and_independent_current_judgement(qt_app, real_results):
    _, items, result = real_results
    dialog = RecordAnalysisDialog()
    dialog.show_record(DailyWavRecord(datetime(2026, 11, 16), 1, 'record.wav', '正转', 'NG'))
    presenter = RecordAnalysisPresenter(dialog)
    presenter.set_items(items)
    assert presenter.selected_key == 'SPL'
    assert dialog.status.text() == '待分析'
    presenter.show_status('分析中')
    dialog.navigation.setCurrentRow(1)
    assert dialog.status.text() == '分析中'
    current = deepcopy(result)
    for value in current['instance_results']:
        value.update(judgement='OK', judgement_status='completed', violations=[])
    presenter.show_result(build_record_analysis_results(items, current))
    old = dialog.content
    assert dialog.content.plots[0].record_panel_key == 'FFT'
    assert dialog.channel_selector.itemText(0) == '全部通道'
    curves = [c for c in old.curves if c.record_role == 'curve']
    assert len(curves) == 2
    second_pen = curves[1].opts['pen']
    assert second_pen.color() != curves[0].opts['pen'].color()
    dialog.channel_selector.setCurrentIndex(2)
    only, = (c for c in dialog.content.curves if c.record_role == 'curve')
    assert only.name().startswith('CH2') and only.opts['pen'] == second_pen
    assert dialog.current_result.isHidden()
    assert {ch: cell.text() for ch, cell in dialog.content.judgement_cells.items()} == {1: 'OK', 2: 'OK'}
    dialog.channel_selector.setCurrentIndex(0)
    assert len([c for c in dialog.content.curves if c.record_role == 'curve']) == 2
    dialog.navigation.setCurrentRow(4)
    assert old.disposed
    assert dialog.channel_selector.count() == 2
    assert dialog.channel_selector.currentData() == 0
    assert dialog.current_result.isHidden()
    assert {ch: cell.text() for ch, cell in dialog.content.judgement_cells.items()} == {1: 'OK', 2: 'OK'}
    assert label_text(dialog.original_result) == '原测试结果：NG'
    dialog.channel_selector.setCurrentIndex(1)
    assert presenter.selected_channel == 1
    assert len(dialog.content.images) == 1
    presenter.dispose()
    assert dialog.content is None and not presenter.results
    dialog.navigation.setCurrentRow(0)
    assert dialog.content is None
    dialog.close()


def test_failed_heatmap_channel_remains_selectable_and_no_stale_graphics(qt_app, real_results):
    _, items, result = real_results
    broken = deepcopy(result)
    for value in broken['instance_results']:
        if value['analysis_type'] == 'Spec' and value['channel_index'] == 0:
            value.update(execution_status='分析失败', error={'message': 'missing calibration'})
        if value['analysis_type'] == 'FFT':
            value['display_payload'] = {'kind': 'wrong'}
    dialog = RecordAnalysisDialog()
    presenter = RecordAnalysisPresenter(dialog)
    presenter.set_items(items)
    presenter.show_result(build_record_analysis_results(items, broken))
    dialog.navigation.setCurrentRow(3)
    assert dialog.channel_selector.count() == 2
    assert not dialog.content.plots
    assert 'missing calibration' in dialog.content.diagnostic_text()
    dialog.channel_selector.setCurrentIndex(1)
    assert len(dialog.content.images) == 1
    old = dialog.content
    dialog.navigation.setCurrentRow(1)
    assert old.disposed and not dialog.content.plots
    assert '没有折线或频段绘图数据' in dialog.content.diagnostic_text()
    dialog.close()
    assert presenter.disposed and not presenter.results


def test_switch_to_pending_item_then_show_its_result(qt_app, real_results):
    _, items, payload = real_results
    mapped = build_record_analysis_results(items, payload)
    dialog = RecordAnalysisDialog()
    presenter = RecordAnalysisPresenter(dialog)
    try:
        presenter.set_items(items)
        presenter.show_status('分析中')
        presenter.show_result({'SPL': mapped['SPL']})
        assert dialog.content.plots[0].record_panel_key == 'SPL'
        dialog.navigation.setCurrentRow(1)
        assert dialog.status.text() == '分析中' and dialog.content is None
        presenter.show_result({'FFT': mapped['FFT']})
        assert dialog.content.plots[0].record_panel_key == 'FFT'
        dialog.navigation.setCurrentRow(0)
        assert dialog.content.plots[0].record_panel_key == 'SPL'
    finally:
        dialog.close()


def test_parent_destruction_releases_presenter_results(qt_app, real_results):
    from PyQt5.QtWidgets import QDialog
    parent = QDialog()
    dialog = RecordAnalysisDialog(parent)
    presenter = RecordAnalysisPresenter(dialog)
    _, items, result = real_results
    presenter.set_items(items)
    presenter.show_result(build_record_analysis_results(items, result))
    old = dialog.content
    curves = list(old.curves)
    parent.deleteLater()
    qt_app.sendPostedEvents(None, QEvent.DeferredDelete)
    assert presenter.disposed and not presenter.results and presenter.dialog is None
    assert old.disposed and all(curve.full_x.size == 0 for curve in curves)
