import csv
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from base.ai.result_summary import AI_HEADER, LEGACY_AI_HEADER, pass_condition
from base.analysis.storage import SUMMARY_ARTIFACTS, save_instance_artifacts, save_summary_artifacts
from base.audio_analysis_result_source import (
    discover_recording_results, item_channels, read_item_scalars, read_saved_selection,
)
from base.saved_analysis_csv_reader import describe_saved_csv, read_saved_csv
from base.saved_analysis_models import SAVED_SOUND_QUALITY_ANALYSES as SOUND_QUALITY_ANALYSES


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        csv.writer(stream).writerows([header, *rows])
    return path


def read(path):
    descriptor, _, _ = describe_saved_csv(path)
    assert descriptor is not None
    return read_saved_csv(descriptor)


def test_legacy_ai_summary_is_compact_without_rewriting_or_rejudging(tmp_path):
    data = dict(zip(LEGACY_AI_HEADER, ["1", "CH2", "NG", "", "", "In2", "1", "model", "1.0",
                                      "0.5", "probability", "gt", "0.5"]))
    data["模型包摘要"] = "private-metadata"
    path = write(tmp_path / "item_AI判定汇总.csv", LEGACY_AI_HEADER,
                 [[data.get(key, "") for key in LEGACY_AI_HEADER]])
    before = path.read_bytes()
    result = read(path)
    assert result.read_ok and path.read_bytes() == before
    assert [(m.metric, m.value) for m in result.metrics] == [
        ("模型名称", "model"), ("分数", "0.5"), ("通过条件", "OK 概率 > 0.5"),
    ]
    assert all(m.judgement == "NG" and m.channel_id == "CH2" for m in result.metrics)
    path.write_bytes(before.replace(b"In2", b"In1"))
    assert not read(path).read_ok


@pytest.mark.parametrize("score,condition", [("nan", "OK 概率 ≥ 0.5"), ("0.5", "")])
def test_ai_summary_rejects_invalid_success(tmp_path, score, condition):
    path = write(tmp_path / "item_AI判定汇总.csv", AI_HEADER, [["CH1", "OK", "model", score, condition]])
    assert not read(path).read_ok


def test_ai_summary_conditions_use_the_model_score_units():
    assert pass_condition("vote_count", "ge", 0.55, 10) == "OK 票数 ≥ 6（共 10 票）"
    assert pass_condition("vote_ratio", "le", 0.3) == "OK 得票率 ≤ 0.3"
    assert pass_condition("decision", "lt", -0.1) == "决策分数 < -0.1"


def test_legacy_summary_preserves_explicit_limit_weighting(tmp_path):
    path = write(tmp_path / '声压级_总体声压级.csv',
                 ['通道', '总体声压级dB(Z)', '上限dB(A)', 'result'], [['CH1', 30, 40, 'OK']])
    metric = read(path).metrics[0]
    assert metric.unit == 'dB(Z)' and metric.limit_unit == 'dB(A)'


@pytest.mark.parametrize("checked", [True, False])
def test_vibration_rms_saves_one_summary_and_reuses_recorded_waveform(tmp_path, checked):
    wav = tmp_path / "audio" / "OK" / "mixed.wav"
    config = {"limit_checked": checked, "lower_limit": None, "upper_limit": 0.5}
    instances = tuple(SimpleNamespace(
        config_key="振动 RMS 1", analysis_type="VIBRATION_RMS", channel_index=index, parameters=config,
    ) for index in (2, 1))
    task = SimpleNamespace(analysis_result_directory=str(tmp_path), wav_path=str(wav),
                           instances=instances, task_id="rms")
    group = []
    for instance, rms in zip(instances, (0.6, 0.0000123456)):
        result = {
            "metrics": {"rms": rms, "unit": "m/s²", "analysis_start_time_sec": 0.2,
                        "analysis_end_time_sec": 0.8},
            "judgement": ("NG" if rms > 0.5 else "OK") if checked else None,
        }
        assert save_instance_artifacts(task, instance, result) == []
        group.append((instance, result))

    outcome = save_summary_artifacts(task, {"rms": group})["rms"]
    assert outcome["status"] == "saved" and outcome["kind"] == "vibration_rms_summary_csv"
    path = Path(outcome["path"])
    assert path == tmp_path / "csv" / "OK" / "mixed" / "振动_RMS_1_振动RMS汇总.csv"
    assert list(path.parent.iterdir()) == [path]
    before = path.read_bytes()
    write(path.parent / "振动_振动波形.csv",
          ["时间 (s)", "CH2_振动加速度 m/s²", "CH3_振动加速度 m/s²", "CH4_振动加速度 m/s²"],
          [[0, 1, 2, 3], [1, 4, 5, 6]])
    found = discover_recording_results(wav)
    assert not found.issues and len(found.items) == 2
    item, = [i for i in found.items if i.analysis_type == "VIBRATION_RMS"]
    assert [name for name, _ in item_channels(item)[0]] == ["CH2", "CH3"]
    scalars = read_item_scalars(item)
    assert not scalars.issues and [v.channel_id for v in scalars.values] == ["CH2", "CH3"]
    for channel, rms, points, verdict in [("CH2", 0.0000123456, [1, 4], "OK"), ("CH3", 0.6, [2, 5], "NG")]:
        selected = read_saved_selection(item, channel)
        assert not selected.issues
        curve, = selected.curves
        np.testing.assert_array_equal(curve.y, points)
        value, = selected.metrics
        assert float(value.value) == rms and value.unit == "m/s²"
        assert value.analysis_window == (0.2, 0.8)
        assert value.lower is None and value.upper == (0.5 if checked else None)
        assert value.judgement == (verdict if checked else "未启用")
    assert path.read_bytes() == before


@pytest.mark.parametrize("unit, end", [("V", 1.0), ("m/s²", 0.1)])
def test_vibration_rms_rejects_incompatible_unit_or_window(tmp_path, unit, end):
    path = write(tmp_path / "X_振动RMS汇总.csv",
                 ["通道", "分析起始时间(s)", "分析结束时间(s)", f"振动 RMS {unit}", "下限m/s²", "上限m/s²", "判定结果"],
                 [["CH1", 0.2, end, 1.25, "", "", "未启用"]])
    assert not read(path).read_ok


def current_artifacts(tmp_path, kind='SPL', channel=0):
    root = tmp_path / 'sample'
    wav = root / 'audio' / 'OK' / 'record.wav'
    unit = {'SPL': 'dB(A)', 'FFT': 'dB', 'FBA': 'dB(Z)', 'LOUD': 'sone',
            'SHRP': 'acum', 'ROUGH': 'asper', 'FLUC': 'vacil'}[kind]
    if kind == 'FLUC':
        # Read a saved format without enabling an unshipped FLUC calculation backend.
        data = root / 'csv' / 'OK' / wav.stem
        key = '自定义_CH7_FLUC'
        curve = write(data / f'{key}_CH{channel + 1}_曲线.csv',
                      ['时间(s)', '波动度vacil', '下限vacil', '上限vacil'],
                      [[0, 20, 10, 40], [1, 25, 10, 40], [2, 21, 10, 40]])
        summary = write(data / f'{key}_波动度汇总_CH{channel + 1}.csv',
                        ['波动度90百分位值vacil', '平均波动度vacil', '最大波动度vacil',
                         '判定指标', '下限vacil', '上限vacil', '判定结果'],
                        [[.25, .25, .25, 'f_mean_vacil_hms', .1, .4, 'OK']])
        return wav, (curve, summary)
    params = {'limit_checked': True, 'limit_metric': 'overall_spl' if kind == 'SPL' else 'curve_y'}
    instance = SimpleNamespace(config_key='自定义_CH7_' + kind, analysis_type=kind,
                               channel_index=channel, parameters=params)
    task = SimpleNamespace(analysis_result_directory=str(root), wav_path=str(wav),
                           instances=(instance,), task_id='saved-view-test')
    metrics = {'unit': unit, 'overall_spl': 24.0, 'overall_lower_limit': 10.0,
               'overall_upper_limit': 40.0, 'limit_metric': 'curve_y',
               'steady_state_average_sone': .4, 'max_transient_sone': .6,
               'valid_frame_count': 3, 'frame_count': 3, 'field_type': 'free',
               'method': 'saved-method', 'implementation_revision': 'test'}
    if kind in SOUND_QUALITY_ANALYSES:
        metrics.update({key: .25 for key, _ in SOUND_QUALITY_ANALYSES[kind]['metrics']})
    payload = {'x': np.array([0., 1., 2.]), 'y': np.array([20., 25., 21.]),
               'lower': np.array([10., 10., 10.]), 'upper': np.array([40., 40., 40.]), 'y_unit': unit}
    result = {'metrics': metrics, 'display_payload': payload, 'judgement': 'OK', 'judgement_status': 'completed'}
    outcomes = save_instance_artifacts(task, instance, result)
    if kind in SUMMARY_ARTIFACTS:
        outcomes.extend(save_summary_artifacts(task, {instance.config_key: [(instance, result)]}).values())
    assert all(a['status'] == 'saved' for a in outcomes), outcomes
    return wav, tuple(Path(a['path']) for a in outcomes)


@pytest.mark.parametrize('kind', ['SPL', 'FFT', 'FBA', 'LOUD', 'SHRP', 'ROUGH', 'FLUC'])
def test_current_writer_roundtrip_is_readonly_and_preserves_identity(tmp_path, kind):
    wav, files = current_artifacts(tmp_path, kind)
    before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    found = discover_recording_results(wav)
    assert len(found.items) == 1 and not found.issues
    item = found.items[0]
    assert item.key == '自定义_CH7_' + kind
    assert ('CH1', '') in item.channels
    selection = read_saved_selection(item, 'CH1')
    assert not selection.issues
    assert len(selection.curves) == 1
    curve = selection.curves[0]
    assert curve.analysis_type == kind and curve.channel_id == 'CH1'
    np.testing.assert_array_equal(curve.y, [20., 25., 21.])
    np.testing.assert_array_equal(curve.upper, [40., 40., 40.])
    assert not curve.x.flags.writeable and not curve.y.flags.writeable
    assert bool(selection.metrics) == (kind not in {'FFT', 'FBA'})
    assert all(m.judgement == 'OK' for m in selection.metrics)
    assert before == {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    assert not wav.exists()


@pytest.mark.parametrize('name,x,y,kind', [
    ('实时声压级', 'X轴时间秒', 'SPL_Y轴dB', 'SPL'),
    ('FFT频谱', 'X轴频率Hz', 'FFT_Y轴dB', 'FFT'),
    ('频段能量', 'X轴中心频率Hz', '频段声压级_Y轴dB', 'FBA'),
    ('响度时间曲线', '时间(s)', '响度_sone', 'LOUD'),
    ('尖锐度时间曲线', '时间(s)', '尖锐度acum', 'SHRP'),
    ('粗糙度时间曲线', '时间(s)', '粗糙度asper', 'ROUGH'),
    ('波动度时间曲线', '时间(s)', '波动度vacil', 'FLUC'),
])
def test_legacy_multichannel_curves_preserve_names_and_gaps(tmp_path, name, x, y, kind):
    unit = y.split('轴')[-1] if '轴' in y else {'LOUD':'sone', 'SHRP':'acum', 'ROUGH':'asper', 'FLUC':'vacil'}[kind]
    path = write(tmp_path / f'自定义_{name}.csv',
                 [x, f'CH2(麦克风)_{y}', f'CH10_{y}', f'下限_Y轴{unit}', f'上限_Y轴{unit}'],
                 [[0, 1, 2, '', 5], [1, '', 3, '', 5], [2, 4, 4, '', '']])
    descriptor, channels, issues = describe_saved_csv(path)
    assert not issues
    assert ('CH2', '麦克风') in channels
    result = read_saved_csv(descriptor)
    assert not result.issues
    assert [c.channel_id for c in result.curves] == ['CH2', 'CH10']
    assert result.curves[0].x is result.curves[1].x
    assert np.isnan(result.curves[0].y[1])
    assert np.isnan(result.curves[0].upper[-1])


@pytest.mark.parametrize('header,rows,message', [
    (['时间(s)', '声压级dB(A)', '声压级dB(A)'], [[0, 1, 2]], '重复'),
    (['时间(s)', '声压级dB(A)'], [[0]], '列数'),
    (['时间(s)', '声压级dB(A)'], [['', 2]], '横坐标'),
    (['时间(s)', '声压级dB(A)'], [[1, 2], [0, 1]], '顺序'),
    (['时间(s)', '声压级dB(A)'], [[0, 'bad']], '不是有效数值'),
    (['时间(s)', '声压级dB(A)'], [[0, 'inf']], '有限'),
    (['时间(s)', '声压级dB(A)'], [], '无有效'),
    (['时间(s)', '声压级dB(A)'], [[0, '']], '无有效'),
])
def test_invalid_curve_does_not_manufacture_values(tmp_path, header, rows, message):
    result = read(write(tmp_path / '项目_CH1_曲线.csv', header, rows))
    assert not result.curves
    assert message in ' '.join(result.issues)


def test_old_summary_weighting_segments_and_missing_verdict(tmp_path):
    result = read(write(tmp_path / '声压级_总体声压级.csv',
                        ['通道', '总体声压级dB', '总体下限dB', '总体上限dB', 'result'],
                        [['时间0~1s_CH2(旧名)', '65.20', 50, 70, ''],
                         ['时间1~2s_CH2(旧名)', '', '', 70, 'NG']]))
    assert not result.issues
    first, second = result.metrics
    assert first.unit == first.limit_unit == 'dB(A)'
    assert first.segment_label == '时间0~1s' and first.channel_label == '旧名'
    assert first.judgement == '' and second.judgement == 'NG'
    assert second.value == '数值不可用'


def test_old_split_spl_summaries_remain_selectable_by_channel(tmp_path):
    wav = tmp_path / 'audio' / 'OK' / 'record.wav'
    data = tmp_path / 'csv' / 'OK' / wav.stem
    header = ['总体声压级dB(A)', '下限dB(A)', '上限dB(A)', '判定结果']
    for channel, value, verdict in [('CH1', 65, 'OK'), ('CH2', 75, 'NG')]:
        write(data / f'SPL_{channel}_总体值.csv', header, [[value, '', 70, verdict]])
    item, = discover_recording_results(wav).items
    for channel, value, verdict in [('CH1', 65, 'OK'), ('CH2', 75, 'NG')]:
        result = read_saved_selection(item, channel)
        assert not result.issues
        metric, = result.metrics
        assert (metric.channel_id, float(metric.value), metric.upper, metric.judgement) == (
            channel, value, 70, verdict)


def test_summary_channel_conflict_is_not_assigned_to_another_channel(tmp_path):
    result = read(write(tmp_path / '尖锐度_尖锐度汇总_CH1.csv',
                        ['通道', '最大尖锐度acum', '平均尖锐度acum', '稳态尖锐度acum', '判定结果'],
                        [['CH2', 1, 2, 3, 'OK']]))
    assert not result.metrics
    assert '通道与文件名不一致' in result.issues[0]


def test_unit_mismatch_retains_data_and_reports_limits(tmp_path):
    result = read(write(tmp_path / '响度_CH1_曲线.csv',
                        ['时间(s)', '响度phon', '下限sone', '上限sone'], [[0, 30, .2, .8]]))
    assert len(result.curves) == 1
    assert result.curves[0].limit_unit == 'sone'
    assert '限值单位' in result.issues[0]


def test_selection_duplicate_curve_and_broken_summary_preserve_other_data(tmp_path):
    wav, files = current_artifacts(tmp_path)
    curve = next(p for p in files if p.stem.endswith('曲线'))
    write(curve.parent / '自定义_CH7_SPL_实时声压级.csv',
          ['X轴时间秒', 'CH1_SPL_Y轴dB', '下限_Y轴dB', '上限_Y轴dB'], [[0, 2, '', '']])
    item = discover_recording_results(wav).items[0]
    result = read_saved_selection(item, 'CH1')
    assert not result.curves and result.metrics
    assert '重复曲线' in ' '.join(result.issues)
    # Unreadable summary does not suppress a different recording's valid curve.
    wav2, files2 = current_artifacts(tmp_path / 'other')
    next(p for p in files2 if p.stem.endswith('总体声压级')).write_bytes(b'broken')
    result2 = read_saved_selection(discover_recording_results(wav2).items[0], 'CH1')
    assert result2.curves and not result2.metrics and result2.issues


def test_cancel_propagates(tmp_path):
    path = write(tmp_path / '声压级_CH1_曲线.csv', ['时间(s)', '声压级dB(A)'], [[0, 1]])
    descriptor = describe_saved_csv(path)[0]
    with pytest.raises(InterruptedError):
        read_saved_csv(descriptor, cancel_requested=lambda: True)


def test_changed_file_invalidates_combined_selection(tmp_path):
    wav, files = current_artifacts(tmp_path)
    item = discover_recording_results(wav).items[0]
    def changing_read(descriptor, cancel):
        result = read_saved_csv(descriptor, cancel_requested=cancel)
        with open(descriptor.path, 'a', encoding='utf-8') as stream:
            stream.write('\n')
        return result
    result = read_saved_selection(item, 'CH1', read_file=changing_read)
    assert not result.curves and not result.metrics
    assert '变化' in result.issues[0]


def test_same_item_name_different_types_remain_selectable_and_separate(tmp_path):
    wav = tmp_path / 'sample/audio/OK/record.wav'
    directory = tmp_path / 'sample/csv/OK/record'
    write(directory / '自定义_实时声压级.csv', ['X轴时间秒', 'CH2_SPL_Y轴dB'], [[0, 30]])
    write(directory / '自定义_FFT频谱.csv', ['X轴频率Hz', 'CH3_FFT_Y轴dB'], [[100, 20]])
    found = discover_recording_results(wav)
    assert len(found.items) == 2 and '不同分析类型' in found.issues[0]
    for item in found.items:
        expected = 'CH2' if item.analysis_type == 'SPL' else 'CH3'
        assert item.channels == ((expected, ''),)
        result = read_saved_selection(item, expected)
        assert len(result.curves) == 1 and result.curves[0].analysis_type == item.analysis_type


def test_segmented_multichannel_curves_keep_separate_local_axes(tmp_path):
    result = read(write(tmp_path / '声压级_实时声压级.csv',
                        ['X轴时间秒', '时间0~1s_CH1_SPL_Y轴dB', '时间1~2s_CH1_SPL_Y轴dB'],
                        [[0, 10, 20], [.5, 11, 21], [1, 12, 22]]))
    assert not result.issues
    assert [c.segment_label for c in result.curves] == ['时间0~1s', '时间1~2s']
    np.testing.assert_array_equal(result.curves[0].x, result.curves[1].x)
    np.testing.assert_array_equal(result.curves[1].y, [20, 21, 22])


def test_nonfinite_and_missing_units_do_not_borrow_current_configuration(tmp_path):
    result = read(write(tmp_path / '声压级_CH1_曲线.csv', ['时间(s)', '声压级'], [[0, 1]]))
    assert len(result.curves) == 1 and result.curves[0].y_unit == ''
    assert '未记录测量单位' in result.issues[0]
    result = read(write(tmp_path / '声压级_CH1_总体值.csv',
                        ['总体声压级dB(A)', '下限dB(A)', '上限dB(A)', '判定结果'],
                        [['nan', '', '', '判定失败']]))
    assert result.metrics[0].judgement == '判定失败'
    assert result.metrics[0].value == '数值不可用'


def test_truncated_encoding_and_empty_file_have_diagnostics(tmp_path):
    path = tmp_path / '声压级_CH1_曲线.csv'
    path.write_bytes(b'')
    assert not read(path).read_ok
    path.write_bytes('时间(s),声压级dB(A)\n0,1\n'.encode() + b'\xff')
    result = read(path)
    assert not result.read_ok and not result.curves


def test_summary_loudness_preserves_separate_limit_units(tmp_path):
    result = read(write(tmp_path / '响度_CH1_汇总.csv',
                        ['稳态平均响度phon', '最大瞬态响度phon', '判定指标', '下限sone', '上限sone', '判定结果'],
                        [[30, 40, 'steady_state_average', '', .5, 'NG']]))
    assert not result.issues
    assert all(v.unit == 'phon' and v.limit_unit == 'sone' for v in result.metrics)
    assert result.metrics[0].upper == .5 and result.metrics[0].judgement == 'NG'


@pytest.mark.parametrize('kind', ['LOUD', 'SHRP', 'ROUGH', 'FLUC'])
def test_legacy_summary_rows_use_real_channel_identity(tmp_path, kind):
    # Hand-written legacy headers remain fixed regression fixtures, independent of the reader.
    if kind == 'LOUD':
        names = ['稳态平均响度sone', '最大瞬态响度sone']
        role = '响度汇总'
    else:
        spec = SOUND_QUALITY_ANALYSES[kind]
        names = [label + spec['unit'] for _, label in spec['metrics']]
        role = spec['label'] + '汇总'
    result = read(write(tmp_path / f'自定义_{role}.csv', ['通道', *names, '判定结果'],
                        [['CH2(远端)', *([.5] * len(names)), '未启用'],
                         ['CH10(近端)', *([''] * len(names)), '']]))
    assert not result.issues
    assert {v.channel_id for v in result.metrics} == {'CH2', 'CH10'}
    assert all(v.judgement == '未启用' for v in result.metrics if v.channel_id == 'CH2')
