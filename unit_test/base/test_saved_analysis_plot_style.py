import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from base.audio_analysis_result_source import SavedAnalysisItem
from base.motor_workbench_config import MotorWorkbenchConfigRepository
from base.saved_analysis_models import SavedArtifactDescriptor
from base.saved_analysis_plot_style import apply_saved_plot_styles
from unit_test.base.test_motor_workbench_config import config_files, write_json


def styled_setup(config_files):
    files = config_files
    product = json.loads(files['product'].read_text(encoding='utf-8'))
    # WAV columns 3 and 1 are independent of hardware input indices.
    first = product['stations'][0]['channels'][0]
    product['stations'][0]['channels'] = [
        {**first, 'channel_id': f'channel-{i}', 'hardware_channel': {
            **first['hardware_channel'], 'physical_channel_index': i + 5}}
        for i in range(3)]
    write_json(files['product'], product)
    queue = json.loads(files['shared'].read_text(encoding='utf-8'))
    queue[0]['seq1']['analysis_list']['A'] = {'type': 'FFT', 'analysis_channels': [0]}
    queue[0]['seq1']['analysis_list']['B']['display'] = {
        'main_curve_color': '#123456', 'upper_limit_color': '#112233',
        'lower_limit_color': '#445566', 'show_threshold_lines': False,
        'channel_curve_styles': {'1': {'color': '#123456', 'line_style': 'dash_dot'},
                                 '3': {'color': '#ABCDEF', 'line_style': 'dotted'}},
    }
    write_json(files['shared'], queue)
    repo = MotorWorkbenchConfigRepository(files['programs'], files['queues'], files['layout'])
    wav = Path(product['result_root_directory']) / '电机/audio/OK/2026-12-02_10-20-30-123_工位三_工况_c2_型号_1.wav'
    item = SavedAnalysisItem('B', 'B', artifacts=(SavedArtifactDescriptor('unused.csv', 'B', 'SPL', 'curve'),),
                             analysis_type='SPL')
    return repo, wav, item


def test_exact_recording_style_and_wav_channel_identity_are_readonly(config_files):
    repo, wav, item = styled_setup(config_files)
    before = {str(p): p.read_bytes() for p in config_files.values() if isinstance(p, Path) and p.is_file()}
    styled, = apply_saved_plot_styles(wav, (item,), repository=repo)
    assert dict(styled.plot_style.colors)['upper_limit_color'] == '#112233'
    channels = dict(styled.plot_style.channel_styles)
    assert set(channels) == {1, 3}
    assert channels[3].color == '#ABCDEF' and channels[3].line_style == 'dotted'
    assert channels[1].color == '#123456'
    assert not styled.plot_style.show_limits and '当前配置' in styled.style_note
    assert item.plot_style is None and not wav.exists()
    assert before == {p: Path(p).read_bytes() for p in before}


@pytest.mark.parametrize('change', ['root', 'station', 'condition', 'kind', 'item'])
def test_unmatched_recording_never_uses_active_product(config_files, change):
    repo, wav, item = styled_setup(config_files)
    if change == 'root':
        wav = Path(str(wav).replace('unused-results', 'different-results'))
    elif change in ('station', 'condition'):
        wav = wav.with_name(wav.name.replace('工位三' if change == 'station' else '工况_c2', '其他'))
    elif change == 'kind':
        item = replace(item, analysis_type='LOUD')
    else:
        item = replace(item, artifacts=(replace(item.artifacts[0], item_key='missing'),))
    styled, = apply_saved_plot_styles(wav, (item,), repository=repo)
    assert styled.plot_style is None and '默认' in styled.style_note


def test_duplicate_products_and_invalid_configs_use_default_styles(config_files):
    repo, wav, item = styled_setup(config_files)
    registry = json.loads(config_files['programs'].read_text(encoding='utf-8'))
    other = config_files['product'].with_name('duplicate.json')
    other.write_bytes(config_files['product'].read_bytes())
    registry['configs'].append({'file': other.name, 'project_name': '电机'})
    write_json(config_files['programs'], registry)
    assert apply_saved_plot_styles(wav, (item,), repository=repo)[0].plot_style is None
    other.write_text('broken json', encoding='utf-8')
    result = apply_saved_plot_styles(wav, (item,), repository=repo)[0]
    assert result.plot_style is None and '读取失败' in result.style_note


def test_sanitized_names_are_ambiguous_without_saved_collision_hash(config_files):
    repo, wav, item = styled_setup(config_files)
    queue = json.loads(config_files['shared'].read_text(encoding='utf-8'))
    config = queue[0]['seq1']['analysis_list']
    config['声压/级'] = config['B']
    config['声压:级'] = config['B']
    config['display_sequence'] = ['声压/级', '声压:级']
    write_json(config_files['shared'], queue)
    descriptor = replace(item.artifacts[0], item_key='声压_级')
    item = replace(item, artifacts=(descriptor,))
    assert apply_saved_plot_styles(wav, (item,), repository=repo)[0].plot_style is None
    digest = hashlib.sha256('声压/级'.encode('utf-8')).hexdigest()[:12]
    item = replace(item, artifacts=(replace(descriptor, item_key=f'声压_级_{digest}'),))
    assert apply_saved_plot_styles(wav, (item,), repository=repo)[0].plot_style is not None


def test_legacy_filename_skips_config_io_and_cancel_propagates():
    repo = Mock()
    item = SavedAnalysisItem('B', 'B', artifacts=(SavedArtifactDescriptor('B.csv', 'B', 'SPL', 'curve'),))
    assert apply_saved_plot_styles('old.wav', (item,), repository=repo)[0].plot_style is None
    repo.load_product_catalog.assert_not_called()
    with pytest.raises(InterruptedError):
        apply_saved_plot_styles('old.wav', (item,), repository=repo, cancel_requested=lambda: True)
