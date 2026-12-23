"""Resolve current display styles for saved CSVs, without running analysis."""

from dataclasses import replace
import hashlib
from pathlib import Path
import re

from base.analysis.contracts import AnalysisInputError
from base.analysis.input_adapter import configured_analysis_items
from base.analysis.storage import _item_file_label
from base.analysis_curve_style import resolve_channel_styles, resolve_curve_colors, show_threshold_lines
from base.file_ops import FileOps
from base.motor_workbench_config import MotorWorkbenchConfigRepository
from base.saved_analysis_csv_reader import check_cancel
from base.saved_analysis_models import SavedPlotStyle
from base.workbench_audio_paths import classified_audio_root, recording_project_folder_name


def _default_styles(items, reason):
    return tuple(replace(item, style_note=f"{reason}，使用默认绘图样式") for item in items)


def _recording_context(wav, repository, cancel_requested):
    audio = classified_audio_root(wav)
    if audio is None and wav.parent.name.casefold() == 'audio':
        audio = wav.parent
    timestamp = re.fullmatch(r'\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}-\d{3}_(.+)', wav.stem)
    if audio is None or timestamp is None:
        return None
    matches = []
    for file_name, project_name in repository.load_product_catalog():
        check_cancel(cancel_requested)
        if recording_project_folder_name(project_name).casefold() != audio.parent.name.casefold():
            continue
        config = repository.load_candidate(file_name).analysis
        context = config.context
        root = Path(context.result_root_directory) / recording_project_folder_name(context.project_name)
        if root.resolve() != audio.parent.resolve():
            continue
        for station in context.stations:
            station_name = FileOps.sanitize_file_name_component(station.station_name)
            for condition in context.conditions:
                if station.station_id not in condition.applicable_station_ids:
                    continue
                condition_name = FileOps.sanitize_file_name_component(condition.condition_name)
                prefix = f'{station_name}_{condition_name}_'
                if timestamp[1].startswith(prefix) and timestamp[1][len(prefix):]:
                    matches.append((config, station, condition))
    return matches[0] if len(matches) == 1 else None


def apply_saved_plot_styles(wav_path, items, *, repository=None, cancel_requested=None):
    """Match exact recording ownership; never fall back to the active product."""
    if not any(item.artifacts for item in items):
        return items
    try:
        check_cancel(cancel_requested)
        matched = _recording_context(Path(wav_path), repository or MotorWorkbenchConfigRepository(), cancel_requested)
        if matched is None:
            return _default_styles(items, '未匹配到唯一的当前录音配置')
        analysis, station, condition = matched
        description = analysis.describe()
        queue = description['test_queues'][condition.test_queue]
        if queue['analysis_channel_basis'] not in (None, 'wav'):
            return _default_styles(items, '当前配置的通道不是 WAV 列编号')
        configured = tuple(configured_analysis_items(queue['analysis_config'], 'saved-view-style', None))
    except InterruptedError:
        raise
    except (ValueError, AnalysisInputError, OSError) as error:
        return _default_styles(items, f'当前样式配置读取失败：{error}')

    output = []
    for item in items:
        check_cancel(cancel_requested)
        keys = {artifact.item_key.casefold() for artifact in item.artifacts}
        candidates = []
        for key, kind, selected, parameters in configured:
            if kind != item.analysis_type:
                continue
            label = _item_file_label(key)
            digest = hashlib.sha256(key.encode('utf-8')).hexdigest()[:12]
            if not keys.intersection((label.casefold(), f'{label}_{digest}'.casefold())):
                continue
            channels = [index + 1 for index in selected if index < len(station.channels)]
            candidates.append(SavedPlotStyle(
                tuple(resolve_curve_colors(parameters).items()),
                tuple(resolve_channel_styles(parameters, channels, analysis_type=kind).items()),
                show_threshold_lines(parameters),
                f'{analysis.context.project_name} / {condition.condition_name} / {key}',
            ))
        if len(candidates) == 1:
            output.append(replace(item, plot_style=candidates[0], style_note=(
                f'样式来自当前配置：{candidates[0].source}；数值与判定来自保存文件')))
        else:
            output.extend(_default_styles((item,), '未匹配到唯一的同类型分析项'))
    return tuple(output)
