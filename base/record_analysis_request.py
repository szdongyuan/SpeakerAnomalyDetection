"""Build a detached, compute-only request for one historical WAV, without I/O."""

from copy import deepcopy
from dataclasses import dataclass
import json

from base.analysis.contracts import AnalysisInputError
from base.analysis.input_adapter import build_analysis_batch, configured_analysis_items
from base.record_analysis_reference import RecordAnalysisReference
from base.workbench_analysis_config import WorkbenchAnalysisConfig


class RecordAnalysisRequestError(ValueError):
    """The selected recording cannot be analyzed using the current config."""


class RecordAnalysisConditionRequired(RecordAnalysisRequestError):
    def __init__(self, conditions):
        super().__init__('请选择用于分析这条录音的当前工况')
        self.choices = tuple((c.condition_id, c.condition_name, c.test_queue) for c in conditions)


@dataclass(frozen=True)
class RecordAnalysisItem:
    config_key: str
    analysis_type: str
    channel_indices: tuple[int, ...]
    parameters: dict
    missing_channels: tuple[int, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, 'channel_indices', tuple(self.channel_indices))
        object.__setattr__(self, 'parameters', deepcopy(self.parameters))
        object.__setattr__(self, 'missing_channels', tuple(self.missing_channels))

    @property
    def available_channels(self):
        return tuple(i for i in self.channel_indices if i not in self.missing_channels)


@dataclass(frozen=True)
class RecordAnalysisRequest:
    payload: dict
    items: tuple[RecordAnalysisItem, ...]

    def __post_init__(self):
        object.__setattr__(self, 'payload', deepcopy(self.payload))
        object.__setattr__(self, 'items', tuple(self.items))


def _current_record_binding(analysis, record, station, condition, selected_condition_id):
    conditions = analysis.context.conditions
    if not conditions:
        raise RecordAnalysisRequestError('当前配置没有可用于分析录音的工况')
    if selected_condition_id is not None:
        condition = analysis.context.get_condition(selected_condition_id)
    if condition is None:
        matches = [c for c in conditions if c.condition_name == record.condition]
        if len(matches) == 1:
            condition = matches[0]
        elif len(conditions) == 1:
            condition = conditions[0]
        else:
            raise RecordAnalysisConditionRequired(matches or conditions)
    eligible = analysis.stations_for(condition.condition_id)
    if not eligible:
        raise RecordAnalysisRequestError('当前工况没有可执行分析的工位')
    if station not in eligible:
        stations = analysis.context.stations
        ordinal_station = stations[record.station_id - 1] if record.station_id <= len(stations) else None
        station = ordinal_station if ordinal_station in eligible else eligible[0]
    return station, condition


def _recorded_station(station, reference):
    return {
        'station_id': station.station_id, 'station_name': station.station_name,
        'device_ref': reference.channels[0].device_ref,
        'channels': [{'channel_id': ch.channel_id, 'channel_name': ch.channel_name,
                      'signal_type': ch.signal_type, 'physical_channel_index': ch.physical_channel_index}
                     for ch in reference.channels],
    }


def _plan_view_items(queue, queue_name, task_id, channel_count):
    """Keep all selections for display and restrict the detached worker queue to recorded columns."""
    config = queue['analysis_config']
    path = f'test_queues[{json.dumps(queue_name, ensure_ascii=False)}].analysis_config'
    items = []
    runnable_keys = []
    for key, kind, selected, parameters in configured_analysis_items(config, path, task_id):
        missing = tuple(i for i in selected if i >= channel_count)
        item = RecordAnalysisItem(key, kind, selected, parameters, missing)
        items.append(item)
        available = item.available_channels
        if available:
            runnable_keys.append(key)
            if missing:
                config[key]['analysis_channels'] = list(available)
                config[key]['analysis_channel'] = available[0]
    config['display_sequence'] = runnable_keys
    return tuple(items)


def build_record_analysis_request(reference, analysis, task_id, *, record=None, selected_condition_id=None):
    """Bind the saved WAV to the chosen current queue for read-only analysis.

    Hardware connectivity and calibration stores are not consulted. Channel
    calibration remains the executor's WAV-metadata responsibility; preparation
    issues, including unsupported algorithms, do not remove navigation items.
    """
    if not isinstance(reference, RecordAnalysisReference):
        raise RecordAnalysisRequestError('reference: 缺少有效的音频定位信息')
    location = (f'record {reference.request_id!r}, station_id={reference.station_id!r}, '
                f'condition_id={reference.condition_id!r}')
    if not isinstance(analysis, WorkbenchAnalysisConfig):
        raise RecordAnalysisRequestError(f'{location}: analysis: 当前没有有效的分析配置')

    station = analysis.context.get_station(reference.station_id)
    condition = analysis.context.get_condition(reference.condition_id)
    description = analysis.describe()
    if record is not None and (station is None or condition is None):
        station, condition = _current_record_binding(
            analysis, record, station, condition, selected_condition_id)
    else:
        if station is None:
            raise RecordAnalysisRequestError(f'{location}: station_id: 当前配置不存在该源工位')
        if condition is None:
            raise RecordAnalysisRequestError(f'{location}: condition_id: 当前配置不存在该源工况')
        if station.station_id not in condition.applicable_station_ids:
            raise RecordAnalysisRequestError(f'{location}: applicable_station_ids: 当前源工位不适用于该工况')
        # Adding channels to a station does not change the identity of its existing WAV columns.
        if any((saved.channel_id, saved.signal_type) != (current.channel_id, current.signal_type)
               for saved, current in zip(reference.channels, station.channels)):
            raise RecordAnalysisRequestError(f'{location}: channels: 当前配置的 WAV 通道身份与该记录不兼容')
    queue_name = condition.test_queue
    if queue_name not in description['test_queues']:
        raise RecordAnalysisRequestError(
            f'{location}: test_queue: 当前配置不存在引用的测试队列 {queue_name!r}',
        )
    payload = {
        'stations': [_recorded_station(station, reference)],
        'conditions': [item for item in description['conditions']
                       if item['condition_id'] == condition.condition_id],
        'test_queues': {queue_name: description['test_queues'][queue_name]},
        'tasks': [{
            'task_id': task_id,
            'station_id': station.station_id,
            'condition_id': condition.condition_id,
            'wav_path': reference.wav_path,
            'analysis_result_directory': None,
            'persist_artifacts': False,
            'stream_item_results': True,
        }],
    }
    try:
        items = _plan_view_items(payload['test_queues'][queue_name], queue_name, task_id, len(reference.channels))
        build_analysis_batch(payload)
    except AnalysisInputError as error:
        raise RecordAnalysisRequestError(f'{location}: {error}') from error

    if not any(item.available_channels for item in items):
        payload['tasks'] = []
    return RecordAnalysisRequest(payload, items)
