"""Resolve model identities off the GUI thread before accepting a recording."""

from dataclasses import replace
from importlib.util import find_spec
from math import ceil

from base.ai.model_service import AiModelService
from base.analysis_config_validation import ai_execution_issue
from consts.model_consts import DATABASE_PATH
from consts.running_consts import DEFAULT_DIR


def resolve_model(catalog, name):
    service = AiModelService(catalog.database_path, catalog.model_root)
    matches = [r for r in catalog.list_records() if r.model_name == name]
    if not matches:
        raise ValueError("未找到所选模型，请重新选择。")
    if len(matches) > 1:
        raise ValueError("存在同名模型，请改名后重选。")
    if not service.is_managed_copy(matches[0]):
        raise ValueError("请在 AI 模型管理中导入完整的 ONNX 模型包")
    record = matches[0]
    directory = service.managed_directory(record.model_id)
    package = service.package_for(record.model_id)
    if package.directory != directory:
        raise ValueError("模型目录与登记不一致")
    binding = dict(model_id=record.model_id, model_version=package.manifest["version"],
                   model_digest=package.digest)
    return binding, package


def ai_items(analysis):
    for condition in analysis.context.conditions:
        config = analysis.test_queues[condition.test_queue].analysis_config
        for key in config["display_sequence"]:
            if config[key].get("type") == "AI":
                yield condition, key, config[key]


def check_configuration(config, catalog=None, *, device_rate=None):
    """Return the validated runtime snapshot, file signatures and per-station models."""
    from base.ai.workbench_inference import package_signature
    from base.analysis.wav_input import sample_window

    if find_spec("onnxruntime") is None:
        raise ValueError("ONNX 推理组件未安装")
    if catalog is None:
        catalog = AiModelService(DATABASE_PATH, DEFAULT_DIR).catalog
    resolved = {}
    updates = {}
    stamps = {}
    station_models = {}
    for condition, key, item in ai_items(config.analysis):
        where = f"{condition.condition_name} · 队列 {condition.test_queue} · {key}"
        # Legacy queues only recorded the model name. Never repair partial or
        # conflicting pins by substituting the currently installed package.
        issue = ai_execution_issue(item)
        if issue and issue[0] != "UnboundAiModel":
            raise ValueError(f"{where}：{issue[1]}")
        legacy = issue is not None
        if legacy and any(field in item for field in ("model_id", "model_version", "model_digest")):
            raise ValueError(f"{where}\n模型信息不全，请确认模型版本后保存。")
        if config.analysis.test_queues[condition.test_queue].analysis_channel_basis not in (None, "wav"):
            raise ValueError(f"{where}\n请选择工位 WAV 通道。")
        index = item.get("analysis_channel")
        if type(index) is not int or index < 0 or item.get("analysis_channels", (index,)) != (index,):
            raise ValueError(f"{where}\n请只选一个输入通道。")
        for station in config.analysis.stations_for(condition.condition_id):
            if index >= len(station.channels) or station.channels[index].signal_type != "sound_pressure":
                raise ValueError(f"{where}\n{station.station_name} In{index + 1} 不可用，请改选声压通道。")
        name = item["analyse_model_name"]
        if name not in resolved:
            try:
                resolved[name] = resolve_model(catalog, name)
            except ValueError as error:
                raise ValueError(f"{where}\n{error}") from error
        binding, package = resolved[name]
        if legacy:
            item = {**item, **binding}
        elif any(item.get(k) != v for k, v in binding.items()):
            raise ValueError(f"{where}\n模型包已变化，请重选并保存。")
        stamps[package.directory] = package_signature(package.directory)
        audio = package.manifest["audio"]
        # Calibration follows the verified package, even if the saved queue has a stale unit.
        if legacy or item.get("model_input_unit") != audio["unit"]:
            updates.setdefault(condition.test_queue, {})[key] = {**item, "model_input_unit": audio["unit"]}
        acq = config.recording.parameters_for(condition.condition_id)
        # Match the effective rate and retained frame count in _build_recording_request.
        rate = acq.get("sample_rate", device_rate)
        if type(rate) is not int or rate <= 0:
            raise ValueError(f"{where}：请确认队列或录制设备的采样率")
        frames = int(rate * acq["total_time"])
        if frames < 1:
            raise ValueError(f"{where}：录制时间不足一个采样点")
        try:
            first, stop = sample_window(item, frames, rate)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{where}：{error}") from error
        if rate != audio["sample_rate"] and audio["sample_rate_policy"] == "reject":
            raise ValueError(f"{where}：模型要求采样率 {audio['sample_rate']} Hz")
        # librosa.resample pads/truncates to ceil(input_length * target_rate / source_rate).
        window_frames = stop - first
        frames = ceil(window_frames * (audio["sample_rate"] / rate))
        if audio["length_policy"] == "reject" and frames != audio["num_samples"]:
            raise ValueError(f"{where}：模型要求 {audio['num_samples']} 个采样点，预计输入 {frames} 点")
        model = (item["model_id"], item["model_digest"], item["model_version"], rate, window_frames)
        for station in config.analysis.stations_for(condition.condition_id):
            models = station_models.setdefault(station.station_id, [])
            if model not in models:
                models.append(model)
    if updates:
        queues = dict(config.analysis.test_queues)
        for name, items in updates.items():
            queue = queues[name]
            queues[name] = replace(queue, analysis_config={**queue.analysis_config, **items})
        config = replace(config, analysis=replace(config.analysis, test_queues=queues))
    return config, stamps, {sid: tuple(models) for sid, models in station_models.items()}
