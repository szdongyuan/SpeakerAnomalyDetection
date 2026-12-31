"""Execute a task; the worker owns its process and save-thread lifecycle."""

from copy import deepcopy
from concurrent.futures import wait
import logging

import numpy as np

from base.analysis_algorithm_adapters import calculate_analysis_instance
from base.analysis_config_validation import (
    ACOUSTIC_ANALYSIS_TYPES, VIBRATION_ANALYSIS_TYPES, acoustic_channel_mismatch, ai_execution_issue,
)
from base.analysis_compute_context import TaskComputeContext
from base.audio_label_policy import requires_judgement
from base.loudness_analysis_adapter import loudness_limit_data
from consts.acoustic_analysis.common_consts import fluctuation_display_metrics

from .contracts import AnalysisTask
from .evaluation import evaluate_instance
from .results import (
    calculation_payload, error_record, instance_result, plain_data, spectrogram_payload, task_result,
)
from .storage import SUMMARY_ARTIFACTS, save_instance_artifacts, save_summary_artifacts
from .wav_input import acoustic_volts, load_task_wav, resolve_calibration, sample_window, vibration_samples


_LOGGER = logging.getLogger(__name__)
_SUPPORTED_TYPES = ACOUSTIC_ANALYSIS_TYPES | VIBRATION_ANALYSIS_TYPES


def _outgoing_results(task, results):
    """Filter only the transport copy. Pending CSV writers still own the full curves."""
    if task.display_instances is None:
        return results
    return [
        item if (item["config_key"], item["analysis_type"], item["channel_index"]) in task.display_instances
        else dict(item, display_payload=None)
        for item in results
    ]


def _worker_result_data(result):
    """Keep finite vibration matrices on the worker pipe without boxing each sample."""
    items = list(result["instance_results"])
    matrices = {}
    for index, item in enumerate(items):
        if item["analysis_type"] != "VIBRATION_SPEC" or item["display_payload"] is None:
            continue
        payload = item["display_payload"]
        matrix = payload["values_db"]
        if np.isfinite(matrix).all():
            matrices[index] = matrix
            items[index] = dict(item, display_payload=dict(payload, values_db=None))

    # Leave all other fields, including non-finite values, to the usual JSON conversion.
    data = plain_data(dict(result, instance_results=items))
    for index, matrix in matrices.items():
        data["instance_results"][index]["display_payload"]["values_db"] = matrix
    return data


def _execution_plan(task, *, streaming):
    """Keep queue positions for delivery. A queue item shares one priority across channels."""
    plan = list(enumerate(task.instances))
    if task.execution_order == "judgement_first" and not streaming:
        plan.sort(key=lambda pair: (
            not requires_judgement(pair[1]), pair[1].analysis_type != "SPL",
        ))
    return plan


def execute_task(task: AnalysisTask, *, reuse_computations: bool = True,
                 on_judgement_ready=None, on_item_result=None, save_executor=None, ai_models=None,
                 worker_transport=False) -> dict:
    """Return a fixed result, without UI, current-config queries or processes.

    The caller must publish/close the WAV before calling. Preparation issues do
    not replace execution checks: calibration may only be known after reading.
    """
    if not task.instances:
        return task_result(task, [])
    try:
        samples, sample_rate, metadata = load_task_wav(task)
    except Exception as error:
        # File/library boundary; preserve diagnostics and return one task failure.
        _LOGGER.exception("Cannot read WAV for analysis task %s", task.task_id)
        return task_result(task, [], error_record("wav_read", error))
    # Item and terminal events share the same wire format. Direct callers still get JSON data.
    result_data = _worker_result_data if worker_transport else plain_data
    context = TaskComputeContext() if reuse_computations else None
    pending = []
    summary_groups = {}
    plan = _execution_plan(task, streaming=task.stream_item_results or on_item_result is not None)
    last_required = max((i for i, (_, item) in enumerate(plan)
                         if requires_judgement(item)), default=-1)
    own_models = ai_models is None
    try:
        results = [None] * len(plan)
        item_start = 0
        for index, (position, instance) in enumerate(plan):
            if instance.analysis_type == "AI" and ai_models is None:
                from base.ai.workbench_inference import StationModels
                ai_models = StationModels()
            result = _execute_instance(task, instance, samples, sample_rate, metadata, context, ai_models)
            results[position] = result
            # The input adapter groups all WAV channels of each configured item.
            # The last item travels in the normal terminal result.
            if (on_item_result is not None and index + 1 < len(task.instances)
                    and task.instances[index + 1].config_key != instance.config_key):
                item_result = {
                    "task_id": task.task_id, "station_id": task.station_id,
                    "condition_id": task.condition_id, "config_key": instance.config_key,
                    "instance_results": _outgoing_results(task, results[item_start:index + 1]),
                }
                on_item_result(result_data(item_result))
                item_start = index + 1
            if index == last_required and on_judgement_ready is not None:
                fields = ("config_key", "analysis_type", "channel_index", "execution_status",
                          "judgement_required", "judgement_status", "judgement", "error")
                on_judgement_ready({
                    "task_id": task.task_id, "station_id": task.station_id,
                    "condition_id": task.condition_id,
                    "instance_results": [{key: deepcopy(item[key]) for key in fields}
                                         for item in results if item is not None and item["judgement_required"]],
                })
            if not task.persist_artifacts or (
                instance.analysis_type != "AI" and result["execution_status"] != "分析完成"
            ):
                continue
            if instance.analysis_type in SUMMARY_ARTIFACTS and (
                instance.analysis_type != "FLUC" or instance.parameters.get("limit_checked")
                or fluctuation_display_metrics(instance.parameters)
            ):
                summary_groups.setdefault(instance.config_key, []).append((instance, result))
            if save_executor is None:
                result["artifacts"] = save_instance_artifacts(task, instance, result)
            else:
                pending.append((result, save_executor.submit(
                    save_instance_artifacts, task, instance, result,
                )))
        for result, future in pending:
            result["artifacts"] = future.result()
        if summary_groups:
            if save_executor is None:
                summaries = save_summary_artifacts(task, summary_groups)
            else:
                summaries = save_executor.submit(save_summary_artifacts, task, summary_groups).result()
            for key, group in summary_groups.items():
                for _, result in group:
                    result["artifacts"].insert(0, summaries[key].copy())
        return result_data(task_result(task, _outgoing_results(task, results)))
    finally:
        # Also drain on calculation/callback/submission failure: no writes may
        # escape into the next task of this resident worker.
        if pending:
            wait([future for _, future in pending])
            pending.clear()
        if own_models and ai_models is not None:
            ai_models.close()
        if context is not None:
            context.clear()
            _LOGGER.debug(
                "Task computation reuse %s: hits=%s misses=%s computes=%s lookup_s=%.6f compute_s=%.6f",
                task.task_id, context.hits, context.misses, context.compute_count,
                context.lookup_seconds, context.compute_seconds,
            )


def _execute_instance(task, instance, samples, sample_rate, metadata, compute_context=None, ai_models=None):
    result = instance_result(instance)
    if instance.analysis_type == "AI":
        issue = ai_execution_issue(instance.parameters)
        if issue:
            result["error"] = error_record("validation", issue[1], error_type=issue[0])
            return result
        try:
            from base.ai.workbench_inference import predict_item
            metrics = predict_item(task, instance, samples, sample_rate, metadata, ai_models)
        except Exception as error:
            # Isolate model, codec and runtime failures from sibling rules.
            _LOGGER.exception("AI analysis failed: %s/%s", task.task_id, instance.config_key)
            result["error"] = error_record(getattr(error, "stage", "model_load"), error)
            return result
        result.update(execution_status="分析完成", judgement_status="completed",
                      judgement=metrics["label"], metrics=metrics)
        return result
    if instance.analysis_type not in _SUPPORTED_TYPES:
        result["error"] = error_record(
            "validation", f"不支持的分析类型：{instance.analysis_type}",
            error_type="UnsupportedAnalysisType",
        )
        return result
    stage = "validation"
    try:
        index = instance.channel_index
        if type(index) is not int or not 0 <= index < len(task.channels):
            raise ValueError("分析实例的 WAV 通道索引越界")
        channel = task.channels[index]
        if channel.channel_index != index:
            raise ValueError("channels 顺序与 WAV 通道索引不一致")
        if acoustic_channel_mismatch(instance.analysis_type, channel.signal_type):
            result["error"] = error_record(
                stage, f"{instance.analysis_type} 尚不支持信号类型 {channel.signal_type}",
                error_type="UnsupportedSignalType",
            )
            return result
        time_config = (instance.parameters.get("advanced", {})
                       if instance.analysis_type in {"LOUD", "SHRP", "ROUGH", "FLUC"} else instance.parameters)
        first, stop = sample_window(time_config, len(samples), sample_rate)
        # SPL weighting runs before cropping, so invalid earlier samples matter.
        used = (
            samples[:stop, index] if instance.analysis_type == "SPL"
            else samples[first:stop, index]
        )
        if not np.all(np.isfinite(used)):
            raise ValueError("分析通道包含非有限音频样本")
        stage = "calibration"
        if instance.analysis_type in VIBRATION_ANALYSIS_TYPES:
            from base.core_algorithm.vibration.acceleration import vibration_waveform

            volts, sensitivity = vibration_samples(channel, metadata, used)
            stage = "calculation"
            is_rms = instance.analysis_type == "VIBRATION_RMS"
            acceleration, unit, rms = vibration_waveform(volts, sensitivity, show_rms=is_rms)
            start, end = first / sample_rate, stop / sample_rate
            metrics = dict(sample_rate=sample_rate,
                           wav_duration_sec=len(samples) / sample_rate,
                           analysis_start_time_sec=start, analysis_end_time_sec=end)
            if not is_rms:
                from base.core_algorithm.vibration.spectrogram import AMPLITUDE_FLOOR, acceleration_spectrogram

                frequencies, times, values = acceleration_spectrogram(
                    acceleration, sample_rate, instance.parameters,
                )
                metrics.update(unit="dB re 1 m/s² (peak)", transform="STFT",
                               normalization="single_sided_peak", reference_m_s2=1.0,
                               amplitude_floor_m_s2=AMPLITUDE_FLOOR)
                result.update(execution_status="分析完成", metrics=metrics, judgement_status="not_enabled",
                              display_payload=spectrogram_payload(frequencies, times, values, start))
                return result
            if not np.isfinite(rms):
                raise ValueError("振动 RMS 不是有限数值")
            metrics.update(rms=rms, unit=unit)
            # One scalar per selected interval, displayed as an interval level.
            result.update(execution_status="分析完成", metrics=metrics, display_payload=dict(
                kind="curve", x=[start, end], y=[rms, rms], x_unit="s", y_unit=unit,
            ))
            _judge(instance, {"metrics": metrics}, result)
            return result
        factor, calibration_source = resolve_calibration(channel, metadata)
        stage = "calculation"
        calculation = calculate_analysis_instance(
            instance.analysis_type, acoustic_volts(samples[:, index], index, metadata), sample_rate,
            deepcopy(instance.parameters), factor, source="station_analysis",
            sequence_snapshot={"segment_window_samples": (first, stop)},
            evaluate_limits=False, full_spectrogram=True,
            compute_context=compute_context,
            input_identity=(task.task_id, index, first, stop, "wav_voltage_float32"),
        )
        metrics, payload = calculation_payload(instance, calculation, first / sample_rate)
        for key in ("overall_spl", "overall_db", "overall_weighted_db", "peak_value"):
            if key in metrics and (metrics[key] is None or not np.isfinite(metrics[key])):
                raise ValueError(f"计算指标 {key} 不是有限数值")
        metrics.update(
            sample_rate=sample_rate, wav_duration_sec=len(samples) / sample_rate,
            analysis_start_time_sec=first / sample_rate,
            analysis_end_time_sec=stop / sample_rate,
            v2pa_factor=factor, calibration_source=calibration_source,
        )
        result.update(execution_status="分析完成", metrics=metrics, display_payload=payload)
    except Exception as error:
        # An algorithm failure must not discard another item's completed data.
        _LOGGER.exception(
            "Analysis instance failed: %s/%s/CH%s",
            task.task_id, instance.config_key, instance.channel_index,
        )
        result["error"] = error_record(stage, error)
        return result
    _judge(instance, calculation, result)
    return result


def _judge(instance, calculation, result):
    if not instance.parameters.get("limit_checked", False):
        result["judgement_status"] = "not_enabled"
        return
    try:
        evaluation = evaluate_instance(instance, calculation)
        if instance.analysis_type in {"LOUD", "SHRP", "ROUGH", "FLUC"}:
            result["metrics"].update(
                limit_metric=instance.parameters.get("limit_metric", "curve_y"),
                limit_unit=evaluation["unit"],
            )
        if evaluation["scalar"]:
            for side in ("upper", "lower"):
                value = evaluation[side][0]
                result["metrics"][f"overall_{side}_limit"] = (
                    float(value) if np.isfinite(value) else None
                )
        else:
            if instance.analysis_type == "LOUD":
                result["display_payload"]["limit_unit"] = evaluation["unit"]
            if (instance.analysis_type != "LOUD"
                    or evaluation["unit"] == result["display_payload"]["y_unit"]):
                for side in ("upper", "lower"):
                    result["display_payload"][side] = evaluation[side]
                if instance.analysis_type == "LOUD":
                    # Resolve only the visual bounds on the legacy display geometry.
                    # The verdict and exported samples above still use full raw data.
                    presentation = result["display_payload"]["plot_curve"]
                    _, _, upper, lower, _, _ = loudness_limit_data(instance.parameters, {
                        **calculation, "curve": presentation,
                        "loudness_curves": calculation["plot_loudness_curves"],
                    })
                    presentation.update(upper=upper, lower=lower)
        result.update(
            judgement_status="completed", judgement=evaluation["judgement"],
            violations=evaluation["violations"], judgement_basis=evaluation["basis"],
        )
    except Exception as error:
        _LOGGER.exception("Judgement failed: %s/CH%s", instance.config_key, instance.channel_index)
        result.update(judgement_status="failed", error=error_record("judgement", error))
