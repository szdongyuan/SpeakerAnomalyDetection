"""Offline evaluation: explicit sample identity and human labels, no archive writes."""

from pathlib import Path
from types import SimpleNamespace

import soundfile as sf

from base.ai.ai_model_contract import AiModelError, file_digest
from base.analysis.wav_input import acoustic_volts, load_task_wav, resolve_calibration, sample_window
from base.ai.onnx_inference import OnnxInference


def evaluation_metrics(results, total):
    succeeded = [r for r in results if r.get("prediction") is not None]
    labeled = [r for r in succeeded if r["sample"]["label"] in {"OK", "NG"}]
    matrix = {truth: {prediction: 0 for prediction in ("OK", "NG")} for truth in ("OK", "NG")}
    for row in labeled:
        matrix[row["sample"]["label"]][row["prediction"]["label"]] += 1
    ok, ng = sum(matrix["OK"].values()), sum(matrix["NG"].values())
    return {
        "miss": matrix["NG"]["OK"] / ng if ng else None,
        "false_alarm": matrix["OK"]["NG"] / ok if ok else None,
        "accuracy": (matrix["OK"]["OK"] + matrix["NG"]["NG"]) / len(labeled) if labeled else None,
        "coverage": len(succeeded) / total if total else None,
        "total": total, "processed": len(results), "succeeded": len(succeeded),
        "failed": len(results) - len(succeeded), "unprocessed": total - len(results),
        "labeled_succeeded": len(labeled), "confusion_matrix": matrix,
    }


def read_sample(sample, audio_contract):
    path = Path(sample["path"])
    info = sf.info(path)
    channel = sample["channel"]
    # Existing requests use the model default. An explicit single-channel
    # selection must also work for packages trained with a mono mixdown.
    mixdown = (
        audio_contract.get("channel_policy") == "mixdown"
        and sample.get("channel_policy", "mixdown") == "mixdown"
    )
    if not mixdown and (type(channel) is not int or not 0 <= channel < info.channels):
        raise AiModelError("audio_read", f"选定音频通道不存在，该 WAV 只有 {info.channels} 个通道。")
    # Preserve the shared WAV/metadata reader and apply the model's channel policy.
    task = SimpleNamespace(wav_path=str(path), channels=range(info.channels), persist_artifacts=False)
    signal, rate, metadata = load_task_wav(task)
    first, stop = sample_window({
        "analysis_time_range_enabled": True,
        "analysis_start_time_sec": sample["start"], "analysis_end_time_sec": sample["end"],
    }, len(signal), rate)
    channels = list(range(info.channels)) if mixdown else [channel]
    values = signal[first:stop, channels].copy()
    if audio_contract["unit"] == "Pa":
        for column, source_channel in enumerate(channels):
            factor, _ = resolve_calibration(SimpleNamespace(channel_index=source_channel, v2pa_factor=None), metadata)
            values[:, column] = acoustic_volts(values[:, column], source_channel, metadata) * factor
    return values.mean(axis=1) if mixdown else values[:, 0], rate


def evaluate(service, model_id, samples, cancel, progress):
    if not samples:
        raise AiModelError("audio_read", "尚未选择评估音频")
    package = service.package_for(model_id)
    runtime = OnnxInference(package.directory, package.digest)
    results = []
    try:
        for sample in samples:
            if cancel.is_set():
                break
            result = {"sample": sample, "prediction": None, "error": None}
            stage = "audio_read"
            try:
                if sample["label"] not in (None, "OK", "NG"):
                    raise AiModelError(stage, "人工标签必须为 OK、NG 或未标注")
                if sample["label"] and sample.get("label_source") != "human_confirmed":
                    raise AiModelError(stage, "效果评估需要人工确认的标签")
                digest = file_digest(sample["path"])
                values, rate = read_sample(sample, package.manifest["audio"])
                if digest != file_digest(sample["path"]):
                    raise AiModelError(stage, "音频文件在读取期间发生变化")
                stage = "inference"
                prediction = runtime.predict(values, rate)
                if prediction["score_kind"] == "vote_count":
                    prediction["n_models"] = package.manifest["output"]["n_models"]
                result["prediction"] = prediction
            except Exception as error:
                # Per-file/library boundary; keep diagnostics and other completed rows.
                result["error"] = {"stage": getattr(error, "stage", stage), "type": type(error).__name__, "message": str(error)}
            results.append(result)
            progress(result)
    finally:
        runtime.close()
    metrics = evaluation_metrics(results, len(samples))
    status = "cancelled" if cancel.is_set() else ("partial" if metrics["failed"] else "completed")
    return {"results": results, "metrics": metrics, "status": status}
