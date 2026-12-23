"""Station-local ONNX sessions. Audio selection belongs to the analysis item."""

from collections import OrderedDict

from base.ai.ai_model_contract import AiModelError, package_files
from base.ai.model_service import AiModelService
from base.ai.onnx_inference import OnnxInference
from base.analysis.wav_input import acoustic_volts, resolve_calibration, sample_window
from consts.model_consts import DATABASE_PATH
from consts.running_consts import DEFAULT_DIR


def package_signature(directory):
    stamps = []
    for name in package_files(directory):
        path = directory / name
        stat = path.stat()
        if path.is_symlink() or path.resolve().parent != directory.resolve():
            raise AiModelError("model_load", "模型包路径已变化")
        stamps.append((name, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    return tuple(stamps)


class StationModels:
    """Owned by one serial worker. No session or audio crosses a process boundary."""

    def __init__(self):
        self._sessions = OrderedDict()

    def get(self, config, model_root):
        service = AiModelService(DATABASE_PATH, model_root or DEFAULT_DIR)
        directory = service.managed_directory(config["model_id"])
        key = directory, config["model_digest"]
        signature = package_signature(directory)
        cached = self._sessions.get(key)
        if cached and cached[0] == signature:
            self._sessions.move_to_end(key)
            return cached[1]
        if cached:
            self._sessions.pop(key)[1].close()
        runtime = OnnxInference(directory, config["model_digest"])
        if signature != package_signature(directory):
            runtime.close()
            raise AiModelError("model_load", "加载期间模型包发生变化")
        self._sessions[key] = signature, runtime
        if len(self._sessions) > 2:
            self._sessions.popitem(last=False)[1][1].close()
        return runtime

    def prepare(self, models, model_root):
        import numpy as np

        for model_id, digest, version, rate, window_frames in models:
            runtime = self.get({"model_id": model_id, "model_digest": digest}, model_root)
            if runtime.package.manifest["version"] != version:
                raise AiModelError("model_load", "模型版本与分析项不一致")
            # Exercise the same resampling and preprocessing as the selected WAV window.
            runtime.predict(np.zeros(window_frames, dtype=np.float32), rate)

    def close(self):
        for _, runtime in self._sessions.values():
            runtime.close()
        self._sessions.clear()


def predict_item(task, instance, samples, sample_rate, metadata, models):
    config = instance.parameters
    index = instance.channel_index
    channel = task.channels[index]
    if channel.signal_type != "sound_pressure" or channel.channel_index != index:
        raise AiModelError("validation", "AI 分析需要有效的声压通道")
    first, stop = sample_window(config, len(samples), sample_rate)
    signal = samples[first:stop, index].copy()
    runtime = models.get(config, task.model_root)
    manifest = runtime.package.manifest
    if manifest["version"] != config["model_version"]:
        raise AiModelError("model_load", "模型版本与分析项不一致")
    unit = manifest["audio"]["unit"]
    factor, source = None, None
    if unit == "Pa":
        try:
            factor, source = resolve_calibration(channel, metadata)
            signal = acoustic_volts(signal, index, metadata)
        except ValueError as error:
            raise AiModelError("calibration", str(error)) from error
        signal *= factor
    prediction = runtime.predict(signal, sample_rate)
    output = manifest["output"]
    return {
        **prediction,
        "model_id": config["model_id"], "model_name": config["analyse_model_name"],
        "model_version": manifest["version"], "model_digest": runtime.package.digest,
        "package_id": manifest["package_id"], "ok_index": output["ok_index"],
        "n_models": output.get("n_models"), "sample_rate": sample_rate, "input_unit": unit,
        "analysis_start_time_sec": first / sample_rate, "analysis_end_time_sec": stop / sample_rate,
        "calibration_source": source, "v2pa_factor": factor,
    }
