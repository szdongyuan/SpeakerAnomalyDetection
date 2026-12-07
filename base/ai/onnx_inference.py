"""CPU-only inference using the project's existing deterministic preprocessing."""

from time import perf_counter
import hashlib
import operator

import numpy as np

from base.ai.ai_model_contract import AiModelError, load_package


class OnnxInference:
    def __init__(self, directory, expected_digest=None):
        self.package = load_package(directory)
        if expected_digest and self.package.digest != expected_digest:
            raise AiModelError("model_load", "模型包已变化，请重新选择模型")
        try:
            import onnxruntime as ort
        except ImportError as error:
            raise AiModelError("model_load", "ONNX 推理组件未安装或无法加载") from error
        self.runtime_version = ort.__version__
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        data = (self.package.directory / "model.onnx").read_bytes()
        if hashlib.sha256(data).hexdigest() != self.package.manifest["files"]["model.onnx"]:
            raise AiModelError("model_load", "模型文件在加载前发生变化")
        try:
            # Loading from bytes prevents resolving external weight files.
            self.session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
            self._validate_nodes(self.session.get_inputs(), self.package.manifest["input"])
            self._validate_nodes(self.session.get_outputs(), self.package.manifest["output"])
        except Exception as error:
            raise AiModelError("model_load", f"模型加载或张量校验失败：{error}") from error

    @staticmethod
    def _validate_nodes(nodes, spec):
        if len(nodes) != 1 or nodes[0].name != spec["name"] or nodes[0].type != "tensor(float)":
            raise ValueError("模型必须有一个指定名称的 float32 输入/输出")
        actual = nodes[0].shape
        if len(actual) != len(spec["shape"]) or any(
            type(a) is int and a != b for a, b in zip(actual, spec["shape"])
        ):
            raise ValueError(f"模型维度 {actual} 与声明 {spec['shape']} 不匹配")

    def prepare_tensor(self, signal, sample_rate):
        """Use the same preprocessing for inference and export parity inspection."""
        manifest = self.package.manifest
        audio = manifest["audio"]
        signal = np.asarray(signal, dtype=np.float32)
        if signal.ndim != 1 or not signal.size or not np.isfinite(signal).all():
            raise AiModelError("preprocess", "输入必须是非空且有限的单通道音频")
        if sample_rate != audio["sample_rate"]:
            if audio["sample_rate_policy"] == "reject":
                raise AiModelError("preprocess", f"采样率不匹配：需要 {audio['sample_rate']} Hz，实际 {sample_rate} Hz")
            try:
                import librosa
                signal = librosa.resample(signal, orig_sr=sample_rate, target_sr=audio["sample_rate"])
                sample_rate = audio["sample_rate"]
            except Exception as error:
                raise AiModelError("preprocess", f"重采样失败：{error}") from error
        if audio["length_policy"] == "reject" and len(signal) != audio["num_samples"]:
            raise AiModelError("preprocess", f"长度不匹配：需要 {audio['num_samples']} 点，实际 {len(signal)} 点")
        try:
            config = self.package.preprocess
            if config["preprocess_method"] != "none":
                from base.pre_processing.preprocessing_manager import PreprocessingManager
                signal = PreprocessingManager().process(signal, sample_rate, **config)
            shape = manifest["input"]["shape"]
            tensor = np.asarray(signal, dtype=np.float32)
            # Only insert singleton axes; never flatten/reorder feature axes implicitly.
            if tuple(x for x in tensor.shape if x != 1) != tuple(x for x in shape[1:] if x != 1):
                raise ValueError(f"预处理输出 {tensor.shape} 与模型输入 {shape} 不匹配")
            tensor = np.ascontiguousarray(tensor.reshape(shape))
            if not np.isfinite(tensor).all():
                raise ValueError("预处理产生非有限数值")
        except Exception as error:
            raise AiModelError("preprocess", str(error)) from error
        return tensor

    def predict(self, signal, sample_rate):
        started = perf_counter()
        tensor = self.prepare_tensor(signal, sample_rate)
        manifest = self.package.manifest
        preprocessed = perf_counter()
        try:
            values = self.session.run([manifest["output"]["name"]], {manifest["input"]["name"]: tensor})[0]
        except Exception as error:
            raise AiModelError("inference", str(error)) from error
        out = manifest["output"]
        if list(values.shape) != out["shape"] or not np.isfinite(values).all():
            raise AiModelError("output_decode", "模型输出维度不符或包含非有限数值")
        if out["score_kind"] in ("probability", "vote_ratio") and np.any((values < 0) | (values > 1)):
            raise AiModelError("output_decode", "模型概率/投票分数超出 0 到 1")
        # LYL compares an unrounded prediction array against acc_req in NumPy.
        selected = values[:, out["ok_index"]]
        if out["score_kind"] == "vote_count":
            if np.any((values < 0) | (values > out["n_models"]) | (values != np.floor(values))):
                raise AiModelError("output_decode", "模型 OK 票数必须是 0 到 n_models 的整数")
            # Match EnsembleSVC's integer sum versus Python float product, without ratio rounding.
            passed = (selected.astype(np.int64) >= out["n_models"] * out["threshold"])[0]
        else:
            compare = {"ge": operator.ge, "le": operator.le, "gt": operator.gt, "lt": operator.lt}
            passed = compare[out["comparison"]](selected, out["threshold"])[0]
        score = float(selected[0])
        return {
            "label": "OK" if passed else "NG", "score": score,
            "scores": values.tolist(), "score_kind": out["score_kind"],
            "threshold": out["threshold"], "comparison": out["comparison"],
            "preprocess_ms": (preprocessed - started) * 1000,
            "inference_ms": (perf_counter() - preprocessed) * 1000,
        }

    def probe(self):
        audio = self.package.manifest["audio"]
        return self.predict(np.zeros(audio["num_samples"], dtype=np.float32), audio["sample_rate"])

    def close(self):
        self.session = None
