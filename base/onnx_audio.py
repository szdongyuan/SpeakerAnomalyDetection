"""Inference for the Jingli ConvNeXtV2 CQT exports. No training dependencies."""

from functools import lru_cache
from pathlib import Path

import librosa
import numpy as np
import yaml
from scipy.special import softmax

from consts import model_consts
from consts.app_paths import resolve_data_path


SAMPLE_RATE = 44100
SAMPLES = SAMPLE_RATE * 4
INPUT_SHAPE = (1, 1, 640, 1379)
CQT = dict(n_bins=640, bins_per_octave=64, fmin=20.5, hop_length=128)


def is_onnx(path):
    return bool(path) and Path(path).suffix.lower() == ".onnx"


def find_config(model_path, data_root):
    """Support adjacent files, the export bundle and the shared model library."""
    model = Path(model_path)
    directories = [model.parent]
    directories.extend(root / "configs/ai_model_config" for root in list(model.parents)[:3])
    directories.append(Path(data_root) / "configs/ai_model_config")
    for directory in directories:
        for extension in (".yaml", ".yml"):
            candidate = directory / (model.stem + extension)
            if candidate.is_file():
                return candidate
    return None


def read_config(model_path, config_path):
    path = Path(config_path)
    with path.open(encoding="utf-8-sig") as stream:
        config = yaml.safe_load(stream)
    try:
        data = config["data"]
        preprocess = config["preprocessing"]
        norm = preprocess["normalization"]
        inference = config["inference"]
        stats_name = preprocess["feature_stats_path"]
        threshold = float(inference.get("acc_req", 0.5))
        if Path(inference["model_path"]).name != Path(model_path).name:
            raise ValueError("YAML 与所选 ONNX 模型不匹配")
        if (data["sr"] != SAMPLE_RATE or data["duration"] != 4 or config["cqt"] != CQT
                or not norm["enabled"] or norm["type"] != "global_per_frequency"
                or not 0 <= threshold <= 1):
            raise ValueError("需要井利 44.1 kHz / 4 s CQT 模型配置和逐频带归一化参数")
        if (not isinstance(stats_name, str) or Path(stats_name).name != stats_name
                or not stats_name.endswith(".npz") or data.get("precomputed_feature_stats", stats_name) != stats_name):
            raise ValueError("YAML 中的归一化统计文件名无效或不一致")
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"井利 ONNX 配置不完整：{exc}") from exc
    return path.parent / stats_name, threshold


def _version(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=2)
def _load_session(path, model_version, weights_version):
    # Import lazily so existing Keras installations can still start without ORT.
    try:
        import onnxruntime as ort
    except (ImportError, OSError) as exc:
        raise ValueError(f"无法加载 ONNX Runtime，请检查 onnxruntime 和 Windows 运行库：{exc}") from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    try:
        session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise ValueError(f"ONNX 模型或权重加载失败：{exc}") from exc
    for nodes, shape in ((session.get_inputs(), INPUT_SHAPE), (session.get_outputs(), (1, 2))):
        if len(nodes) != 1 or nodes[0].type != "tensor(float)" or tuple(nodes[0].shape) != shape:
            raise ValueError(f"ONNX 张量不匹配，需要 float32 {shape}")
    return session


class OnnxAudioPredictor:
    def __init__(self, model_path, config_path=None):
        path = Path(resolve_data_path(model_path, model_consts.DEFAULT_DIR))
        if config_path:
            config_path = resolve_data_path(config_path, model_consts.DEFAULT_DIR)
        else:
            config_path = find_config(path, model_consts.DEFAULT_DIR)
            if not config_path:
                raise FileNotFoundError(f"找不到 {path.name} 配套的 YAML 配置文件")
        stats_path, self.threshold = read_config(path, config_path)
        with np.load(stats_path, allow_pickle=False) as stats:
            self.mean = np.asarray(stats["mean"], dtype=np.float32)
            self.std = np.asarray(stats["std"], dtype=np.float32)
        if (any(x.shape != (CQT["n_bins"],) or not np.isfinite(x).all() for x in (self.mean, self.std))
                or np.any(self.std <= 0)):
            raise ValueError(f"归一化统计数据无效：{stats_path.name}")
        self.std = np.maximum(self.std, 1e-6)
        weights = path.with_suffix(path.suffix + ".data")
        self.session = _load_session(path, _version(path), _version(weights))
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def summary(self):
        return (f"ONNX Runtime (CPU)\nAudio: {SAMPLE_RATE} Hz, {SAMPLES} × 1 (4 s)\n"
                f"CQT: {self.input_name} {INPUT_SHAPE}\n"
                f"Output: {self.output_name} (1, 2) [OK, NG]\nOK ≥ {self.threshold:.2%}")

    def prepare_tensor(self, signal, sample_rate):
        audio = np.asarray(signal, dtype=np.float32)
        if audio.ndim != 1 or not audio.size or not np.isfinite(audio).all():
            raise ValueError("需要非空、数值有效的单通道音频")
        if not sample_rate or not np.isfinite(sample_rate) or sample_rate <= 0:
            raise ValueError("音频采样率无效")
        if sample_rate != SAMPLE_RATE:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=SAMPLE_RATE)
        audio = librosa.util.fix_length(audio, size=SAMPLES)
        magnitude = np.abs(librosa.cqt(audio, sr=SAMPLE_RATE, pad_mode="constant", **CQT))
        # The Jingli per-frequency statistics use an absolute reference. A
        # per-recording peak reference would remove amplitude information.
        db = librosa.amplitude_to_db(magnitude, ref=1.0, top_db=None)
        features = (db - self.mean[:, None]) / self.std[:, None]
        if features.shape != INPUT_SHAPE[2:] or not np.isfinite(features).all():
            raise ValueError("CQT 特征无效")
        return np.ascontiguousarray(features[None, None], dtype=np.float32)

    def predict(self, signals, rates):
        if not len(signals) or len(signals) != len(rates):
            raise ValueError("音频为空或采样率数量不匹配")
        scores = []
        for signal, rate in zip(signals, rates):
            tensor = self.prepare_tensor(signal, rate)
            logits = self.session.run([self.output_name], {self.input_name: tensor})[0]
            if logits.shape != (1, 2) or not np.isfinite(logits).all():
                raise ValueError("ONNX 分类输出无效")
            # Export order is [OK, NG]. The application's positive label is OK = 1.
            scores.append(softmax(logits[0])[0])
        scores = np.asarray(scores)
        return (scores >= self.threshold).astype(int), scores
