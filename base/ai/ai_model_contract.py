"""Versioned ONNX package contract; no Qt or inference-framework imports."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import yaml


__version__ ="1.1.0"
__all__ = [
    "AiCancelled", "AiModelError", "ModelPackage", "file_digest", "load_package",
    "package_files", "read_json", "read_model_config", "read_training_config",
    "validate_preprocessing", "write_json",
]


class AiModelError(ValueError):
    def __init__(self, stage, message):
        super().__init__(message)
        self.stage = stage


class AiCancelled(Exception):
    pass


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as error:
        raise AiModelError("package_read", f"无法读取 {Path(path).name}：{error}") from error


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@dataclass(frozen=True)
class ModelPackage:
    directory: Path
    manifest: dict
    preprocess: dict
    digest: str
    filenames: tuple[str, ...]

    @property
    def name(self):
        return f"{self.manifest['display_name']} @ {self.manifest['version']}"


def _require(condition, message):
    if not condition:
        raise AiModelError("package_validate", message)


class _UniqueKeysLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            name = self.construct_object(key, deep=deep)
            _require(isinstance(name, (str, int, float)), "YAML 字段名称无效")
            _require(name not in seen, f"YAML 字段重复：{name}")
            seen.add(name)
        return super().construct_mapping(node, deep)


def read_training_config(path):
    """Parse the original YAML without discarding training fields or duplicate keys."""
    try:
        items = yaml.load(Path(path).read_bytes(), Loader=_UniqueKeysLoader)
        _require(isinstance(items, list), "YAML 顶层必须是模块列表")
        modules = {}
        for item in items:
            _require(isinstance(item, dict), "YAML 模块必须是字典")
            name = item.get("module_name")
            _require(isinstance(name, str) and name not in modules, "无效或重复的 YAML 模块")
            _require(isinstance(item.get("module_config"), dict), "模块配置必须是字典")
            modules[name] = item["module_config"]
        _require("model" in modules and "preprocess" in modules, "缺少 model 或 preprocess 模块")
        return items, modules
    except (OSError, UnicodeError, yaml.YAMLError, RecursionError) as error:
        raise AiModelError("config_read", f"无法读取训练配置：{error}") from error


def package_files(directory):
    configs = [name for name in ("config.yml", "config.yaml", "manifest.json")
               if (directory / name).exists()]
    _require(len(configs) == 1, "模型包须包含唯一的 config.yml、config.yaml 或旧版 manifest.json")
    name = configs[0]
    if name == "manifest.json":
        return name, "preprocess.json", "model.onnx"
    _require(not (directory / "preprocess.json").exists(), "YAML 模型包不应同时包含 preprocess.json")
    return name, "model.onnx"


def read_model_config(path, data=None):
    """Read configuration metadata without opening the model or loading a runtime."""
    if data is None:
        try:
            data = path.read_bytes()
        except OSError as error:
            raise AiModelError("package_read", f"无法读取 {path.name}：{error}") from error
    try:
        if path.name == "manifest.json":
            return json.loads(data), None
        items = yaml.load(data, Loader=_UniqueKeysLoader)
        _require(isinstance(items, list), "YAML 顶层必须是模块列表")
        modules = {}
        for item in items:
            name = item["module_name"]
            _require(isinstance(name, str) and name not in modules, f"无效或重复的模块：{name}")
            modules[name] = item["module_config"]
        model = modules["model"]
        audio = model["audio_config"]
        io = model["onnx_config"]
        pred = model["model_predict_config"]
        _require(isinstance(modules["preprocess"], dict), "preprocess.module_config 必须是字典")
        _require(isinstance(audio, dict) and isinstance(io, dict) and isinstance(pred, dict),
                 "audio_config、onnx_config 和 model_predict_config 必须是字典")
        if model.get("model_name") == "EnsembleSVC":
            _require(pred.get("score_kind") == "vote_count" and pred.get("comparison") == "ge",
                     "EnsembleSVC 须导出 OK 票数，score_kind=vote_count、comparison=ge")
            pred = {**pred, "n_models": model["model_init_config"]["n_models"]}
        _require(audio.get("channels", 1) == 1, "当前模型输入需要单通道音频")
        for side in ("input", "output"):
            _require(isinstance(io[side], dict), f"onnx_config.{side} 必须是字典")
            _require(io[side].get("dtype", "float32") == "float32", f"当前运行时要求 {side} 为 float32")
        prep = modules["preprocess"].copy()
        if prep.get("preprocess_method") == "None":
            prep["preprocess_method"] = "none"
        return {
            "schema_version": model["config_version"], "package_id": model["package_id"],
            "version": model["version"], "display_name": model["display_name"],
            "audio": {"sample_rate_policy": "reject", **audio},
            "input": {"dtype": "float32", **io["input"]},
            "output": {**io["output"], "ok_index": pred["score_index"],
                       "comparison": pred["comparison"], "score_kind": pred["score_kind"],
                       "threshold": pred["acc_req"],
                       **({"n_models": pred["n_models"]} if "n_models" in pred else {})},
        }, prep
    except AiModelError:
        raise
    except (yaml.YAMLError, UnicodeError, ValueError, TypeError, KeyError, RecursionError) as error:
        raise AiModelError("package_read", f"{path.name} 配置无效：{error}") from error


def validate_preprocessing(config):
    _require(isinstance(config, dict), "预处理配置必须是对象")
    method = config.get("preprocess_method")
    allowed = {
        "none", "spectrogram", "mfcc", "mel_spec", "zero_crossing_rate",
        "spectral_flatness", "data_normalize", "data_padding", "apply_equalizer",
        "sequence_process", "stack_process",
    }
    _require(isinstance(method, str) and method in allowed, f"不支持的推理预处理：{method}")
    params = config.get("preprocess_param", {})
    _require(isinstance(params, dict), "预处理参数必须是对象")
    if method == "data_padding":
        keys = {"maxlen", "padding", "truncating", "dtype", "truncating_offset_samples", "truncating_offset_sec"}
    elif method == "apply_equalizer":
        keys = {"start_freq", "end_freq", "gain", "gain_mode", "window_type", "transition_width",
                "transition_type", "complement_mode_fre"}
        for field in ("start_freq", "end_freq"):
            _require(type(params.get(field)) in (int, float) and math.isfinite(params[field]) and params[field] >= 0,
                     f"均衡参数 {field} 必须为非负有限数值")
        for field, default in (("gain", 0), ("transition_width", 0.1)):
            value = params.get(field, default)
            _require(type(value) in (int, float) and math.isfinite(value), f"均衡参数 {field} 必须为有限数值")
        _require(params.get("gain_mode", "linear") in ("linear", "db"), "均衡增益模式必须为 linear/db")
        _require(params.get("transition_width", 0.1) >= 0, "均衡过渡宽度不能为负数")
        _require(params.get("transition_type", "cosine") in ("cosine", "linear", "sigmoid"), "均衡过渡类型无效")
        _require(type(params.get("complement_mode_fre", False)) is bool, "均衡频带反选必须为布尔值")
        _require(params.get("window_type") is None or isinstance(params["window_type"], str), "均衡窗函数须为名称或 null")
    elif method in {"sequence_process", "stack_process"}:
        keys = {"processor_list"}
    elif method in {"none", "data_normalize"}:
        keys = set()
    else:
        keys = {"extraction_kwargs", "time_series_first", "flatten"}
        _require(isinstance(params.get("extraction_kwargs", {}), dict), "特征提取参数必须是字典")
        _require(all(type(params[k]) is bool for k in ("flatten", "time_series_first") if k in params),
                 "flatten 和 time_series_first 必须为布尔值")
    _require(not params.keys() - keys, f"{method} 含未知参数：{params.keys() - keys}")
    _require(not config.keys() - {"preprocess_method", "preprocess_param"}, f"{method} 预处理字段无效")
    if method in {"sequence_process", "stack_process"}:
        steps = params.get("processor_list")
        _require(isinstance(steps, list) and bool(steps), "预处理步骤不能为空")
        for step in steps:
            validate_preprocessing(step)
    if method == "data_padding":
        _require(type(params.get("maxlen")) is int and params["maxlen"] > 0, "必须明确指定补齐长度 maxlen")
        _require(params.get("padding", "post") in ("post", "pre"), "补零方向 padding 无效")
        mode = params.get("truncating", "post")
        _require(mode in ("post", "pre", "center", "offset"), "裁剪方式无效")
        offsets = params.keys() & {"truncating_offset_samples", "truncating_offset_sec"}
        _require(len(offsets) == int(mode == "offset"), "offset 裁剪需要且只允许一个偏移参数")
        for field in offsets:
            value = params[field]
            types = (int,) if field.endswith("samples") else (int, float)
            _require(type(value) in types and math.isfinite(value) and value >= 0, f"{field} 无效")


def load_package(directory):
    directory = Path(directory).resolve()
    names = package_files(directory)
    for name in names:
        path = directory / name
        _require(path.is_file() and path.resolve().parent == directory and not path.is_symlink(), f"模型包缺少独立文件：{name}")
    config_data = (directory / names[0]).read_bytes()
    manifest, preprocess = read_model_config(directory / names[0], config_data)
    hashes = {names[0]: hashlib.sha256(config_data).hexdigest(),
              "model.onnx": file_digest(directory / "model.onnx")}
    legacy = names[0] == "manifest.json"
    if legacy:
        data = (directory / "preprocess.json").read_bytes()
        hashes["preprocess.json"] = hashlib.sha256(data).hexdigest()
        try:
            preprocess = json.loads(data)
        except (ValueError, UnicodeError) as error:
            raise AiModelError("package_read", f"preprocess.json 配置无效：{error}") from error
    _require(isinstance(manifest, dict) and type(manifest.get("schema_version")) is int
             and manifest["schema_version"] == 1, "仅支持模型包配置版本 1")
    if not legacy:
        manifest["files"] = {"model.onnx": hashes["model.onnx"]}
    for key in ("package_id", "version", "display_name"):
        _require(isinstance(manifest.get(key), str) and bool(manifest[key].strip()), f"缺少模型字段：{key}")
    for key in ("audio", "input", "output", "files"):
        _require(isinstance(manifest.get(key), dict), f"缺少配置对象：{key}")
    audio = manifest["audio"]
    for key in ("sample_rate", "num_samples"):
        _require(type(audio.get(key)) is int and audio[key] > 0, f"audio.{key} 必须是正整数")
    _require(audio.get("unit") in ("wav", "Pa"), "audio.unit 必须为 wav 或 Pa")
    _require(audio.get("sample_rate_policy") in ("reject", "resample"), "采样率策略必须为 reject/resample")
    _require(audio.get("channel_policy", "selected") in ("selected", "mixdown"),
             "通道策略必须为 selected/mixdown")
    _require(audio.get("length_policy") in ("reject", "preprocess"), "必须声明长度策略 reject/preprocess")
    inp, out = manifest["input"], manifest["output"]
    for spec in (inp, out):
        _require(isinstance(spec.get("name"), str) and bool(spec["name"]), "必须声明张量名称")
        shape = spec.get("shape")
        _require(isinstance(shape, list) and bool(shape) and all(type(x) is int and x > 0 for x in shape), "必须声明固定正整数张量维度")
        _require(shape[0] == 1, "首期只支持 batch=1")
    _require(inp.get("dtype") == "float32", "首期输入 dtype 必须为 float32")
    _require(out["shape"] in ([1, 1], [1, 2]), "输出维度必须为 [1,1] 或 [1,2]")
    _require(out.get("score_kind") in ("probability", "decision", "vote_ratio", "vote_count"), "必须声明分数类型")
    if out["score_kind"] == "vote_count":
        _require(type(out.get("n_models")) is int and 0 < out["n_models"] <= 2**24,
                 "vote_count 需要 n_models 为正整数且不超过 float32 精确整数范围 2**24")
        _require(out.get("comparison") == "ge", "vote_count 按 OK 票数大于等于总票数乘 acc_req 判定")
    _require(type(out.get("ok_index")) is int and 0 <= out["ok_index"] < out["shape"][1], "OK 分数索引无效")
    _require(out.get("comparison") in ("ge", "le", "gt", "lt"), "比较方向必须为 ge/le/gt/lt")
    threshold = out.get("threshold")
    _require(type(threshold) in (int, float) and math.isfinite(threshold), "判定阈值必须是有限数值")
    if out["score_kind"] != "decision":
        _require(0 <= threshold <= 1, "概率/投票阈值必须位于 0 到 1")
    validate_preprocessing(preprocess)
    if legacy:
        _require(set(manifest["files"]) == {"model.onnx", "preprocess.json"}, "files 必须包含模型和预处理文件的 SHA256")
    for name, expected in manifest["files"].items():
        _require(hashes[name] == expected, f"文件校验失败：{name}")
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update(bytes.fromhex(hashes[name]))
    return ModelPackage(directory, manifest, preprocess, digest.hexdigest(), names)
