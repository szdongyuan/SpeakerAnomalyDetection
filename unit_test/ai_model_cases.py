"""Small real ONNX graph for IO/decision tests, not a trained business model."""

from pathlib import Path
import base64

from base.ai.ai_model_contract import file_digest, write_json


def make_package(directory, *, package_id="test-model", version="1", name="测试模型"):
    directory = Path(directory)
    directory.mkdir(parents=True)
    # Generated with ONNX helper: IR8/opset13, float32 [1,16] ->
    # ReduceMean(axis=1, keepdims=1) -> Sigmoid -> float32 [1,1].
    # Keep bytes fixed: the Windows ONNX authoring DLL cannot follow Qt imports.
    graph = "CAg6jAEKNwoFYXVkaW8SBG1lYW4iClJlZHVjZU1lYW4qCwoEYXhlc0ABoAEHKg8KCGtlZXBkaW1zGAGgAQIKFgoEbWVhbhIFc2NvcmUiB1NpZ21vaWQSB2ZpeHR1cmVaFwoFYXVkaW8SDgoMCAESCAoCCAEKAggQYhcKBXNjb3JlEg4KDAgBEggKAggBCgIIAUIECgAQDQ=="
    (directory / "model.onnx").write_bytes(base64.b64decode(graph))
    write_json(directory / "preprocess.json", {"preprocess_method": "none", "preprocess_param": {}})
    manifest = {
        "schema_version": 1, "package_id": package_id, "version": version, "display_name": name,
        "audio": {"sample_rate": 8000, "num_samples": 16, "unit": "wav", "sample_rate_policy": "reject", "length_policy": "reject"},
        "input": {"name": "audio", "dtype": "float32", "shape": [1, 16]},
        "output": {"name": "score", "shape": [1, 1], "score_kind": "probability", "ok_index": 0, "threshold": 0.5, "comparison": "ge"},
        "files": {name: file_digest(directory / name) for name in ("model.onnx", "preprocess.json")},
    }
    write_json(directory / "manifest.json", manifest)
    return directory


def sample(path, label=None, channel=0, start=0, end=0):
    from uuid import uuid4
    return {"path": str(path), "label": label, "channel": channel, "start": start, "end": end,
            "sample_id": uuid4().hex, "source": "test", "label_source": "human_confirmed" if label else "unlabeled"}
