import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import yaml

from base import onnx_audio as audio
from base.predict_model import predict_from_audio
from base.training_model_management import TrainingModelManagement
from consts import error_code, model_consts


@pytest.fixture
def library(tmp_path, monkeypatch):
    root = tmp_path / "business"
    monkeypatch.setattr(model_consts, "DEFAULT_DIR", str(root))
    monkeypatch.setattr(model_consts, "AUDIO_DATABASE_PATH", str(root / "database/audio_data.db"))
    model = tmp_path / "扬声器模型/井利模型/convnext_test.onnx"
    config = tmp_path / "configs/ai_model_config/convnext_test.yaml"
    model.parent.mkdir(parents=True)
    config.parent.mkdir(parents=True)
    model.write_bytes(b"graph")
    weights = model.with_suffix(".onnx.data")
    weights.write_bytes(b"weights")
    stats = config.parent / "stats.npz"
    np.savez(stats, mean=np.full(640, -40), std=np.full(640, 2))
    contents = {
        "data": {"sr": 44100, "duration": 4.0},
        "preprocessing": {"normalization": {"enabled": True, "type": "global_per_frequency"},
                          "feature_stats_path": stats.name},
        "cqt": audio.CQT,
        "inference": {"model_path": "models/" + model.name, "acc_req": 0.8},
    }
    config.write_text(yaml.safe_dump(contents), encoding="utf-8")
    session = Mock()
    session.get_inputs.return_value = [SimpleNamespace(name="input", shape=list(audio.INPUT_SHAPE), type="tensor(float)")]
    session.get_outputs.return_value = [SimpleNamespace(name="logits", shape=[1, 2], type="tensor(float)")]
    session.run.return_value = [np.array([[3, 0]], dtype=np.float32)]
    factory = Mock(return_value=session)
    monkeypatch.setattr("onnxruntime.InferenceSession", factory)
    audio._load_session.cache_clear()
    yield SimpleNamespace(root=root, model=model, config=config, weights=weights, stats=stats,
                          session=session, factory=factory)
    audio._load_session.cache_clear()


def test_register_original_names_relative_paths_and_isolated_deletion(library):
    lib = library
    assert audio.find_config(lib.model, lib.root) == lib.config
    registry = TrainingModelManagement()
    assert registry.register_onnx_model("alias", lib.model, lib.config)[0] == error_code.OK
    _, rows = registry.get_all_model_info_from_db()
    name, inputs, outputs, _, _, config, model = rows[0]
    assert (name, inputs, outputs) == ("alias", "176400 x 1", 2)
    assert not Path(model).is_absolute() and not Path(config).is_absolute()
    model, config = lib.root / model, lib.root / config
    assert model.name == lib.model.name and config.name == lib.config.name
    assert {p.name for p in model.parent.iterdir()} == {
        lib.model.name, lib.config.name, lib.weights.name, lib.stats.name
    }
    assert registry.register_onnx_model("alias", lib.model, lib.config)[0] != error_code.OK
    assert list((lib.root / "models").iterdir()) == [model.parent]
    registry.remove_onnx_files(lib.model, lib.config)
    registry.remove_onnx_files(model, config)
    assert not model.parent.exists()
    assert all(p.is_file() for p in [lib.model, lib.config, lib.weights, lib.stats])


@pytest.mark.parametrize("missing", ["weights", "stats", "config"])
def test_missing_files_never_leave_a_registration(library, missing):
    getattr(library, missing).unlink()
    registry = TrainingModelManagement()
    with pytest.raises(FileNotFoundError):
        registry.register_onnx_model("alias", library.model, library.config)
    assert registry.get_all_model_info_from_db()[0] == error_code.INVALID_QUERY
    assert not list((library.root / "models").glob("*"))


def test_resample_cqt_normalization_logits_threshold_and_session_reuse(library, monkeypatch):
    calls = []

    def cqt(signal, **options):
        assert options == dict(sr=44100, n_bins=640, bins_per_octave=64, fmin=20.5,
                               hop_length=128, pad_mode="constant")
        calls.append(signal)
        # A non-unit peak distinguishes the absolute dB reference from ref=np.max.
        features = np.full((640, 1379), 10.0, dtype=np.float32)
        features[1] = 0.01
        features[2] = 0.00001
        return features

    monkeypatch.setattr(audio.librosa, "cqt", cqt)
    # The first pair sums to one but is still logits. The second clears the OK threshold.
    library.session.run.side_effect = [[np.array([[0.9, 0.1]])], [np.array([[1002.0, 1000.0]])]]
    result, config = predict_from_audio(
        [np.ones(48000), np.ones(200000)], ["a.wav", "b.wav"], [48000, 44100],
        load_model_path=library.model, config_path=library.config,
    )
    assert config == {"acc_req": 0.8}
    rows = json.loads(result)["result"]
    assert [row[:2] for row in rows] == [["a.wav", "NG"], ["b.wav", "OK"]]
    np.testing.assert_allclose([float(row[2]) for row in rows], [0.68997448, 0.88079708])
    assert all(len(x) == 176400 for x in calls)
    assert np.all(calls[0][44100:] == 0) and np.all(calls[1] == 1)
    tensor = library.session.run.call_args.args[1]["input"]
    assert tensor.shape == (1, 1, 640, 1379) and tensor.dtype == np.float32
    np.testing.assert_allclose(tensor[0, 0, :3, 0], [30, 0, -30], atol=1e-5)
    audio.OnnxAudioPredictor(library.model, library.config)
    library.factory.assert_called_once()
    library.weights.unlink()
    with pytest.raises(FileNotFoundError):
        audio.OnnxAudioPredictor(library.model, library.config)


def test_rejects_bad_stats_graph_and_invalid_values(library, monkeypatch):
    library.session.get_outputs.return_value[0].shape = [1, 1]
    with pytest.raises(ValueError, match="float32"):
        audio.OnnxAudioPredictor(library.model, library.config)
    library.session.get_outputs.return_value[0].shape = [1, 2]
    model = audio.OnnxAudioPredictor(library.model, library.config)
    for signal in ([], [np.nan], [[1, 2]]):
        with pytest.raises(ValueError):
            model.predict([signal], [44100])
    library.session.run.return_value = [np.array([[np.nan, 0]])]
    monkeypatch.setattr(model, "prepare_tensor", lambda *args: np.empty(0))
    with pytest.raises(ValueError):
        model.predict([[0]], [44100])
    np.savez(library.stats, mean=np.zeros(640), std=np.zeros(640))
    with pytest.raises(ValueError):
        audio.OnnxAudioPredictor(library.model, library.config)
