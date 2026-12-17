import sqlite3
from threading import Event

import numpy as np
import pytest
import soundfile as sf
import yaml

from base.ai.ai_model_contract import AiCancelled, AiModelError, file_digest, load_package, read_json, write_json
from base.ai.model_service import AiModelService
from base.ai.evaluation import evaluate, evaluation_metrics
from base.ai.onnx_inference import OnnxInference
from unit_test.ai_model_cases import make_package, sample


def test_yaml_import_and_evaluation_use_current_threshold(service, source, tmp_path):
    directory = tmp_path / "yaml-model"
    directory.mkdir()
    (directory / "model.onnx").write_bytes((source / "model.onnx").read_bytes())
    prep = {"preprocess_method": "data_padding", "preprocess_param": {
        "maxlen": 16, "truncating": "offset", "truncating_offset_samples": 16}}
    model = {
        "model_name": "CNN1d", "model_fit_config": {"epochs": 5},
        "config_version": 1, "package_id": "test", "display_name": "YAML", "version": "1",
        "audio_config": {"sample_rate": 8000, "num_samples": 16, "unit": "wav", "length_policy": "preprocess"},
        "onnx_config": {"input": {"name": "audio", "shape": [1, 16]},
                        "output": {"name": "score", "shape": [1, 1]}},
        "model_predict_config": {"score_kind": "probability", "score_index": 0, "comparison": "ge", "acc_req": 0.7},
    }
    modules = [{"module_name": "preprocess", "module_config": prep}, {"module_name": "model", "module_config": model}]
    path = directory / "config.yml"
    prep["preprocess_param"]["padding"] = "typo"
    path.write_text(yaml.safe_dump(modules), encoding="utf-8")
    with pytest.raises(AiModelError, match="padding"):
        service.import_package(directory)
    prep["preprocess_param"]["padding"] = "post"
    path.write_text(yaml.safe_dump(modules), encoding="utf-8")
    model_id = service.import_package(directory)["model_id"]
    record = service.get_record(model_id)
    assert record.technical_status == "已导入，执行前校验" and record.config_path.endswith("config.yml")
    assert service.import_package(directory)["duplicate"]
    # The selected middle block gives float32(0.7) after sigmoid. The other blocks give NG.
    wav = tmp_path / "three_blocks.wav"
    sf.write(wav, np.repeat([-1, np.float32(0.84729785), -1], 16), 8000, subtype="FLOAT")
    report = evaluate(service, model_id, [sample(wav, "OK")], Event(), lambda row: None)
    prediction = report["results"][0]["prediction"]
    assert prediction["score"] == float(np.float32(0.7))
    assert prediction["label"] == "OK" and prediction["threshold"] == 0.7
    registered = service.model_root / record.config_path
    model["model_predict_config"]["acc_req"] = 0.9
    registered.write_text(yaml.safe_dump(modules), encoding="utf-8")
    updated = evaluate(service, model_id, [sample(wav)], Event(), lambda row: None)
    current = updated["results"][0]["prediction"]
    assert current["score"] == prediction["score"]
    assert current["label"] == "NG" and current["threshold"] == 0.9


@pytest.fixture
def source(tmp_path):
    return make_package(tmp_path / "source")


@pytest.fixture
def service(tmp_path):
    return AiModelService(tmp_path / "app/database.sqlite", tmp_path / "app", tmp_path / "queues.json")


def update_manifest(source, change):
    manifest = read_json(source / "manifest.json")
    change(manifest)
    write_json(source / "manifest.json", manifest)


@pytest.mark.parametrize("change", [
    lambda m: m.update(schema_version=10),
    lambda m: m["audio"].update(sample_rate=0),
    lambda m: m["audio"].update(unit="unknown"),
    lambda m: m["input"].update(shape=[1, -1]),
    lambda m: m["output"].update(threshold=float("nan")),
    lambda m: m["output"].update(ok_index=2),
])
def test_invalid_contract_is_rejected(source, change):
    manifest = read_json(source / "manifest.json")
    change(manifest)
    import json
    (source / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(AiModelError):
        load_package(source)


def test_hash_and_unknown_preprocessing_rejected(source):
    (source / "model.onnx").write_bytes(b"broken")
    with pytest.raises(AiModelError, match="校验失败"):
        load_package(source)
    update_manifest(source, lambda m: m["files"].update({"model.onnx": file_digest(source / "model.onnx")}))
    write_json(source / "preprocess.json", {"preprocess_method": "random_fluctuation"})
    update_manifest(source, lambda m: m["files"].update({"preprocess.json": file_digest(source / "preprocess.json")}))
    with pytest.raises(AiModelError, match="预处理"):
        load_package(source)


def test_real_runtime_threshold_and_input_failures(source):
    runtime = OnnxInference(source)
    assert runtime.predict(np.zeros(16), 8000)["label"] == "OK"
    assert runtime.predict(-np.ones(16), 8000)["score"] == pytest.approx(1 / (1 + np.e))
    assert runtime.predict(-np.ones(16), 8000)["label"] == "NG"
    for values, rate in [(np.ones(16), 44100), (np.ones(15), 8000), (np.full(16, np.nan), 8000), ([], 8000)]:
        with pytest.raises(AiModelError):
            runtime.predict(values, rate)
    runtime.close()


def test_existing_padding_algorithm_is_reused(source):
    write_json(source / "preprocess.json", {"preprocess_method": "data_padding", "preprocess_param": {"maxlen": 16}})
    update_manifest(source, lambda m: (m["audio"].update(length_policy="preprocess"), m["files"].update({"preprocess.json": file_digest(source / "preprocess.json")})))
    runtime = OnnxInference(source)
    assert runtime.predict(np.ones(8), 8000)["score"] == pytest.approx(1 / (1 + np.exp(-0.5)))


def test_import_duplicate_reload_and_delete_keep_source(service, source):
    result = service.import_package(source)
    model_id = result["model_id"]
    assert not result["duplicate"]
    assert service.import_package(source) == {"model_id": model_id, "duplicate": True}
    record = service.get_record(model_id)
    assert record.technical_status == "已导入，执行前校验"
    assert not (service.managed_root / model_id / "validation.json").exists()
    with sqlite3.connect(service.database_path) as db:
        assert not db.execute("SELECT 1 FROM sqlite_master WHERE name='ai_model_integrity'").fetchone()
        columns = {row[1] for row in db.execute("PRAGMA table_info(training_model_table)")}
        assert not columns & {"model_package_hash", "package_digest"}
    assert record.version == "1"
    reloaded = AiModelService(service.database_path, service.model_root)
    assert reloaded.package_for(model_id).digest == load_package(source).digest
    reloaded.update_note(model_id, "note")
    assert reloaded.get_record(model_id).model_description == "note"
    reloaded.delete_model(model_id)
    assert not reloaded.catalog.list_records()
    assert source.joinpath("model.onnx").exists()
    assert not reloaded.managed_root.joinpath(model_id).exists()


def test_import_failure_and_cancel_leave_no_models(service, source):
    cancel = Event()
    cancel.set()
    with pytest.raises(AiCancelled):
        service.import_package(source, cancel)
    assert service.catalog.list_records() == ()
    assert list(service.managed_root.iterdir()) == []
    update_manifest(source, lambda m: m["input"].update(name="wrong"))
    with pytest.raises(AiModelError):
        service.import_package(source)
    assert service.catalog.list_records() == ()
    assert list(service.managed_root.iterdir()) == []


def test_registry_conflict_rolls_back_only_new_copy(service, source, tmp_path):
    first = service.import_package(source)["model_id"]
    other = make_package(tmp_path / "other", package_id="different")
    with pytest.raises(AiModelError, match="已存在同名模型，请修改模型名称后重新导入。"):
        service.import_package(other)
    assert [r.model_id for r in service.catalog.list_records()] == [first]
    assert {p.name for p in service.managed_root.iterdir()} == {first}
    update_manifest(source, lambda m: m["output"].update(threshold=0.6))
    with pytest.raises(AiModelError, match="版本"):
        service.import_package(source)


def test_reimport_damaged_model_explains_which_queue_to_update(service, source, tmp_path):
    model_id = service.import_package(source)["model_id"]
    queue = tmp_path / "queue.json"
    write_json(queue, [{"seq1": {"analysis_list": {"AI 1": {"type": "AI", "model_id": model_id}}}}])
    write_json(service.queue_registry_path, {"Q1": str(queue)})
    (service.managed_directory(model_id) / "model.onnx").rename(tmp_path / "missing.onnx")
    with pytest.raises(AiModelError, match="Q1.*取消引用.*删除模型.*重新导入"):
        service.import_package(source)
    assert service.get_record(model_id).model_id == model_id


def test_delete_checks_saved_queue_and_scan_errors(service, source, tmp_path):
    model_id = service.import_package(source)["model_id"]
    record = service.get_record(model_id)
    queue = tmp_path / "queue.json"
    write_json(queue, [{"sequence": {"analysis_list": {"AI 1": {"type": "AI", "analyse_model_name": record.model_name}}}}])
    write_json(service.queue_registry_path, {"queue": str(queue)})
    assert service.usage(model_id) == ["queue"]
    with pytest.raises(AiModelError, match="引用"):
        service.delete_model(model_id)
    queue.write_text("broken", encoding="utf-8")
    with pytest.raises(AiModelError):
        service.delete_model(model_id)
    assert service.get_record(model_id)


@pytest.mark.parametrize("committed", [False, True])
def test_delete_recovery_uses_registry_commit(service, source, committed):
    model_id = service.import_package(source)["model_id"]
    target = service.managed_root / model_id
    write_json(service.managed_root / f"{model_id}.operation.json", {"kind": "delete", "model_id": model_id})
    target.rename(service.managed_root / f".{model_id}.deleted")
    if committed:
        with sqlite3.connect(service.database_path) as db:
            db.execute("DELETE FROM training_model_table WHERE model_id=?", (model_id,))
    service.recover()
    assert target.exists() is not committed
    assert not list(service.managed_root.glob("*.operation.json"))


def test_removed_wav_reports_path_and_continues_evaluation(service, source, tmp_path, monkeypatch):
    model_id = service.import_package(source)["model_id"]
    removed = tmp_path / "removed.wav"
    available = tmp_path / "available.wav"
    for path in (removed, available):
        sf.write(path, np.ones(16), 8000)
    original_info = sf.info

    def remove_after_inspection(path):
        info = original_info(path)
        if path == removed:
            removed.unlink()
        return info

    monkeypatch.setattr(sf, "info", remove_after_inspection)
    rows = []
    evaluate(service, model_id, [sample(removed), sample(available)], Event(), rows.append)
    assert rows[0]["error"]["stage"] == "audio_read"
    assert rows[0]["error"]["message"] == f"WAV 文件不存在\n{removed}"
    assert rows[1]["prediction"]["label"] == "OK"


def test_multichannel_evaluation_metrics_and_report(service, source, tmp_path):
    model_id = service.import_package(source)["model_id"]
    wav = tmp_path / "sample.wav"
    sf.write(wav, np.column_stack([np.ones(16), -np.ones(16)]), 8000, subtype="FLOAT")
    samples = [sample(wav, "OK", 0), sample(wav, "NG", 1), sample(wav, "NG", 0),
               sample(wav, None, 1), sample(wav, "OK", 2)]
    rows = []
    report = evaluate(service, model_id, samples, Event(), rows.append)
    assert report["status"] == "partial"
    assert len(rows) == 5
    metrics = report["metrics"]
    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["miss"] == 0.5
    assert metrics["false_alarm"] == 0
    assert metrics["coverage"] == 0.8
    assert metrics["failed"] == 1


def test_cancel_preserves_partial_results_and_no_denominator(service, source, tmp_path):
    model_id = service.import_package(source)["model_id"]
    wav = tmp_path / "sample.wav"
    sf.write(wav, np.ones(16), 8000, subtype="FLOAT")
    cancelled = Event()
    report = evaluate(service, model_id, [sample(wav), sample(wav)], cancelled, lambda row: cancelled.set())
    assert report["status"] == "cancelled"
    assert report["metrics"]["unprocessed"] == 1
    assert report["metrics"]["accuracy"] is None
    assert evaluation_metrics([], 0)["coverage"] is None


def test_file_change_is_checked_at_execution_not_by_catalog(service, source):
    model_id = service.import_package(source)["model_id"]
    package = service.package_for(model_id)
    (package.directory / "model.onnx").write_bytes(b"changed")
    assert service.get_record(model_id).technical_status == "已导入，执行前校验"
    with pytest.raises(AiModelError):
        service.package_for(model_id)


def test_missing_runtime_has_explicit_error_and_catalog_still_works(service, source, monkeypatch):
    import builtins
    model_id = service.import_package(source)["model_id"]
    original = builtins.__import__

    def without_runtime(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError("runtime unavailable")
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_runtime)
    assert service.get_record(model_id).model_file_exists
    with pytest.raises(AiModelError, match="推理组件"):
        OnnxInference(source)


def test_physical_unit_requires_existing_wav_calibration(service, source, tmp_path):
    update_manifest(source, lambda m: m["audio"].update(unit="Pa"))
    model_id = service.import_package(source)["model_id"]
    wav = tmp_path / "uncalibrated.wav"
    sf.write(wav, np.ones(16), 8000, subtype="FLOAT")
    report = evaluate(service, model_id, [sample(wav, "OK")], Event(), lambda row: None)
    assert report["metrics"]["accuracy"] is None
    assert report["metrics"]["failed"] == 1
    assert "标定系数" in report["results"][0]["error"]["message"]


def test_evaluation_worker_returns_results_without_saving(service, source, tmp_path):
    from base.ai.management_worker import run_management_job
    model_id = service.import_package(source)["model_id"]
    wav = tmp_path / "sample.wav"
    sf.write(wav, np.ones(16), 8000, subtype="FLOAT")

    class Connection:
        messages = []
        def send(self, value):
            self.messages.append(value)
        def close(self):
            pass

    connection = Connection()
    run_management_job(connection, Event(), {"database_path": service.database_path, "model_root": service.model_root},
                       "evaluate", {"model_id": model_id, "samples": [sample(wav, "OK")]})
    kind, result = connection.messages[-1]
    assert kind == "finished"
    assert not (service.model_root / "output").exists()
    assert result["metrics"]["accuracy"] == 1


def test_legacy_validation_stamp_is_ignored_and_cleaned_on_initialization(service, source):
    model_id = service.import_package(source)["model_id"]
    stamp = service.managed_root / model_id / "validation.json"
    stamp.write_bytes(b"invalid legacy stamp")
    source_stamp = source / "validation.json"
    source_stamp.write_bytes(b"source must be preserved")
    assert service.get_record(model_id).technical_status == "已导入，执行前校验"
    assert service.package_for(model_id).digest == load_package(source).digest
    service.initialize_registry()
    assert not stamp.exists()
    assert source_stamp.read_bytes() == b"source must be preserved"


def test_legacy_model_migrates_without_reimport_and_keeps_predictions(service, source):
    from contextlib import closing

    model_id = service.import_package(source)["model_id"]
    record = service.get_record(model_id)
    digest = service.package_for(model_id).digest
    directory = service.managed_root / model_id
    stamp = directory / "validation.json"
    stamp.write_bytes(b"legacy cache is not the migration source")
    with closing(sqlite3.connect(service.database_path)) as db, db:
        db.execute("CREATE TABLE ai_model_integrity (model_id TEXT PRIMARY KEY, digest TEXT NOT NULL)")
        db.execute("INSERT INTO ai_model_integrity VALUES (?,?)", (model_id, digest))
        db.execute("ALTER TABLE training_model_table ADD COLUMN model_package_hash TEXT")
        db.execute("UPDATE training_model_table SET model_package_hash=?", (digest,))
    restarted = AiModelService(service.database_path, service.model_root)
    restarted.initialize_registry()
    assert not stamp.exists()
    assert restarted.get_record(model_id) == record
    package = restarted.package_for(model_id)
    assert package.digest == digest
    runtime = OnnxInference(package.directory, digest)
    try:
        assert runtime.predict(np.zeros(16), 8000)["label"] == "OK"
        assert runtime.predict(-np.ones(16), 8000)["score"] == pytest.approx(1 / (1 + np.e))
    finally:
        runtime.close()



def make_yaml_package(directory, source, *, preprocess=None, model_name="CNN1d"):
    directory.mkdir()
    (directory / "model.onnx").write_bytes((source / "model.onnx").read_bytes())
    model = {
        "model_name": model_name, "config_version": 1, "package_id": "yaml-review",
        "display_name": "YAML review", "version": "1",
        "audio_config": {"sample_rate": 8000, "num_samples": 16, "unit": "wav",
                         "length_policy": "preprocess"},
        "onnx_config": {"input": {"name": "audio", "shape": [1, 16]},
                        "output": {"name": "score", "shape": [1, 1]}},
        "model_predict_config": {"score_kind": "probability", "score_index": 0,
                                 "comparison": "ge", "acc_req": 0.7},
    }
    modules = [{"module_name": "preprocess", "module_config": preprocess or {
        "preprocess_method": "data_padding", "preprocess_param": {"maxlen": 16}}},
        {"module_name": "model", "module_config": model}]
    (directory / "config.yml").write_text(yaml.safe_dump(modules), encoding="utf-8")
    return modules, model


def test_yaml_preserves_normalize_before_crop(service, source, tmp_path):
    from base.pre_processing.preprocessing_manager import PreprocessingManager
    prep = {"preprocess_method": "sequence_process", "preprocess_param": {"processor_list": [
        {"preprocess_method": "data_normalize"},
        {"preprocess_method": "data_padding", "preprocess_param": {
            "maxlen": 16, "truncating": "offset", "truncating_offset_samples": 8}},
    ]}}
    directory = tmp_path / "ordered"
    make_yaml_package(directory, source, preprocess=prep)
    model_id = service.import_package(directory)["model_id"]
    signal = np.arange(40, dtype=np.float32) / 40
    expected = PreprocessingManager().process(signal, 8000, **prep)
    runtime = OnnxInference(service.package_for(model_id).directory)
    real_session = runtime.session
    captured = []
    class Capture:
        def run(self, names, inputs):
            captured.append(inputs["audio"].copy())
            return real_session.run(names, inputs)
    runtime.session = Capture()
    runtime.predict(signal, 8000)
    np.testing.assert_array_equal(captured[0], expected.reshape(1, 16))
    runtime.close()


def test_audio_mixdown_resample_matches_training_loader(source, tmp_path):
    import librosa
    from base.ai.evaluation import read_sample
    directory = tmp_path / "mixed"
    modules, model = make_yaml_package(directory, source)
    model["audio_config"].update(channel_policy="mixdown", sample_rate_policy="resample")
    (directory / "config.yml").write_text(yaml.safe_dump(modules), encoding="utf-8")
    wav = tmp_path / "stereo.wav"
    signal = np.stack([np.linspace(-.8, .8, 64), np.linspace(.2, .6, 64)], axis=1)
    sf.write(wav, signal, 16000, subtype="PCM_16")
    runtime = OnnxInference(directory)
    values, rate = read_sample(sample(wav, channel=123), runtime.package.manifest["audio"])
    expected, _ = librosa.load(wav, sr=8000)
    real_session = runtime.session
    captured = []
    class Capture:
        def run(self, names, inputs):
            captured.append(inputs["audio"].copy())
            return real_session.run(names, inputs)
    runtime.session = Capture()
    runtime.predict(values, rate)
    np.testing.assert_allclose(captured[0][0], expected[:16], rtol=0, atol=0)
    runtime.close()
    selected, _ = read_sample(sample(wav, channel=1), {"unit": "wav"})
    np.testing.assert_array_equal(selected, sf.read(wav, dtype="float32")[0][:, 1])
    explicit = dict(sample(wav, channel=1), channel_policy="selected")
    actual, _ = read_sample(explicit, runtime.package.manifest["audio"])
    np.testing.assert_array_equal(actual, selected)
    with pytest.raises(AiModelError, match="通道不存在"):
        read_sample(dict(explicit, channel=2), runtime.package.manifest["audio"])
    with pytest.raises(AiModelError, match="通道"):
        read_sample(sample(wav, channel=123), {"unit": "wav"})


@pytest.mark.parametrize("threshold,votes", [(0.14, 14), (0.7, 70), (0, 0), (1, 100), (.8, 79), (.8, 81)])
def test_ensemble_vote_boundary_matches_lyl(source, tmp_path, threshold, votes):
    from types import SimpleNamespace
    directory = tmp_path / "ensemble"
    modules, model = make_yaml_package(directory, source, model_name="EnsembleSVC")
    model["model_init_config"] = {"n_models": 100}
    model["model_predict_config"].update(score_kind="vote_count", acc_req=threshold)
    (directory / "config.yml").write_text(yaml.safe_dump(modules), encoding="utf-8")
    runtime = OnnxInference(directory)
    runtime.session = SimpleNamespace(run=lambda *args: [np.array([[votes]], dtype=np.float32)])
    # LYL EnsembleSVC.predict sums per-estimator labels, then multiplies n_models * acc_req.
    labels = np.array([1] * votes + [0] * (100 - votes))[:, None]
    expected = bool((np.sum(labels, axis=0) >= 100 * threshold)[0])
    assert runtime.predict(np.zeros(16), 8000)["label"] == ("OK" if expected else "NG")
    runtime.session = SimpleNamespace(run=lambda *args: [np.array([[14.5]], dtype=np.float32)])
    with pytest.raises(AiModelError, match="整数"):
        runtime.predict(np.zeros(16), 8000)
    runtime.close()


def test_ensemble_rejects_rounded_ratio(source, tmp_path):
    directory = tmp_path / "ensemble"
    make_yaml_package(directory, source, model_name="EnsembleSVC")
    with pytest.raises(AiModelError, match="OK 票数"):
        load_package(directory)


def test_whole_directory_replacement_uses_current_package(service, source, tmp_path):
    import shutil
    first = service.import_package(source)["model_id"]
    second_source = make_package(tmp_path / "replacement", package_id="other", name="other")
    second = service.import_package(second_source)["model_id"]
    shutil.copytree(service.managed_root / second, service.managed_root / first, dirs_exist_ok=True)
    assert service.get_record(first).technical_status == "已导入，执行前校验"
    package = service.package_for(first)
    assert package.manifest["package_id"] == "other"
    runtime = OnnxInference(package.directory, package.digest)
    try:
        assert runtime.predict(np.zeros(16), 8000)["label"] == "OK"
    finally:
        runtime.close()


def test_no_digest_is_required_for_current_model_or_duplicate_import(service, source):
    model_id = service.import_package(source)["model_id"]
    assert service.get_record(model_id).technical_status == "已导入，执行前校验"
    assert service.import_package(service.managed_root / model_id) == {"model_id": model_id, "duplicate": True}
    cancel = Event()
    cancel.set()
    with pytest.raises(AiCancelled):
        service.import_package(source, cancel)
    assert service.package_for(model_id).digest == load_package(source).digest
    assert service.import_package(source) == {"model_id": model_id, "duplicate": True}


@pytest.mark.parametrize("threshold", [0, .1, .5, .7, .8, 1])
def test_neural_probability_neighbors_keep_training_comparison(source, threshold):
    from types import SimpleNamespace
    update_manifest(source, lambda m: m["output"].update(threshold=threshold))
    runtime = OnnxInference(source)
    midpoint = np.float32(threshold)
    for value in (np.nextafter(midpoint, np.float32(-np.inf)), midpoint,
                  np.nextafter(midpoint, np.float32(np.inf))):
        if value < 0 or value > 1:
            continue
        predictions = np.array([[value]], dtype=np.float32)
        runtime.session = SimpleNamespace(run=lambda *args: [predictions])
        expected = [0 if row < threshold else 1 for row in predictions][0]
        assert runtime.predict(np.zeros(16), 8000)["label"] == ("OK" if expected else "NG")
    runtime.close()


def test_real_onnx_vote_count_import_and_evaluation(service, source, tmp_path):
    import base64
    directory = tmp_path / "real-votes"
    modules, model = make_yaml_package(directory, source, model_name="EnsembleSVC")
    model["model_init_config"] = {"n_models": 100}
    model["model_predict_config"].update(score_kind="vote_count", acc_req=.14)
    (directory / "config.yml").write_text(yaml.safe_dump(modules), encoding="utf-8")
    # ONNX Constant outputs 14 OK votes, float32 [1,1], with declared audio input [1,16].
    graph = "CAg6dAoyEgVzY29yZSIIQ29uc3RhbnQqHwoFdmFsdWUqEwgBCAEQASIEAABgQUIFdm90ZXOgAQQSDHZvdGVfZml4dHVyZVoXCgVhdWRpbxIOCgwIARIICgIIAQoCCBBiFwoFc2NvcmUSDgoMCAESCAoCCAEKAggBQgQKABAN"
    (directory / "model.onnx").write_bytes(base64.b64decode(graph))
    model_id = service.import_package(directory)["model_id"]
    wav = tmp_path / "votes.wav"
    sf.write(wav, np.zeros(32), 8000)
    report = evaluate(service, model_id, [sample(wav, "NG")], Event(), lambda row: None)
    assert report["metrics"]["accuracy"] == 1
    assert report["results"][0]["prediction"]["score"] == 14


@pytest.mark.parametrize("change", [
    lambda m: m["audio_config"].update(channel_policy="typo"),
    lambda m: m["audio_config"].update(sample_rate_policy="typo"),
    lambda m: m["model_init_config"].update(n_models=0),
    lambda m: m["model_init_config"].update(n_models=2**24+1),
])
def test_new_policy_validation(source, tmp_path, change):
    directory = tmp_path / "invalid"
    modules, model = make_yaml_package(directory, source, model_name="EnsembleSVC")
    model["model_init_config"] = {"n_models": 100}
    model["model_predict_config"].update(score_kind="vote_count")
    change(model)
    (directory / "config.yml").write_text(yaml.safe_dump(modules), encoding="utf-8")
    with pytest.raises(AiModelError):
        load_package(directory)


def test_wrong_preprocessed_shape_is_rejected_on_import(service, source, tmp_path):
    directory = tmp_path / "wrong-shape"
    make_yaml_package(directory, source, preprocess={
        "preprocess_method": "data_padding", "preprocess_param": {"maxlen": 8}})
    with pytest.raises(AiModelError, match="与模型输入"):
        service.import_package(directory)
    assert not service.catalog.list_records()


@pytest.mark.parametrize("damage", ["model", "config", "directory", "corrupt_model", "corrupt_config"])
@pytest.mark.parametrize("package_format", ["json", "yaml"])
def test_damaged_model_requires_explicit_removal_and_reimport(service, source, damage, package_format):
    import shutil
    if package_format == "yaml":
        directory = source.parent / "repair-yaml"
        make_yaml_package(directory, source)
        source = directory
    config_name = "config.yml" if package_format == "yaml" else "manifest.json"
    original = OnnxInference(source)
    try:
        expected = original.predict(np.zeros(16), 8000)
    finally:
        original.close()
    model_id = service.import_package(source)["model_id"]
    if damage == "model":
        service.rename_model(model_id, "renamed before file loss")
    service.update_note(model_id, "keep this note")
    record = service.get_record(model_id)
    report_path = service.model_root / "output/ai_evaluations/old/report.json"
    report_path.parent.mkdir(parents=True)
    write_json(report_path, {"model_id": model_id, "started_at": "2026", "status": "completed"})
    target = service.managed_root / model_id
    if damage == "directory":
        shutil.rmtree(target)
    elif damage.startswith("corrupt_"):
        filename = {"corrupt_model": "model.onnx", "corrupt_config": config_name}[damage]
        (target / filename).write_bytes(b"broken")
    else:
        filename = {"model": "model.onnx", "config": config_name}[damage]
        (target / filename).unlink()
    with pytest.raises(AiModelError, match="删除|版本"):
        service.import_package(source)
    unchanged = service.get_record(model_id)
    assert unchanged.model_description == "keep this note"
    assert unchanged.update_date == record.update_date
    assert [r.model_id for r in service.catalog.list_records()] == [model_id]
    # No historical fingerprint remains to authorize replacing the old model's files.
    service.delete_model(model_id)
    replacement = service.import_package(source)
    assert not replacement["duplicate"] and replacement["model_id"] != model_id
    package = service.package_for(replacement["model_id"])
    runtime = OnnxInference(package.directory, package.digest)
    try:
        actual = runtime.predict(np.zeros(16), 8000)
        assert (actual["label"], actual["score"], actual["threshold"]) == (
            expected["label"], expected["score"], expected["threshold"])
    finally:
        runtime.close()
    assert source.joinpath("model.onnx").is_file()
    assert report_path.is_file()


@pytest.mark.parametrize("failure", ["copy", "probe", "cancel", "rename"])
def test_import_failure_keeps_existing_registration_and_can_retry(service, source, monkeypatch, failure):
    import shutil
    from pathlib import Path
    model_id = service.import_package(source)["model_id"]
    target = service.managed_root / model_id
    original_digest = service.package_for(model_id).digest
    other = make_package(source.parent / "other", package_id="other", name="other")
    original_rename = Path.rename
    cancel = Event()
    def fail(*args, **kwargs):
        raise OSError("injected failure")
    def rename(path, destination):
        if path.name.endswith(".pending"):
            raise OSError("injected failure")
        return original_rename(path, destination)
    with monkeypatch.context() as patch:
        if failure == "copy":
            patch.setattr(shutil, "copy2", fail)
        elif failure == "probe":
            patch.setattr(OnnxInference, "probe", fail)
        elif failure == "rename":
            patch.setattr(Path, "rename", rename)
        else:
            cancel.set()
        with pytest.raises((OSError, AiCancelled)):
            service.import_package(other, cancel)
    assert service.package_for(model_id).digest == original_digest
    assert [r.model_id for r in service.catalog.list_records()] == [model_id]
    assert {p.name for p in service.managed_root.iterdir()} == {model_id}
    assert not service.import_package(other)["duplicate"]
    assert service.package_for(model_id).digest == original_digest


@pytest.mark.parametrize("stage", ["prepared", "backed_up", "installed"])
def test_legacy_repair_journal_recovery_after_interruption(service, source, stage):
    import shutil
    model_id = service.import_package(source)["model_id"]
    target = service.managed_root / model_id
    pending = service.managed_root / f".{model_id}.pending"
    backup = service.managed_root / f".{model_id}.deleted"
    shutil.copytree(target, pending)
    (target / "model.onnx").unlink()
    write_json(service.managed_root / f"{model_id}.operation.json", {"kind": "repair", "model_id": model_id})
    if stage in ("backed_up", "installed"):
        target.rename(backup)
    if stage == "installed":
        pending.rename(target)
    restarted = AiModelService(service.database_path, service.model_root)
    restarted.recover()
    restarted.recover()
    assert {p.name for p in service.managed_root.iterdir()} == {model_id}
    assert (target / "model.onnx").exists() == (stage == "installed")
    if stage != "installed":
        with pytest.raises(AiModelError, match="删除"):
            restarted.import_package(source)
    else:
        assert restarted.package_for(model_id).digest == load_package(source).digest
