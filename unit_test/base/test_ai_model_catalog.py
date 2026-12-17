import json
import sqlite3

import pytest

from base.ai.model_catalog import AiModelCatalog, ModelCatalogError


def test_missing_database_returns_empty_without_creating_it(tmp_path):
    path = tmp_path / "missing.db"
    assert AiModelCatalog(path, tmp_path).list_models() == ()
    assert AiModelCatalog(path, tmp_path).list_records() == ()
    assert not path.exists()


def test_registry_is_read_only_and_filters_legacy_or_missing_models(tmp_path):
    path = tmp_path / "models.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE training_model_table (model_name TEXT, model_path TEXT)")
        db.executemany("INSERT INTO training_model_table VALUES (?, ?)", [
            ("legacy", "old.keras"), ("missing", "absent.onnx"), ("ready", "model.onnx"),
        ])
    # File existence is catalog eligibility, not a claim that ONNX can load it.
    (tmp_path / "model.onnx").write_bytes(b"catalog-fixture")
    original = path.read_bytes()
    choices = AiModelCatalog(path, tmp_path).list_models()
    assert [choice.available for choice in choices] == [False, False, True]
    assert [choice.reason for choice in choices[:2]] == ["不是 ONNX 模型", "模型文件不存在"]
    assert path.read_bytes() == original


def test_invalid_database_reports_error(tmp_path):
    path = tmp_path / "models.db"
    path.write_bytes(b"broken")
    with pytest.raises(ModelCatalogError, match="模型目录读取失败"):
        AiModelCatalog(path, tmp_path).list_models()
    with pytest.raises(ModelCatalogError, match="模型目录读取失败"):
        AiModelCatalog(path, tmp_path).list_records()


def test_management_reads_all_metadata_without_filtering_legacy_or_writing(tmp_path):
    path = tmp_path / "models.db"
    with sqlite3.connect(path) as db:
        db.execute("""CREATE TABLE training_model_table (
            model_id TEXT, model_name TEXT, model_path TEXT, config_path TEXT,
            input_dim TEXT, output_dim INTEGER, accuracy REAL, update_date TEXT,
            model_description TEXT)""")
        db.executemany("INSERT INTO training_model_table VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", [
            ("a", "legacy", "old.keras", "old.yml", "132300 x 1", 1, None, "2026-01-01", None),
            ("b", "registered", str(tmp_path / "model.onnx"), "model.yml",
             "144000 x 1", 1, 0.0, "2026-01-02", "stored description"),
        ])
    (tmp_path / "model.onnx").write_bytes(b"not-a-real-model")
    (tmp_path / "old.yml").write_text("not parsed", encoding="utf-8")
    before = path.read_bytes()

    legacy, registered = AiModelCatalog(path, tmp_path).list_records()

    assert legacy.model_id == "a"
    assert legacy.model_name == "legacy"
    assert legacy.input_dim == "132300 x 1"
    assert legacy.accuracy is None
    assert legacy.model_description is None
    assert not legacy.model_file_exists and legacy.config_file_exists
    assert registered.model_file_exists and not registered.config_file_exists
    assert registered.output_dim == 1
    assert registered.accuracy == 0.0
    assert registered.update_date == "2026-01-02"
    assert registered.model_description == "stored description"
    assert path.read_bytes() == before


def test_missing_registry_table_is_an_error_not_empty_success(tmp_path):
    path = tmp_path / "empty.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE unrelated (id INTEGER)")
    with pytest.raises(ModelCatalogError, match="模型目录读取失败"):
        AiModelCatalog(path, tmp_path).list_records()


@pytest.mark.parametrize("rate,samples,unit,expected", [
    (48000, 96000, "wav", "48000 Hz · 2 s · 单通道"),
    (8000, 16, "Pa", "8000 Hz · 0.002 s · 单通道（Pa）"),
    (0, 96000, "wav", ""),
    (48000, -1, "wav", ""),
    ("48000", 96000, "wav", ""),
])
def test_catalog_audio_summary_uses_duration_and_handles_invalid_metadata(
    tmp_path, monkeypatch, rate, samples, unit, expected
):
    catalog = AiModelCatalog(tmp_path / "unused.db", tmp_path)
    monkeypatch.setattr(catalog, "_read_rows", lambda query: [
        ("id", "model", "model.onnx", "manifest.json", "[1, 96000]", 1, None, "2026-11-17", "")
    ])
    (tmp_path / "model.onnx").write_bytes(b"catalog-fixture")
    (tmp_path / "manifest.json").write_text(json.dumps({
        "version": "1", "audio": {"sample_rate": rate, "num_samples": samples, "unit": unit}
    }), encoding="utf-8")
    record, = catalog.list_records()
    assert record.input_summary == expected
    expected_status = "已导入，执行前校验" if expected else "配置缺失或待校验"
    assert record.technical_status == expected_status
    if expected:
        path = tmp_path / "manifest.json"
        model = json.loads(path.read_text(encoding="utf-8"))
        model["audio"]["channel_policy"] = "mixdown"
        path.write_text(json.dumps(model), encoding="utf-8")
        mixed, = catalog.list_records()
        assert "工作台单通道" in mixed.input_summary and "评估默认混音，可选单通道" in mixed.input_summary
