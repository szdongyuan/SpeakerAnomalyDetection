"""Product configuration service acceptance tests for stations/conditions."""
import copy
import json
import os
from pathlib import Path
from uuid import UUID

import pytest
from base.load_config import LoadUiConfig
from base.product_test.config_model import resize_stations, hardware_channels
from base.product_test.config_validation import validate_structure
from base.product_test_config_refresh import build_product_test_refresh_snapshot, ProductTestConfigurationError
from base.config_deletion import ConfigDeletionService, ConfigDeletionError
from base.sequence_queue_references import SequenceQueueReferenceScanner, QueueReferenceDraft
from base.product_test.queue_context import validate_queue_save
from consts import error_code
from unit_test.product_config_fixtures import make_manager, make_project


@pytest.fixture
def registered_products(tmp_path):
    manager = make_manager(tmp_path)
    assert manager.save_project(None, make_project(tmp_path)) == (True, "电机A.json")
    assert manager.save_project(None, make_project(tmp_path, project_name="电机B")) == (True, "电机B.json")
    return manager


def test_set_active_product_rereads_latest_registry_and_preserves_unknown_fields(registered_products):
    manager = registered_products
    earlier = manager.load_registry()
    latest = copy.deepcopy(earlier)
    latest["custom"] = {"nested": [1, {"value": "latest"}]}
    latest["configs"][0]["custom"] = ["keep"]
    latest["configs"].append({"file": "future.json", "project_name": "后续产品", "unknown": True})
    assert manager.save_registry(latest)
    before_products = {path: path.read_bytes() for path in Path(manager.program_dir).glob("电机*.json")}

    assert manager.set_active_product("电机B.json") == (True, "电机B.json")

    expected = copy.deepcopy(latest)
    expected["active_file"] = "电机B.json"
    assert manager.load_registry() == expected
    assert earlier["active_file"] == "电机A.json"
    assert before_products == {path: path.read_bytes() for path in before_products}


def test_set_active_product_rejects_target_removed_before_commit(registered_products, monkeypatch):
    manager = registered_products
    assert any(item["file"] == "电机B.json" for item in manager.load_registry()["configs"])
    latest = manager.load_registry()
    latest["configs"] = [item for item in latest["configs"] if item["file"] != "电机B.json"]
    assert manager.save_registry(latest)
    before = {path: path.read_bytes() for path in Path(manager.program_dir).iterdir()}
    monkeypatch.setattr(manager, "save_registry", lambda _: pytest.fail("must reject before saving"))

    assert manager.set_active_product("电机B.json") == (False, "目标产品配置已不在配置列表中")
    assert before == {path: path.read_bytes() for path in before}


@pytest.mark.parametrize("file_name", ["unknown.json", "../电机B.json", r"C:\电机B.json", None])
def test_set_active_product_rejects_unknown_or_unsafe_target(registered_products, file_name):
    manager = registered_products
    before = {path: path.read_bytes() for path in Path(manager.program_dir).iterdir()}

    assert manager.set_active_product(file_name) == (False, "目标产品配置已不在配置列表中")
    assert before == {path: path.read_bytes() for path in before}


@pytest.mark.parametrize("failure", ["false", "save io", "load io", "load value"])
def test_set_active_product_failure_preserves_registry_and_product_bytes(
    registered_products, monkeypatch, failure,
):
    manager = registered_products
    before = {path: path.read_bytes() for path in Path(manager.program_dir).iterdir()}

    def fail(_=None):
        if failure == "false":
            return False
        if failure == "load value":
            raise ValueError("invalid registry")
        raise PermissionError("registry access denied")

    monkeypatch.setattr(manager, "load_registry" if failure.startswith("load") else "save_registry", fail)

    saved, message = manager.set_active_product("电机B.json")

    assert not saved
    assert message == {
        "false": "当前配置记录保存失败，请检查配置目录权限",
        "save io": "registry access denied", "load io": "registry access denied",
        "load value": "invalid registry",
    }[failure]
    assert before == {path: path.read_bytes() for path in before}


def test_set_active_product_unexpected_error_propagates(registered_products, monkeypatch):
    manager = registered_products
    before = Path(manager.registry_path).read_bytes()

    def fail(_):
        raise RuntimeError("unexpected registry failure")

    monkeypatch.setattr(manager, "save_registry", fail)

    with pytest.raises(RuntimeError, match="unexpected registry failure"):
        manager.set_active_product("电机B.json")
    assert Path(manager.registry_path).read_bytes() == before


def test_saved_station_configuration_loads_in_current_workbench(tmp_path):
    from base.motor_workbench_config import MotorWorkbenchConfigRepository

    manager = make_manager(tmp_path)
    project = make_project(tmp_path, condition_count=2)
    saved, filename = manager.save_project(None, project)
    assert saved, filename
    layout = tmp_path / "plots.json"
    cell = {"title": "声压级", "analysis_item": "声压级", "analysis_type": "SPL"}
    layout.write_text(json.dumps({"rows": 1, "columns": 2, "cells": [[cell, cell]]}), encoding="utf-8")
    repository = MotorWorkbenchConfigRepository(manager.registry_path, manager.queue_registry_path, layout)
    snapshot = repository.load_active()
    assert snapshot.recording.context.project_id == project["project_id"]
    assert Path(repository.source_identity).name == filename
    assert [s.station_id for s in snapshot.recording.context.stations] == [s["station_id"] for s in project["stations"]]
    assert [c.condition_id for c in snapshot.recording.context.conditions] == [c["condition_id"] for c in project["conditions"]]
    assert snapshot.recording.context.stations[1].channels[0].hardware_channel.physical_channel_index == 4
    assert snapshot.analysis.test_queues[snapshot.recording.context.conditions[0].test_queue].analysis_config["声压级"]["analysis_channels"] == (0,)


def test_roundtrip_rename_updates_filename_keeps_identity_and_order(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path, condition_count=2)
    ok, filename = manager.save_project(None, project)
    assert ok, filename
    assert filename == "电机A.json"
    assert manager.load_project(filename) == (error_code.OK, project)
    project["project_name"] = "改名"
    project["stations"][0]["channels"][0]["channel_name"] = "麦克风"
    assert manager.save_project(filename, project) == (True, "改名.json")
    assert not Path(manager.program_dir, filename).exists()
    assert manager.load_project("改名.json")[1] == project
    assert manager.load_registry()["active_file"] == "改名.json"
    assert manager.load_registry()["configs"][0]["project_name"] == "改名"
    assert not (tmp_path / "results").exists()


def test_save_as_remaps_ids_and_keeps_original_active(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    ok, original = manager.save_project(None, project)
    assert ok
    snapshot = copy.deepcopy(project)
    ok, filename = manager.save_as(project, "副本")
    assert ok, filename
    copied = manager.load_project(filename)[1]
    assert copied["project_id"] != project["project_id"]
    assert copied["conditions"][0]["applicable_station_ids"] == [s["station_id"] for s in copied["stations"]]
    assert copied["stations"][0]["channels"][0]["channel_id"] != project["stations"][0]["channels"][0]["channel_id"]
    assert project == snapshot
    assert manager.load_registry()["active_file"] == original


def test_new_defaults_are_independent_and_saved_products_still_require_names(tmp_path):
    manager = make_manager(tmp_path)
    project = make_project(tmp_path, project_name="", condition_count=2)
    project["conditions"][1]["applicable_station_ids"] = [project["stations"][1]["station_id"]]
    snapshot = copy.deepcopy(project)
    assert manager.save_new_project_defaults(project)[0]
    assert project == snapshot
    defaults = json.loads(Path(manager.defaults_path).read_text(encoding="utf-8"))
    assert all("segmented_analysis" not in c for c in defaults["conditions"])
    assert manager.load_registry()["configs"] == []
    first, message = manager.new_project_from_defaults()
    assert message == "" and first["project_name"] == ""
    assert not manager.save_project(None, first)[0]
    assert all("segmented_analysis" not in c for c in first["conditions"])
    second, _ = manager.new_project_from_defaults()
    assert first["project_id"] != second["project_id"]
    for draft, name in ((first, "甲"), (second, "乙")):
        assert draft["conditions"][1]["applicable_station_ids"] == [draft["stations"][1]["station_id"]]
        draft["project_name"] = name
        assert manager.save_project(None, draft)[0]
    assert first["stations"][1]["station_id"] != second["stations"][1]["station_id"]
    assert first["stations"][1]["channels"][0]["channel_id"] != second["stations"][1]["channels"][0]["channel_id"]
    assert first["conditions"][1]["condition_id"] != second["conditions"][1]["condition_id"]


def test_invalid_defaults_preserve_previous_snapshot_and_stale_queues_remain_editable(tmp_path):
    manager = make_manager(tmp_path)
    project = make_project(tmp_path)
    assert manager.save_new_project_defaults(project)[0]
    path = Path(manager.defaults_path)
    previous = path.read_bytes()
    project["conditions"][0]["test_queue"] = "已删除"
    assert not manager.save_new_project_defaults(project)[0]
    assert path.read_bytes() == previous
    Path(manager.queue_registry_path).write_text("{}", encoding="utf-8")
    draft, message = manager.new_project_from_defaults()
    assert message == "" and draft["conditions"][0]["test_queue"] == "测试队列A"
    draft["project_name"] = "新产品"
    assert "测试队列不存在" in manager.save_project(None, draft)[1]


@pytest.mark.parametrize("content", [None, "{", "{}"])
def test_new_project_missing_or_corrupt_defaults(tmp_path, content):
    manager = make_manager(tmp_path)
    if content is not None:
        Path(manager.defaults_path).write_text(content, encoding="utf-8")
    draft, message = manager.new_project_from_defaults()
    assert bool(message) == (content is not None)
    assert draft["project_name"] == "" and len(draft["stations"]) == 1


@pytest.mark.parametrize("mutation", [
    lambda p: p.update(project_id="invalid"),
    lambda p: p["stations"][1].update(station_id=p["stations"][0]["station_id"]),
    lambda p: p["conditions"][0].update(applicable_station_ids=["missing"]),
    lambda p: p["conditions"][0].update(applicable_station_ids=[]),
    lambda p: p["stations"][0]["channels"][0]["hardware_channel"].update(physical_channel_index=True),
    lambda p: p["stations"][0]["channels"][0].update(signal_type=[]),
    lambda p: p.update(export_raw_audio_csv=False),
    lambda p: p["conditions"][0].update(input_voltage="12"),
    lambda p: p.update(stations=[]),
])
def test_invalid_structure_never_writes(tmp_path, mutation):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    mutation(project)
    ok, error = manager.save_project(None, project)
    assert not ok and error
    assert not (tmp_path / "products").exists()


def test_trigger_is_protocol_neutral(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    project["conditions"][0]["trigger_state"] = "PLC.motorReady"
    assert manager.save_project(None, project)[0]


def test_product_condition_rejects_retired_segmentation_field(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    project["conditions"][0]["segmented_analysis"] = {
        "mode": "output_load", "load_values": [0, 1], "load_unit": "A", "analysis_seconds": 1,
    }
    assert any("segmented_analysis" in error
               for error in manager.validate_project(project)["save_errors"])


def test_resize_removes_references_not_conditions(tmp_path):
    project = make_project(tmp_path, condition_count=2)
    ids = [c["condition_id"] for c in project["conditions"]]
    resize_stations(project, 1)
    assert [c["condition_id"] for c in project["conditions"]] == ids
    assert all(c["applicable_station_ids"] == [project["stations"][0]["station_id"]] for c in project["conditions"])


def test_queue_channel_missing_and_type_mismatch(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    project["stations"][1]["channels"][0]["signal_type"] = "acceleration"
    assert any("需要声学" in e for e in manager.validate_project(project)["save_errors"])
    catalog = manager.load_queue_catalog()
    catalog["测试队列A"]["data"][0]["seq1"]["analysis_list"]["声压级"]["analysis_channels"] = [2]
    assert any("不存在" in e for e in manager.validate_project(make_project(tmp_path), queue_catalog=catalog)["save_errors"])


def test_original_queue_can_be_used_without_conversion(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    catalog = manager.load_queue_catalog()
    assert "analysis_channel_basis" not in catalog["测试队列A"]["data"][0]["seq1"]
    assert not manager.validate_project(project, queue_catalog=catalog)["save_errors"]


@pytest.mark.parametrize("analysis_list", [{"display_sequence": [], "auto_analysis": True}, {}])
def test_recording_only_queue_is_available_and_product_can_be_saved(tmp_path, analysis_list):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    info = manager.load_queue_catalog()["测试队列A"]
    info["data"][0]["seq1"]["analysis_list"] = analysis_list
    assert LoadUiConfig.save_data_to_json(info["data"], info["path"])
    current = manager.load_queue_catalog()["测试队列A"]
    assert current["available"] and not current["can_auto_judge"]
    assert current["analysis_items"] == []
    assert manager.save_project(None, project)[0]


@pytest.mark.parametrize("fault", ["duration", "sample_rate", "missing_analysis", "malformed_order"])
def test_recording_only_support_does_not_accept_invalid_queue(tmp_path, fault):
    manager = make_manager(tmp_path)
    info = manager.load_queue_catalog()["测试队列A"]
    sequence = info["data"][0]["seq1"]
    sequence["analysis_list"] = {"display_sequence": []}
    if fault in {"duration", "sample_rate"}:
        sequence["acq"]["detail"]["total_time" if fault == "duration" else "sample_rate"] = 0
    else:
        sequence["analysis_list"]["display_sequence"] = ["missing"] if fault == "missing_analysis" else "bad"
    assert LoadUiConfig.save_data_to_json(info["data"], info["path"])
    assert not manager.load_queue_catalog()["测试队列A"]["available"]


@pytest.mark.parametrize("rename", [True, False])
def test_registry_failure_restores_original(tmp_path, monkeypatch, rename):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    ok, filename = manager.save_project(None, project)
    assert ok
    before = (tmp_path / "products" / filename).read_bytes()
    if rename:
        project["project_name"] = "修改"
    project["stations"][0]["station_name"] = "已修改工位"
    monkeypatch.setattr(manager, "save_registry", lambda _: False)
    assert not manager.save_project(filename, project)[0]
    assert (tmp_path / "products" / filename).read_bytes() == before
    assert not (tmp_path / "products" / "修改.json").exists()
    assert manager.load_registry()["active_file"] == filename


@pytest.mark.parametrize("name", ["a/b", "a\\b", "a:b", 'a"b', "a?b", "a*b", "a|b", "a<b>",
                                   "a\nb", "CON", "nul", "COM1", "LPT9", "CON.txt", "项目.",
                                   "program_registry", "PROGRAM_REGISTRY", "名" * 251])
def test_invalid_file_names_are_rejected_before_writing(tmp_path, name):
    manager, project = make_manager(tmp_path), make_project(tmp_path, project_name=name)
    assert not manager.validate_project(project)["can_save"]
    assert not manager.save_project(None, project)[0]
    assert not Path(manager.program_dir).exists()


@pytest.mark.parametrize("registered", [True, False])
def test_case_insensitive_name_collision_does_not_overwrite(tmp_path, registered):
    manager = make_manager(tmp_path)
    original = make_project(tmp_path, project_name="Motor")
    assert manager.save_project(None, original)[0]
    before = Path(manager.program_dir, "Motor.json").read_bytes()
    if not registered:
        manager.save_registry({"active_file": None, "configs": []})
    registry_before = Path(manager.registry_path).read_bytes()
    candidate = make_project(tmp_path, project_name="motor")
    assert not manager.save_project(None, candidate)[0]
    assert Path(manager.program_dir, "Motor.json").read_bytes() == before
    assert Path(manager.registry_path).read_bytes() == registry_before


def test_rename_collision_preserves_both_projects(tmp_path):
    manager = make_manager(tmp_path)
    project_a = make_project(tmp_path, project_name="A")
    project_b = make_project(tmp_path, project_name="B")
    assert manager.save_project(None, project_a)[0]
    assert manager.save_project(None, project_b)[0]
    before = {p.name: p.read_bytes() for p in Path(manager.program_dir).iterdir()}
    project_b["project_name"] = "A"
    assert not manager.save_project("B.json", project_b)[0]
    assert {p.name: p.read_bytes() for p in Path(manager.program_dir).iterdir()} == before


def test_uuid_filename_remains_readable_and_migrates_on_save(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    legacy_file = project["project_id"] + ".json"
    LoadUiConfig.save_data_to_json(project, str(Path(manager.program_dir, legacy_file)))
    manager.save_registry({"active_file": legacy_file, "configs": [{
        "project_id": project["project_id"], "project_name": project["project_name"], "file": legacy_file,
    }]})
    assert manager.load_project(legacy_file) == (error_code.OK, project)
    assert manager.save_project(legacy_file, project, update_active=False) == (True, "电机A.json")
    assert not Path(manager.program_dir, legacy_file).exists()
    assert manager.load_project("电机A.json") == (error_code.OK, project)
    assert manager.load_registry()["active_file"] == "电机A.json"


@pytest.mark.parametrize("registry_fails", [False, True])
def test_case_only_rename_and_rollback(tmp_path, monkeypatch, registry_fails):
    manager, project = make_manager(tmp_path), make_project(tmp_path, project_name="Motor")
    assert manager.save_project(None, project)[0]
    before = {p.name: p.read_bytes() for p in Path(manager.program_dir).iterdir()}
    project["project_name"] = "motor"
    if registry_fails:
        monkeypatch.setattr(manager, "save_registry", lambda _: False)
    result = manager.save_project("Motor.json", project)
    if registry_fails:
        assert not result[0]
        assert {p.name: p.read_bytes() for p in Path(manager.program_dir).iterdir()} == before
    else:
        assert result == (True, "motor.json")
        assert "motor.json" in os.listdir(manager.program_dir)
        assert "Motor.json" not in os.listdir(manager.program_dir)
        assert manager.load_registry()["active_file"] == "motor.json"


def test_old_file_cleanup_failure_rolls_back_registry_and_new_file(tmp_path, monkeypatch):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    ok, filename = manager.save_project(None, project)
    assert ok
    before = {p.name: p.read_bytes() for p in Path(manager.program_dir).iterdir()}
    original_remove = os.remove

    def fail_old_removal(path):
        if Path(path).name == filename:
            raise PermissionError("file in use")
        return original_remove(path)

    monkeypatch.setattr(os, "remove", fail_old_removal)
    project["project_name"] = "新名称"
    assert not manager.save_project(filename, project)[0]
    assert {p.name: p.read_bytes() for p in Path(manager.program_dir).iterdir()} == before


def test_same_name_save_and_nonactive_rename_preserve_active_project(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    assert manager.save_project(None, project) == (True, "电机A.json")
    project["stations"][0]["station_name"] = "修改工位"
    assert manager.save_project("电机A.json", project) == (True, "电机A.json")
    assert manager.load_project("电机A.json")[1] == project
    second = make_project(tmp_path, project_name="B")
    assert manager.save_project(None, second)[0]
    second["project_name"] = "C"
    assert manager.save_project("B.json", second) == (True, "C.json")
    assert manager.load_registry()["active_file"] == "电机A.json"


@pytest.mark.parametrize("failure", ["return_false", "raise_error"])
def test_project_write_failure_keeps_original_and_registry(tmp_path, monkeypatch, failure):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    ok, filename = manager.save_project(None, project)
    assert ok
    before = {p.name: p.read_bytes() for p in Path(manager.program_dir).iterdir()}

    def fail_write(*args):
        if failure == "raise_error":
            raise OSError("write failed")
        return False

    monkeypatch.setattr(LoadUiConfig, "save_data_to_json", fail_write)
    project["project_name"] = "新名称"
    assert not manager.save_project(filename, project)[0]
    assert {p.name: p.read_bytes() for p in Path(manager.program_dir).iterdir()} == before


def test_unregistered_file_cannot_be_overwritten_with_another_identity(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    LoadUiConfig.save_data_to_json(project, str(Path(manager.program_dir, "旧文件.json")))
    original = Path(manager.program_dir, "旧文件.json").read_bytes()
    other = make_project(tmp_path, project_name="其他项目")
    assert not manager.save_project("旧文件.json", other)[0]
    assert Path(manager.program_dir, "旧文件.json").read_bytes() == original
    assert not Path(manager.registry_path).exists()


def test_save_as_requires_different_name(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    assert manager.save_project(None, project)[0]
    original = Path(manager.program_dir, "电机A.json").read_bytes()
    assert not manager.save_as(project, "电机A")[0]
    assert Path(manager.program_dir, "电机A.json").read_bytes() == original


def test_corrupt_registry_is_not_overwritten(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    path = tmp_path / "products" / "program_registry.json"
    path.parent.mkdir()
    path.write_text("broken")
    assert not manager.save_project(None, project)[0]
    assert path.read_text() == "broken"


def test_import_is_draft_and_duplicate_identity_requires_explicit_target(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    source = tmp_path / "import.json"
    source.write_text(json.dumps(project), encoding="utf-8")
    assert manager.import_project(str(source)) == (True, project)
    assert not (tmp_path / "products").exists()
    assert manager.save_project(None, project)[0]
    assert not manager.save_project(None, project)[0]


def test_legacy_format_rejected_without_modification(tmp_path):
    manager = make_manager(tmp_path)
    source = tmp_path / "legacy.json"
    source.write_text('{"test_groups": []}', encoding="utf-8")
    before = source.read_bytes()
    assert not manager.import_project(str(source))[0]
    assert source.read_bytes() == before


def test_runtime_rejects_new_configuration(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    ok, filename = manager.save_project(None, project)
    assert ok
    assert manager.validate_project(project)["can_save"]
    assert not manager.validate_project(project)["is_usable"]
    with pytest.raises(ProductTestConfigurationError, match="尚未接通"):
        build_product_test_refresh_snapshot(manager, filename)
    assert not build_product_test_refresh_snapshot(manager, None).conditions


def test_saved_and_draft_queue_references_protect_deletion(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    assert manager.save_project(None, project)[0]
    service = ConfigDeletionService(manager)
    target = service.list_targets("queue")[0]
    with pytest.raises(ConfigDeletionError, match="正在使用"):
        service.check(target)
    scanner = service.scanner
    draft = QueueReferenceDraft(project)
    result = scanner.find_references(target.path, drafts=(draft,))
    assert len(result.references) == 2 and not result.issues


def test_queue_candidate_validates_all_referenced_stations(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    assert manager.save_project(None, project)[0]
    info = manager.load_queue_catalog()["测试队列A"]
    payload = copy.deepcopy(info["data"])
    payload[0]["seq1"]["analysis_list"]["声压级"]["analysis_channels"] = [1]
    assert any("需要声学" in e for e in validate_queue_save(payload, info["path"], manager))


def test_queue_save_checks_saved_mapping_even_when_editor_draft_changes_it(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    ok, filename = manager.save_project(None, project)
    assert ok
    draft = copy.deepcopy(project)
    for station in draft["stations"]:
        station["channels"][1]["signal_type"] = "sound_pressure"
    info = manager.load_queue_catalog()["测试队列A"]
    payload = copy.deepcopy(info["data"])
    payload[0]["seq1"]["analysis_list"]["声压级"]["analysis_channels"] = [1]
    references = (QueueReferenceDraft(draft, product_path=tmp_path / "products" / filename),)
    assert any("需要声学" in e for e in validate_queue_save(payload, info["path"], manager, references))


def test_product_delete_keeps_results(tmp_path):
    manager, project = make_manager(tmp_path), make_project(tmp_path)
    ok, filename = manager.save_project(None, project)
    assert ok
    results = tmp_path / "results"
    results.mkdir()
    (results / "keep.wav").write_bytes(b"test")
    assert manager.delete_project(filename)[0]
    assert (results / "keep.wav").exists()
    assert not manager.load_registry()["configs"]


def test_hardware_snapshot_preserves_physical_indices():
    channels = hardware_channels({"backend": "vkinging", "machine_id": "TEST", "name": "设备A", "physical_channels": [0, 4]})
    assert [c["physical_channel_index"] for c in channels] == [0, 4]
    assert channels[0]["device_ref"] == "vkinging:TEST"
    assert channels[0]["label"] == "设备A / 输入通道 1"
    assert channels[1]["label"] == "设备A / 输入通道 5"


@pytest.mark.parametrize("name", [None, "", "  ", "3084191f3e2608c54efd079cb10b4c0f", "VK 3084191f3e2608c54efd079cb10b4c0f"])
def test_hardware_labels_do_not_expose_internal_device_identity(name):
    identity = "3084191f3e2608c54efd079cb10b4c0f"
    device = {"backend": "vkinging", "machine_id": identity, "physical_channels": [0, 4]}
    if name is not None:
        device["name"] = name
    channels = hardware_channels(device)
    assert [entry["label"] for entry in channels] == ["设备名称未提供 / 输入通道 1", "设备名称未提供 / 输入通道 5"]
    assert all("device_name" not in entry for entry in channels)
    assert channels[0]["device_ref"] == f"vkinging:{identity}"


def test_known_hardware_range_and_offline_warning(tmp_path):
    manager = make_manager(tmp_path, input_device_provider=lambda: {"backend": "vkinging", "machine_id": "TEST", "physical_channels": [0]})
    project = make_project(tmp_path)
    assert any("超出" in e for e in manager.validate_project(project)["save_errors"])
    manager.input_device_provider = None
    validation = manager.validate_project(project)
    assert validation["can_save"] and validation["use_warnings"]


@pytest.mark.parametrize("backend", ["vkinging", "sounddevice"])
def test_save_captures_names_for_all_matched_channels_and_preserves_offline_names(tmp_path, backend):
    device = {"backend": backend, "machine_id": "TEST", "name": "设备 A", "hostapi": 0, "hostapi_name": "MME", "physical_channels": [0, 1, 4, 5]}
    manager = make_manager(tmp_path, input_device_provider=lambda: device)
    project = make_project(tmp_path)
    reference = hardware_channels(device)[0]["device_ref"]
    for station in project["stations"]:
        for channel in station["channels"]:
            channel["hardware_channel"]["device_ref"] = reference
    original = copy.deepcopy(project)
    ok, filename = manager.save_project(None, project)
    assert ok
    assert project == original
    code, saved = manager.load_project(filename)
    assert code == error_code.OK
    for station in saved["stations"]:
        for channel in station["channels"]:
            assert channel["hardware_channel"]["device_name"] == "设备 A"
            assert channel["hardware_channel"]["device_ref"] == reference
    # A new selection must not rename bindings belonging to the original device.
    device.update(machine_id="OTHER", name="设备 B")
    assert manager.save_project(filename, saved)[0]
    assert manager.load_project(filename)[1] == saved


def test_saved_name_refreshes_only_when_binding_matches_and_normalizes_whitespace(tmp_path):
    device = {"backend": "vkinging", "machine_id": "TEST", "name": "新设备名", "physical_channels": [0, 1, 4, 5]}
    manager = make_manager(tmp_path, input_device_provider=lambda: device)
    project = make_project(tmp_path)
    project["stations"][0]["channels"][0]["hardware_channel"]["device_name"] = "旧设备名"
    ok, filename = manager.save_project(None, project)
    assert ok
    saved = manager.load_project(filename)[1]
    assert saved["stations"][0]["channels"][0]["hardware_channel"]["device_name"] == "新设备名"
    manager.input_device_provider = None
    saved["stations"][0]["channels"][0]["hardware_channel"]["device_name"] = "  离线设备名  "
    assert manager.save_project(filename, saved)[0]
    assert manager.load_project(filename)[1]["stations"][0]["channels"][0]["hardware_channel"]["device_name"] == "离线设备名"


@pytest.mark.parametrize("name", [None, "", "  ", 42, [], {}])
def test_optional_device_name_rejects_invalid_values(tmp_path, name):
    manager = make_manager(tmp_path)
    project = make_project(tmp_path)
    project["stations"][0]["channels"][0]["hardware_channel"]["device_name"] = name
    ok, message = manager.save_project(None, project)
    assert not ok and "device_name" in message


def test_offline_device_name_survives_save_as_and_import(tmp_path):
    manager = make_manager(tmp_path)
    project = make_project(tmp_path)
    project["stations"][0]["channels"][0]["hardware_channel"]["device_name"] = "离线采集设备"
    ok, filename = manager.save_as(project, "设备名副本")
    assert ok
    ok, imported = manager.import_project(str(Path(manager.program_dir) / filename))
    assert ok
    assert imported["stations"][0]["channels"][0]["hardware_channel"]["device_name"] == "离线采集设备"


@pytest.mark.parametrize("available,name", [(False, "VK 设备"), (True, "TEST")])
def test_offline_or_unnamed_snapshot_cannot_overwrite_saved_name(tmp_path, available, name):
    manager = make_manager(tmp_path, input_device_provider=lambda: {
        "backend": "vkinging", "machine_id": "TEST", "name": name,
        "available": available, "physical_channels": [0, 1, 4, 5],
    })
    project = make_project(tmp_path)
    project["stations"][0]["channels"][0]["hardware_channel"]["device_name"] = "生产线采集卡 A"
    ok, filename = manager.save_project(None, project)
    assert ok
    assert manager.load_project(filename)[1]["stations"][0]["channels"][0]["hardware_channel"]["device_name"] == "生产线采集卡 A"
    if not available:
        assert manager.get_hardware_channels() == []
