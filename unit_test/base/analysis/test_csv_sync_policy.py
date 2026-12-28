"""The workbench skips only synchronous disk flushes, not CSV publication."""

from pathlib import Path
from unittest.mock import Mock

import pytest

from base import csv_writer
from base.analysis import storage
from base.analysis.contracts import AnalysisInstance
from base.analysis.executor import execute_task
from unit_test.base.analysis.test_executor import task
from unit_test.base.analysis.test_loudness import loud_task


@pytest.mark.parametrize("fixture_name", ["task", "loud_task"])
def test_workbench_files_match_synced_export_without_fsync(request, fixture_name, monkeypatch):
    analysis = request.getfixturevalue(fixture_name)
    sync = Mock(wraps=csv_writer.os.fsync)
    monkeypatch.setattr(csv_writer.os, "fsync", sync)
    with monkeypatch.context() as patch:
        patch.setattr(storage, "write_csv_atomic", csv_writer.write_csv_atomic)
        baseline = execute_task(analysis)
    paths = {Path(a["path"]) for item in baseline["instance_results"] for a in item["artifacts"]}
    assert len(paths) == (2 if fixture_name == "task" else 5)
    assert sync.call_count == len(paths)
    expected = {path: path.read_bytes() for path in paths}
    for path in paths:
        path.unlink()

    sync.reset_mock()
    assert execute_task(analysis) == baseline
    sync.assert_not_called()
    assert {path: path.read_bytes() for path in paths} == expected


def test_ai_summary_skips_fsync_without_changing_other_exports(task, monkeypatch):
    sync = Mock(side_effect=OSError("sync failure"))
    monkeypatch.setattr(csv_writer.os, "fsync", sync)
    instance = AnalysisInstance("AI", "AI", 0, {"analyse_model_name": "test"})
    result = {"metrics": {}, "judgement": None, "error": {"message": "missing model"}}
    artifact, = storage.save_instance_artifacts(task, instance, result)
    assert artifact["status"] == "saved"
    sync.assert_not_called()
    path = Path(artifact["path"])
    before = path.read_bytes()
    assert b"missing model" in before

    with pytest.raises(OSError, match="sync failure"):
        csv_writer.write_csv_atomic(path, ["value"], [[1]])
    sync.assert_called_once()
    assert path.read_bytes() == before
    assert not list(path.parent.glob("*.tmp"))
