"""Regression coverage for scalar polarity results on the production export path."""

import csv

import pytest
from openpyxl import load_workbook

import base.excel_result_exporter as exporter
from base.excel_result_exporter import build_excel_from_csv_spool, export_analysis_to_csv_spool
from consts.excel_export_consts import CSV_DECIMAL_PLACES_KEY


@pytest.fixture(autouse=True)
def close_export_locks():
    yield
    exporter._RUNTIME_LOCKER.close_all()


@pytest.mark.parametrize("lock_files", [False, True])
@pytest.mark.parametrize("places, correlation, delay", [
    (0, "1", "1"), (2, "0.99", "1.24"), (10, "0.9876543210", "1.2350000000"),
])
@pytest.mark.parametrize("selection", [
    {"save_items": ["POL1"]}, {"save_item_outputs": {"POL1": ["test_curve"]}},
])
def test_polarity_csv_spool_rebuild_preserves_all_scalar_fields(
    tmp_path, places, correlation, delay, selection, lock_files
):
    cfg = {"enabled": True, "lock_files": lock_files, "max_points": 2,
           CSV_DECIMAL_PLACES_KEY: places, **selection}
    target = tmp_path / "polarity.xlsx"
    spool = tmp_path / "spool"
    cases = [
        ("same", True, 0.987654321, 1.235, ""),
        ("inverted", False, -0.987654321, 1.235, ""),
        ("indeterminate", False, None, None, "low_signal"),
    ]
    for index, (status, passed, score, delay_ms, reason) in enumerate(cases):
        exported = export_analysis_to_csv_spool(
            cfg, sn=f"00{index}", date_text="2026/12/2 10:00:00",
            analysis_items_data={"POL1": {"type": "POL", "result": {
                "status": status, "passed": passed, "correlation": score,
                "delay_ms": delay_ms, "reason": reason}}},
            analysis_config={"display_sequence": ["POL1"], "POL1": {"type": "POL"}},
            analysis_result_dict={"POL1": (passed, reason)},
            file_path=str(target), spool_dir=str(spool),
        )
        assert exported.ok, exported.message

    assert {path.name for path in spool.iterdir()} == {"POL1.csv"}
    exporter._RUNTIME_LOCKER.close_all()
    with (spool / "POL1.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.reader(stream))
    assert rows[0][2:] == ["Polarity", "Result", "Correlation", "Delay (ms)", "Reason"]
    assert rows[1][2:] == ["same", "OK", correlation, delay, ""]
    assert rows[2][2:] == ["inverted", "NG", "-" + correlation, delay, ""]
    assert rows[3][2:] == ["indeterminate", "NG", "", "", "low_signal"]
    rebuilt = build_excel_from_csv_spool(cfg, file_path=str(target), spool_dir=str(spool))
    assert rebuilt.ok, rebuilt.message
    exporter._RUNTIME_LOCKER.close_all()
    workbook = load_workbook(target)
    try:
        values = list(workbook["POL1"].values)
    finally:
        workbook.close()
    assert values[0][2:] == tuple(rows[0][2:])
    assert values[1] == ("000", "2026/12/2 10:00:00", "same", "OK", float(correlation), float(delay), None)
    assert values[2][2:] == ("inverted", "NG", -float(correlation), float(delay), None)
    assert values[3][2:] == ("indeterminate", "NG", None, None, "low_signal")
