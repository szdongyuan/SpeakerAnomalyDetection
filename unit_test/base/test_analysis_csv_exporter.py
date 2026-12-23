from datetime import datetime
import csv
from pathlib import Path
import pytest
from base.analysis_artifact_paths import AnalysisStorageContext
from base.analysis_csv_exporter import export_item_csvs
from base.spl_csv_schema import resolve_overall_spl_csv_columns


def test_streamed_arrays_preserve_interpolation_and_empty_values():
    import numpy as np
    from base.analysis_csv_exporter import iter_curve_csv_table
    outputs = [
        {"raw_channel": 0, "csv_curve": {"x": np.array([0., 1., 2.]),
         "y": np.array([1., np.nan, np.inf]), "lower": np.array([0., 0., 0.])}},
        {"raw_channel": 1, "csv_curve": {"x": np.array([0., 2.]), "y": np.array([2., 4.])}},
    ]
    name, header, rows = iter_curve_csv_table("test", "t", "y", outputs, {})
    assert iter(rows) is rows
    assert list(rows) == [("0", "1", "2", "0", ""), ("1", "", "3", "0", ""), ("2", "", "4", "0", "")]
    assert name == "test" and len(header) == 5


def test_row_iteration_failure_keeps_original_file_and_cleans_temporary(tmp_path):
    from base.csv_writer import write_csv_atomic
    path = tmp_path / "curve.csv"
    path.write_bytes(b"original")

    def rows():
        yield (1, 2)
        raise ValueError("bad curve row")

    with pytest.raises(ValueError, match="bad curve row"):
        write_csv_atomic(path, ["x", "y"], rows())
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]


def _context(tmp_path):
    return AnalysisStorageContext(
        str(tmp_path.resolve()),
        "项目",
        "型号",
        "样本",
        1,
        "端口",
        "0.3",
        datetime(2026, 9, 1, 8, 0, 0),
    )


def _read(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.reader(stream))


@pytest.mark.parametrize('voltage', ['9', '9V', '230Vac/50Hz', ''])
def test_overall_csv_preserves_voltage_text_with_new_header(tmp_path, voltage):
    records = export_item_csvs(
        _context(tmp_path), '共同主名', '声压级1', 'SPL',
        {'show_overall_spl': True},
        [{'raw_channel': 0, 'judgement': 'OK', 'metrics': {'overall_spl': 30}}],
        {}, input_voltage=voltage,
    )
    assert records[0].ok
    rows = _read(records[0].file_path)
    assert rows[0][-1] == '电压'
    assert '输入电压' not in rows[0]
    assert rows[1][-1] == voltage


def test_vibration_rms_exports_window_without_thresholds(tmp_path):
    output = {
        "raw_channel": 1,
        "metrics": {"rms": 0.125, "unit": "m/s²", "analysis_start_time_sec": 0.25,
                    "analysis_end_time_sec": 1.5},
    }
    record, = export_item_csvs(_context(tmp_path), "mixed", "RMS", "VIBRATION_RMS",
                               {"limit_checked": False, "upper_limit": 1.0}, [output], {"CH2": "X"})
    assert record.ok
    assert _read(record.file_path) == [
        ["通道", "分析起始时间(s)", "分析结束时间(s)", "振动 RMS m/s²", "下限m/s²", "上限m/s²", "判定结果"],
        ["CH2(X)", "0.25", "1.5", "0.125", "", "", "未启用"],
    ]


def test_spl_exports_overall_and_one_shared_axis_realtime_csv(tmp_path):
    outputs = [
        {
            "raw_channel": 0,
            "judgement": "OK",
            "metrics": {
                "overall_spl": 78.2,
                "overall_lower_limit": 70.0,
                "overall_upper_limit": 85.0,
            },
            "csv_curve": {
                "x": [100.0, 100.01],
                "y": [77.8, 78.0],
                "lower": [70.0, 70.0],
                "upper": [82.0, 82.0],
            },
        },
        {
            "raw_channel": 1,
            "judgement": "NG",
            "metrics": {
                "overall_spl": 86.1,
                "overall_lower_limit": 70.0,
                "overall_upper_limit": 85.0,
            },
            "csv_curve": {
                "x": [100.0, 100.01],
                "y": [81.2, 82.4],
                "lower": [70.0, 70.0],
                "upper": [82.0, 82.0],
            },
        },
    ]
    records = export_item_csvs(
        _context(tmp_path),
        "共同主名",
        "声压级1",
        "SPL",
        {
            "show_overall_spl": True,
            "limit_checked": True,
            "limit_metric": "overall_spl",
        },
        outputs,
        {"CH1": "前", "CH2": "后"},
    )

    assert [item.config_item_name for item in records] == ["总体声压级", "实时声压级"]
    assert all(item.ok for item in records)
    assert all(Path(item.file_path).parent.name == "共同主名" for item in records)
    assert [Path(item.file_path).name for item in records] == [
        "声压级1_总体声压级.csv",
        "声压级1_实时声压级.csv",
    ]
    overall = _read(records[0].file_path)
    realtime = _read(records[1].file_path)
    assert overall[0] == ["通道", "总体声压级dB(Z)", "总体下限dB(Z)", "总体上限dB(Z)", "result"]
    assert [row[0] for row in overall[1:]] == ["CH1(前)", "CH2(后)"]
    assert overall[1][-1] == "OK"
    assert realtime[0] == [
        "X轴时间秒",
        "CH1(前)_SPL_Y轴dB",
        "CH2(后)_SPL_Y轴dB",
        "下限_Y轴dB",
        "上限_Y轴dB",
    ]
    assert "result" not in realtime[0]
    assert len(realtime) == 3


def test_curve_csv_keeps_empty_limit_columns_after_channel_values(tmp_path):
    records = export_item_csvs(
        _context(tmp_path),
        "共同主名",
        "频段能量1",
        "FBA",
        {},
        [
            {
                "raw_channel": 0,
                "csv_curve": {
                    "x": [100.0, 200.0],
                    "y": [61.0, 62.0],
                    "lower": [],
                    "upper": [],
                },
            }
        ],
        {"CH1": "前"},
    )

    rows = _read(records[0].file_path)
    assert rows == [
        [
            "X轴中心频率Hz",
            "CH1(前)_频段声压级_Y轴dB",
            "下限_Y轴dB",
            "上限_Y轴dB",
        ],
        ["100", "61", "", ""],
        ["200", "62", "", ""],
    ]


def test_fft_csv_places_threshold_curves_after_channel_values(tmp_path):
    records = export_item_csvs(
        _context(tmp_path),
        "共同主名",
        "快速傅里叶变换1",
        "FFT",
        {},
        [
            {
                "raw_channel": 0,
                "csv_curve": {
                    "x": [100.0],
                    "y": [-18.0],
                    "lower": [-30.0],
                    "upper": [-10.0],
                },
            }
        ],
    )

    rows = _read(records[0].file_path)
    assert rows == [
        [
            "X轴频率Hz",
            "CH1_FFT_Y轴dB",
            "下限_Y轴dB",
            "上限_Y轴dB",
        ],
        ["100", "-18", "-30", "-10"],
    ]


def test_removed_ai_does_not_create_csv(tmp_path):
    records = export_item_csvs(
        _context(tmp_path), "recording", "legacy", "AI", {},
        [{"raw_channel": 0, "metrics": {"model_output_value": 0.9}}],
    )
    assert records == ()
    assert not list(tmp_path.rglob("*.csv"))


@pytest.mark.parametrize("weighting", ["A", "B", "C", "D", "Z", "None", None])
def test_overall_csv_records_weighting_without_changing_values(tmp_path, weighting):
    unit = weighting if weighting in ("A", "B", "C", "D", "Z") else "Z"
    outputs = [{"raw_channel": 0, "judgement": "OK", "metrics": {
        "overall_spl": 50.969, "overall_lower_limit": 40, "overall_upper_limit": 60,
    }}]
    saved = export_item_csvs(_context(tmp_path), "recording", "SPL1", "SPL", {
        "weighting": weighting, "show_overall_spl": True, "limit_checked": True,
    }, outputs, {})
    rows = _read(saved[0].file_path)
    assert saved[0].ok
    assert rows[0] == ["通道", f"总体声压级dB({unit})", f"总体下限dB({unit})",
                       f"总体上限dB({unit})", "result"]
    assert rows[1][1:] == ["50.969", "40", "60", "OK"]


@pytest.mark.parametrize("headers", [
    ["通道"], ["总体声压级dB(A)", "总体声压级dB(C)"],
    ["总体声压级dB(A)", "总体上限dB(Z)"],
    ["总体声压级dB", "总体下限dB(C)"],
])
def test_conflicting_or_missing_unit_columns_are_rejected(headers):
    with pytest.raises(ValueError):
        resolve_overall_spl_csv_columns(headers)
