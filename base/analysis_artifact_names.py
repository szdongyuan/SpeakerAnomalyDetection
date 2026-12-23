"""Saved analysis artifact naming for storage and the recording viewer."""

import re
from pathlib import Path

CHANNEL_IMAGE_RE = re.compile(
    r"^(?P<key>.+)_CH(?P<channel>[1-9][0-9]*)(?:\((?P<label>[^)]*)\))?$"
)
CHANNEL_ARTIFACT_RE = re.compile(
    r"^CH(?P<channel>[1-9][0-9]*)(?:\((?P<label>[^)]*)\))?(?=$|_)"
)
SPECIFIC_LOUDNESS_HEADER = ("临界带率(Bark)", "特征响度(sone/Bark)", "参考限值(sone/Bark)", "超限贡献量(cSones)")
VIBRATION_RMS_SUMMARY = "振动RMS汇总"
VIBRATION_RMS_COLUMNS = (
    "分析起始时间(s)", "分析结束时间(s)", "振动 RMS m/s²", "下限m/s²", "上限m/s²", "判定结果",
)
CSV_ROLES = (
    (VIBRATION_RMS_SUMMARY, "VIBRATION_RMS", True),
    ("AI判定汇总", "AI", True),
    ("振动波形", "VIBRATION_WAVEFORM", False),
    ("总体声压级", "SPL", True),
    ("实时声压级", "SPL", False),
    ("频段能量", "FBA", False),
    ("FFT频谱", "FFT", False),
    ("响度汇总", "LOUD", True),
    ("响度时间曲线", "LOUD", False),
    ("尖锐度汇总", "SHRP", True),
    ("尖锐度时间曲线", "SHRP", False),
    ("粗糙度汇总", "ROUGH", True),
    ("粗糙度时间曲线", "ROUGH", False),
    ("波动度汇总", "FLUC", True),
    ("波动度时间曲线", "FLUC", False),
)

def parse_csv_artifact(path: Path):
    stem = path.stem
    for role, analysis_type, _is_scalar in CSV_ROLES:
        if analysis_type in {"SHRP", "ROUGH", "FLUC"}:
            match = re.fullmatch(rf"(.+)_{role}_CH[1-9][0-9]*", stem)
            if match:
                return match.group(1), analysis_type, role
        suffix = f"_{role}"
        if stem.endswith(suffix) and len(stem) > len(suffix):
            key = stem[: -len(suffix)]
            return key, analysis_type, role
    return None


def split_segment_channel(value):
    match = re.fullmatch(
        r"(?P<label>(?:输出负载|时间).*)_(?P<channel>CH[1-9][0-9]*(?:\(.*\))?)",
        str(value or "").strip(),
    )
    return (match.group("label"), match.group("channel")) if match else ("", "")


def parse_saved_csv_name(path):
    """Describe saved files without changing the historical parser's contract.

    Empty analysis_type means the generic single-channel suffix needs a header.
    Match only the right-hand channel slot; item names can themselves contain CHn.
    """
    stem = Path(path).stem
    match = re.fullmatch(r"(.+)_CH([1-9][0-9]*)_特征响度曲线", stem)
    if match:
        return match[1], "LOUD", "curve", f"CH{match[2]}", "profile"
    match = re.fullmatch(r"(.+)_CH([1-9][0-9]*)_(曲线|总体值|汇总)", stem)
    if match:
        key, channel, suffix = match.groups()
        kind = {"总体值": "SPL", "汇总": "LOUD"}.get(suffix, "")
        return key, kind, "curve" if suffix == "曲线" else "summary", f"CH{channel}", "single"
    for role, kind, scalar in CSV_ROLES:
        if kind in {"SHRP", "ROUGH", "FLUC"}:
            match = re.fullmatch(rf"(.+)_{role}_CH([1-9][0-9]*)", stem)
            if match:
                return match[1], kind, "summary" if scalar else "curve", f"CH{match[2]}", "single"
    parsed = parse_csv_artifact(Path(path))
    if parsed is not None:
        key, kind, role = parsed
        scalar = next(scalar for name, _, scalar in CSV_ROLES if name == role)
        return key, kind, "summary" if scalar else "curve", "", "legacy"
    return None
