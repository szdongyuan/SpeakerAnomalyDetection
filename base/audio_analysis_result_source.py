"""Read existing artifacts of one recording; never execute analysis or write data."""

import csv
from dataclasses import dataclass, replace
import logging
import math
import os
from pathlib import Path

import numpy as np
import soundfile as sf

from base.analysis_artifact_names import (
    CHANNEL_ARTIFACT_RE, CHANNEL_IMAGE_RE, VIBRATION_RMS_SUMMARY, parse_csv_artifact,
    split_segment_channel,
)
from base.audio_record_filter import natural_sort_key, parse_audio_filter_metadata
from base.workbench_audio_paths import classified_audio_root, saved_csv_directory
from base.spl_csv_schema import resolve_overall_spl_csv_columns
from base.saved_analysis_csv_reader import describe_saved_csv, file_signature, read_saved_csv
from base.recorded_waveform import read_waveform_samples, waveform_columns
from base.saved_analysis_models import SavedCurve, SavedFileResult, SavedPlotStyle, SavedSelectionResult
from consts.running_consts import DEFAULT_DIR


@dataclass(frozen=True)
class SavedImage:
    path: str
    channel_id: str = ""
    channel_label: str = ""


@dataclass(frozen=True)
class SavedWaveform:
    path: str
    signature: tuple
    columns: tuple


@dataclass(frozen=True)
class SavedAnalysisItem:
    key: str
    name: str
    images: tuple = ()
    csv_files: tuple = ()
    channels: tuple = ()
    artifacts: tuple = ()
    analysis_type: str = ""
    plot_style: SavedPlotStyle | None = None
    style_note: str = ""
    waveform: SavedWaveform | None = None


@dataclass(frozen=True)
class SavedRecordingResults:
    wav_path: str
    directories: tuple = ()
    items: tuple = ()
    issues: tuple = ()


@dataclass(frozen=True)
class SavedScalar:
    channel_id: str
    channel_label: str
    segment_label: str
    metric: str
    value: str
    unit: str
    judgement: str


@dataclass(frozen=True)
class ScalarReadResult:
    values: tuple = ()
    issues: tuple = ()


def _check_cancel(cancel_requested):
    if cancel_requested and cancel_requested():
        raise InterruptedError("结果读取已停止")


def _channel(value):
    segment, text = split_segment_channel(value)
    match = CHANNEL_ARTIFACT_RE.match(str(text or value or "").strip())
    if match is None:
        return segment, "", ""
    return segment, f"CH{match.group('channel')}", match.group("label") or ""


def item_channels(item, scalars=()):
    """Return physical channels; conflicting saved labels must not be guessed."""
    labels = {}
    entries = list(item.channels)
    entries.extend((v.channel_id, v.channel_label) for v in scalars)
    for channel, label in entries:
        labels.setdefault(channel, set())
        if label:
            labels[channel].add(label)
    result, issues = [], []
    for channel in sorted(labels, key=natural_sort_key):
        names = labels[channel]
        label = next(iter(names)) if len(names) == 1 else ""
        if len(names) > 1:
            issues.append(f"{channel} 的已保存通道名称不一致，按通道编号显示")
        result.append((channel, f"{channel}({label})" if label else channel or "未记录通道"))
    return tuple(result), tuple(issues)


def _waveform_items(wav, items):
    """Use only the recorded channel map. Keep legacy CSV items if it is unavailable."""
    if not wav.is_file():
        return items
    try:
        signature = file_signature(wav)
        columns = waveform_columns(wav)
    except (OSError, ValueError) as error:
        logging.getLogger("core").warning("Cannot read saved WAV channel metadata: %s", error)
        return items
    if not columns:
        return items
    source = SavedWaveform(str(wav), signature, columns)
    for signal, kind, title in (
        ("sound_pressure", "MICROPHONE_WAVEFORM", "麦克风时域波形"),
        ("acceleration", "VIBRATION_WAVEFORM", "振动时域波形"),
    ):
        channels = tuple((f"CH{i}", "") for i, col in enumerate(columns, 1) if col.signal_type == signal)
        if not channels:
            continue
        summaries = []
        if signal == "acceleration":
            # Join matching RMS summaries by WAV column, never by user-assigned names.
            numbers = {number for number, _ in channels}
            retained = []
            for item in items:
                if (item.analysis_type in ("VIBRATION_WAVEFORM", "VIBRATION_RMS") and not item.images
                        and item.channels and all(ch in numbers for ch, _ in item.channels)):
                    summaries.extend(a for a in item.artifacts if a.analysis_type == "VIBRATION_RMS")
                else:
                    retained.append(item)
            items = retained
        items.append(SavedAnalysisItem(kind, title, channels=channels, analysis_type=kind,
                                       artifacts=tuple(summaries), waveform=source))
    return items


def read_saved_waveform(source, cancel_requested=None):
    """Decode all WAV columns together for reuse when switching signal or channel."""
    try:
        _check_cancel(cancel_requested)
        if file_signature(source.path) != source.signature:
            raise ValueError("文件在读取期间发生变化，请重新打开")
        samples, rate = read_waveform_samples(source.path, source.columns)
        if file_signature(source.path) != source.signature:
            raise ValueError("文件在读取期间发生变化，请重新打开")
    except InterruptedError:
        raise
    except (OSError, ValueError, sf.SoundFileError, MemoryError) as error:
        return SavedFileResult(issues=(str(error) or "录音过大，内存不足",), read_ok=False)
    _check_cancel(cancel_requested)
    times = np.arange(len(samples)) / rate
    curves = []
    for i, column in enumerate(source.columns):
        vibration = column.signal_type == "acceleration"
        kind = "VIBRATION_WAVEFORM" if vibration else "MICROPHONE_WAVEFORM"
        curves.append(SavedCurve(f"CH{i + 1}", "", "", kind, times, samples[:, i],
                                 "时间（s）", "s", "", column.unit, source_path=source.path))
    return SavedFileResult(curves=tuple(curves))


def discover_recording_results(wav_path, *, application_root=DEFAULT_DIR,
                               cancel_requested=None):
    wav = Path(os.path.abspath(Path(application_root) / wav_path))
    audio = classified_audio_root(wav)
    if audio is not None:
        sample = audio.parent
    else:
        metadata = parse_audio_filter_metadata(str(wav))
        if metadata.project_key is None:
            return SavedRecordingResults(str(wav), issues=("无法定位这条录音的分析结果目录",))
        relative = wav.relative_to(Path(metadata.project_key)).parts
        project = wav.parents[len(relative) - 1]
        sample = project / relative[0] / relative[1]
    states, directories, issues = {}, [], []
    vibration_waveform = None
    for kind, directory in (
        ("分析图片", sample / "images" / wav.stem),
        ("分析数据", saved_csv_directory(wav, sample)),
    ):
        _check_cancel(cancel_requested)
        try:
            paths = sorted(directory.iterdir(), key=lambda p: natural_sort_key(p.name))
        except FileNotFoundError:
            continue
        except OSError as error:
            issues.append(f"无法读取分析结果目录：{kind}（{error}）")
            continue
        directories.append((kind, str(directory)))
        for path in paths:
            _check_cancel(cancel_requested)
            if not path.is_file():
                continue
            if kind == "分析图片" and path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                match = CHANNEL_IMAGE_RE.fullmatch(path.stem)
                key = match.group("key") if match else f"image:{path.name}"
                name = match.group("key") if match else path.name
                state = states.setdefault(key, {"name": name, "images": [], "csv": [], "channels": []})
                channel = f"CH{match.group('channel')}" if match else ""
                label = (match.group("label") or "") if match else ""
                state["images"].append(SavedImage(str(path), channel, label))
                state["channels"].append((channel, label))
            elif kind == "分析数据" and path.suffix.lower() == ".csv":
                artifact, channels, problems = describe_saved_csv(path, cancel_requested=cancel_requested)
                issues.extend(problems)
                if artifact is None:
                    if path.name.lower() not in {"channel_mapping.csv", "analysis_judgement.csv"}:
                        issues.append(f"暂不支持查看的结果文件：{path.name}")
                    continue
                if artifact.analysis_type == "VIBRATION_WAVEFORM" and path.name == "振动_振动波形.csv":
                    vibration_waveform = artifact
                key = artifact.item_key
                parsed = parse_csv_artifact(path)
                role = parsed[2] if parsed else artifact.role
                state = states.setdefault(key, {"name": key, "images": [], "csv": [], "channels": []})
                state["csv"].append((role, str(path)))
                state["channels"].extend(channels)
                state.setdefault("artifacts", []).append(artifact)
                state.setdefault("artifact_channels", {})[artifact.path] = channels
            elif path.name.lower() != "channel_mapping.csv":
                issues.append(f"暂不支持查看的结果文件：{path.name}")
    items = []
    for key, state in sorted(states.items(), key=lambda pair: natural_sort_key(pair[1]["name"])):
        artifacts = tuple(state.get("artifacts", ()))
        kinds = sorted({a.analysis_type for a in artifacts if a.analysis_type})
        if len(kinds) <= 1:
            items.append(SavedAnalysisItem(key, state["name"], tuple(state["images"]),
                                           tuple(state["csv"]), tuple(state["channels"]),
                                           artifacts, kinds[0] if kinds else ""))
            continue
        # Same display name is not sufficient evidence to combine different types.
        issues.append(f"{key} 包含不同分析类型，已分别显示；图片不自动关联")
        for kind in kinds:
            selected = tuple(a for a in artifacts if a.analysis_type == kind)
            paths = {a.path for a in selected}
            channels = tuple(channel for a in selected
                             for channel in state["artifact_channels"][a.path])
            items.append(SavedAnalysisItem(f"{kind}:{key}", f"{key}（{kind}）", (),
                                           tuple(pair for pair in state["csv"] if pair[1] in paths),
                                           channels, selected, kind))
        if state["images"]:
            items.append(SavedAnalysisItem(f"image:{key}", f"{key}（历史图片）",
                                           tuple(state["images"]), channels=tuple(
                                               (i.channel_id, i.channel_label) for i in state["images"])))
    if vibration_waveform is not None:
        # Reuse the recording's waveform without adding other channels to the RMS selector.
        items = [
            replace(item, artifacts=(*item.artifacts, vibration_waveform))
            if item.analysis_type == "VIBRATION_RMS" else item
            for item in items
        ]
    _check_cancel(cancel_requested)
    return SavedRecordingResults(str(wav), tuple(directories), tuple(_waveform_items(wav, items)), tuple(issues))


def _saved_number(value):
    text = str(value or "").strip()
    try:
        valid = math.isfinite(float(text))
    except ValueError:
        valid = False
    return text if valid else "数值不可用"


def read_item_scalars(item, *, cancel_requested=None):
    values, issues = [], []
    for role, filename in item.csv_files:
        if role == VIBRATION_RMS_SUMMARY:
            descriptor, _, problems = describe_saved_csv(filename, cancel_requested=cancel_requested)
            issues.extend(problems)
            if descriptor is not None and not problems:
                saved = read_saved_csv(descriptor, cancel_requested=cancel_requested)
                issues.extend(saved.issues)
                values.extend(SavedScalar(v.channel_id, v.channel_label, v.segment_label, v.metric,
                                          v.value, v.unit, v.judgement) for v in saved.metrics)
            continue
        if role != "总体声压级":
            continue
        _check_cancel(cancel_requested)
        try:
            with open(filename, encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if "通道" not in (reader.fieldnames or ()):
                    raise ValueError("缺少通道列")
                columns, unit = resolve_overall_spl_csv_columns(reader.fieldnames)
                column = columns[0]
                for row in reader:
                    _check_cancel(cancel_requested)
                    segment, channel, label = _channel(row.get("通道"))
                    if not channel:
                        issues.append(f"未识别数值通道：{Path(filename).name}")
                        continue
                    values.append(SavedScalar(
                        channel, label, segment, role, _saved_number(row.get(column)),
                        unit, str(row.get("result") or "").strip(),
                    ))
        except InterruptedError:
            raise
        except (OSError, UnicodeError, csv.Error, ValueError) as error:
            issues.append(f"数值读取失败：{Path(filename).name}（{error}）")
    return ScalarReadResult(tuple(values), tuple(dict.fromkeys(issues)))


def read_saved_selection(item, channel_id, *, cancel_requested=None, read_file=None):
    """Read only selected files and preserve partial results, without changing data."""
    curves, metrics, issues = [], [], []
    groups, versions = {}, {}
    if item.waveform is not None:
        result = (read_file or read_saved_waveform)(item.waveform, cancel_requested)
        issues.extend(result.issues)
        for curve in result.curves:
            if curve.channel_id == channel_id and curve.analysis_type == item.analysis_type:
                if curve.y_unit == "V":
                    issues.append("未配置灵敏度")
                else:
                    curves.append(curve)
    for artifact in item.artifacts:
        if artifact.channel_id and artifact.channel_id != channel_id:
            continue
        _check_cancel(cancel_requested)
        try:
            versions[artifact.path] = file_signature(artifact.path)
        except OSError:
            pass  # The file reader supplies the detailed, local error below.
        result = (read_file(artifact, cancel_requested) if read_file is not None else
                  read_saved_csv(artifact, cancel_requested=cancel_requested))
        issues.extend(result.issues)
        selected = result.curves if artifact.role == "curve" else result.metrics
        for value in selected:
            if value.channel_id == channel_id:
                # Time and Bark profiles are distinct even for the same LOUD channel.
                segment = value.segment_label
                if item.waveform and len(item.artifacts) > 1 and value.analysis_window:
                    start, end = value.analysis_window
                    segment = f"{artifact.item_key} · {start:g}–{end:g} s"
                    value = replace(value, segment_label=segment)
                group = groups.setdefault((artifact.role, segment, artifact.schema_kind == "profile"), {})
                group.setdefault(artifact.path, []).append(value)
    for (role, segment, _profile), files in groups.items():
        if len(files) > 1:
            issues.append(f"{channel_id} {segment} 存在重复{ '曲线' if role == 'curve' else '汇总'}文件，未自动合并："
                          + "、".join(Path(path).name for path in files))
        else:
            (curves if role == "curve" else metrics).extend(next(iter(files.values())))
    for path, before in versions.items():
        try:
            unchanged = before == file_signature(path)
        except OSError:
            unchanged = False
        if not unchanged:
            return SavedSelectionResult(item.key, channel_id, issues=("文件在读取期间发生变化，请重新打开",))
    _check_cancel(cancel_requested)
    return SavedSelectionResult(item.key, channel_id, tuple(curves), tuple(metrics), tuple(dict.fromkeys(issues)))
