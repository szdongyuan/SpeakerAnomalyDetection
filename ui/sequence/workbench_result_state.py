"""Qt-free condition display snapshots and station recording-day results."""

import math
from dataclasses import dataclass, field
from datetime import date, datetime

from consts.acoustic_analysis.common_consts import SOUND_QUALITY_ANALYSES
from base.ai.result_summary import prediction_detail, score_text
from base.audio_label_policy import aggregate_judgements, result_status
from base.analysis_display_format import format_analysis_measurement
from ui.sequence.workbench_status import WorkbenchStatus as Status
from ui.sequence.workbench_units import format_workbench_spl_unit


def _metric_text(value, item, unit=None):
    if type(value) not in (int, float) or not math.isfinite(value):
        return ""
    if unit is None:
        metrics = item.get("metrics", {})
        unit = (format_workbench_spl_unit(metrics["weighting"])
                if "weighting" in metrics else (metrics.get("unit") or ""))
    return f"{format_analysis_measurement(value, item['analysis_type'])} {unit}".strip()


def selected_station_scalars(instances):
    """Freeze scalar identities for results without a returned judgement basis."""
    selected = {}
    for instance in instances:
        config = instance.parameters
        if instance.analysis_type == "VIBRATION_RMS":
            selected[instance.config_key, instance.analysis_type, instance.channel_index] = "rms", "m/s²"
            continue
        if not config.get("limit_checked"):
            continue
        key = config.get("limit_metric")
        kind = instance.analysis_type
        if not isinstance(key, str):
            continue
        if kind in ("SPL", "LOUD"):
            key = key.lower()
        unit = None
        if kind in SOUND_QUALITY_ANALYSES:
            if key not in dict(SOUND_QUALITY_ANALYSES[kind]["metrics"]):
                continue
        elif kind == "LOUD":
            if key == "specific_loudness_summed_exceedance":
                unit = "sone"
            elif key in ("steady_state_average", "max_transient"):
                from base.loudness_analysis_adapter import loudness_unit
                try:
                    unit = loudness_unit(config, limits=True)
                except ValueError:
                    continue
                key = f"{key}_{unit}"
            else:
                continue
        elif (kind, key) != ("SPL", "overall_spl"):
            continue
        selected[instance.config_key, kind, instance.channel_index] = key, unit
    return selected


def _instance_cell(item, scalar):
    error = item.get("error") or {}
    reason = error.get("message") or error.get("type") or ""
    if item.get("execution_status") == "分析失败":
        status = {"validation": "检查未通过", "calibration": "标定失败",
                  "calculation": "计算失败"}.get(error.get("stage"), "分析失败")
        return status, reason
    if item.get("execution_status") != "分析完成":
        return "--", ""
    metrics = item.get("metrics", {})
    status = item.get("judgement_status")
    if status == "failed":
        value = _metric_text(metrics.get(scalar[0]), item, scalar[1]) if scalar else ""
        return (f"{value}（判定失败）" if value else "判定失败"), reason
    if status == "not_enabled":
        if item.get("analysis_type") == "VIBRATION_RMS":
            return _metric_text(metrics.get("rms"), item) or Status.NO_VALID_VALUE, ""
        return "分析完成", ""
    if status != "completed":
        return "未判定", ""
    if item.get("analysis_type") == "AI":
        detail = prediction_detail(metrics, item["channel_index"])
        return score_text(metrics), f"判定结果：{item['judgement']}\n{detail}"
    basis = item.get("judgement_basis") or {}
    if basis and basis["metric"] != "curve_y":
        value = _metric_text(basis.get("measured"), item, metrics.get("limit_unit"))
    elif not basis and scalar:
        value = _metric_text(metrics.get(scalar[0]), item, scalar[1])
    elif item.get("analysis_type") == "VIBRATION_RMS":
        value = _metric_text(metrics.get("rms"), item)
    else:
        return {"OK": Status.PASSED, "NG": "超限"}.get(item.get("judgement"), "未判定"), ""
    return value or Status.NO_VALID_VALUE, ""


def _instance_key(item):
    return item["config_key"], item["analysis_type"], item["channel_index"]


def _verdict_text(item):
    if item.get("execution_status") != "分析完成":
        return item.get("execution_status") or "未判定"
    if item.get("judgement_status") == "failed":
        return "判定失败"
    verdict = item.get("judgement")
    if item.get("judgement_status") == "completed" and isinstance(verdict, str):
        return verdict.strip().upper() or "未判定"
    return "未判定"


def _channel_cell(matches, scalar, early, multiple):
    if not matches:
        return (Status.MISSING_RESULT if multiple else "--"), "", "", None
    if len(matches) != 1:
        return Status.DUPLICATE_RESULT, "", "同一分析项的同一通道返回了多个结果", None
    item = matches[0]
    text, reason = _instance_cell(item, scalar)
    final = _verdict_text(item)
    conflict = early is not None and early != final
    if conflict:
        reason = "\n".join(filter(None, (f"提前判定：{early}，最终判定：{final}", reason)))
    return text, "（判定冲突）" if conflict else "", reason, final


@dataclass(frozen=True)
class _MetricCell:
    text: str = "--"
    tooltip: str = ""
    ng_ranges: tuple[tuple[int, int], ...] = ()
    ok_ranges: tuple[tuple[int, int], ...] = ()
    vibration_rms: tuple[tuple[int, str], ...] = ()


def _station_cells(payload, configured_instances, selected_scalars, early_evidence):
    items = payload.get("instance_results", ())
    if not items and payload.get("execution_status") == "分析失败" and payload.get("error"):
        return {}
    received = {}
    for item in items:
        received.setdefault(_instance_key(item), []).append(item)
    early = {_instance_key(item): _verdict_text(item) for item in early_evidence}
    groups = {}
    identities = configured_instances if configured_instances is not None else received
    for identity in identities:
        groups.setdefault(identity[0], []).append(identity)
    values = {}
    for key, group in groups.items():
        texts, tips, ranges = [], [], []
        offset = 0
        multiple = len(group) > 1
        all_complete = True
        ok_ranges = []
        vibration_rms = []
        for identity in group:
            matches = received.get(identity, ())
            text, suffix, reason, verdict = _channel_cell(
                matches, selected_scalars.get(identity), early.get(identity), multiple)
            if (identity[1] == "VIBRATION_RMS" and len(matches) == 1
                    and matches[0].get("execution_status") == "分析完成"
                    and matches[0].get("judgement_status") in ("completed", "not_enabled")
                    and text != Status.NO_VALID_VALUE):
                vibration_rms.append((identity[2] + 1, text))
            prefix = f"CH{identity[2] + 1}: " if multiple else ""
            texts.append(prefix + text + suffix)
            all_complete = all_complete and text == "分析完成" and not (reason or suffix or verdict == "NG")
            start = offset + len(prefix)
            end = start + len(text)
            if text not in (Status.NO_VALID_VALUE, "未判定"):
                if verdict == "NG":
                    ranges.append((start, end))
                elif verdict == "OK" and not suffix:
                    ok_ranges.append((start, end))
            offset = end + len(suffix) + 1  # newline before the next channel
            if reason:
                tips.append(prefix + reason)
        if multiple and all_complete:
            values[key] = _MetricCell("分析完成", "\n".join(texts))
        else:
            values[key] = _MetricCell("\n".join(texts), "\n".join(tips), tuple(ranges), tuple(ok_ranges),
                                      tuple(vibration_rms))
    return values


@dataclass(frozen=True)
class WorkbenchStationResult:
    """All configured columns; legacy direction fields only serve daily-record consumers."""

    condition_statuses: tuple[str, ...]
    result: str
    rows: list[list[str]]
    complete: bool
    judgement_complete: bool = False
    tooltips: dict[tuple[int, int], str] = field(default_factory=dict)
    ng_ranges: dict[tuple[int, int], tuple[tuple[int, int], ...]] = field(default_factory=dict)
    ok_ranges: dict[tuple[int, int], tuple[tuple[int, int], ...]] = field(default_factory=dict)
    vibration_rms: dict[str, dict[int, tuple[str, str]]] = field(default_factory=dict)

    @property
    def forward(self):
        return self.condition_statuses[0] if self.condition_statuses else "--"

    @property
    def reverse(self):
        return self.condition_statuses[1] if len(self.condition_statuses) > 1 else "--"


@dataclass
class _Station:
    ordinal: int
    metric_keys: tuple[str, ...]
    expected_conditions: tuple[str, ...]
    received: dict[str, dict[str, _MetricCell]] = field(default_factory=dict)
    judgements: dict[str, str] = field(default_factory=dict)
    cancelled: bool = False

    def snapshot(self, condition_ids):
        if self.cancelled:
            return WorkbenchStationResult(
                ("--",) * len(condition_ids), "--",
                [[key, *(["--"] * len(condition_ids))] for key in self.metric_keys], False,
            )
        statuses = tuple(self.judgements.get(key, "--") for key in condition_ids)
        complete = bool(self.expected_conditions) and all(
            key in self.received for key in self.expected_conditions)
        judgement_complete = bool(self.expected_conditions) and all(
            key in self.judgements for key in self.expected_conditions)
        rows, tooltips, ng_ranges, ok_ranges = [], {}, {}, {}
        vibration_rms = {}
        for row, key in enumerate(self.metric_keys):
            cells = [key]
            for column, condition in enumerate(condition_ids, 1):
                cell = self.received.get(condition, {}).get(key, _MetricCell())
                cells.append(cell.text)
                # One readout per WAV channel, in the same order as the station table.
                for number, text in cell.vibration_rms:
                    vibration_rms.setdefault(condition, {}).setdefault(number, (key, text))
                if cell.tooltip:
                    tooltips[row, column] = cell.tooltip
                if cell.ng_ranges:
                    ng_ranges[row, column] = cell.ng_ranges
                if cell.ok_ranges:
                    ok_ranges[row, column] = cell.ok_ranges
            rows.append(cells)
        return WorkbenchStationResult(
            statuses,
            aggregate_judgements(self.judgements[key] for key in self.expected_conditions)
            if judgement_complete else "--",
            rows, complete, judgement_complete, tooltips, ng_ranges, ok_ranges, vibration_rms,
        )


@dataclass(frozen=True)
class _Round:
    analysis_version: str
    source_identity: str
    recorded_at: datetime
    condition_ids: tuple[str, ...]
    stations: dict[str, _Station]
    product_code: str
    pending_records: list[dict] | None


class WorkbenchResultState:
    """Own all rounds and complete records for one workbench process lifetime."""

    def __init__(self):
        self._rounds: dict[str, _Round] = {}
        self._records: list[dict] = []

    def open_round(self, round_id, *, analysis_version, source_identity,
                   recorded_at, condition_ids, stations, product_code, expected_analysis_keys=None,
                   defer_records=False):
        """Freeze display metadata once; reopening an existing round is a no-op."""
        if round_id in self._rounds:
            return
        self._rounds[round_id] = _Round(
            analysis_version, source_identity, recorded_at, tuple(condition_ids),
            {station_id: _Station(ordinal, tuple(keys), tuple(
                condition for condition in condition_ids
                if expected_analysis_keys is None or (condition, station_id) in expected_analysis_keys))
             for station_id, ordinal, keys in stations},
            product_code, [] if defer_records else None,
        )

    def _locate(self, round_id, station_id, condition_id, payload):
        """Validate shared round/condition identities for both event types."""
        if round_id not in self._rounds:
            raise ValueError(
                f"Unknown round {round_id!r} for station {station_id!r}, "
                f"condition {condition_id!r}",
            )
        round_state = self._rounds[round_id]
        if station_id not in round_state.stations:
            raise ValueError(f"Unknown station {station_id!r} in round {round_id!r}")
        if condition_id not in round_state.condition_ids:
            raise ValueError(
                f"Unknown condition {condition_id!r} in round {round_id!r}, "
                f"station {station_id!r}",
            )
        for field_name, expected in (("station_id", station_id), ("condition_id", condition_id)):
            actual = payload.get(field_name)
            if actual != expected:
                raise ValueError(
                    f"Task {payload.get('task_id')!r} in round {round_id!r}: "
                    f"{field_name} {actual!r} does not match {expected!r}",
                )
        station = round_state.stations[station_id]
        if condition_id not in station.expected_conditions:
            raise ValueError(f"Unexpected condition {condition_id!r} for station {station_id!r}")
        return round_state, station

    def commit_round(self, round_id):
        """Publish deferred station records together after whole-round validation."""
        pending = self._rounds[round_id].pending_records
        if pending is not None:
            self._records.extend(pending)
            pending.clear()

    def cancel_round(self, round_id):
        """Discard a deferred round as a unit. Keep published manual results."""
        state = self._rounds[round_id]
        discard_all = state.pending_records is not None
        if discard_all:
            state.pending_records.clear()
        cancelled = {}
        for station_id, station in state.stations.items():
            if not station.cancelled and (discard_all or not station.snapshot(state.condition_ids).complete):
                station.cancelled = True
                cancelled[station_id] = station.snapshot(state.condition_ids)
        return cancelled

    def receive_judgement(self, round_id, station_id, condition_id, payload):
        """Update verdicts only; terminal metrics and daily records stay pending."""
        round_state, station = self._locate(round_id, station_id, condition_id, payload)
        if station.cancelled or condition_id in station.judgements:
            return None
        station.judgements[condition_id] = result_status(payload)
        return station.snapshot(round_state.condition_ids)

    def receive(self, round_id, station_id, condition_id, payload, *, selected_scalars=None,
                configured_instances=None, early_evidence=()):
        """Accept each terminal once, independently of an earlier verdict."""
        round_state, station = self._locate(round_id, station_id, condition_id, payload)
        if condition_id in station.received:
            return None
        status = result_status(payload)
        station.judgements[condition_id] = status
        station.received[condition_id] = _station_cells(
            payload, configured_instances, selected_scalars or {}, early_evidence)
        snapshot = station.snapshot(round_state.condition_ids)
        # Only the last unreceived condition can complete this round once.
        if snapshot.complete:
            records = round_state.pending_records
            if records is None:
                records = self._records
            records.append({
                "completed_at": round_state.recorded_at,
                "station_id": station.ordinal,
                "product_code": round_state.product_code,
                "forward": snapshot.forward,
                "reverse": snapshot.reverse,
                "result": "未标记" if snapshot.result == "--" else snapshot.result,
            })
        return snapshot

    def records_for(self, day: date) -> list[dict]:
        """Return independent complete records belonging to the recording day."""
        return [dict(record) for record in self._records
                if record["completed_at"].date() == day]

    def station_snapshots(self, round_id):
        """Return the frozen station identities and current results for a round."""
        state = self._rounds[round_id]
        return {key: (station.ordinal, station.expected_conditions, station.snapshot(state.condition_ids))
                for key, station in state.stations.items()}
