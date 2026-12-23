"""Detached, read-only data for saved analysis artifacts; no Qt or analysis jobs."""

from dataclasses import dataclass

import numpy as np

from consts.acoustic_analysis.common_consts import SOUND_QUALITY_ANALYSES


@dataclass(frozen=True)
class SavedPlotStyle:
    colors: tuple
    channel_styles: tuple
    show_limits: bool
    source: str


@dataclass(frozen=True)
class SavedArtifactDescriptor:
    path: str
    item_key: str
    analysis_type: str
    role: str
    channel_id: str = ""
    schema_kind: str = "legacy"


@dataclass(frozen=True)
class SavedLoudnessProfile:
    mode: str
    reference_curve: str = ""
    fixed_limit: str = ""


@dataclass(frozen=True)
class SavedMetric:
    channel_id: str
    channel_label: str
    segment_label: str
    metric: str
    value: str
    unit: str
    judgement: str
    lower: float | None = None
    upper: float | None = None
    limit_unit: str = ""
    judgement_scope: str = ""
    source_path: str = ""
    limit_metric: str = ""
    loudness_profile: SavedLoudnessProfile | None = None
    analysis_window: tuple[float, float] | None = None


@dataclass(frozen=True, eq=False)
class SavedCurve:
    channel_id: str
    channel_label: str
    segment_label: str
    analysis_type: str
    x: np.ndarray
    y: np.ndarray
    x_label: str
    x_unit: str
    y_label: str
    y_unit: str
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    limit_unit: str = ""
    source_path: str = ""
    contributions_csones: np.ndarray | None = None


@dataclass(frozen=True)
class SavedFileResult:
    curves: tuple = ()
    metrics: tuple = ()
    issues: tuple = ()
    read_ok: bool = True

    @property
    def array_bytes(self):
        arrays = {id(a): a for curve in self.curves
                  for a in (curve.x, curve.y, curve.lower, curve.upper, curve.contributions_csones) if a is not None}
        return sum(a.nbytes for a in arrays.values())


@dataclass(frozen=True)
class SavedSelectionResult:
    item_key: str
    channel_id: str
    curves: tuple = ()
    metrics: tuple = ()
    issues: tuple = ()


SAVED_SOUND_QUALITY_ANALYSES = SOUND_QUALITY_ANALYSES
