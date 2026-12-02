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


@dataclass(frozen=True)
class SavedFileResult:
    curves: tuple = ()
    metrics: tuple = ()
    issues: tuple = ()
    read_ok: bool = True

    @property
    def array_bytes(self):
        arrays = {id(a): a for curve in self.curves
                  for a in (curve.x, curve.y, curve.lower, curve.upper) if a is not None}
        return sum(a.nbytes for a in arrays.values())


@dataclass(frozen=True)
class SavedSelectionResult:
    item_key: str
    channel_id: str
    curves: tuple = ()
    metrics: tuple = ()
    issues: tuple = ()


# Saved-file schemas may outlive or precede the installed calculation backends.

SAVED_SOUND_QUALITY_ANALYSES = {
    **SOUND_QUALITY_ANALYSES,
    "FLUC": {
        "label": "波动度", "unit": "vacil", "default_metric": "f90_vacil_hms",
        "metrics": (("f90_vacil_hms", "波动度90百分位值"),
                    ("f_mean_vacil_hms", "平均波动度"), ("f_max_vacil_hms", "最大波动度")),
    },
}
