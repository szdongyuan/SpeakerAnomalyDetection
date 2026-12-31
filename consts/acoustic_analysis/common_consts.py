"""Common constants for acoustic analysis algorithms."""

REFERENCE_PRESSURE_PA = 20e-6

GOLDEN_SAMPLE_CHECKED_KEY = "golden_sample_checked"
GOLDEN_SAMPLE_RESULT_PATH_KEY = "golden_sample_result_path"
GOLDEN_SAMPLE_DISPLAY_MODE_KEY = "golden_sample_display_mode"

GOLDEN_SAMPLE_DISPLAY_DEVIATION = "deviation"
GOLDEN_SAMPLE_DISPLAY_ENVELOPE = "envelope"
DEFAULT_GOLDEN_SAMPLE_DISPLAY_MODE = GOLDEN_SAMPLE_DISPLAY_DEVIATION

LIMIT_VALUE_SEMANTICS_BOUNDS = "bounds"
LIMIT_VALUE_SEMANTICS_OFFSET = "offset"

# Product SHRP contract; the general-purpose numerical cores retain both modes.
SHARPNESS_METHOD = "time_varying_iso532_1"
SHARPNESS_OUTPUT_TIME_RESOLUTION_MS = 2.0
FLUCTUATION_METHOD = "ecma418_2_2025"

# Persisted queue name prefixes include the separator before the item number.
VIBRATION_RMS_ITEM = "振动 RMS "
VIBRATION_SPEC_ITEM = "振动时频图 "
SUPPORTED_ANALYSIS_ITEMS = [
    "声压级 (SPL) ",
    "频谱分析 (Spec) ",
    "频段能量 (FBA) ",
    "快速傅里叶变换 (FFT) ",
    "响度 (LOUD) ",
    "AI 分析 ",
    "尖锐度 (SHRP) ",
    "粗糙度 (ROUGH) ",
    "波动度 (FLUC) ",
    VIBRATION_RMS_ITEM,
    VIBRATION_SPEC_ITEM,
]

# Presentation names shared by configuration, exports and result consumers.
SOUND_QUALITY_ANALYSES = {
    "FLUC": {
        "label": "波动度", "unit": "vacil", "default_metric": "f90_vacil_hms",
        "metrics": (("f90_vacil_hms", "波动度90百分位值"),
                    ("f_mean_vacil_hms", "平均波动度"), ("f_max_vacil_hms", "最大波动度")),
    },
    "SHRP": {
        "label": "尖锐度", "unit": "acum", "default_metric": "s_mean_acum",
        "metrics": (("s_max_acum", "最大尖锐度"), ("s_mean_acum", "平均尖锐度"),
                    ("s_stationary_acum", "稳态尖锐度")),
    },
    "ROUGH": {
        "label": "粗糙度", "unit": "asper", "default_metric": "r_mean_asper",
        "metrics": (("r_mean_asper", "平均粗糙度"), ("r_max_asper", "最大粗糙度")),
    },
}


def fluctuation_display_metrics(config):
    """Use the configured selection, including an explicitly empty selection."""
    if "display_metrics" in config:
        return config["display_metrics"]
    spec = SOUND_QUALITY_ANALYSES["FLUC"]
    metric = config.get("limit_metric")
    return [metric if metric in dict(spec["metrics"]) else spec["default_metric"]]
