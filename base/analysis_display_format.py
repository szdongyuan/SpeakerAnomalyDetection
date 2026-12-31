"""Display settings shared by analysis dialogs, saved results and station cells."""


VIBRATION_SPEC_COLOR_DEFAULTS = {"bottom_limit": -80, "top_limit": 20}


def spectrogram_color_limit(value, default):
    """Fill empty imported bounds without rounding valid levels or replacing zero."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    return value


def format_analysis_measurement(value, analysis_type):
    """Format a validated measurement; retain full precision in the source data."""
    if analysis_type == "VIBRATION_RMS":
        return f"{value:.4g}"
    decimals = 4 if analysis_type == "FLUC" else 2
    return f"{value:.{decimals}f}"
