"""Display precision shared by saved results, analysis details and station cells."""


def format_analysis_measurement(value, analysis_type):
    """Format a validated measurement; retain full precision in the source data."""
    if analysis_type == "VIBRATION_RMS":
        return f"{value:.4g}"
    decimals = 4 if analysis_type == "FLUC" else 2
    return f"{value:.{decimals}f}"
