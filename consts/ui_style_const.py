import re

CUSTOM_WIDGET_CONTROL_VERTICAL_PADDING_PX = 8
CUSTOM_WIDGET_BUTTON_VERTICAL_PADDING_PX = 10


def _get_font_scale():
    """Keep legacy pixel sizes independent of screen and import order."""
    return 1.0


_FONT_SCALE = _get_font_scale()
_FONT_SIZE_PATTERN = re.compile(r"(font-size\s*:\s*)(\d+(?:\.\d+)?)(\s*)(pt|px)(\s*;)", re.IGNORECASE)


def _format_size(value):
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.2f}".rstrip("0").rstrip(".")

def scale_size_px(size_px):
    return max(1, int(round(size_px * _FONT_SCALE)))
