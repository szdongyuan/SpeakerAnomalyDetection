"""System fonts for the desktop UI."""

from PyQt5.QtGui import QFont, QFontDatabase
from PyQt5.QtWidgets import QApplication

from consts.ui_style_const import scale_size_px


YAHEI_UI = "Microsoft YaHei UI"


def _has_yahei_ui():
    return YAHEI_UI in QFontDatabase().families()


def install_ui_fonts(app, *, english):
    """Set the Qt default before constructing widgets, including native Qt controls."""
    if not isinstance(app, QApplication):
        return
    if not english:
        if hasattr(app, "_speaker_original_font"):
            app.setFont(app._speaker_original_font)
            del app._speaker_original_font
        return

    if not hasattr(app, "_speaker_original_font"):
        app._speaker_original_font = app.font()
    font = QFont(YAHEI_UI if _has_yahei_ui() else "Segoe UI")
    font.setPixelSize(scale_size_px(18))
    app.setFont(font)


def menu_font():
    return ui_font(15 if hasattr(QApplication.instance(), "_speaker_original_font") else 20)


def ui_font(size=20, *, heading=False, result=False):
    """Preserve legacy Chinese sizes and the dedicated sizes for large readouts."""
    app = QApplication.instance()
    if hasattr(app, "_speaker_original_font"):
        font = app.font()
        if heading:
            size = 20
            font.setWeight(QFont.DemiBold)
        elif result:
            size = 64
            font.setWeight(QFont.Bold)
        elif size == 20:
            size = 18
    else:
        font = QFont("SimSun")
    font.setPixelSize(scale_size_px(size))
    return font
