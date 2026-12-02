"""Legacy UI pixel sizes must not depend on when QApplication is created."""

import importlib.util
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt5.QtWidgets import QApplication, QWidget


@pytest.mark.parametrize("height", [720, 1080, 1440, 2160])
@pytest.mark.parametrize("application_exists", [False, True])
def test_legacy_sizes_survive_application_import_order_and_screen_resolution(monkeypatch, height, application_exists):
    screen = SimpleNamespace(size=lambda: SimpleNamespace(width=lambda: 3840, height=lambda: height))
    application = SimpleNamespace(primaryScreen=lambda: screen) if application_exists else None
    monkeypatch.setattr(QApplication, "instance", lambda: application)
    path = Path(__file__).resolve().parents[2] / "consts/ui_style_const.py"
    spec = importlib.util.spec_from_file_location("isolated_ui_scale", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.scale_size_px(20) == 20
    assert module.scale_size_px(180) == 180
    assert module.scale_size_px(80) == 80


def test_real_controls_use_legacy_font_sizes_after_application_creation():
    app = QApplication.instance() or QApplication([])
    from ui.custom_ui_widget.widgets import ComboBox, Label, LineEdit, PushButton
    for factory, expected in [(Label, 20), (LineEdit, 20), (PushButton, 20), (ComboBox, 18)]:
        control = factory()
        assert QWidget.font(control).pixelSize() == expected
        control.close()
    app.processEvents()
