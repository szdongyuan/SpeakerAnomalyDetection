"""Show measured samples without adding data items or changing plot ranges."""

import numpy as np
from PyQt5.QtCore import QEvent, QPointF, Qt
from PyQt5.QtWidgets import QFrame, QLabel


def _unit(axis):
    if axis.labelUnits:
        return axis.labelUnits
    text = axis.labelText
    # Keep nested weighting suffixes, e.g. SPL (dB(A)) or FFT [dB(A) SPL].
    for start, end in (("[", "]"), ("(", ")")):
        if start in text and text.endswith(end):
            return text.split(start, 1)[1][:-1]
    return text


def _value(number, unit):
    if unit == "s":
        return f"{number:.4f} s"
    if unit in ("Hz", "Bark"):
        return f"{number:.2f}".rstrip("0").rstrip(".") + f" {unit}"
    if not unit or unit == "%":
        return f"{number:.5g} {unit}".strip()
    return f"{number:.2f} {unit}"


class ResultReadout(QLabel):
    """A mouse-transparent marker and label shared by result plot types."""

    @classmethod
    def attach(cls, plot, *, curve_index=0):
        if not hasattr(plot, "_result_readout"):
            plot._result_readout = cls(plot, curve_index)
        return plot._result_readout

    def __init__(self, plot, curve_index):
        viewport = plot.viewport()
        super().__init__(viewport)
        self.plot = plot
        self.curve_index = curve_index
        self._last_x = None
        self._sample = self._curve_sample
        self.setTextFormat(Qt.PlainText)
        self.setStyleSheet("""
            QLabel { background: #19365b; color: white; font: 14px "Segoe UI";
                     border: 1px solid #597598; border-radius: 6px; padding: 5px 9px; }
        """)
        self.marker = QFrame(viewport)
        self.marker.setFixedSize(10, 10)
        self.marker.setStyleSheet("background: #175fdd; border: 2px solid white; border-radius: 5px;")
        for widget in (self, self.marker):
            widget.setAttribute(Qt.WA_TransparentForMouseEvents)
            widget.hide()
        viewport.installEventFilter(self)
        plot.getViewBox().sigRangeChanged.connect(self.dismiss)

    def dismiss(self):
        self.hide()
        self.marker.hide()

    def _curve_sample(self, scene_pos):
        # Result renderers plot the measurement before limits and highlights.
        curves = self.plot.listDataItems()
        if not curves or self.curve_index >= len(curves):
            return
        curve = curves[self.curve_index]
        if not curve.isVisible():
            return
        x, y = curve.getData()
        if x is None or not len(x):
            return
        if self._last_x is not x:
            self._last_x = x
            self._order = None
            if not np.all(np.isfinite(x)) or np.any(x[1:] < x[:-1]):
                valid = np.flatnonzero(np.isfinite(x))
                self._order = valid[np.argsort(x[valid])]
            self._sorted_x = x if self._order is None else x[self._order]
        xs = self._sorted_x
        if not len(xs):
            return
        view = self.plot.getViewBox()
        target = view.mapSceneToView(scene_pos).x()
        j = min(int(np.searchsorted(xs, target)), len(xs) - 1)
        if j and abs(xs[j - 1] - target) < abs(xs[j] - target):
            j -= 1
        i = j if self._order is None else self._order[j]
        if not np.isfinite(y[i]):
            return
        point = view.mapViewToScene(QPointF(x[i], y[i]))
        if (target < xs[0] or target > xs[-1]) and abs(point.x() - scene_pos.x()) > 5:
            return
        values = []
        for coord, side in ((x[i], "bottom"), (y[i], "left")):
            axis = self.plot.getAxis(side)
            values.append(_value(10.0 ** coord if axis.logMode else coord, _unit(axis)))
        return point, values

    def set_image(self, image, x, y, units):
        self.dismiss()

        def sample(scene_pos):
            # Read actual pixel indices. CQT and Mel rows are not linear in Hz.
            pixel = image.mapFromScene(scene_pos)
            if not image.boundingRect().contains(pixel):
                return
            i, j = int(pixel.x()), int(pixel.y())
            if i >= len(x) or j >= len(y):
                return
            level = image.image[i, j]
            if np.isfinite(level):
                values = [_value(v, u) for v, u in zip((x[i], y[j], level), units)]
                return image.mapToScene(QPointF(i + 0.5, j + 0.5)), values

        self._sample = sample

    def set_bands(self, bands, levels, unit):
        self.dismiss()

        def sample(scene_pos):
            view = self.plot.getViewBox()
            index = round(view.mapSceneToView(scene_pos).x())
            if 0 <= index < len(bands) and np.isfinite(levels[index]):
                point = view.mapViewToScene(QPointF(index, levels[index]))
                return point, [_value(bands[index].f_center, "Hz"), _value(levels[index], unit)]

        self._sample = sample

    def eventFilter(self, viewport, event):
        if event.type() in (QEvent.Leave, QEvent.Hide, QEvent.Resize, QEvent.MouseButtonPress, QEvent.Wheel):
            self.dismiss()
        elif event.type() == QEvent.MouseMove and not event.buttons():
            pos = self.plot.mapToScene(event.pos())
            bounds = self.plot.getViewBox().sceneBoundingRect()
            sample = self._sample(pos) if bounds.contains(pos) else None
            if sample and bounds.contains(sample[0]):
                self._display(self.plot.mapFromScene(sample[0]), sample[1])
            else:
                self.dismiss()
        return False

    def _display(self, point, values):
        self.marker.move(point.x() - 5, point.y() - 5)
        self.marker.show()
        bounds = self.plot.mapFromScene(self.plot.getViewBox().sceneBoundingRect()).boundingRect()
        bounds.adjust(4, 4, -4, -4)
        text = "  ·  ".join(values)
        if self.fontMetrics().horizontalAdvance(text) + 24 > bounds.width():
            text = "\n".join(values)
        self.setText(text)
        self.adjustSize()
        x, y = point.x() + 12, point.y() - self.height() - 12
        if x + self.width() > bounds.right():
            x = point.x() - self.width() - 12
        if y < bounds.top():
            y = point.y() + 12
        self.move(
            max(bounds.left(), min(x, bounds.right() - self.width())),
            max(bounds.top(), min(y, bounds.bottom() - self.height())),
        )
        self.show()
