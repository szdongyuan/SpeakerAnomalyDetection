"""Bottom axis for the equally spaced frequency bands in both result viewers."""

from math import ceil, floor

from PyQt5.QtGui import QFontMetricsF

from ui.sequence.station_plot_cell import _BottomAxis


class FrequencyBandAxis(_BottomAxis):
    def __init__(self, labels):
        super().__init__('bottom')
        self.labels = tuple(labels)
        self.enableAutoSIPrefix(False)

    def tickValues(self, minVal, maxVal, size):
        # The plot's native Invert X action reverses the range, not the band order.
        low, high = sorted((minVal, maxVal))
        first = max(0, ceil(low))
        stop = min(len(self.labels), floor(high) + 1)
        return [(1, range(first, stop))]

    def tickStrings(self, values, scale, spacing):
        labels = [self.labels[index] for index in values]
        if len(labels) < 2:
            return labels
        # Keep all band ticks. Reserve space for both ends of the visible range
        # before fitting intermediate labels, including user-defined band names.
        pixels = self.width() / abs(self.range[1] - self.range[0])
        metrics = QFontMetricsF(self.style['tickFont'])
        widths = [metrics.horizontalAdvance(label) for label in labels]
        gap = 6
        right = widths[0] / 2
        end = (len(labels) - 1) * pixels - widths[-1] / 2
        for index in range(1, len(labels) - 1):
            center = index * pixels
            half = widths[index] / 2
            if center - half >= right + gap and center + half <= end - gap:
                right = center + half
            else:
                labels[index] = None
        if end < right + gap:
            labels[-1] = None
        return labels
