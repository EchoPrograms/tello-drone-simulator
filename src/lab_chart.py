"""Native, time-aligned telemetry drawing for live and recorded flights."""

import numpy as np
from PySide6 import QtCore as Q, QtGui as G, QtWidgets as W
from lab_view import color


class TelemetryChart(W.QWidget):
    def __init__(self):
        super().__init__()
        self.series = []
        self.message = "Waiting for samples"
        self.setMinimumHeight(86)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)
        self.setAccessibleName("Telemetry over simulation time")

    def set_samples(self, history, k, enabled, other, origin):
        self.series = []
        self.message = "Waiting for samples" if enabled else "Select an aircraft"
        if history and enabled:
            times = np.array([f.t for f in history])
            self.start, self.end = times[0], times[-1]
            if other:
                ref = other.times - other.times[0] + origin
                window = slice(
                    *np.searchsorted(ref, [self.start, np.nextafter(self.end, np.inf)])
                )
                for i in enabled:
                    self.series.append(
                        (
                            ref[window],
                            other.metrics[window, i, k],
                            color(history[-1], i),
                            True,
                        )
                    )
            values = np.array([f.metrics[:, k] for f in history])
            for i in enabled:
                self.series.append((times, values[:, i], color(history[-1], i), False))
        self.update()

    def paintEvent(self, event):
        with G.QPainter(self) as painter:
            self.draw(painter)

    def draw(self, p):
        p.fillRect(self.rect(), G.QColor("#0e1722"))
        ink = G.QColor("#cad6df")
        p.setPen(ink)
        samples = [v[np.isfinite(v)] for _, v, _, _ in self.series]
        samples = [v for v in samples if v.size]
        if not samples:
            p.drawText(self.rect(), Q.Qt.AlignCenter, self.message)
            return
        lo, hi = min(v.min() for v in samples), max(v.max() for v in samples)
        margin = (hi - lo) * 0.05 or max(abs(lo) * 0.01, 0.01)
        lo, hi = lo - margin, hi + margin
        fm = p.fontMetrics()
        top = fm.height() // 2 + 3
        bottom = self.height() - fm.height() - 9
        n = max(1, min(8, (bottom - top) // (fm.height() + 6)))
        digits = max(0, min(6, 1 - int(np.floor(np.log10((hi - lo) / n)))))
        labels = [f"{v:.{digits}f}" for v in np.linspace(hi, lo, n + 1)]
        left = max(map(fm.horizontalAdvance, labels)) + 15
        right = self.width() - 12
        if right <= left or bottom <= top:
            return
        for y, label in zip(np.linspace(top, bottom, n + 1), labels):
            p.setPen(G.QColor("#2a3947"))
            p.drawLine(left, round(y), right, round(y))
            p.setPen(ink)
            p.drawText(
                left - 8 - fm.horizontalAdvance(label),
                round(y) + (fm.ascent() - fm.descent()) // 2,
                label,
            )
        duration = self.end - self.start
        count = min(
            8,
            (right - left) // max(100, 2 * fm.horizontalAdvance(f"{self.end:.1f} s")),
            int(duration * 10),
        )
        for j, t in enumerate(np.linspace(self.start, self.end, count + 1)):
            label = f"{t:.1f} s"
            width = fm.horizontalAdvance(label)
            x = left + (right - left) * j / max(count, 1)
            p.drawText(
                round(max(left, min(right - width, x - width / 2))),
                self.height() - fm.descent() - 2,
                label,
            )
        p.setRenderHint(G.QPainter.Antialiasing)
        for times, values, rgb, reference in self.series:
            pen = G.QPen(G.QColor(*rgb), 1.7)
            if reference:
                pen.setStyle(Q.Qt.DashLine)
            p.setPen(pen)
            xs = left + (times - self.start) * (right - left) / max(duration, 1e-9)
            ys = bottom - (values - lo) * (bottom - top) / (hi - lo)
            valid = np.flatnonzero(np.isfinite(ys))
            for run in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
                if run.size == 1:
                    p.drawPoint(Q.QPointF(xs[run[0]], ys[run[0]]))
                elif run.size:
                    p.drawPolyline(
                        G.QPolygonF([Q.QPointF(x, y) for x, y in zip(xs[run], ys[run])])
                    )
