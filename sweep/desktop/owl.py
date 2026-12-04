"""Original vector owl: tiny, resolution-independent and drawn locally."""
import math

import pytweening
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QWidget

from .motion import Tween, reduced


def paint_owl(painter, rect, active=False, state="idle", *, tilt=0.0, blink=0.0):
    """Original paper-cut owl: one silhouette, two ink eyes, one copper beak."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(rect.center())
    painter.rotate(tilt)
    painter.scale(rect.width() / 100, rect.height() / 100)
    painter.translate(-50, -50)
    painter.setPen(Qt.PenStyle.NoPen)
    silhouette = QPainterPath(QPointF(17, 19))
    silhouette.cubicTo(17, 13, 20, 13, 25, 17)
    silhouette.lineTo(37, 26)
    silhouette.quadTo(50, 22, 63, 26)
    silhouette.lineTo(75, 17)
    silhouette.cubicTo(80, 13, 83, 13, 83, 19)
    silhouette.lineTo(83, 54)
    silhouette.cubicTo(83, 77, 68, 87, 50, 87)
    silhouette.cubicTo(32, 87, 17, 77, 17, 54)
    silhouette.closeSubpath()
    paper = QLinearGradient(18, 18, 76, 84)
    paper.setColorAt(0, QColor("#fff3d7"))
    paper.setColorAt(1, QColor("#dec8a4"))
    painter.fillPath(silhouette, paper)
    # Two open, round facial discs read as an owl even at 20 physical pixels.
    painter.setBrush(QColor("#fff8e9"))
    painter.drawEllipse(QRectF(24, 32, 27, 29))
    painter.drawEllipse(QRectF(49, 32, 27, 29))
    dx, dy = {"thinking": (0, -2), "searching": (2, 0), "reading": (0, 2),
              "analyzing": (-2, 0), "responding": (1, 0)}.get(state, (0, 0))
    painter.setBrush(QColor("#292931"))
    eye_height = max(2.2, 12 * (1 - blink))
    for x in (34, 58):
        painter.drawRoundedRect(QRectF(x + dx, 45 + dy - eye_height / 2, 8, eye_height), 4, 4)
    beak = QPainterPath(QPointF(45, 57))
    beak.quadTo(50, 53, 55, 57)
    beak.lineTo(50, 65)
    beak.closeSubpath()
    painter.fillPath(beak, QColor("#e78242"))
    painter.setPen(QPen(QColor("#b7a084"), 2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawArc(QRectF(29, 51, 42, 29), 220 * 16, 100 * 16)
    if state in {"success", "attention"}:
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#b6d2a1" if state == "success" else "#eea56c"))
        painter.drawEllipse(QRectF(77, 17, 10, 10))
    painter.restore()


def owl_icon():
    pixmap = QPixmap(128, 128)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    paint_owl(painter, QRectF(0, 0, 128, 128))
    painter.end()
    return QIcon(pixmap)


class Owl(QWidget):
    STATES = {"idle": "ready", "thinking": "thinking", "searching": "searching the web",
              "reading": "reading your file", "analyzing": "analyzing your content",
              "responding": "writing a response", "working": "working on your request",
              "success": "finished", "attention": "needs attention"}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state = None
        self._gesture = 0.0
        self._lively = False
        self._motion = Tween(self, self._frame, 920, "linear")
        self._motion.finished.connect(lambda: self._frame(0))
        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.timeout.connect(self._idle_gesture)
        self.setFixedSize(84, 84)
        self.set_state("idle")

    @property
    def active(self):
        return self.state not in {"idle", "success", "attention"}

    @active.setter
    def active(self, value):
        self.set_state("working" if value else "idle")

    def set_state(self, state):
        state = state if state in self.STATES else "idle"
        if self.state == state:
            return
        self.state = state
        description = "Sweep · " + self.STATES[self.state]
        self.setAccessibleName(description)
        self.setToolTip(description)
        if self.isVisible() and self._lively and not reduced(self):
            self._motion.play(0, 1)
        self.update()

    def set_lively(self, enabled):
        self._lively = bool(enabled)
        self.sync_motion()

    def sync_motion(self):
        self._idle.stop()
        self._motion.stop()
        self._frame(0)
        if self._lively and self.isVisible() and not reduced(self):
            self._idle.start(45000)

    def _idle_gesture(self):
        if self._lively and self.isVisible() and not reduced(self):
            self._motion.play(0, 1)
            self._idle.start(45000)

    def _frame(self, value):
        self._gesture = float(value)
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_motion()

    def hideEvent(self, event):
        self._idle.stop()
        self._motion.stop()
        self._gesture = 0
        super().hideEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        t = self._gesture
        # One small lean and blink; neutral endpoints, no endless bouncing.
        envelope = math.sin(math.pi * t) ** 2
        tilt = 7 * envelope * math.sin(2 * math.pi * t)
        blink = pytweening.easeInOutSine(max(0, 1 - abs(t - .5) / .12)) if .38 < t < .62 else 0
        paint_owl(painter, QRectF(self.rect()), self.active, self.state, tilt=tilt, blink=blink)
