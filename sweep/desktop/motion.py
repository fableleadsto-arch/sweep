"""Finite CPU raster motion, driven by Qt's shared clock and PyTweening curves.

No worker, frame polling or GPU scene is created. Each animation stops at its
endpoint; accessibility and a hidden owner cancel it immediately.
"""
from __future__ import annotations

import pytweening
from PySide6.QtCore import QRectF, Qt, QVariantAnimation
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPalette, QPen
from PySide6.QtWidgets import QDialog, QGraphicsOpacityEffect, QMenu, QPushButton, QSizeGrip


def reduced(widget):
    from .appearance import system_visual_preferences
    current = widget
    while current is not None:
        if hasattr(current, "motion_reduced"):
            return current.motion_reduced()
        current = current.parentWidget()
    return system_visual_preferences()["reduce_motion"]


class Tween(QVariantAnimation):
    def __init__(self, parent, callback, duration=180, curve="easeOutQuint"):
        super().__init__(parent)
        self.curve = getattr(pytweening, curve)
        self.setDuration(duration)
        self.valueChanged.connect(callback)

    def setEndValue(self, end):
        # Materialize a small keyframe table once per interaction. Avoid
        # PySide's native custom-easing callback lifetime (copies can dangle),
        # and keep interpolation on Qt's shared C++ clock.
        start = self.startValue()
        self.setKeyValues([(i / 60, start + (end - start) * self.curve(i / 60))
                           for i in range(61)])

    def play(self, start, end):
        self.stop()
        self.blockSignals(True)
        self.setStartValue(float(start))
        self.setEndValue(float(end))
        self.setCurrentTime(0)
        self.blockSignals(False)
        self.start()


class MotionButton(QPushButton):
    """A light rolls onto the button on hover; no layout or text is scaled."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._light = 0.0
        self._hover_motion = Tween(self, self._frame, 150, "easeOutCubic")

    def _frame(self, value):
        self._light = float(value)
        self.update()

    def enterEvent(self, event):
        super().enterEvent(event)
        if self.isEnabled() and not reduced(self):
            self._hover_motion.play(self._light, 1)

    def leaveEvent(self, event):
        super().leaveEvent(event)
        if not reduced(self):
            self._hover_motion.play(self._light, 0)
        else:
            self._frame(0)

    def hideEvent(self, event):
        self._hover_motion.stop()
        self._light = 0
        super().hideEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._light <= 0 or not self.isEnabled():
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor(255, 245, 228, round(48 * self._light)), 1))
        p.setBrush(QColor(255, 245, 228, round(14 * self._light)))
        p.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 8, 8)


def reveal_page(widget):
    if reduced(widget):
        return
    previous = getattr(widget, "_page_arrival", None)
    if previous:
        previous.stop()
        previous.deleteLater()
    effect = QGraphicsOpacityEffect(widget)
    widget.setGraphicsEffect(effect)
    arrival = Tween(widget, effect.setOpacity, 140, "easeOutCubic")
    arrival.finished.connect(lambda: effect.setEnabled(False))
    widget._page_arrival = arrival
    arrival.play(.4, 1)


class MotionMenu(QMenu):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setObjectName("sweepMenu")
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setWindowFlag(Qt.WindowType.NoDropShadowWindowHint)
        self._arrival = Tween(self, self.setWindowOpacity, 120, "easeOutCubic")

    def paintEvent(self, event):
        from .appearance import surface_path, system_visual_preferences
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        shape = surface_path(rect, 12)
        prefs = system_visual_preferences()
        if prefs["high_contrast"]:
            p.fillPath(shape, self.palette().color(QPalette.ColorRole.Window))
            p.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        else:
            gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
            gradient.setColorAt(0, QColor("#35383f"))
            gradient.setColorAt(1, QColor("#202229"))
            p.fillPath(shape, gradient)
            p.setPen(QPen(QColor(255, 255, 255, 65), 1))
        p.drawPath(shape)
        p.end()
        super().paintEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        if not reduced(self):
            self._arrival.play(.75, 1)

    def hideEvent(self, event):
        self._arrival.stop()
        self.setWindowOpacity(1)
        super().hideEvent(event)


class MotionDialog(QDialog):
    """One shared material and a brief arrival for history, settings and review."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setObjectName("sweepPanel")
        self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        # Qt's automatic grip paints into the transparent rounded corner.
        # Keep a small real resize control wholly inside the painted contour.
        self._grip = QSizeGrip(self)
        self._grip.setFixedSize(10, 10)
        self._drag = None
        self._arrival = Tween(self, self.setWindowOpacity, 160, "easeOutCubic")

    def paintEvent(self, event):
        from .appearance import surface_path
        owner = self.parentWidget()
        prefs = getattr(owner, "_visual_preferences", {})
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        path = surface_path(rect, 22)
        if prefs.get("high_contrast"):
            p.fillPath(path, self.palette().color(QPalette.ColorRole.Window))
            p.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        else:
            alpha = 255 if prefs.get("reduce_transparency") else 240
            gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
            gradient.setColorAt(0, QColor(45, 47, 54, alpha))
            gradient.setColorAt(.35, QColor(25, 27, 33, alpha))
            gradient.setColorAt(1, QColor(20, 22, 28, alpha))
            p.fillPath(path, gradient)
            p.setPen(QPen(QColor(255, 255, 255, 62), 1))
        p.drawPath(path)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() < 64:
            self._drag = event.globalPosition().toPoint() - self.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag = None
        super().mouseReleaseEvent(event)

    def showEvent(self, event):
        if self.layout():
            margins = self.layout().contentsMargins()
            self.layout().setContentsMargins(*(max(20, value) for value in (
                margins.left(), margins.top(), margins.right(), margins.bottom())))
        super().showEvent(event)
        if not reduced(self):
            self.setWindowOpacity(.86)
            self._arrival.play(.86, 1)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._grip.move(self.width() - 17, self.height() - 17)

    def hideEvent(self, event):
        self._arrival.stop()
        self.setWindowOpacity(1)
        super().hideEvent(event)
