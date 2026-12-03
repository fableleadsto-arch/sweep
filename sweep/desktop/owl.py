"""Original vector owl: tiny, resolution-independent and drawn locally."""
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PySide6.QtWidgets import QWidget


def paint_owl(painter, rect, active=False, state="idle"):
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.translate(rect.x(), rect.y())
    painter.scale(rect.width() / 100, rect.height() / 100)
    painter.setPen(Qt.PenStyle.NoPen)
    body = QLinearGradient(15, 12, 80, 92)
    body.setColorAt(0, QColor("#ffcc87"))
    body.setColorAt(.38, QColor("#f39842"))
    body.setColorAt(1, QColor("#a44722"))
    painter.setBrush(body)
    shape = QPainterPath()
    shape.moveTo(18, 30)
    shape.lineTo(17, 12)
    shape.quadTo(33, 16, 38, 22)
    shape.quadTo(50, 18, 62, 22)
    shape.quadTo(67, 16, 83, 12)
    shape.lineTo(82, 30)
    shape.cubicTo(104, 63, 80, 91, 50, 92)
    shape.cubicTo(20, 91, -4, 63, 18, 30)
    painter.drawPath(shape)
    face = QLinearGradient(20, 29, 70, 72)
    face.setColorAt(0, QColor("#fff2d5"))
    face.setColorAt(1, QColor("#e5bd87"))
    painter.setBrush(face)
    painter.drawEllipse(QRectF(14, 29, 39, 42))
    painter.drawEllipse(QRectF(47, 29, 39, 42))
    painter.setBrush(QColor("#fffaf0"))
    painter.drawEllipse(QRectF(24, 38, 22, 24))
    painter.drawEllipse(QRectF(54, 38, 22, 24))
    painter.setBrush(QColor("#30231e"))
    shift, down = {"thinking": (0, -3), "searching": (3, 0), "reading": (0, 3),
                   "analyzing": (-2, 1), "responding": (1, 0)}.get(state, (2 if active else 0, 0))
    painter.drawEllipse(QRectF(31 + shift, 44 + down, 10, 13))
    painter.drawEllipse(QRectF(59 + shift, 44 + down, 10, 13))
    painter.setBrush(QColor("#ffffff"))
    painter.drawEllipse(QRectF(32 + shift, 44 + down, 3.5, 4))
    painter.drawEllipse(QRectF(60 + shift, 44 + down, 3.5, 4))
    painter.setBrush(QColor("#a75a2b"))
    beak = QPainterPath(QPointF(44, 62))
    beak.lineTo(56, 62)
    beak.lineTo(50, 72)
    beak.closeSubpath()
    painter.drawPath(beak)
    painter.setPen(QPen(QColor("#ffd8a0"), 2))
    painter.drawArc(QRectF(35, 69, 30, 16), 205 * 16, 130 * 16)
    painter.setPen(Qt.PenStyle.NoPen)
    highlight = QRadialGradient(33, 24, 52)
    highlight.setColorAt(0, QColor(255, 255, 255, 105))
    highlight.setColorAt(.6, QColor(255, 255, 255, 0))
    painter.fillPath(shape, highlight)
    if state != "idle":
        accent = {"success": "#b3d98d", "attention": "#e4b474", "searching": "#9acbd1",
                  "analyzing": "#c3b2df", "reading": "#dbc891"}.get(state, "#aacb9b")
        painter.setPen(QPen(QColor("#4c2d20"), 3))
        painter.setBrush(QColor(accent))
        painter.drawEllipse(QRectF(76, 7, 18, 18))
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
        # State changes reflect task events. There is no continuous animation
        # or idle timer, so reduced-motion mode and idle power stay respected.
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        paint_owl(painter, QRectF(self.rect()), self.active, self.state)
