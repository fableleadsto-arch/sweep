"""Native dock materials and original vector controls, with no idle rendering loop.

Windows acrylic is composed by the OS, without capturing the desktop.
The low-tint accent path is required for translucent Qt tool windows: the
standard DWM system material is nearly opaque. Unsupported systems use a
readable solid fallback; accessibility preferences always take precedence.
"""
from __future__ import annotations

import ctypes
import math
import sys
from functools import lru_cache

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import QFrame

DOCK_STYLE = """
QMainWindow { background: transparent; }
QWidget { font-family: 'Segoe UI Variable Text', 'Segoe UI'; font-size: 14px; font-weight: 400; color: #f5f5f7; }
QFrame#dock { background: transparent; border: none; }
QFrame#handle { background: transparent; border: none; }
QFrame#handle QLabel { background: transparent; }
QFrame#handle QPushButton { background: transparent; border: 1px solid transparent; padding: 2px; border-radius: 7px; }
QFrame#handle QPushButton:hover { background: rgba(255,255,255,18); }
QFrame#handle QPushButton:checked { background: rgba(255,255,255,28); border-color: rgba(255,255,255,25); }
QFrame#composer { background: rgba(45,46,53,190); border: 1px solid rgba(255,255,255,65); border-radius: 19px; }
QPushButton#dockBrand { text-align: left; font-size: 13px; font-weight: 600; }
QLabel#composerHint { color: #c0c1c7; font-size: 10px; }
QPushButton#sendButton { background: #f4f4f7; border: 1px solid #ffffff; border-radius: 13px; padding: 4px; }
QPushButton#sendButton:hover { background: white; }
QPushButton#sendButton:pressed { background: #d4d4dc; }
QPushButton#sendButton:disabled { background: rgba(255,255,255,45); border-color: transparent; }
QFrame#recoverySource { background: #25272e; border: 1px solid #454750; border-radius: 10px; }
QScrollArea#recoveryScroll, QWidget#recoveryBody, QScrollArea#settingsScroll, QWidget#settingsBody { background: transparent; border: none; }
QLabel#conversationTitle { font-size: 13px; font-weight: 600; color: #e7e7eb; }
QLabel#conversationDetail { font-size: 11px; color: #b5b7c1; }
QPlainTextEdit#messageInput { border: none; background: transparent; padding: 3px 4px; font-size: 14px; color: #fafafa; selection-background-color: #52596e; }
QPushButton { background: #30323a; border: 1px solid #4c4e58; border-radius: 8px; padding: 7px 10px; }
QPushButton:hover { background: #40424b; border-color: #747681; }
QPushButton:pressed { background: #24262e; }
QPushButton:focus { border-color: #c7cbd8; }
QPushButton:disabled { color: #9295a1; background: #272930; border-color: #373942; }
QPushButton#iconButton { background: transparent; border: 1px solid transparent; border-radius: 8px; padding: 4px; }
QPushButton#iconButton:hover { background: rgba(255,255,255,20); }
QPushButton#iconButton:focus { border-color: #c7cbd8; }
QPushButton#iconButton:checked { background: rgba(255,255,255,30); }
QPushButton::menu-indicator { image: none; width: 0; }
QPushButton#owlButton { background: transparent; border: 1px solid transparent; padding: 0; border-radius: 8px; }
QPushButton#owlButton:focus { border-color: #e9c79f; }
QPushButton#primary { background: #f2f2f5; color: #1d1f25; border: 1px solid #ffffff; border-radius: 10px; font-weight: 600; }
QPushButton#primary:hover { background: #ffffff; }
QPushButton#primary:pressed { background: #c9cbd2; }
QPushButton#primary:disabled { background: #454750; color: #a6a8b2; border-color: #50525c; }
QTextBrowser { background: transparent; border: none; padding: 8px; selection-background-color: #52596e; }
QPlainTextEdit { background: #24262d; border: 1px solid #565862; border-radius: 9px; padding: 8px; font-size: 14px; selection-background-color: #52596e; }
QLabel#muted { color: #b5b7c1; }
QDialog, QMessageBox { background: #1d1f25; }
QLineEdit, QComboBox, QSpinBox { background: #282a32; border: 1px solid #565862; border-radius: 6px; padding: 7px; selection-background-color: #52596e; }
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus { border-color: #aeb3c3; }
QComboBox QAbstractItemView { background: #282a32; color: #f4f4f6; selection-background-color: #4a4e5c; selection-color: #ffffff; }
QComboBox::drop-down { border: none; width: 22px; }
QListWidget { background: #22242b; border: 1px solid #3e404a; border-radius: 9px; }
QListWidget::item { padding: 12px; border-radius: 6px; }
QListWidget::item:selected { background: #444854; color: #ffffff; }
QListWidget::item:hover { background: #353842; }
QToolTip { background: #30333c; color: #ffffff; padding: 6px; border: 1px solid #60636f; border-radius: 5px; }
QMenu { background: #282a32; border: 1px solid #555762; padding: 5px; }
QMenu::item { padding: 7px 20px; border-radius: 4px; }
QMenu::item:selected { background: #484c59; }
QMenu::separator { height: 1px; background: #4b4d57; margin: 4px 8px; }
QScrollArea#transcript, QWidget#chatContent { background: transparent; border: none; }
QLabel#messageText { font-size: 14px; color: #f5f5f7; background: transparent; }
QLabel#messageRole, QLabel#eyebrow { color: #b5b7c1; font-size: 10px; font-weight: 600; }
QFrame#userMessage { background: qlineargradient(x1:0,y1:0,x2:0,y2:1,stop:0 #f68b40,stop:1 #ee7d32); border: 1px solid rgba(255,206,166,72); border-radius: 17px; border-bottom-right-radius: 6px; }
QFrame#userMessage QLabel#messageText { color: #100b08; }
QFrame#assistantMessage { background: rgba(24,25,29,240); border: 1px solid rgba(255,255,255,52); border-radius: 17px; }
QFrame#assistantMessage[conversation="true"] { background: rgba(33,34,38,232); border: 1px solid rgba(255,255,255,78); border-bottom-left-radius: 6px; }
QFrame#sourceCard, QFrame#artifactCard { background: #2a2c34; border: 1px solid #4a4d58; border-radius: 9px; }
QLabel#taskTitle { font-size: 15px; font-weight: 600; }
QLabel#taskState { color: #c5c8d5; font-size: 11px; padding-left: 9px; }
QLabel#taskState[state="failed"], QLabel#taskState[state="interrupted"] { color: #ffb7a4; }
QLabel#attachmentCaption { color: #c3c6d0; font-size: 11px; }
QLabel#sourceSnippet { color: #c3c6d0; font-size: 12px; }
QLabel#welcomeTitle { font-size: 23px; font-weight: 500; color: #f6f6f8; }
QLabel#welcomeDescription { font-size: 13px; color: #b5b7c1; }
QPushButton#suggestion { background: rgba(36,37,41,235); border: 1px solid rgba(255,255,255,65); border-radius: 13px; padding: 4px 10px; font-size: 12px; color: #ededf0; }
QPushButton#suggestion:hover { background: #383b44; border-color: #777b89; color: #ffffff; }
QPushButton#cardAction { background: transparent; color: #c9d0eb; border: 1px solid transparent; padding: 5px 3px; font-size: 11px; }
QPushButton#cardAction:hover { background: #3a3e49; }
QPushButton#cardAction:focus { border-color: #c7cbd8; }
QPushButton#cardPrimary { background: #e0e3ed; color: #20232a; border: 1px solid #f0f2f8; font-size: 12px; }
QPushButton#advanced { text-align: left; background: transparent; border: none; color: #c3c6d0; }
QLabel#settingsTitle { font-size: 22px; font-weight: 600; }
QLabel#settingsSection { font-size: 14px; font-weight: 600; margin-top: 8px; }
QTableWidget#dataPreview { border: 1px solid #555863; background: #25272f; alternate-background-color: #2c2e37; font-size: 12px; gridline-color: #454853; selection-background-color: #4b5265; }
QHeaderView::section { background: #343740; color: #eeeef3; border: none; border-bottom: 1px solid #595d6a; padding: 6px; }
QTableCornerButton::section { background: #343740; border: none; }
QTabWidget::pane { border: 1px solid #4b4e58; border-radius: 5px; }
QTabBar::tab { background: #292c34; padding: 8px 14px; border-bottom: 2px solid transparent; }
QTabBar::tab:selected { background: #3b3f4a; border-bottom-color: #d4b482; }
QProgressBar { background: #353842; border: none; border-radius: 2px; min-height: 4px; max-height: 4px; }
QProgressBar::chunk { background: #cfb58c; border-radius: 2px; }
QScrollBar:vertical { width: 7px; background: transparent; margin: 3px 0; }
QScrollBar::handle:vertical { background: #636672; border-radius: 3px; min-height: 26px; }
QScrollBar::handle:vertical:hover { background: #9297a6; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: none; }
QScrollBar:horizontal { height: 7px; background: transparent; margin: 0 3px; }
QScrollBar::handle:horizontal { background: #636672; border-radius: 3px; min-width: 26px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal { background: none; }
"""

# Keep native system colors rather than guessing black/white in accessibility mode.
_HIGH_CONTRAST_STYLE = """
QMainWindow { background: transparent; }
QWidget { font-family: 'Segoe UI'; font-size: 13px; color: palette(window-text); }
QFrame#dock { background: transparent; border: none; }
QDialog, QMessageBox { background: palette(window); }
QFrame#composer, QFrame#userMessage, QFrame#assistantMessage,
QFrame#sourceCard, QFrame#artifactCard, QFrame#recoverySource {
    background: palette(base); border: 1px solid palette(text); border-radius: 10px;
}
QPlainTextEdit, QTextBrowser, QLineEdit, QComboBox, QListWidget, QTableWidget {
    color: palette(text); background: palette(base);
    selection-color: palette(highlighted-text); selection-background-color: palette(highlight);
}
QPushButton { color: palette(button-text); background: palette(button); padding: 7px; border: 1px solid palette(button-text); border-radius: 6px; }
QPushButton:focus, QPushButton:checked { color: palette(highlighted-text); background: palette(highlight); }
QPushButton:disabled { color: palette(mid); }
QFrame#handle, QScrollArea#transcript, QWidget#chatContent,
QScrollArea#settingsScroll, QWidget#settingsBody,
QScrollArea#recoveryScroll, QWidget#recoveryBody { background: transparent; border: none; }
QLabel#messageText { font-size: 14px; }
QLabel#welcomeTitle { font-size: 23px; font-weight: 500; }
"""


def _windows_version_supported() -> bool:
    return sys.platform == "win32" and sys.getwindowsversion().build >= 17763


def system_visual_preferences() -> dict[str, bool]:
    """Read accessibility settings without changing user preferences.

    The SPI calls are documented Win32 APIs. The optional Personalize registry
    value covers the Windows transparency toggle; missing values leave DWM's
    own documented transparency/battery fallback policy in charge.
    """
    preferences = {"high_contrast": False, "reduce_motion": False, "reduce_transparency": False}
    if sys.platform != "win32":
        return preferences
    try:
        from ctypes import wintypes

        class HighContrast(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.UINT), ("dwFlags", wintypes.DWORD),
                        ("lpszDefaultScheme", wintypes.LPWSTR)]

        spi = ctypes.WinDLL("user32", use_last_error=True).SystemParametersInfoW
        spi.argtypes = [wintypes.UINT, wintypes.UINT, ctypes.c_void_p, wintypes.UINT]
        spi.restype = wintypes.BOOL
        contrast = HighContrast()
        contrast.cbSize = ctypes.sizeof(contrast)
        if not spi(0x0042, contrast.cbSize, ctypes.byref(contrast), 0):
            raise OSError("Windows accessibility settings are unavailable")
        preferences["high_contrast"] = bool(contrast.dwFlags & 1)
        animations = wintypes.BOOL()
        overlap_disabled = wintypes.BOOL()
        preferences["reduce_motion"] = not (
            spi(0x1042, 0, ctypes.byref(animations), 0) and animations.value
        )
        preferences["reduce_transparency"] = (
            not spi(0x1040, 0, ctypes.byref(overlap_disabled), 0) or bool(overlap_disabled.value)
        )
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                                r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize") as key:
                enabled, _ = winreg.QueryValueEx(key, "EnableTransparency")
                preferences["reduce_transparency"] |= enabled == 0
        except OSError:
            pass
    except (AttributeError, OSError, ValueError):
        preferences["reduce_motion"] = True
        preferences["reduce_transparency"] = True
    if preferences["high_contrast"]:
        preferences["reduce_transparency"] = True
    return preferences


def dock_style(preferences: dict[str, bool] | None = None) -> str:
    prefs = system_visual_preferences() if preferences is None else preferences
    if prefs.get("high_contrast", False):
        return _HIGH_CONTRAST_STYLE
    solid = """
QFrame#assistantMessage, QFrame#assistantMessage[conversation="true"] { background: #2e2f34; }
QPushButton#suggestion { background: #303135; }
""" if prefs.get("reduce_transparency", False) else ""
    return DOCK_STYLE + solid


def _set_window_backdrop(handle: int, enabled: bool) -> bool:
    """Apply low-tint desktop acrylic to this window only.

    SetWindowCompositionAttribute is an OS export, but its accent policy is a
    compatibility API rather than a stable SDK contract. Keep it isolated and
    optional. Tested against the native Windows compositor; the system backdrop
    API was rejected for this design because its default tint hid the desktop.
    No desktop bitmap is acquired or retained by the application.
    """
    from ctypes import wintypes

    class AccentPolicy(ctypes.Structure):
        _fields_ = [("state", wintypes.DWORD), ("flags", wintypes.DWORD),
                    ("tint", wintypes.DWORD), ("animation", wintypes.DWORD)]

    class CompositionData(ctypes.Structure):
        _fields_ = [("attribute", wintypes.DWORD), ("data", ctypes.c_void_p),
                    ("size", ctypes.c_size_t)]

    # Clear any earlier default system material before applying a low-tint one.
    if sys.getwindowsversion().build >= 22621:
        setter = ctypes.WinDLL("dwmapi", use_last_error=True).DwmSetWindowAttribute
        setter.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
        setter.restype = ctypes.c_long
        material = ctypes.c_int(1)  # DWMSBT_NONE
        setter(handle, 38, ctypes.byref(material), ctypes.sizeof(material))
    setter = ctypes.WinDLL("user32", use_last_error=True).SetWindowCompositionAttribute
    setter.argtypes = [wintypes.HWND, ctypes.POINTER(CompositionData)]
    setter.restype = wintypes.BOOL
    # ACCENT_ENABLE_ACRYLICBLURBEHIND=4. Alpha must be nonzero for acrylic;
    # the Qt material supplies tint, keeping this native layer almost clear.
    policy = AccentPolicy(4 if enabled else 0, 0, 0x01242220 if enabled else 0, 0)
    data = CompositionData(19, ctypes.cast(ctypes.pointer(policy), ctypes.c_void_p), ctypes.sizeof(policy))
    return bool(setter(handle, ctypes.byref(data)))


def configure_window_glass(window, enabled: bool) -> bool:
    """Request low-tint native acrylic, reverting to solid on any failure.

    Call after the native window exists. Accessibility checks are repeated here
    so opting into glass never overrides the OS's reduced-transparency setting.
    A false result means the caller must paint an opaque surface.
    """
    try:
        if not _windows_version_supported():
            return False
        prefs = system_visual_preferences()
        allowed = bool(enabled and not prefs["high_contrast"] and not prefs["reduce_transparency"])
        accepted = _set_window_backdrop(int(window.winId()), allowed)
        return allowed and accepted
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
        return False


def surface_path(rect: QRectF, radius: float, *, tail=None, top_flush=False):
    """One circular-corner contour for paint and native hit regions.

    Arc segments match Qt's stylesheet radii. Quadratic approximations previously
    cut across the painted borders, leaving uneven corners on the desktop.
    """
    r = QRectF(rect)
    radius = min(radius, r.width() / 2, r.height() / 2)
    tl = tr = 0 if top_flush else radius
    bl, br = (6, radius) if tail == "left" else (radius, 6) if tail == "right" else (radius, radius)
    path = QPainterPath(QPointF(r.left() + tl, r.top()))
    path.lineTo(r.right() - tr, r.top())
    if tr:
        path.arcTo(QRectF(r.right() - 2 * tr, r.top(), 2 * tr, 2 * tr), 90, -90)
    path.lineTo(r.right(), r.bottom() - br)
    path.arcTo(QRectF(r.right() - 2 * br, r.bottom() - 2 * br, 2 * br, 2 * br), 0, -90)
    path.lineTo(r.left() + bl, r.bottom())
    path.arcTo(QRectF(r.left(), r.bottom() - 2 * bl, 2 * bl, 2 * bl), 270, -90)
    path.lineTo(r.left(), r.top() + tl)
    if tl:
        path.arcTo(QRectF(r.left(), r.top(), 2 * tl, 2 * tl), 180, -90)
    path.closeSubpath()
    return path


class GlassSurface(QFrame):
    """Static smoked material with a faint light-catching rim, flat at screen top."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self._compact = False
        self._glass_enabled = False
        self._backdrop_paused = False
        self._backdrop_timer = QTimer(self)
        self._backdrop_timer.setSingleShot(True)
        self._backdrop_timer.timeout.connect(self._restore_backdrop)
        self._preferences = system_visual_preferences()

    def set_compact(self, compact: bool) -> None:
        if self._compact != bool(compact):
            self._compact = bool(compact)
            self.update()

    def set_visual_preferences(self, preferences: dict[str, bool]) -> None:
        if self._preferences != preferences:
            self._preferences = dict(preferences)
            self.update()

    def set_glass_enabled(self, enabled: bool) -> None:
        self.set_visual_preferences(system_visual_preferences())
        if self._glass_enabled != bool(enabled):
            self._glass_enabled = bool(enabled)
            self.update()

    def pause_backdrop(self):
        # Resizing live Windows acrylic lags the layered-window mask and can
        # leave rectangular corner trails. Keep translucent paint in motion,
        # then restore the compositor blur at its final, stable geometry.
        self._backdrop_timer.stop()
        if self._glass_enabled and not self._backdrop_paused:
            try:
                self._backdrop_paused = _set_window_backdrop(int(self.winId()), False)
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
                pass

    def resume_backdrop(self):
        # Native material setup can block for several frames. Let Qt present
        # the final geometry first, rather than stalling the last animation frame.
        if self._backdrop_paused:
            self._backdrop_timer.start(48)

    def _restore_backdrop(self):
        if self._backdrop_paused:
            self._backdrop_paused = False
            self.set_glass_enabled(configure_window_glass(self, self._glass_enabled))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, -0.5, -0.5, -0.5)
        shape = surface_path(rect, min(20, self.height() / 2), top_flush=True)
        if self._preferences.get("high_contrast", False):
            painter.fillPath(shape, self.palette().color(QPalette.ColorRole.Window))
            painter.setPen(QPen(self.palette().color(QPalette.ColorRole.WindowText), 1.0))
            painter.drawPath(shape)
            return
        transparent = self._glass_enabled and not self._preferences.get("reduce_transparency", False)
        alpha = 202 if transparent else 255
        material = QLinearGradient(rect.topLeft(), rect.bottomRight())
        material.setColorAt(0.0, QColor(12, 12, 15, alpha))
        material.setColorAt(0.3, QColor(12, 12, 15, min(255, alpha + 4)))
        material.setColorAt(1.0, QColor(10, 10, 13, min(255, alpha + 10)))
        painter.fillPath(shape, material)
        sheen = QLinearGradient(rect.topLeft(), QPointF(rect.left(), min(rect.bottom(), 140.0)))
        sheen.setColorAt(0.0, QColor(255, 255, 255, 9))
        sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
        painter.fillPath(shape, sheen)
        rim = QLinearGradient(rect.topLeft(), rect.bottomRight())
        rim.setColorAt(0.0, QColor(255, 255, 255, 48))
        rim.setColorAt(0.35, QColor(255, 255, 255, 28))
        rim.setColorAt(0.70, QColor(255, 255, 255, 20))
        rim.setColorAt(1.0, QColor(255, 255, 255, 38))
        # A broad, faint inner reflection plus a sharp edge gives the glass
        # thickness without an offscreen blur effect or an animation timer.
        painter.save()
        painter.setClipPath(shape)
        reflection = QLinearGradient(rect.topLeft(), rect.bottomRight())
        reflection.setColorAt(0.0, QColor(255, 255, 255, 35))
        reflection.setColorAt(0.40, QColor(255, 255, 255, 2))
        reflection.setColorAt(0.75, QColor(255, 255, 255, 8))
        reflection.setColorAt(1.0, QColor(255, 255, 255, 32))
        painter.setPen(QPen(reflection, 2.0))
        painter.drawPath(shape)
        painter.restore()
        painter.setPen(QPen(rim, 1.0))
        painter.drawPath(shape)
        accent = QLinearGradient(QPointF(rect.width() * 0.25, 0), QPointF(rect.width() * 0.75, 0))
        accent.setColorAt(0.0, QColor(221, 181, 124, 0))
        accent.setColorAt(0.5, QColor(221, 181, 124, 30))
        accent.setColorAt(1.0, QColor(221, 181, 124, 0))
        painter.setPen(QPen(accent, 1.0))
        painter.drawLine(QPointF(rect.width() * 0.25, rect.bottom()),
                         QPointF(rect.width() * 0.75, rect.bottom()))


@lru_cache(maxsize=128)
def icon(name: str, color: str = "#e5e5e8", size: int = 20) -> QIcon:
    """Draw the small native controls from original paths at common DPI scales."""
    if name not in {"plus", "history", "settings", "pin", "collapse", "attach", "screen", "send", "stop", "close", "more", "back", "grid", "chat", "expand"}:
        raise ValueError(f"Unknown dock icon: {name}")
    if not isinstance(size, int) or not 8 <= size <= 128:
        raise ValueError("Icon size must be between 8 and 128 pixels")
    result = QIcon()
    for scale in (1, 2, 3):
        pixmap = QPixmap(size * scale, size * scale)
        pixmap.fill(Qt.GlobalColor.transparent)
        pixmap.setDevicePixelRatio(scale)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(size / 20, size / 20)
        pen = QPen(QColor(color), 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        if name == "grid":
            for x in (4, 11):
                for y in (4, 11):
                    painter.drawRoundedRect(QRectF(x, y, 5, 5), .5, .5)
        elif name == "chat":
            path.moveTo(5, 14)
            path.lineTo(3.5, 17)
            path.lineTo(8, 15.7)
            path.cubicTo(19, 18, 19, 3, 10, 3)
            path.cubicTo(3, 3, 1, 10, 5, 14)
        elif name == "expand":
            for x, y, sign in ((15, 4, -1), (4, 15, 1)):
                path.moveTo(x + 5 * sign, y)
                path.lineTo(x, y)
                path.lineTo(x, y - 5 * sign)
                path.moveTo(x, y)
                path.lineTo(x + 6 * sign, y - 6 * sign)
        elif name == "back":
            path.moveTo(12, 5)
            path.lineTo(7, 10)
            path.lineTo(12, 15)
        elif name == "plus":
            path.moveTo(10, 4.5)
            path.lineTo(10, 15.5)
            path.moveTo(4.5, 10)
            path.lineTo(15.5, 10)
        elif name == "history":
            painter.drawArc(QRectF(4, 4, 12, 12), 38 * 16, -307 * 16)
            path.moveTo(3.5, 4.3)
            path.lineTo(3.5, 8)
            path.lineTo(7.2, 8)
            path.moveTo(10, 6.5)
            path.lineTo(10, 10)
            path.lineTo(12.7, 11.5)
        elif name == "settings":
            painter.drawEllipse(QRectF(7, 7, 6, 6))
            for i in range(24):
                angle = math.radians(i * 15 - 7.5)
                radius = 7.0 if i % 4 in (0, 3) else 5.7
                point = QPointF(10 + radius * math.cos(angle), 10 + radius * math.sin(angle))
                path.moveTo(point) if i == 0 else path.lineTo(point)
            path.closeSubpath()
        elif name == "pin":
            path.moveTo(7, 4)
            path.lineTo(13, 4)
            path.lineTo(12.5, 8)
            path.lineTo(15, 11)
            path.lineTo(5, 11)
            path.lineTo(7.5, 8)
            path.closeSubpath()
            path.moveTo(10, 11)
            path.lineTo(10, 16)
        elif name == "collapse":
            path.moveTo(5, 12)
            path.lineTo(10, 7)
            path.lineTo(15, 12)
        elif name == "attach":
            path.moveTo(7, 10.5)
            path.lineTo(11.4, 6.1)
            path.cubicTo(13.7, 3.8, 16.9, 7, 14.6, 9.3)
            path.lineTo(8.1, 15.8)
            path.cubicTo(4.7, 19.2, 0.8, 14.4, 4, 11.2)
            path.lineTo(11.4, 3.8)
        elif name == "screen":
            painter.drawRoundedRect(QRectF(3, 4, 14, 10), 1.5, 1.5)
            path.moveTo(10, 14)
            path.lineTo(10, 17)
            path.moveTo(6.5, 17)
            path.lineTo(13.5, 17)
        elif name == "send":
            path.moveTo(10, 16)
            path.lineTo(10, 4)
            path.moveTo(5, 9)
            path.lineTo(10, 4)
            path.lineTo(15, 9)
        elif name == "stop":
            painter.setBrush(QColor(color))
            painter.drawRoundedRect(QRectF(5.5, 5.5, 9, 9), 1.5, 1.5)
        elif name == "close":
            path.moveTo(5, 5)
            path.lineTo(15, 15)
            path.moveTo(15, 5)
            path.lineTo(5, 15)
        elif name == "more":
            painter.setBrush(QColor(color))
            for x in (5, 10, 15):
                painter.drawEllipse(QPointF(x, 10), 0.8, 0.8)
        painter.drawPath(path)
        painter.end()
        result.addPixmap(pixmap)
    return result
