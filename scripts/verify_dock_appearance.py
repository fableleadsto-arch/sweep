"""Render the native dock with synthetic state; exercise motion and idle cost.

No personal history, model or network requests are used. --compositor covers the
display with a synthetic fixture and captures only the dock's rectangle to check
real native blur. Without that flag images are Qt widget renders only.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compositor", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    root = Path(tempfile.mkdtemp(prefix="sweep-glass-check-"))
    os.environ["SWEEP_DESKTOP_DIR"] = str(root / "desktop")
    os.environ["SWEEP_CONTROLLER_DIR"] = str(root / "controller")
    from PySide6.QtCore import QAbstractAnimation, QRectF, Qt
    from PySide6.QtGui import QColor, QLinearGradient, QPainter
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QWidget

    from sweep.desktop.appearance import _set_window_backdrop
    from sweep.desktop.dock import DockWindow

    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    background = None
    if args.compositor:
        class Background(QWidget):
            def paintEvent(self, event):
                painter = QPainter(self)
                gradient = QLinearGradient(0, 0, self.width(), self.height())
                gradient.setColorAt(0, QColor("#b4cbd4"))
                gradient.setColorAt(.35, QColor("#cabea7"))
                gradient.setColorAt(.75, QColor("#8babb7"))
                gradient.setColorAt(1, QColor("#dfac80"))
                painter.fillRect(self.rect(), gradient)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor("#4e7f99"))
                painter.drawEllipse(QRectF(self.width() / 2 - 290, 40, 350, 350))
                painter.setBrush(QColor("#e6bf88"))
                painter.drawEllipse(QRectF(self.width() / 2 - 20, 150, 340, 340))
                for x in range(int(self.width() / 2 - 300), int(self.width() / 2 + 300), 10):
                    painter.fillRect(x, 250, 10, 40, QColor("white" if x % 20 == 0 else "black"))
        background = Background()
        background.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        background.setGeometry(app.primaryScreen().geometry())
        background.show()
    window = DockWindow(root / "desktop")
    window.settings.setValue("notifications", False)
    window.pinned = True
    measurements = {}

    def capture():
        if background:
            rect = window.geometry()
            return window.screen().grabWindow(0, rect.x(), rect.y(), rect.width(), rect.height())
        return window.grab()

    def save(name):
        app.processEvents()
        assert capture().save(str(root / f"{name}.png"))

    def settle():
        QTest.qWait(440)
        assert window.dock_animation.state() == QAbstractAnimation.State.Stopped
        assert not window.body_effect.isEnabled()

    def idle(name):
        start = time.monotonic()
        before = sum(os.times()[:2])
        QTest.qWait(5000)
        wall = time.monotonic() - start
        cpu = sum(os.times()[:2]) - before
        measurements[name] = {"wall_s": round(wall, 3), "cpu_s": round(cpu, 4),
                              "machine_cpu_percent": round(100 * cpu / wall / (os.cpu_count() or 1), 3),
                              "worker_polling": window.timer.isActive(),
                              "motion_running": window.dock_animation.state() != QAbstractAnimation.State.Stopped}

    try:
        window.show()
        settle()
        save("collapsed")
        window.reveal()
        QTest.qWait(100)
        save("opening")
        settle()
        save("welcome")
        if background and window.frame._glass_enabled:
            def stripe_contrast(pixmap):
                image = pixmap.toImage()
                scale = pixmap.devicePixelRatio()
                y = int(270 * scale)
                values = [image.pixelColor(int(x * scale), y).lightness()
                          for x in range(60, 500)]
                return sum(abs(a - b) for a, b in zip(values[:-10], values[10:], strict=True)) / (len(values) - 10)
            blurred = capture()
            assert _set_window_backdrop(int(window.winId()), False)
            QTest.qWait(200)
            clear = capture()
            clear.save(str(root / "clear-control.png"))
            assert _set_window_backdrop(int(window.winId()), True)
            QTest.qWait(200)
            before, after = stripe_contrast(clear), stripe_contrast(blurred)
            assert before > 40 and after < before * .35, (before, after)
            image = blurred.toImage()
            scale = blurred.devicePixelRatio()
            left = image.pixelColor(int(85 * scale), int(220 * scale))
            right = image.pixelColor(int(475 * scale), int(220 * scale))
            difference = sum(abs(a - b) for a, b in zip(left.getRgb()[:3], right.getRgb()[:3], strict=True))
            assert difference > 40, "A flat opaque material must not count as glass"
            measurements["compositor"] = {"clear_stripe_contrast": round(before, 2),
                                          "blurred_stripe_contrast": round(after, 2),
                                          "backdrop_color_difference": difference, "passed": True}
        idle("expanded")
        window.chat_store.append(window.thread_id, {"role": "user", "text": "today was rough ngl. can we just talk?"})
        window.chat_store.append(window.thread_id, {"role": "assistant", "text": "Of course. What was the hardest part of your day? We can take it one thing at a time."})
        window.refresh_chat()
        window.prompt.setPlainText("I have a few ideas for tomorrow")
        save("conversation")
        window.resize(380, 620)
        app.processEvents()
        save("narrow")
        # Exercise the real history/settings UI using only synthetic state.
        original_exec = QDialog.exec
        def inspect(dialog):
            dialog.show()
            QTest.qWait(80)
            dialog.grab().save(str(root / ("history.png" if "conversations" in dialog.windowTitle() else "settings.png")))
            dialog.reject()
            return QDialog.DialogCode.Rejected
        QDialog.exec = inspect
        try:
            window.show_history()
            window.show_settings()
        finally:
            QDialog.exec = original_exec
        window.show()
        window.reveal()
        settle()
        window.use_example("__screen__")
        assert window.prompt.toPlainText() == "Read my screen" and window.process is None
        new_chat = next(button for button in window.header_actions.findChildren(QPushButton)
                        if button.accessibleName() == "New chat")
        QTest.mouseClick(new_chat, Qt.MouseButton.LeftButton)
        assert not window.chat_store.get(window.thread_id)["turns"]
        window.collapse()
        settle()
        idle("collapsed")
        measurements.update({"passed": True, "qt_renders_only": not args.compositor,
                             "native_backdrop_accepted": window.frame._glass_enabled,
                             "system_visual_preferences": window._visual_preferences,
                             "workspace": str(root)})
        (root / "summary.json").write_text(json.dumps(measurements, indent=2), encoding="utf-8")
        print(json.dumps(measurements), flush=True)
    finally:
        window.shutdown()
        if background:
            background.close()
        window.deleteLater()
        app.processEvents()


if __name__ == "__main__":
    main()
