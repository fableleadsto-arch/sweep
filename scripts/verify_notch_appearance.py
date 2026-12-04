"""Verify the native notch using isolated synthetic data and a synthetic desktop.

--compositor covers the display with an owned fixture and captures only the test
dock rectangle. No personal history is opened or OS input automated. Without the
flag, outputs are Qt renders, not proof of native blur.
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
    parser.add_argument("--background", choices=("wallpaper", "light", "dark"), default="wallpaper")
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    root = Path(tempfile.mkdtemp(prefix="sweep-notch-check-"))
    os.environ["SWEEP_DESKTOP_DIR"] = str(root / "desktop")
    os.environ["SWEEP_CONTROLLER_DIR"] = str(root / "controller")
    from PySide6.QtCore import QAbstractAnimation, QEventLoop, QPoint, QRectF, Qt, QTimer
    from PySide6.QtGui import QColor, QLinearGradient, QPainter
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QDialog, QWidget

    from sweep.desktop.dock import DockWindow

    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    class Background(QWidget):
        stripes = False

        def paintEvent(self, event):
            p = QPainter(self)
            gradient = QLinearGradient(0, 0, self.width(), self.height())
            gradient.setColorAt(0, QColor("#b1d1df"))
            gradient.setColorAt(1, QColor("#b89a7f"))
            p.fillRect(self.rect(), gradient)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#698d9d"))
            p.drawEllipse(QRectF(self.width() / 2 - 330, 30, 400, 400))
            p.setBrush(QColor("#e7c79e"))
            p.drawEllipse(QRectF(self.width() / 2 + 10, 150, 320, 320))
            p.setPen(QColor("#2b4d61"))
            p.drawText(int(self.width() / 2 - 180), 225, "SYNTHETIC DESKTOP — empty space stays clear")
            if args.background != "wallpaper":
                p.fillRect(self.rect(), QColor("#ffffff" if args.background == "light" else "#17181b"))
            if self.stripes:
                for x in range(0, self.width(), 10):
                    p.fillRect(x, 0, 10, 48, QColor("white" if x % 20 == 0 else "black"))
    background = Background() if args.compositor else None
    if background:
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
        pixmap = window.grab()
        p = QPainter(pixmap)
        p.drawPixmap(window._bar_rect.topLeft(), window.handle.grab())
        p.end()
        return pixmap

    def save(name):
        app.processEvents()
        assert capture().save(str(root / f"{name}.png"))

    def settle():
        loop = QEventLoop()
        QTimer.singleShot(450, loop.quit)
        loop.exec()
        assert window.dock_animation.state() == QAbstractAnimation.State.Stopped
        assert not window.body_effect.isEnabled()

    def idle(name):
        start, before = time.monotonic(), sum(os.times()[:2])
        QTest.qWait(5000)
        wall, cpu = time.monotonic() - start, sum(os.times()[:2]) - before
        measurements[name] = {"wall_s": round(wall, 3), "cpu_s": round(cpu, 4),
                              "machine_cpu_percent": round(100 * cpu / wall / (os.cpu_count() or 1), 3),
                              "worker_polling": window.timer.isActive(), "mask_timer": window._mask_timer.isActive()}
        assert not window.timer.isActive() and not window._mask_timer.isActive()

    try:
        window.show()
        settle()
        save("rest")
        window._peeking = True
        window._finish_transition()
        save("hover")
        window.reveal()
        settle()
        save("welcome")
        menu = window.options_button.menu()
        menu.popup(window.handle.mapToGlobal(QPoint(window.handle.width() - 180, window.handle.height() + 8)))
        QTest.qWait(180)
        menu.grab().save(str(root / "options-menu.png"))
        menu.hide()
        if background:
            uncovered = QPoint(180, 300)
            assert not window.mask().contains(uncovered)
            visible = capture().toImage()
            window.hide()
            QTest.qWait(120)
            bare = capture().toImage()
            scale = visible.devicePixelRatio()
            point = QPoint(int(uncovered.x() * scale), int(uncovered.y() * scale))
            a, b = visible.pixelColor(point), bare.pixelColor(point)
            delta = max(abs(x - y) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3], strict=True))
            assert delta <= 2, ("The gaps must remain clear", delta)
            window.show()
            window.reveal()
            settle()
            measurements["clear_gap_max_rgb_difference"] = delta
        for role, text in [("assistant", "hey! how’s it going?"), ("user", "hello"),
                           ("assistant", "hey, what’s up?"), ("user", "hi")]:
            window.chat_store.append(window.thread_id, {"role": role, "text": text})
        window.refresh_chat()
        QTest.qWait(100)
        save("conversation")
        if background:
            from PySide6.QtGui import QPalette
            from PySide6.QtWidgets import QLabel
            def luminance(color):
                channels = [v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4
                            for v in color.getRgbF()[:3]]
                return sum(a * b for a, b in zip(channels, (.2126, .7152, .0722), strict=True))
            picture = capture().toImage()
            scale = picture.devicePixelRatio()
            ratios = {}
            for name in ("assistantMessage", "userMessage"):
                card = window.transcript.findChild(QWidget, name)
                label = card.findChild(QLabel, "messageText")
                point = card.mapTo(window, QPoint(card.width() // 2, card.height() - 5))
                surface = picture.pixelColor(round(point.x() * scale), round(point.y() * scale))
                foreground = label.palette().color(QPalette.ColorRole.WindowText)
                a, b = sorted((luminance(surface), luminance(foreground)))
                ratios[name] = round((b + .05) / (a + .05), 2)
            assert min(ratios.values()) >= 7, ratios
            measurements["text_contrast"] = ratios
            # The earlier gap-only check missed blur escaping rounded corners.
            # Compare every extreme corner against the *same* uncovered fixture.
            surfaces = [window.handle, *window.transcript.floating_surfaces()]
            corners = []
            for surface in surfaces:
                for x, y in [(0, surface.height() - 1), (surface.width() - 1, surface.height() - 1)]:
                    point = window.mapFromGlobal(surface.mapToGlobal(QPoint(x, y)))
                    corners.append(point)
            painted = capture().toImage()
            window.hide()
            QTest.qWait(100)
            bare = capture().toImage()
            differences = []
            for point in corners:
                x, y = round(point.x() * scale), round(point.y() * scale)
                a, b = painted.pixelColor(x, y), bare.pixelColor(x, y)
                differences.append(max(abs(c - d) for c, d in zip(a.getRgb()[:3], b.getRgb()[:3], strict=True)))
            assert max(differences, default=0) <= 2, differences
            measurements["corner_max_rgb_difference"] = max(differences, default=0)
            window.show()
            window.reveal()
            settle()
        samples = []
        def record_frame(value):
            samples.append((window.expanded, time.perf_counter(), float(value)))
        idle("expanded")
        window.collapse()
        QTest.qWait(80)
        save("folding-80ms")
        QTest.qWait(80)
        save("folding-160ms")
        settle()
        save("folded")
        idle("collapsed")
        window.reveal()
        settle()
        # Measure a separate transition pair without screenshot capture in its
        # event loop; screenshot overhead is not a frame-rendering measurement.
        window.reveal_animation.valueChanged.connect(record_frame)
        window.collapse()
        settle()
        window.reveal()
        settle()
        window.reveal_animation.valueChanged.disconnect(record_frame)
        intervals = [(b[1] - a[1]) * 1000 for a, b in zip(samples, samples[1:], strict=False)
                     if a[0] == b[0]]
        measurements["motion"] = {"sampled_frames": len(samples), "slide_pixels": window._reveal_distance,
                                  "open_ms": 240, "close_ms": 200,
                                  "largest_sampled_frame_interval_ms": round(max(intervals, default=0), 2)}
        window.transcript.render([{"role": "assistant", "state": "running", "state_label": "Reading",
                                   "task_title": "Reading your document", "text": "Extracting text from the synthetic invoice."}])
        QTest.qWait(80)
        save("task")
        window.transcript.render([{"role": "assistant", "text": "A longer answer with several ideas. " * 100}])
        QTest.qWait(80)
        assert window.transcript.verticalScrollBar().maximum() > 0
        assert window.transcript.horizontalScrollBar().maximum() == 0
        save("long-reply")
        original_exec = QDialog.exec
        def inspect(dialog):
            dialog.show()
            QTest.qWait(220)
            name = "history" if "conversations" in dialog.windowTitle() else "settings"
            dialog.grab().save(str(root / f"{name}.png"))
            from PySide6.QtWidgets import QTabWidget
            tabs = dialog.findChild(QTabWidget, "settingsPages")
            if tabs:
                for index in range(tabs.count()):
                    tabs.setCurrentIndex(index)
                    QTest.qWait(180)
                    dialog.grab().save(str(root / f"settings-{index}.png"))
            dialog.reject()
            return QDialog.DialogCode.Rejected
        QDialog.exec = inspect
        try:
            window.show_history()
            window.show_settings()
        finally:
            QDialog.exec = original_exec
        measurements.update({"passed": True, "qt_renders_only": not args.compositor,
                             "material": "CPU raster alpha; no native backdrop",
                             "system_visual_preferences": window._visual_preferences,
                             "background": args.background, "workspace": str(root)})
        (root / "summary.json").write_text(json.dumps(measurements, indent=2), encoding="utf-8")
        print(json.dumps(measurements), flush=True)
    finally:
        window.shutdown()
        window.hide()
        if background:
            background.close()
        window.deleteLater()
        app.processEvents()


if __name__ == "__main__":
    main()
