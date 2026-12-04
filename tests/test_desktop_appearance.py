"""Material fallback and user-preference boundaries for the native dock."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from sweep.desktop import appearance


class Window:
    def winId(self):
        return 101


@pytest.mark.parametrize("high_contrast,reduce_transparency,enabled,expected", [
    (False, False, True, True), (True, False, True, False),
    (False, True, True, False), (False, False, False, False),
])
def test_native_glass_never_overrides_accessibility(monkeypatch, high_contrast, reduce_transparency, enabled, expected):
    calls = []
    monkeypatch.setattr(appearance, "_windows_version_supported", lambda: True)
    monkeypatch.setattr(appearance, "system_visual_preferences", lambda: {
        "high_contrast": high_contrast, "reduce_transparency": reduce_transparency, "reduce_motion": False,
    })
    monkeypatch.setattr(appearance, "_set_window_backdrop", lambda handle, allowed: calls.append((handle, allowed)) or True)
    assert appearance.configure_window_glass(Window(), enabled) is expected
    assert calls == [(101, expected)]


def test_unsupported_or_failed_compositor_stays_solid(monkeypatch):
    monkeypatch.setattr(appearance, "_windows_version_supported", lambda: False)
    monkeypatch.setattr(appearance, "_set_window_backdrop", lambda *args: pytest.fail("Must not call an unsupported compositor"))
    assert not appearance.configure_window_glass(Window(), True)
    monkeypatch.setattr(appearance, "_windows_version_supported", lambda: True)
    monkeypatch.setattr(appearance, "system_visual_preferences", lambda: {"high_contrast": False, "reduce_transparency": False})
    def missing_export(*args):
        raise AttributeError("No native acrylic export")
    monkeypatch.setattr(appearance, "_set_window_backdrop", missing_export)
    assert not appearance.configure_window_glass(Window(), True)


def test_material_has_real_alpha_and_solid_accessibility_fallback(monkeypatch):
    app = QApplication.instance() or QApplication([])
    prefs = {"high_contrast": False, "reduce_motion": False, "reduce_transparency": False}
    monkeypatch.setattr(appearance, "system_visual_preferences", lambda: dict(prefs))
    surface = appearance.GlassSurface()
    surface.resize(400, 300)
    surface.set_glass_enabled(True)
    surface.show()
    app.processEvents()
    clear = surface.grab().toImage().pixelColor(200, 200)
    assert 180 < clear.alpha() < 235, "Glass must retain translucency and enough tint for text contrast"
    surface.set_glass_enabled(False)
    assert surface.grab().toImage().pixelColor(200, 200).alpha() == 255
    prefs["reduce_transparency"] = True
    surface.set_glass_enabled(True)
    assert surface.grab().toImage().pixelColor(200, 200).alpha() == 255
    surface.close()
    surface.deleteLater()
    app.processEvents()


def test_native_blur_restore_waits_until_motion_settles(monkeypatch):
    from PySide6.QtTest import QTest
    app = QApplication.instance() or QApplication([])
    calls = []
    monkeypatch.setattr(appearance, "_set_window_backdrop", lambda *args: True)
    monkeypatch.setattr(appearance, "configure_window_glass", lambda *args: calls.append("restore") or True)
    surface = appearance.GlassSurface()
    surface.set_glass_enabled(True)
    surface.pause_backdrop()
    surface.resume_backdrop()
    assert not calls, "Restoring acrylic must not stall the last animation frame"
    surface.pause_backdrop()  # An interrupted transition cancels queued setup.
    QTest.qWait(70)
    assert not calls
    surface.resume_backdrop()
    QTest.qWait(70)
    assert calls == ["restore"] and not surface._backdrop_timer.isActive()
    surface.deleteLater()
    app.processEvents()
