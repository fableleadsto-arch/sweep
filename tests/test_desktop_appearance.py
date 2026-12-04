"""Material fallback and user-preference boundaries for the native dock."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtWidgets import QApplication

from sweep.desktop import appearance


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


@pytest.mark.parametrize("role,conversation", [("assistantMessage", True), ("assistantMessage", False), ("userMessage", True)])
def test_glass_cards_have_clear_corners_and_match_accessibility(role, conversation):
    app = QApplication.instance() or QApplication([])
    card = appearance.GlassCard()
    card._visual_preferences = {"reduce_transparency": False}
    card.setObjectName(role)
    card.setProperty("conversation", conversation)
    card.setStyleSheet(appearance.dock_style({}))
    card.resize(300, 80)
    card.show()
    app.processEvents()
    image = card.grab().toImage()
    scale = image.devicePixelRatio()
    for x, y in [(0, 0), (299, 0), (0, 79), (299, 79)]:
        assert image.pixelColor(round(x * scale), round(y * scale)).alpha() == 0
    if role == "assistantMessage":
        assert 200 < image.pixelColor(round(150 * scale), round(40 * scale)).alpha() < 245
    card._visual_preferences["reduce_transparency"] = True
    card.setStyleSheet(appearance.dock_style(card._visual_preferences))
    card.update()
    solid = card.grab().toImage()
    assert solid.pixelColor(round(150 * scale), round(40 * scale)).alpha() == 255
    assert solid.pixelColor(0, 0).alpha() == 0
    card.close()
    card.deleteLater()
    app.processEvents()
