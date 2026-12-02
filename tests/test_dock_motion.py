"""Native interaction checks for interrupted dock transitions and idle work."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QAbstractAnimation, QCoreApplication, QEvent, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton

from sweep.desktop.dock import DockWindow


@pytest.fixture
def dock(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    monkeypatch.setenv("SWEEP_DESKTOP_DIR", str(tmp_path / "desktop"))
    monkeypatch.setattr("sweep.desktop.dock.system_visual_preferences", lambda: {
        "high_contrast": False, "reduce_motion": False, "reduce_transparency": True,
    })
    window = DockWindow(tmp_path / "desktop")
    window.show()
    window.pinned = True  # A test cursor outside the dock must not fold it away.
    app.processEvents()
    yield app, window
    window.shutdown()
    window.close()
    window.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def settle(app, window):
    QTest.qWait(420)
    app.processEvents()
    assert window.dock_animation.state() == QAbstractAnimation.State.Stopped
    assert not window.body_effect.isEnabled()


def test_dock_grows_from_top_edge_and_fold_returns_to_small_bar(dock):
    app, window = dock
    area = window.screen().availableGeometry()
    assert window.width() == 260 and window.height() == 32
    sizes = []
    window.geometry_animation.valueChanged.connect(lambda rect: sizes.append(rect.height()))
    window.reveal()
    settle(app, window)
    assert any(32 < height < 460 for height in sizes)
    assert window.y() == area.top()
    assert abs(window.geometry().center().x() - area.center().x()) <= 1
    assert window.width() == 560 and window.height() == 460
    assert window.prompt.hasFocus()
    QTest.keyClick(window.prompt, Qt.Key.Key_Escape)
    settle(app, window)
    assert not window.expanded and not window.body.isVisible()
    assert not window.header_actions.isVisible()
    assert window.width() == 260 and window.height() == 32
    assert not window.timer.isActive()


def test_reversing_motion_preserves_target_size_and_draft(dock):
    app, window = dock
    window.reveal()
    window.prompt.setPlainText("Keep this draft when I fold the dock")
    QTest.qWait(70)
    window.collapse()
    QTest.qWait(45)
    window.reveal()
    settle(app, window)
    assert window.width() == 560 and window.height() == 460
    assert window.prompt.toPlainText().startswith("Keep this draft")
    window.resize(470, 520)
    window.collapse()
    settle(app, window)
    window.reveal()
    settle(app, window)
    assert window.width() == 470 and window.height() == 520


def test_reduced_motion_and_keyboard_controls_work_without_animation(dock):
    app, window = dock
    window.settings.setValue("reduce_motion", True)
    window.reveal()
    assert window.height() == 460
    assert window.dock_animation.state() == QAbstractAnimation.State.Stopped
    assert not window.body_effect.isEnabled()
    buttons = {button.accessibleName(): button for button in window.findChildren(QPushButton)}
    assert {"New chat", "Conversation history", "Settings", "Read screen", "Send message"} <= buttons.keys()
    window.attachments = ["synthetic-selected-file"]
    QTest.mouseClick(buttons["Read screen"], Qt.MouseButton.LeftButton)
    assert window.prompt.toPlainText() == "Read my screen"
    assert window.attachments == [] and window.process is None
    window.collapse()
    assert window.height() == 32


def test_hover_and_pin_do_not_steal_focus_or_discard_input(dock, monkeypatch):
    app, window = dock
    window.settings.setValue("reduce_motion", True)
    window.expand(False)
    window.prompt.setPlainText("A longer note")
    window.pinned = True
    window.auto_collapse()
    assert window.expanded
    window.pinned = False
    monkeypatch.setattr(window, "underMouse", lambda: False)
    monkeypatch.setattr(window, "isActiveWindow", lambda: False)
    window.auto_collapse()
    assert not window.expanded
    window.reveal()
    assert window.prompt.toPlainText() == "A longer note"


def test_pending_hover_is_cancelled_by_explicit_fold(dock):
    app, window = dock
    window.hover_timer.start(50)
    window.collapse()
    settle(app, window)
    assert not window.expanded and not window.hover_timer.isActive()


def test_persisted_pin_does_not_call_uninitialized_timers(tmp_path):
    from PySide6.QtCore import QSettings
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / "desktop.ini"), QSettings.Format.IniFormat)
    settings.setValue("dock_pinned", True)
    settings.sync()
    window = DockWindow(tmp_path)
    assert window.pinned and window.pin.isChecked()
    window.shutdown()
    window.deleteLater()
    app.processEvents()
