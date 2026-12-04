"""Native interaction checks for interrupted dock transitions and idle work."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QAbstractAnimation, QCoreApplication, QEvent, QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QPushButton, QWidget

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
    assert window.width() == 44 and window.height() == 30
    sizes = []
    window.reveal_animation.valueChanged.connect(lambda _: sizes.append((window.width(), window.handle.width())))
    window.reveal()
    assert not window.prompt.isHidden(), "Opening motion must not block immediate typing"
    settle(app, window)
    assert all(width == 380 for width, _ in sizes), "Text layout must stay stable while opening"
    assert any(44 < handle_width < 380 for _, handle_width in sizes)
    assert window.y() == area.top()
    assert abs(window.geometry().center().x() - area.center().x()) <= 1
    assert window.width() == 380 and window.height() == 480
    assert window.handle.height() == 48
    assert window.prompt.mapToGlobal(QPoint()).y() < window.body.mapToGlobal(QPoint()).y()
    assert window.prompt.hasFocus()
    from PySide6.QtGui import QPalette
    assert window.prompt.palette().color(QPalette.ColorRole.PlaceholderText).alpha() == 255
    QTest.keyClick(window.prompt, Qt.Key.Key_Escape)
    settle(app, window)
    assert not window.expanded and not window.body.isVisible()
    assert not window.header_actions.isVisible()
    assert window.width() == 44 and window.height() == 30
    assert window.handle.size() == window.size()
    assert not window.timer.isActive()
    assert not window.controls_effect.isEnabled()


def test_reversing_motion_preserves_target_size_and_draft(dock):
    app, window = dock
    window.reveal()
    window.prompt.setPlainText("Keep this draft when I fold the dock")
    QTest.qWait(70)
    before_reverse = window._reveal_progress
    window.collapse()
    assert window._reveal_progress == before_reverse, "Configuring a reverse must not render endpoint frames"
    QTest.qWait(45)
    before_reverse = window._reveal_progress
    window.reveal()
    assert window._reveal_progress == before_reverse
    settle(app, window)
    assert window.width() == 380 and window.height() == 480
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
    assert window.height() == 480
    assert window.dock_animation.state() == QAbstractAnimation.State.Stopped
    assert not window.body_effect.isEnabled()
    buttons = {button.accessibleName(): button for button in window.findChildren(QPushButton)}
    assert {"Sweep options", "Conversation history", "Change conversation size", "Send message"} <= buttons.keys()
    options = {action.text(): action for action in window.options_button.menu().actions()}
    assert {"New chat", "Conversation history", "Settings", "Keep chat expanded"} <= options.keys()
    window.attachments = ["synthetic-selected-file"]
    next(action for action in window.add_button.menu().actions() if action.text() == "Read my screen").trigger()
    assert window.prompt.toPlainText() == "Read my screen"
    assert window.attachments == [] and window.process is None
    window.collapse()
    assert window.height() == 30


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
    monkeypatch.setattr(window.handle, "isActiveWindow", lambda: False)
    monkeypatch.setattr(window.handle, "underMouse", lambda: False)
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


def test_owl_gesture_stops_and_hidden_or_reduced_ui_never_idles(dock):
    app, window = dock
    neutral = window.owl.grab().toImage()
    window.owl._idle_gesture()
    assert window.owl._motion.state() == QAbstractAnimation.State.Running
    window.owl._motion.setCurrentTime(460)
    assert window.owl.grab().toImage() != neutral, "The gesture must visibly change the vector"
    QTest.qWait(1000)
    assert window.owl._motion.state() == QAbstractAnimation.State.Stopped
    assert window.owl._gesture == 0
    assert window.owl._idle.remainingTime() > 40000
    window.hide()
    assert not window.owl._idle.isActive()
    window.show()
    window.settings.setValue("reduce_motion", True)
    window.apply_appearance()
    assert not window.owl._idle.isActive()
    window.owl._idle_gesture()
    assert window.owl._motion.state() == QAbstractAnimation.State.Stopped


def test_hover_setting_and_appearance_preferences_persist(dock, monkeypatch):
    from PySide6.QtWidgets import QCheckBox, QDialog, QDialogButtonBox, QTabWidget
    app, window = dock
    def save(dialog):
        tabs = dialog.findChild(QTabWidget, "settingsPages")
        assert [tabs.tabText(i) for i in range(tabs.count())] == ["Appearance", "Intelligence", "Privacy"]
        for control in dialog.findChildren(QCheckBox):
            if control.text() in {"Show notch controls on hover", "Let the owl blink and move occasionally"}:
                control.setChecked(False)
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Save).click()
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(QDialog, "exec", save)
    window.show_settings()
    assert not window.settings.value("open_on_hover", True, type=bool)
    assert not window.owl._idle.isActive()
    window.collapse()
    window._hover_suppressed = False
    from PySide6.QtGui import QEnterEvent
    window.enterEvent(QEnterEvent(QPoint(), QPoint(), QPoint()))
    assert not window.hover_timer.isActive()


def test_hover_reveals_only_small_controls_without_focus(dock, monkeypatch):
    app, window = dock
    monkeypatch.setattr(window, "underMouse", lambda: True)
    window._hover_expand()
    settle(app, window)
    assert window.width() == 136 and window.height() == 30
    assert not window.expanded and not window.prompt.isVisible()
    assert window.peek_actions.isVisible() and not window.body.isVisible()


def test_floating_bubbles_leave_empty_desktop_outside_native_hit_region(dock):
    app, window = dock
    window.reveal()
    settle(app, window)
    window.transcript.render([{"role": "assistant", "text": "Hey, how are you?"},
                              {"role": "user", "text": "hello"}])
    QTest.qWait(80)
    cards = [window.transcript.findChild(QWidget, name) for name in ("assistantMessage", "userMessage")]
    for card in cards:
        assert window.mask().contains(card.mapTo(window, card.rect().center()))
    assert not window.mask().contains(QPoint(180, 300))
    assert not window.mask().contains(cards[0].mapTo(window, QPoint(300, 18)))
    assert window.handle.isWindow()  # Only this tiny surface receives acrylic.
    window.hide()
    assert not window.handle.isVisible()
    window.show()
    assert window.handle.isVisible()


def test_fold_moves_messages_upward_without_reflow(dock):
    app, window = dock
    window.reveal()
    settle(app, window)
    window.transcript.render([{"role": "assistant", "text": "A reply that stays the same width as it folds away."}])
    QTest.qWait(50)
    card = window.transcript.findChild(QWidget, "assistantMessage")
    before_y, before_width = window.body.y(), card.width()
    window.collapse()
    window.dock_animation.setCurrentTime(100)
    assert window.body.y() < before_y
    assert card.width() == before_width
    assert 0 < window.body_effect.opacity() < 1
    assert window.controls_effect.opacity() == 0, "Controls fade before the notch narrows"
    assert before_y - window.body.y() <= 32
    settle(app, window)


def test_opening_long_conversation_keeps_wrap_and_scroll_stable(dock):
    app, window = dock
    window.reveal()
    settle(app, window)
    window.transcript.render([{"role": "assistant", "text": "Readable text with stable wrapping. " * 70}])
    QTest.qWait(50)
    card = window.transcript.findChild(QWidget, "assistantMessage")
    width = card.width()
    window.collapse()
    settle(app, window)
    window.reveal()
    for elapsed in (0, 40, 80, 120, 180, 239):
        window.dock_animation.setCurrentTime(elapsed)
        app.processEvents()
        assert card.width() == width
        assert window.transcript.horizontalScrollBar().maximum() == 0
        assert not window.prompt.isHidden()
    settle(app, window)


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
