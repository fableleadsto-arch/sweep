"""Native notch and floating conversation geometry, with finite reveal motion.

The window region is the union of the visible surfaces, never the transcript's
bounding rectangle. Windows therefore passes clicks through the empty desktop
between messages. An owned tool window confines native acrylic to the notch;
there is no desktop screenshot, browser host or continuous rendering loop.
"""
from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QEvent,
    QParallelAnimationGroup,
    QPoint,
    QPropertyAnimation,
    QRect,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
)
from PySide6.QtGui import QPainterPathStroker, QRegion
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLayout,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .appearance import GlassSurface, surface_path
from .owl import Owl
from .presentation import ChatTranscript


def rounded_region(rect, radius=17, tail=None, *, top_flush=False):
    path = surface_path(QRectF(rect).adjusted(.5, .5, -.5, -.5), radius,
                        tail=tail, top_flush=top_flush)
    # Native regions are binary. Include the antialiased fringe instead of
    # clipping half-covered pixels off the painted circular corners.
    fringe = QPainterPathStroker()
    fringe.setWidth(2)
    path = path.united(fringe.createStroke(path))
    return QRegion(path.toFillPolygon().toPolygon())


class NotchShell:
    REST_SIZE = (44, 30)
    PEEK_SIZE = (136, 30)
    OPEN_SIZE = (380, 480)

    def build_notch(self, input_type):
        self._reveal_progress = 0.0
        self._peeking = False
        self._layout_busy = False
        self._opening_from_width = self.REST_SIZE[0]
        self._open_bar_height = 48
        self._reveal_distance = 32
        self._focus_after_reveal = False
        self.frame = QWidget()
        self.frame.setObjectName("dock")
        self.frame.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setCentralWidget(self.frame)
        self.handle = GlassSurface(self.frame)
        # Acrylic ignores the nonrectangular window region on current Windows.
        # Confine it to a separate, owned notch window; the message overlay has
        # no native backdrop, so gaps remain truly clear and click-through.
        self.handle.setWindowFlags(Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.handle.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.handle.setObjectName("handle")
        self.composer = self.handle
        layout = QVBoxLayout(self.handle)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        layout.setContentsMargins(10, 5, 10, 7)
        layout.setSpacing(3)
        self.top_row = QWidget()
        row = QHBoxLayout(self.top_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(2)
        self.open_button = QPushButton()
        self.open_button.setObjectName("owlButton")
        self.open_button.setFixedSize(24, 24)
        self.open_button.setAccessibleName("Open Sweep conversation")
        self.open_button.setToolTip("Sweep · Ctrl+Alt+Space")
        self.open_button.clicked.connect(self.reveal)
        self.owl = Owl(self.open_button)
        self.owl.setFixedSize(24, 24)
        self.owl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        row.addWidget(self.open_button)
        self.input_controls = QWidget()
        input_row = QHBoxLayout(self.input_controls)
        input_row.setContentsMargins(0, 0, 0, 0)
        input_row.setSpacing(2)
        self.controls_effect = QGraphicsOpacityEffect(self.input_controls)
        self.input_controls.setGraphicsEffect(self.controls_effect)
        self.controls_effect.setEnabled(False)
        self.prompt = input_type()
        self.prompt.setObjectName("messageInput")
        self.prompt.setAccessibleName("Message Sweep")
        self.prompt.setPlaceholderText("Ask Sweep")
        self.prompt.setFixedHeight(28)
        self.prompt.setMinimumWidth(40)
        self.prompt.setTabChangesFocus(True)
        self.prompt.document().setDocumentMargin(0)
        self.prompt.submitted.connect(self.submit)
        self.prompt.textChanged.connect(self.update_composer)
        self.prompt.resized.connect(self.update_composer)
        input_row.addWidget(self.prompt, 1)
        self.header_actions = QWidget()
        actions = QHBoxLayout(self.header_actions)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(0)
        self.fold_button = self.icon_button("back", "Collapse Sweep (Esc)", self.collapse)
        actions.addWidget(self.fold_button)
        self.add_button = self.icon_button("plus", "Add to conversation", None)
        add_menu = QMenu(self.add_button)
        add_menu.addAction("Attach files…", self.choose_file)
        add_menu.addAction("Read my screen", self.prepare_screen_request)
        add_menu.addSeparator()
        add_menu.addAction("New chat", self.new_workspace)
        self.add_button.setMenu(add_menu)
        actions.addWidget(self.add_button)
        self.options_button = self.icon_button("grid", "Sweep options", None)
        options = QMenu(self.options_button)
        options.addAction("Conversation history", self.show_history)
        options.addAction("Settings", self.show_settings)
        self.pin = options.addAction("Keep chat expanded")
        self.pin.setCheckable(True)
        self.pin.toggled.connect(self.toggle_pin)
        options.addSeparator()
        options.addAction("New chat", self.new_workspace)
        self.options_button.setMenu(options)
        actions.addWidget(self.options_button)
        self.size_button = self.icon_button("expand", "Change conversation size", self.toggle_size)
        actions.addWidget(self.size_button)
        self.cancel_button = self.icon_button("stop", "Stop response", self.cancel_task)
        self.cancel_button.setEnabled(False)
        self.cancel_button.hide()
        actions.addWidget(self.cancel_button)
        self.run_button = self.icon_button("send", "Send message", self.submit)
        self.run_button.setObjectName("sendButton")
        self.run_button.setEnabled(False)
        actions.addWidget(self.run_button)
        input_row.addWidget(self.header_actions)
        row.addWidget(self.input_controls, 1)
        self.peek_actions = QWidget()
        peek = QHBoxLayout(self.peek_actions)
        peek.setContentsMargins(0, 0, 0, 0)
        peek.setSpacing(2)
        peek_options = self.icon_button("grid", "Sweep options", None)
        peek_options.setMenu(options)
        peek.addWidget(peek_options)
        peek.addWidget(self.icon_button("chat", "Open chat", self.reveal))
        peek.addWidget(self.icon_button("history", "Conversation history", self.show_history))
        row.addWidget(self.peek_actions)
        row.addStretch(0)  # Keep the owl left-aligned while the controls fold away.
        layout.addWidget(self.top_row)
        self.attachment_preview = QLabel()
        self.attachment_preview.setAccessibleName("Selected attachment preview")
        self.attachment_preview.hide()
        layout.addWidget(self.attachment_preview)
        attachment_row = QHBoxLayout()
        self.attachment_label = QLabel()
        self.attachment_label.setObjectName("attachmentCaption")
        self.attachment_label.hide()
        attachment_row.addWidget(self.attachment_label, 1)
        self.clear_attachment_button = self.icon_button("close", "Remove attached files", self.clear_attachment)
        self.clear_attachment_button.hide()
        attachment_row.addWidget(self.clear_attachment_button)
        layout.addLayout(attachment_row)
        self.status = QLabel(self.frame)
        self.status.hide()
        # Retain the engine's title/detail contract without adding a second bar.
        self.conversation_title = QLabel(self.frame)
        self.conversation_detail = QLabel(self.frame)
        self.conversation_title.hide()
        self.conversation_detail.hide()
        self.body = QWidget(self.frame)
        self.body.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        body = QVBoxLayout(self.body)
        body.setContentsMargins(0, 0, 0, 0)
        self.transcript = ChatTranscript()
        self.transcript.anchorClicked.connect(self.chat_link)
        self.transcript.exampleRequested.connect(self.use_example)
        body.addWidget(self.transcript)
        self.body_effect = QGraphicsOpacityEffect(self.body)
        self.body.setGraphicsEffect(self.body_effect)
        self.body_effect.setEnabled(False)
        self.geometry_animation = QPropertyAnimation(self, b"geometry", self)
        self.geometry_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.geometry_animation.finished.connect(self.handle.resume_backdrop)
        self.reveal_animation = QVariantAnimation(self)
        self.reveal_animation.setEasingCurve(QEasingCurve.Type.InOutCubic)
        self.reveal_animation.valueChanged.connect(self._reveal_frame)
        self.dock_animation = QParallelAnimationGroup(self)
        self.dock_animation.addAnimation(self.geometry_animation)
        self.dock_animation.addAnimation(self.reveal_animation)
        self.dock_animation.finished.connect(self._finish_transition)
        self._mask_timer = QTimer(self)
        self._mask_timer.setSingleShot(True)
        self._mask_timer.timeout.connect(self._update_surface_mask)
        self.transcript.surfacesChanged.connect(self._queue_surface_mask)
        self.transcript.verticalScrollBar().valueChanged.connect(self._queue_surface_mask)
        self.transcript.content.installEventFilter(self)
        self.handle.installEventFilter(self)
        self._set_controls(False)

    def _set_controls(self, opened):
        self.input_controls.setVisible(opened)
        self.prompt.setVisible(opened)
        self.header_actions.setVisible(opened)
        self.peek_actions.setVisible(not opened and self._peeking)
        self.handle.layout().setContentsMargins(10 if opened else 9, 5 if opened else 3,
                                                10 if opened else 9, 7 if opened else 3)
        self.handle.layout().setSpacing(3 if opened else 0)
        self.attachment_label.setVisible(opened and bool(self.attachments))
        self.clear_attachment_button.setVisible(opened and bool(self.attachments))
        self.attachment_preview.setVisible(opened and bool(self.attachment_preview.pixmap())
                                           and not self.attachment_preview.pixmap().isNull())

    def update_composer(self):
        if not hasattr(self, "run_button"):
            return
        self.run_button.setEnabled(bool(self.prompt.toPlainText().strip() or self.attachments))
        lines = min(5, max(1, int(self.prompt.document().documentLayout().documentSize().height())))
        height = max(28, 6 + lines * self.prompt.fontMetrics().lineSpacing())
        if self.prompt.height() != height:
            self.prompt.setFixedHeight(height)
        self._layout_surfaces()

    def _layout_surfaces(self):
        if self._layout_busy or not hasattr(self, "body_effect"):
            return
        self._layout_busy = True
        try:
            progress = self._reveal_progress
            bar_progress = min(1.0, progress / .7)
            width = round(self._opening_from_width + (self.width() - self._opening_from_width) * bar_progress)
            # The composer retains its final layout while its native surface
            # reveals it. Neither the prompt nor message text is squeezed.
            moving = self.expanded or self.dock_animation.state() == QAbstractAnimation.State.Running
            row_width = max(24, self.width() - (20 if moving else 18))
            if self.top_row.width() != row_width:
                self.top_row.setFixedWidth(row_width)
            opened_height = max(48, self.handle.layout().sizeHint().height()) if self.expanded else self._open_bar_height
            height = round(30 + (opened_height - 30) * bar_progress)
            if not self.expanded and self.dock_animation.state() == QAbstractAnimation.State.Stopped:
                width, height = self.width(), 30
            self._bar_rect = QRect((self.width() - width) // 2, 0, width, height)
            self.handle.setGeometry(QRect(self.mapToGlobal(self._bar_rect.topLeft()), self._bar_rect.size()))
            notch_region = rounded_region(self.handle.rect(), min(20, height / 2), top_flush=True)
            if self.handle.mask() != notch_region:
                self.handle.setMask(notch_region)
            self.handle.set_compact(progress < .5)
            self._open_bar_height = opened_height
            # A short upward slide keeps long histories from flying across the
            # screen. Text stays at its final width for the entire transition.
            top = opened_height + 8 - round((1 - progress) * self._reveal_distance)
            self.body.setGeometry(0, top, self.width(), max(1, self.height() - opened_height - 10))
            self.handle.raise_()
            self._queue_surface_mask()
        finally:
            self._layout_busy = False

    def _reveal_frame(self, value):
        self._reveal_progress = float(value)
        # Fade controls continuously, rather than popping them on at a threshold.
        # The input remains focusable so hotkey users can type immediately.
        self.controls_effect.setOpacity(max(0.0, min(1.0, (self._reveal_progress - .7) / .3)))
        self.body_effect.setOpacity(max(0.0, min(1.0, (self._reveal_progress - .15) / .85)))
        self._layout_surfaces()
        self._update_surface_mask()

    def _queue_surface_mask(self, *_):
        if hasattr(self, "_mask_timer"):
            self._mask_timer.start(0)

    def _update_surface_mask(self):
        if not hasattr(self, "handle"):
            return
        self._mask_timer.stop()
        # Keep top shoulders square at the screen edge, round the lower edge.
        rect = self._bar_rect
        region = rounded_region(rect, min(20, rect.height() / 2), top_flush=True)
        if self.body.isVisible() and self._reveal_progress > .01:
            viewport = self.transcript.viewport()
            view_rect = QRect(viewport.mapTo(self, QPoint()), viewport.size())
            clip = QRegion(view_rect.intersected(QRect(0, rect.bottom() + 1, self.width(), self.height())))
            for surface in self.transcript.floating_surfaces():
                if surface.isVisible():
                    bounds = QRect(surface.mapTo(self, QPoint()), surface.size())
                    tail = ("right" if surface.objectName() == "userMessage" else
                            "left" if surface.objectName() == "assistantMessage" and surface.property("conversation") else None)
                    radius = 13 if surface.objectName() == "suggestion" else 17
                    region |= rounded_region(bounds, radius, tail) & clip
            bar = self.transcript.verticalScrollBar()
            if bar.isVisible():
                region |= rounded_region(QRect(bar.mapTo(self, QPoint()), bar.size()), 3) & clip
        if self.mask() != region:
            self.setMask(region)

    def eventFilter(self, watched, event):
        if event.type() in {QEvent.Type.LayoutRequest, QEvent.Type.Resize}:
            self._queue_surface_mask()
        if watched is getattr(self, "handle", None):
            if event.type() == QEvent.Type.Enter:
                self.enterEvent(event)
            elif event.type() == QEvent.Type.Leave:
                self.leaveEvent(event)
            elif event.type() == QEvent.Type.Close and not self.closing:
                self.collapse()
                event.ignore()
                return True
            elif event.type() == QEvent.Type.MouseButtonPress:
                self.mousePressEvent(event)
            elif event.type() == QEvent.Type.MouseMove:
                self.mouseMoveEvent(event)
            elif event.type() == QEvent.Type.MouseButtonRelease:
                self.mouseReleaseEvent(event)
        return super().eventFilter(watched, event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "_open_bar_height"):
            self._layout_surfaces()

    def moveEvent(self, event):
        super().moveEvent(event)
        if hasattr(self, "_bar_rect"):
            self.handle.move(self.mapToGlobal(self._bar_rect.topLeft()))

    def _target_geometry(self, width, height, screen=None):
        screen = screen or QApplication.screenAt(self.pos()) or QApplication.primaryScreen()
        area = screen.availableGeometry()
        width, height = min(width, area.width()), min(height, area.height())
        return QRect(area.x() + (area.width() - width) // 2, area.y(), width, height)

    def _transition(self, target, opening):
        self.dock_animation.stop()
        self.geometry_animation.stop()
        if not self.motion_reduced() and self.isVisible():
            self.handle.pause_backdrop()
        self.setMinimumSize(*self.REST_SIZE)
        self.setMaximumSize(16777215, 16777215)
        if opening:
            # Allocate the transparent overlay once. Animating its geometry
            # caused per-frame text wrapping, scrollbar changes and Qt relayouts.
            self.setGeometry(target)
            self._set_controls(True)
            self.body.show()
        if self.motion_reduced() or not self.isVisible():
            self.setGeometry(target)
            self._reveal_progress = 1.0 if opening else 0.0
            self._finish_transition()
            return
        self.body_effect.setEnabled(True)
        self.controls_effect.setEnabled(True)
        self._reveal_frame(self._reveal_progress)
        self.geometry_animation.setStartValue(self.geometry())
        # Keep message widths stable during folding, so prose doesn't reflow
        # while it moves. Only the notch shrinks; the window contracts at rest.
        self.geometry_animation.setEndValue(self.geometry())
        # QVariantAnimation emits valueChanged while its endpoints/duration are
        # being configured, even when stopped. Do not render those phantom
        # frames: they briefly snapped the notch to an endpoint on reversal.
        self.reveal_animation.blockSignals(True)
        self.reveal_animation.setStartValue(self._reveal_progress)
        self.reveal_animation.setEndValue(1.0 if opening else 0.0)
        self.geometry_animation.setDuration(240 if opening else 200)
        self.reveal_animation.setDuration(240 if opening else 200)
        self.reveal_animation.setCurrentTime(0)
        self.reveal_animation.blockSignals(False)
        self.dock_animation.start()

    def _finish_transition(self):
        self._reveal_progress = 1.0 if self.expanded else 0.0
        self.body_effect.setOpacity(1)
        self.body_effect.setEnabled(False)
        self.controls_effect.setOpacity(1)
        self.controls_effect.setEnabled(False)
        self.body.setVisible(self.expanded)
        self._set_controls(self.expanded)
        if self.expanded:
            self.setMinimumSize(360, 180)
            if self._focus_after_reveal and self.handle.isActiveWindow():
                self.prompt.setFocus()
        else:
            self.setGeometry(self._target_geometry(*(self.PEEK_SIZE if self._peeking else self.REST_SIZE)))
            if not self.underMouse() and not self.handle.underMouse():
                self._hover_suppressed = False
        self._layout_surfaces()
        self._update_surface_mask()
        self.handle.resume_backdrop()
        self._focus_after_reveal = False

    def expand(self, focus=True):
        self._focus_after_reveal = bool(focus)
        self._hover_suppressed = False
        self.collapse_timer.stop()
        self.hover_timer.stop()
        if not self.expanded:
            if self._reveal_progress == 0:
                self._opening_from_width = self.width()
            self.expanded = True
            self._peeking = False
            width = self.settings.value("notch_width", self.OPEN_SIZE[0], type=int)
            height = self.settings.value("notch_height", self.OPEN_SIZE[1], type=int)
            target = self._target_geometry(max(360, width), max(180, height))
            self._expanded_size = target.size()
            self._transition(target, True)
        self.show()
        if focus:
            self.raise_()
            self.handle.raise_()
            self.handle.activateWindow()
            self.prompt.setFocus()

    def collapse(self, *, manual=True):
        if hasattr(self, "hover_timer"):
            self.hover_timer.stop()
            self.collapse_timer.stop()
        if self.expanded:
            size = self._expanded_size if self.dock_animation.state() == QAbstractAnimation.State.Running else self.size()
            self.settings.setValue("notch_width", size.width())
            self.settings.setValue("notch_height", size.height())
            self._reveal_distance = 32
        self.expanded = False
        self._peeking = False
        if manual:
            self._hover_suppressed = True
        self._transition(self._target_geometry(*self.REST_SIZE), False)

    def _hover_expand(self):
        if (not self._hover_suppressed and not self.expanded and (self.underMouse() or self.handle.underMouse())
                and QApplication.activeModalWidget() is None):
            self._peeking = True
            self._set_controls(False)
            self.geometry_animation.setDuration(180)
            self.geometry_animation.setStartValue(self.geometry())
            self.geometry_animation.setEndValue(self._target_geometry(*self.PEEK_SIZE))
            if self.motion_reduced():
                self.setGeometry(self.geometry_animation.endValue())
            else:
                self.handle.pause_backdrop()
                self.geometry_animation.start()
            self._layout_surfaces()

    def toggle_size(self):
        self.expand(False)
        self.dock_animation.stop()
        self._finish_transition()
        large = self.width() < 500
        self.setGeometry(self._target_geometry(600 if large else 380, 640 if large else 480))
        self._expanded_size = self.size()
        self.settings.setValue("notch_width", self.width())
        self.settings.setValue("notch_height", self.height())
