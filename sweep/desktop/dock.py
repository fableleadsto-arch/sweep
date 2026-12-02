"""A compact native chat dock; the existing worker queue stays behind the chat."""
from __future__ import annotations

import shutil
from pathlib import Path

from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QParallelAnimationGroup,
    QPropertyAnimation,
    QRect,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import QColor, QKeySequence, QPalette, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizeGrip,
    QTableWidget,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .appearance import (
    GlassSurface,
    configure_window_glass,
    dock_style,
    icon,
    system_visual_preferences,
)
from .chat import ChatStore, result_text, understand, validate_proposal
from .owl import Owl
from .platform import set_startup, startup_enabled
from .presentation import ChatTranscript, granted_thumbnail, public_source
from .providers import load_config, save_config
from .recovery import recovery_sources, validate_selection
from .window import SweepWindow, label


class ChatInput(QPlainTextEdit):
    submitted = Signal()
    resized = Signal()

    def keyPressEvent(self, event):
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter} and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
            event.accept()
        else:
            super().keyPressEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.resized.emit()


class DockWindow(SweepWindow):
    def __init__(self, root: Path):
        self.chat_store = ChatStore(root)
        self.attachments = []
        self.expanded = False
        self._drag_offset = None
        self.thread_id = None
        self._task_threads = {}
        self._scroll_to_latest = True
        self._preview_cache = {}
        self._response_previews = {}
        self._screen_capture_pending = None
        self._glass_configured = False
        self._visual_preferences = system_visual_preferences()
        self._expanded_size = None
        self._hover_suppressed = False
        super().__init__(root)
        self.setWindowTitle("Sweep")
        self.setStyleSheet(dock_style(self._visual_preferences))
        self.setMinimumSize(260, 32)
        self.timer.stop()  # Worker polling is needed only while a task is running.
        self.pinned = self.settings.value("dock_pinned", False, type=bool)
        self.pin.blockSignals(True)
        self.pin.setChecked(self.pinned)
        self.pin.blockSignals(False)
        threads = self.chat_store.list()
        saved = self.settings.value("active_chat", "")
        self.thread_id = next((thread["id"] for thread in threads if thread["id"] == saved), None)
        if not self.thread_id:
            self.thread_id = threads[0]["id"] if threads else self.chat_store.create()["id"]
        self.settings.setValue("active_chat", self.thread_id)
        self.hover_timer = QTimer(self)
        self.hover_timer.setSingleShot(True)
        self.hover_timer.timeout.connect(self._hover_expand)
        self.collapse_timer = QTimer(self)
        self.collapse_timer.setSingleShot(True)
        self.collapse_timer.timeout.connect(self.auto_collapse)
        QShortcut(QKeySequence("Escape"), self, activated=self.collapse)
        self.collapse(manual=False)
        self.refresh_chat()

    def build_ui(self):
        # Set native styles before the base class creates the window handle for
        # the global shortcut. Changing them afterwards leaves stale Windows
        # frame margins on the first show and invalidates hotkey registration.
        self.setWindowFlags(Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        # Keep the tested task engine's detail widgets internal; chat is the only visible workspace.
        hidden = QWidget(self)
        hidden.hide()
        self.history = QListWidget(hidden)
        self.retry_button = QPushButton(hidden)
        self.cancel_queued_button = QPushButton(hidden)
        self.queue_summary = QLabel(hidden)
        self.result_view = QTextBrowser(hidden)
        self.sources = QListWidget(hidden)
        self.table = QTableWidget(hidden)
        self.image_view = QLabel(hidden)
        self.tabs = QTabWidget(hidden)
        for widget in (self.result_view, self.sources, self.table, self.image_view):
            self.tabs.addTab(widget, "")
        self.activity = QListWidget(hidden)
        self.activity_summary = QLabel(hidden)
        self.export_button = QPushButton(hidden)
        self.shortcut_label = QLabel(hidden)
        self.mode = QComboBox(hidden)
        self.mode.addItem("Automatic", "auto")

        self.frame = GlassSurface()
        self.frame.setObjectName("dock")
        outer = QVBoxLayout(self.frame)
        outer.setContentsMargins(6, 3, 6, 6)
        outer.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        outer.setSpacing(0)
        self.setCentralWidget(self.frame)
        self.handle = QFrame()
        self.handle.setObjectName("handle")
        self.handle.setFixedHeight(29)
        header = QHBoxLayout(self.handle)
        header.setContentsMargins(9, 0, 3, 0)
        header.setSpacing(4)
        self.owl = Owl()
        self.owl.setFixedSize(22, 22)
        header.addWidget(self.owl)
        self.open_button = QPushButton("sweep")
        self.open_button.setObjectName("dockBrand")
        self.open_button.setToolTip("Open Sweep · Ctrl+Alt+Space")
        self.open_button.setAccessibleName("Open Sweep conversation")
        self.open_button.clicked.connect(self.reveal)
        header.addWidget(self.open_button)
        header.addStretch(1)
        self.header_actions = QWidget()
        actions = QHBoxLayout(self.header_actions)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.setSpacing(2)
        for name, tip, callback in (("plus", "New chat", self.new_workspace),
                                     ("history", "Conversation history", self.show_history),
                                     ("settings", "Settings", self.show_settings)):
            button = self.icon_button(name, tip, callback)
            actions.addWidget(button)
        self.pin = self.icon_button("pin", "Keep chat expanded", None)
        self.pin.setCheckable(True)
        self.pin.toggled.connect(self.toggle_pin)
        actions.addWidget(self.pin)
        actions.addWidget(self.icon_button("collapse", "Collapse Sweep (Esc)", self.collapse))
        header.addWidget(self.header_actions)
        outer.addWidget(self.handle)
        self.body = QWidget()
        body = QVBoxLayout(self.body)
        body.setContentsMargins(10, 8, 10, 4)
        body.setSpacing(10)
        self.conversation_title = label("New conversation", "conversationTitle")
        self.conversation_title.setTextFormat(Qt.TextFormat.PlainText)
        self.conversation_title.setWordWrap(True)
        self.conversation_title.setMaximumHeight(24)
        self.conversation_title.setWordWrap(False)
        body.addWidget(self.conversation_title)
        self.conversation_detail = label("On this device · Ready when you are", "conversationDetail")
        self.conversation_detail.setWordWrap(False)
        body.addWidget(self.conversation_detail)
        self.transcript = ChatTranscript()
        self.transcript.anchorClicked.connect(self.chat_link)
        self.transcript.exampleRequested.connect(self.use_example)
        body.addWidget(self.transcript, 1)
        composer = QFrame()
        self.composer = composer
        composer.setObjectName("composer")
        composer_layout = QVBoxLayout(composer)
        composer_layout.setContentsMargins(7, 5, 7, 5)
        composer_layout.setSpacing(6)
        body.addWidget(composer)
        self.attachment_preview = QLabel()
        self.attachment_preview.setAccessibleName("Selected attachment preview")
        self.attachment_preview.hide()
        composer_layout.addWidget(self.attachment_preview)
        self.attachment_label = label("", "muted")
        self.attachment_label.hide()
        attachment_row = QHBoxLayout()
        attachment_row.addWidget(self.attachment_label, 1)
        self.clear_attachment_button = QPushButton("Remove")
        self.clear_attachment_button.setAccessibleName("Remove attached files")
        self.clear_attachment_button.clicked.connect(self.clear_attachment)
        self.clear_attachment_button.hide()
        attachment_row.addWidget(self.clear_attachment_button)
        composer_layout.addLayout(attachment_row)
        self.prompt = ChatInput()
        self.prompt.setAccessibleName("Message Sweep")
        self.prompt.setPlaceholderText("Message Sweep…")
        self.prompt.setObjectName("messageInput")
        self.prompt.setFixedHeight(40)
        self.prompt.submitted.connect(self.submit)
        row = QHBoxLayout()
        attach = self.icon_button("attach", "Attach files (Ctrl+O)", self.choose_file)
        row.addWidget(attach)
        screen = self.icon_button("screen", "Read screen", self.prepare_screen_request)
        screen.setToolTip("Read visible text on your primary display once, with your permission")
        row.addWidget(screen)
        row.addWidget(self.prompt, 1)
        self.status = label("Local processing", "muted")
        self.status.hide()  # Progress is already shown in each task card.
        self.cancel_button = self.icon_button("stop", "Stop response", self.cancel_task)
        self.cancel_button.setEnabled(False)
        row.addWidget(self.cancel_button)
        self.run_button = self.icon_button("send", "Send message", self.submit)
        self.run_button.setObjectName("sendButton")
        self.run_button.setIcon(icon("send", "#232327"))
        self.prompt.textChanged.connect(self.update_composer)
        self.prompt.resized.connect(self.update_composer)
        self.run_button.setEnabled(False)
        row.addWidget(self.run_button)
        composer_layout.addLayout(row)
        footer = QHBoxLayout()
        hint = label("Enter to send · Shift+Enter for a new line", "composerHint")
        hint.setWordWrap(True)
        hint.setToolTip("Ctrl+Alt+Space opens Sweep from other apps")
        footer.addWidget(hint, 1)
        footer.addWidget(QSizeGrip(self))
        body.addLayout(footer)
        outer.addWidget(self.body, 1)
        self.body_effect = QGraphicsOpacityEffect(self.body)
        self.body.setGraphicsEffect(self.body_effect)
        self.body_effect.setOpacity(1)
        self.body_effect.setEnabled(False)
        self.reveal_animation = QPropertyAnimation(self.body_effect, b"opacity", self)
        self.reveal_animation.setDuration(320)
        self.reveal_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.geometry_animation = QPropertyAnimation(self, b"geometry", self)
        self.geometry_animation.setDuration(360)
        self.geometry_animation.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.dock_animation = QParallelAnimationGroup(self)
        self.dock_animation.addAnimation(self.geometry_animation)
        self.dock_animation.addAnimation(self.reveal_animation)
        self.dock_animation.finished.connect(self._finish_transition)

    def update_composer(self):
        self.run_button.setEnabled(bool(self.prompt.toPlainText().strip() or self.attachments))
        # QPlainTextDocumentLayout reports visual lines, including wrapped prose.
        # A single long paragraph should grow just like explicit newlines do.
        lines = min(5, max(1, int(self.prompt.document().documentLayout().documentSize().height())))
        height = max(40, 14 + lines * self.prompt.fontMetrics().lineSpacing())
        if self.prompt.height() != height:
            self.prompt.setFixedHeight(height)

    def use_example(self, request):
        if request == "__screen__":
            self.prepare_screen_request()
        elif request == "__attach__":
            self.choose_file()
        else:
            self.prompt.setPlainText(request)
            self.prompt.setFocus()
            cursor = self.prompt.textCursor()
            cursor.movePosition(cursor.MoveOperation.End)
            self.prompt.setTextCursor(cursor)

    def prepare_screen_request(self):
        self.clear_attachment()
        self.use_example("Read my screen")

    def icon_button(self, name, title, callback):
        button = QPushButton()
        button.setObjectName("iconButton")
        button.setProperty("dockIcon", name)
        button.setIcon(icon(name))
        button.setIconSize(QSize(18, 18))
        button.setFixedSize(30, 28)
        button.setToolTip(title)
        button.setAccessibleName(title)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        if callback:
            button.clicked.connect(callback)
        return button

    def apply_appearance(self):
        self._visual_preferences = system_visual_preferences()
        self.setStyleSheet(dock_style(self._visual_preferences))
        palette = QApplication.palette()
        contrast = self._visual_preferences["high_contrast"]
        if not contrast:
            palette.setColor(QPalette.ColorRole.Link, QColor("#e0e6ff"))
            palette.setColor(QPalette.ColorRole.LinkVisited, QColor("#e0e6ff"))
        self.setPalette(palette)
        for button in self.findChildren(QPushButton):
            name = button.property("dockIcon")
            if name:
                color = palette.color(QPalette.ColorRole.ButtonText).name() if contrast else (
                    "#232327" if button is self.run_button else "#e5e5e8"
                )
                button.setIcon(icon(name, color))
        self.frame.set_visual_preferences(self._visual_preferences)
        enabled = not self.settings.value("reduce_transparency", False, type=bool)
        self.frame.set_glass_enabled(configure_window_glass(self, enabled))
        self._glass_configured = True
        if self.motion_reduced() and self.dock_animation.state() == QAbstractAnimation.State.Running:
            self.dock_animation.stop()
            self.setGeometry(self.geometry_animation.endValue())
            self._finish_transition()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._glass_configured:
            self.apply_appearance()

    def motion_reduced(self):
        return self.settings.value("reduce_motion", False, type=bool) or self._visual_preferences["reduce_motion"]

    def _target_geometry(self, width, height, screen=None):
        screen = screen or QApplication.screenAt(self.pos()) or QApplication.primaryScreen()
        area = screen.availableGeometry()
        width, height = min(width, area.width()), min(height, area.height())
        return QRect(area.x() + (area.width() - width) // 2, area.y(), width, height)

    def _transition(self, target, opening):
        previous_opacity = self.body_effect.opacity() if self.body_effect.isEnabled() else (1.0 if self.body.isVisible() else 0.0)
        self.dock_animation.stop()
        self.setMinimumSize(260, 32)
        self.setMaximumHeight(16777215)
        self.frame.set_compact(not opening)
        self.handle.setFixedHeight(32 if opening else 23)
        if opening:
            self.header_actions.show()
            self.body.show()
        if self.motion_reduced() or not self.isVisible():
            self.setGeometry(target)
            self._finish_transition()
            return
        self.body_effect.setEnabled(True)
        self.geometry_animation.setStartValue(self.geometry())
        self.geometry_animation.setEndValue(target)
        self.reveal_animation.setStartValue(previous_opacity)
        self.reveal_animation.setEndValue(1.0 if opening else 0.0)
        self.geometry_animation.setDuration(360 if opening else 280)
        self.reveal_animation.setDuration(320 if opening else 160)
        self.dock_animation.start()

    def _finish_transition(self):
        self.body_effect.setOpacity(1)
        self.body_effect.setEnabled(False)
        self.body.setVisible(self.expanded)
        self.header_actions.setVisible(self.expanded)
        self.handle.setFixedHeight(32 if self.expanded else 23)
        if self.expanded:
            area = self.screen().availableGeometry()
            self.setMinimumSize(min(380, area.width()), min(360, area.height()))
        else:
            self.setMinimumSize(260, 32)
            self.setMaximumHeight(32)
            if not self.underMouse():
                self._hover_suppressed = False

    def expand(self, focus=True):
        self._hover_suppressed = False
        self.collapse_timer.stop()
        self.hover_timer.stop()
        if not self.expanded:
            self.expanded = True
            width = self.settings.value("dock_width", 560, type=int)
            height = self.settings.value("dock_height", 460, type=int)
            target = self._target_geometry(max(380, width), max(360, height))
            self._expanded_size = target.size()
            self._transition(target, True)
        self.show()
        if focus:
            self.raise_()
            self.activateWindow()
            self.prompt.setFocus()

    def place_at_top(self, screen=None):
        target = self._target_geometry(self.width(), self.height(), screen)
        self.move(target.topLeft())

    def collapse(self, *, manual=True):
        if hasattr(self, "hover_timer"):
            self.hover_timer.stop()
            self.collapse_timer.stop()
        if self.expanded:
            size = self._expanded_size if self.dock_animation.state() == QAbstractAnimation.State.Running else self.size()
            self.settings.setValue("dock_width", size.width())
            self.settings.setValue("dock_height", size.height())
        self.expanded = False
        if manual:
            self._hover_suppressed = True
        self._transition(self._target_geometry(260, 32), False)

    def reveal(self):
        self.expand(True)

    def toggle_pin(self, checked):
        self.pinned = checked
        self.settings.setValue("dock_pinned", checked)
        if checked and hasattr(self, "body"):
            self.expand(True)

    def enterEvent(self, event):
        if hasattr(self, "hover_timer"):
            self.collapse_timer.stop()
            if not self.expanded and not self._hover_suppressed:
                self.hover_timer.start(220)
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover_suppressed = False
        if hasattr(self, "hover_timer"):
            self.hover_timer.stop()
            self.collapse_timer.start(900)
        super().leaveEvent(event)

    def _hover_expand(self):
        if (not self._hover_suppressed and not self.expanded and self.underMouse()
                and QApplication.activeModalWidget() is None):
            self.expand(False)

    def auto_collapse(self):
        if not self.pinned and not self.underMouse() and not self.isActiveWindow() and QApplication.activeModalWidget() is None:
            self.collapse(manual=False)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and event.position().y() < 48:
            self._drag_offset = event.globalPosition().toPoint() - self.pos()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_offset is not None:
            screen = QApplication.screenAt(event.globalPosition().toPoint()) or QApplication.primaryScreen()
            area = screen.availableGeometry()
            x = event.globalPosition().toPoint().x() - self._drag_offset.x()
            self.move(max(area.left(), min(x, area.right() - self.width())), area.top())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def clear_attachment(self):
        self.attachments = []
        self.attachment_label.clear()
        self.attachment_label.hide()
        self.attachment_preview.clear()
        self.attachment_preview.hide()
        self.clear_attachment_button.hide()
        self.update_composer()

    def set_attachment(self, path):
        self.set_attachments([path])

    def set_attachments(self, paths):
        selected = list(dict.fromkeys(str(Path(path).resolve()) for path in paths))
        if len(selected) > 4:
            QMessageBox.information(self, "Too many files", "Choose up to four documents to compare, or one image, recording or data file.")
            return
        if not selected:
            return
        self.attachments = selected
        self.update_composer()
        self.clear_attachment_button.show()
        self.attachment_label.setTextFormat(Qt.TextFormat.PlainText)
        self.attachment_label.setText(" · ".join(Path(path).name for path in selected) + " · ready for local processing")
        self.attachment_label.setWordWrap(True)
        self.attachment_label.show()
        preview = granted_thumbnail(selected[0], self.attachments, 420, 145) if len(selected) == 1 else None
        self.attachment_preview.setVisible(preview is not None)
        if preview is not None:
            self.attachment_preview.setPixmap(preview)

    def choose_file(self):
        self.reveal()
        paths, _ = QFileDialog.getOpenFileNames(self, "Attach files (up to four documents, or one other file)")
        if paths:
            self.set_attachments(paths)
            self.prompt.setFocus()

    def dropEvent(self, event):
        paths = [url.toLocalFile() for url in event.mimeData().urls()
                 if url.isLocalFile() and Path(url.toLocalFile()).is_file()]
        if paths:
            self.set_attachments(paths)
            self.reveal()
            event.acceptProposedAction()

    def context_messages(self):
        messages = []
        for turn in self.chat_store.get(self.thread_id)["turns"][-24:]:
            text = turn.get("text", "")
            if turn.get("task_id"):
                try:
                    task = self.task_store.get(turn["task_id"])
                    if task.get("thread_id") not in (None, self.thread_id):
                        continue
                    if task["state"] != "completed":
                        continue
                    result = self.task_store.result(task["id"])
                    text = result_text(result)
                except (OSError, ValueError):
                    continue
            messages.append({"role": turn["role"], "content": str(text)[:12000]})
        return messages[-12:]

    def submit(self):
        text = self.prompt.toPlainText().strip()
        if not text and self.attachments:
            from .media import AUDIO_SUFFIXES, VIDEO_SUFFIXES
            suffix = Path(self.attachments[0]).suffix.lower()
            text = ("Transcribe this recording" if suffix in AUDIO_SUFFIXES else
                    "Inspect this video" if suffix in VIDEO_SUFFIXES else
                    "Inspect this image" if suffix in {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"} else "Inspect this file")
            if len(self.attachments) > 1:
                text = "Summarize these documents"
        if not text:
            return
        if len(text) > 60_000:
            QMessageBox.information(self, "Message too long", "Send up to 60,000 characters at a time, or attach a file for local inspection.")
            return
        self.reveal()
        self._scroll_to_latest = True
        context = self.context_messages()
        attachments = list(self.attachments)
        from .data_tools import DOCUMENT_SUFFIXES
        if len(attachments) > 1 and not all(Path(path).suffix.lower() in DOCUMENT_SUFFIXES for path in attachments):
            self.chat_store.append(self.thread_id, {"role": "assistant", "text": "I can compare up to four text documents, PDFs or DOCX files together. For images, recordings and data, choose one file for now. Your selections remain attached."})
            self.refresh_chat()
            return
        capability, request = understand(text, attachments)
        source_tasks = []
        source_output = False
        if not attachments:
            from .followups import followup_request, recent_sources
            continuation = followup_request(text, recent_sources(self.chat_store.get(self.thread_id), self.task_store))
            if continuation:
                capability, request = continuation["capability"], continuation["text"]
                attachments = continuation.get("granted_paths", [])
                source_tasks = continuation.get("source_tasks", [])
                source_output = continuation.get("source_output", False)
        if capability == "chat.new":
            self.new_workspace()
            return
        self.chat_store.append(self.thread_id, {"role": "user", "text": text, "attachments": [Path(path).name for path in attachments]})
        self.prompt.clear()
        self.clear_attachment()
        if len(attachments) > 1:
            extracted = []
            for path in attachments:
                if not self.start_task("documents.inspect", "Extract the document text", granted_paths=[path], history=[]):
                    self.chat_store.append(self.thread_id, {"role": "assistant", "text": "The document comparison could not be queued. Any completed extractions remain available."})
                    self.refresh_chat()
                    return
                extracted.append(self.last_enqueued_id)
                self.chat_store.append(self.thread_id, {"role": "assistant", "task_id": self.last_enqueued_id})
            if self.start_task("context.answer", text, source_tasks=extracted, history=[]):
                self.chat_store.append(self.thread_id, {"role": "assistant", "task_id": self.last_enqueued_id})
            self.refresh_chat()
            return
        if capability == "chat.clarify":
            self.chat_store.append(self.thread_id, {"role": "assistant", "text": request})
            self.refresh_chat()
            return
        if capability == "images.inspect":
            from .images import identity_request
            config = load_config(self.root)
            if identity_request(text):
                self.chat_store.append(self.thread_id, {"role": "assistant", "text": "I can describe the image's visible content, text and metadata. To find public profiles, provide a name or handle; I can't identify a private person or match their accounts from a photo."})
                self.refresh_chat()
                return
            configured = bool(config["vision_model"])
            metadata_only = any(value in text.lower() for value in ("metadata only", "inspect locally"))
            if configured and not metadata_only:
                capability = "images.analyze"
        if capability == "files.inspect":
            request = attachments[0]
        if self.start_task(capability, request, granted_paths=attachments, history=context, source_tasks=source_tasks,
                           source_output=source_output):
            self.chat_store.append(self.thread_id, {"role": "assistant", "task_id": self.last_enqueued_id})
        else:
            message = ("I couldn’t start a reply. You can send your message again." if capability in {"conversation", "context.answer"}
                       else "That action wasn’t started. You can try again when you’re ready.")
            self.chat_store.append(self.thread_id, {"role": "assistant", "text": message})
        self.refresh_chat()

    def start_task(self, *args, **kwargs):
        origin = self.thread_id
        kwargs.setdefault("thread_id", origin)
        started = super().start_task(*args, **kwargs)
        if started:
            self._task_threads[self.last_enqueued_id] = origin
        return started

    def approve_queued_task(self, task, selected_file=False):
        return self.approve_task(task["capability"], task["text"], selected_file,
                                 thread_id=self._task_threads.get(task["id"], ""))

    def approve_task(self, capability, text, selected_file=False, *, thread_id=None):
        if capability == "screen.read":
            dialog = QMessageBox(QMessageBox.Icon.Question, "Read your screen?",
                "Sweep will briefly hide and capture your primary display once. Visible text is recognized locally "
                "and saved in this chat, including any private text on screen. The screenshot is discarded.\n\n"
                "Move the content you want read to your primary display before continuing.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setDefaultButton(QMessageBox.StandardButton.No)
            return dialog.exec() == QMessageBox.StandardButton.Yes
        if capability in {"images.inspect", "files.inspect", "documents.inspect", "data.inspect", "media.inspect", "audio.transcribe"}:
            return True  # Picker/drop grants are independently checked in the worker.
        if capability == "speech.setup":
            dialog = QMessageBox(QMessageBox.Icon.Question, "Set up local speech?",
                "Download the English speech model (about 40 MB) from alphacephei.com?\n\n"
                "This is a one-time setup download. Recordings are never sent to that site; transcription runs on this device. "
                "About 100 MB of free local storage is needed.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setDefaultButton(QMessageBox.StandardButton.No)
            return dialog.exec() == QMessageBox.StandardButton.Yes
        if capability == "media.analyze":
            dialog = QMessageBox(QMessageBox.Icon.Question, "Describe video frames?",
                f"{text}\n\nSweep will sample up to eight still frames and describe them locally. "
                "This does not analyze continuous motion or audio. The video stays on this computer.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setDefaultButton(QMessageBox.StandardButton.No)
            return dialog.exec() == QMessageBox.StandardButton.Yes
        if capability in {"conversation", "context.answer"}:
            # Sending a message already requests a local reply. Configuration
            # validation still rejects non-loopback inference; file/source
            # access and every real action retain their own permission checks.
            try:
                load_config(self.root)
            except (OSError, RuntimeError, ValueError) as exc:
                QMessageBox.warning(self, "Local processing settings", str(exc))
                return False
            return True
        if capability == "images.analyze":
            detail = f"Analyze the attached image on this device?\n\n{text}\n\nThe image stays on this computer. Analysis may take a moment."
            dialog = QMessageBox(QMessageBox.Icon.Question, "Allow image analysis?", detail,
                                 QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setDefaultButton(QMessageBox.StandardButton.No)
            return dialog.exec() == QMessageBox.StandardButton.Yes
        if capability == "data.transform":
            dialog = QMessageBox(QMessageBox.Icon.Question, "Create a transformed copy?",
                f"{text}\n\nSweep will read your selected file and save a new file in this task’s local storage. The original file stays unchanged.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, self)
            dialog.setTextFormat(Qt.TextFormat.PlainText)
            dialog.setDefaultButton(QMessageBox.StandardButton.No)
            return dialog.exec() == QMessageBox.StandardButton.Yes
        return super().approve_task(capability, text, selected_file)

    def load_history(self):
        super().load_history()
        if self.thread_id:
            self.refresh_chat()

    def accept_event(self, event):
        if event.get("kind") == "screen.captured":
            self.restore_after_capture()
            return
        if event.get("kind") == "response.preview":
            if not self.task or self.task["state"] != "running" or not isinstance(event.get("text"), str):
                return
            if len(self._response_previews) >= 50 and self.task["id"] not in self._response_previews:
                self._response_previews.pop(next(iter(self._response_previews)))
            self._response_previews[self.task["id"]] = event["text"][:12000]
            self.refresh_chat()
            return
        super().accept_event(event)
        self.refresh_chat()

    def render_result(self, result):
        self.last_result = result
        self.export_button.setEnabled(True)
        self.refresh_chat()

    def launch_task(self):
        if self.task["capability"] == "screen.read":
            self._screen_capture_pending = self.task["id"]
            self.hide()
        self.timer.start(150)
        super().launch_task()
        self.run_button.setText("")
        self.update_owl_state()

    def worker_finished(self, code, status):
        self.restore_after_capture()
        super().worker_finished(code, status)
        self.run_button.setText("")
        if self.process is None:
            self.timer.stop()
        self.refresh_chat()

    def restore_after_capture(self):
        if self._screen_capture_pending:
            self._screen_capture_pending = None
            if not self.closing:
                self.reveal()

    def update_owl_state(self):
        if not self.task:
            self.owl.set_state("idle")
            return
        state = self.task["state"]
        if state == "running":
            capability = self.task["capability"]
            if self._response_previews.get(self.task["id"]):
                state = "responding"
            elif capability.startswith("web."):
                state = "searching"
            elif capability in {"images.analyze", "data.inspect", "data.transform", "media.analyze", "audio.transcribe"}:
                state = "analyzing"
            elif capability in {"images.inspect", "documents.inspect", "files.inspect", "media.inspect"}:
                state = "reading"
            elif capability in {"conversation", "context.answer"}:
                state = "thinking"
            else:
                state = "working"
        else:
            state = {"completed": "success", "failed": "attention", "interrupted": "attention"}.get(state, "idle")
            if self.task["capability"] in {"conversation", "context.answer"} and state == "success":
                state = "idle"
        self.owl.set_state(state)

    def _task_preview(self, task):
        paths = task.get("granted_paths", [])
        if not paths:
            return None
        path = str(paths[0])
        try:
            stamp = Path(path).stat().st_mtime_ns
        except OSError:
            return None
        key = (path, stamp)
        if key not in self._preview_cache:
            if len(self._preview_cache) >= 16:
                self._preview_cache.clear()
            self._preview_cache[key] = granted_thumbnail(path, paths)
        return self._preview_cache[key]

    def _result_message(self, task, result):
        task_id = task["id"]
        conversation = task["capability"] in {"conversation", "context.answer"}
        value = {"role": "assistant", "state": "completed", "state_label": "Complete",
                 "text": str(result.get("message") or result.get("text") or "Done.")[:30000]}
        if conversation:
            value["kind"] = "conversation"
            value.pop("state_label")
        if result.get("text") and result.get("message") and result["text"] != result["message"]:
            extracted = str(result["text"])
            if not result.get("summary") and result.get("kind") != "transcript":
                value["text"] += "\n\n" + extracted[:1200] + ("…" if len(extracted) > 1200 else "")
        if result.get("evidence"):
            value["text"] = result_text({key: item for key, item in result.items() if key not in {"hits", "sources"}})
        value["sources"] = [source for source in result.get("hits", result.get("sources", []))[:8]
                            if isinstance(source, dict) and public_source(str(source.get("url", "")))]
        value["columns"] = result.get("columns", [])[:30]
        value["rows"] = result.get("rows", [])[:15]
        if result.get("exif"):
            value["text"] += "\n\nEmbedded metadata:\n" + "\n".join(f"{key}: {item}" for key, item in result["exif"].items())
        location = result.get("location", {})
        if location.get("status") == "embedded_gps":
            value["text"] += f"\nEmbedded GPS (unverified): {location['latitude']}, {location['longitude']}"
        value["actions"] = []
        transcription = result.get("transcription", {})
        if isinstance(transcription, dict) and transcription.get("status") == "unavailable":
            value["state_label"] = "Setup needed"
            value["actions"].append(("Set up speech", f"sweep:speech-setup/{task_id}", True))
        if isinstance(transcription, dict) and transcription.get("status") == "partial":
            value["state_label"] = "Partial transcript"
        if task["capability"] == "media.analyze":
            analysis_status = result.get("analysis", {}).get("status")
            value["state_label"] = {"partial": "Partial description", "failed": "Frames ready",
                                    "not_configured": "Setup needed"}.get(analysis_status, "Complete")
        if result.get("segments"):
            value["columns"] = ["Start (s)", "End (s)", "Recognized speech"]
            value["rows"] = [[item.get("start", ""), item.get("end", ""), str(item.get("text", ""))[:300]]
                             for item in result["segments"][:15] if isinstance(item, dict)]
        sheet = result.get("contact_sheet")
        if isinstance(sheet, dict) and isinstance(sheet.get("path"), str):
            try:
                path = Path(sheet["path"]).resolve(strict=True)
                directory = self.task_store.directory(task_id).resolve() / "artifacts"
                if path.is_relative_to(directory):
                    value["preview"] = self._task_preview({"granted_paths": [str(path)]})
            except (OSError, ValueError):
                pass
        if not conversation and result.get("text") and (result.get("summary") or len(str(result["text"])) > 1200):
            value["actions"].append(("Read extracted text", f"sweep:text/{task_id}", False))
        if result.get("proposal"):
            value["actions"].append(("Review proposed task", f"sweep:propose/{task_id}", True))
        if result.get("context_sources"):
            value["actions"].append(("Sources used", f"sweep:context/{task_id}", False))
        if not conversation:
            value["actions"].extend([("Export result", f"sweep:export/{task_id}", False),
                                      ("Try again", f"sweep:retry/{task_id}", False)])
        artifacts = result.get("artifacts", [])
        if isinstance(artifacts, list):
            indexed = [(index, item) for index, item in enumerate(artifacts[:10]) if isinstance(item, dict)]
            if result.get("contact_sheet"):
                # Keep the overview and its timing manifest ahead of individual frames.
                indexed.sort(key=lambda pair: {"png": 0, "json": 1}.get(pair[1].get("format"), 2))
            value["artifacts"] = [{"name": str(item.get("name") or item.get("title") or "Created file"),
                                   "type": str(item.get("format") or item.get("type") or "File"),
                                   "url": f"sweep:artifact/{task_id}/{index}"}
                                  for index, item in indexed]
        return value

    def refresh_chat(self):
        if not self.thread_id or not hasattr(self, "transcript"):
            return
        messages = []
        thread = self.chat_store.get(self.thread_id)
        turns = thread["turns"]
        title = thread.get("title") or "New conversation"
        self.conversation_title.setText(title[:65] + ("…" if len(title) > 65 else ""))
        self.conversation_title.setToolTip(title)
        self.conversation_title.setVisible(bool(turns))
        waiting = len(self.pending)
        working = self.process is not None
        replying = bool(working and self.task and self.task["capability"] in {"conversation", "context.answer"})
        detail = ("Replying…" if replying else "Working on your request") if working else "On this device"
        if waiting:
            detail += f" · {waiting} waiting"
        elif not working:
            detail += " · Ready when you are"
        self.conversation_detail.setText(detail)
        self.conversation_detail.setVisible(working or bool(waiting))
        self.cancel_button.setVisible(working)
        self.update_composer()
        titles = {"web.search": "Searching the web", "web.scrape": "Reading the page",
                  "web.research": "Following the evidence", "images.analyze": "Looking at the image",
                  "images.inspect": "Reading image details", "documents.inspect": "Reading your document",
                  "data.inspect": "Exploring your data", "data.transform": "Preparing your file",
                  "files.inspect": "Reading your file", "conversation": "Thinking", "context.answer": "Reading earlier results",
                  "media.inspect": "Sampling your media", "media.analyze": "Describing sampled frames",
                  "audio.transcribe": "Recognizing speech locally", "speech.setup": "Setting up local speech",
                  "computer.command": "Taking care of your request", "providers.check": "Checking local processing",
                  "providers.start": "Starting local processing", "screen.read": "Reading your screen"}
        for index, turn in enumerate(turns):
            value = {"role": turn["role"], "text": str(turn.get("text", "")),
                     "attachments": turn.get("attachments", [])}
            task_id = turn.get("task_id")
            if task_id:
                task = None
                try:
                    task = self.task_store.get(task_id)
                    if task.get("thread_id") not in (None, self.thread_id):
                        task = None
                        raise ValueError("The task belongs to a different conversation.")
                    state = task["state"]
                    conversation = task["capability"] in {"conversation", "context.answer"}
                    if state == "completed":
                        result = self.task_store.result(task_id)
                        value = self._result_message(task, result)
                    else:
                        value.update(state=state)
                        if conversation:
                            value["kind"] = "conversation"
                        else:
                            value.update(state_label=state.capitalize(), task_title=titles.get(task["capability"], "Working on your request"))
                        if state == "queued":
                            value["text"] = ("I’ll reply when the current request finishes." if conversation else
                                             "Waiting to use the earlier results in this conversation." if task.get("source_tasks") else
                                             "Ready to begin when the current task finishes.")
                            value["actions"] = [("Cancel reply" if conversation else "Remove from queue", f"sweep:cancel/{task_id}", False)]
                        elif state == "running":
                            value["text"] = self._response_previews.get(task_id) or (
                                "Thinking…" if conversation else self.activity_summary.text() if self.task and self.task["id"] == task_id else "Working on your request…")
                        else:
                            value["text"] = ("Reply stopped." if conversation and state == "cancelled" else task.get("error") or
                                             ("My reply was interrupted. You can try again." if conversation else "The task stopped before finishing. You can try again."))
                            value["actions"] = [("Review recovery" if task.get("source_tasks") else "Try again", f"sweep:retry/{task_id}", True)]
                except (OSError, ValueError, KeyError):
                    is_reply = bool(task and task["capability"] in {"conversation", "context.answer"})
                    value.update(state="failed", state_label="Reply unavailable" if is_reply else "Result unavailable",
                                 text="The saved reply is missing or damaged. You can ask me to reply again." if is_reply else
                                 "The saved result is missing or damaged. You can retry the task; its original record is preserved.")
                    if task and task["state"] in {"completed", "failed", "cancelled", "interrupted"}:
                        value["actions"] = [("Review recovery" if task.get("source_tasks") else "Try again", f"sweep:retry/{task_id}", True)]
            elif value["attachments"] and index + 1 < len(turns) and turns[index + 1].get("task_id"):
                try:
                    task = self.task_store.get(turns[index + 1]["task_id"])
                    if task.get("thread_id") in (None, self.thread_id):
                        value["preview"] = self._task_preview(task)
                except (OSError, ValueError):
                    pass
            messages.append(value)
        self.transcript.render(messages, scroll_to_latest=self._scroll_to_latest)
        self._scroll_to_latest = False
        self.update_owl_state()

    def chat_link(self, url):
        if url.scheme() != "sweep":
            self.open_link(url)
            return
        try:
            segments = url.path().split("/")
            action, task_id = segments[:2]
            thread = self.chat_store.get(self.thread_id)
            if task_id not in {turn.get("task_id") for turn in thread["turns"]}:
                raise ValueError("This task does not belong to the open conversation.")
            task = self.task_store.get(task_id)
            if task.get("thread_id") not in (None, self.thread_id):
                raise ValueError("This task belongs to a different conversation.")
            if action == "speech-setup":
                if self.start_task("speech.setup", "Set up English speech recognition on this device"):
                    self.chat_store.append(self.thread_id, {"role": "assistant", "task_id": self.last_enqueued_id})
            elif action == "cancel" and task["state"] == "queued":
                self.task_store.update(task_id, state="cancelled", error="Cancelled before execution.")
                self.pending = [item for item in self.pending if item != task_id]
                self.load_history()
            elif action == "retry" and task["state"] in {"completed", "failed", "cancelled", "interrupted"}:
                self.retry_chat_task(task)
            elif action in {"export", "propose", "artifact", "text", "context"}:
                result = self.task_store.result(task_id)
                if action == "context":
                    parts = [f"{item['label']} {item['filename']}\n{item['scope']}\n\n{item['excerpt']}"
                             for item in result.get("context_sources", [])[:4]]
                    self.show_extracted_text({"title": "Sources used for this answer", "text": "\n\n".join(parts)})
                elif action == "export":
                    self.last_result = result
                    self.export_result()
                elif action == "propose":
                    proposal = validate_proposal(result.get("proposal"))
                    if proposal and self.start_task(proposal["capability"], proposal["text"]):
                        self.chat_store.append(self.thread_id, {"role": "assistant", "task_id": self.last_enqueued_id})
                elif action == "text":
                    self.show_extracted_text(result)
                else:
                    index = int(segments[2])
                    artifacts = result.get("artifacts", [])
                    if index < 0 or index >= len(artifacts):
                        raise ValueError("This file is no longer available.")
                    directory = self.task_store.directory(task_id).resolve()
                    artifact_directory = directory / "artifacts"
                    candidate = Path(artifacts[index]["path"])
                    path = (candidate if candidate.is_absolute() else directory / candidate).resolve(strict=True)
                    allowed = {".csv", ".tsv", ".json", ".jsonl", ".txt", ".md", ".srt", ".pdf", ".docx", ".xlsx", ".parquet", ".png", ".jpg", ".jpeg", ".webp"}
                    if not path.is_relative_to(artifact_directory) or not path.is_file() or path.suffix.lower() not in allowed:
                        raise ValueError("This file cannot be opened from the task.")
                    self.show_artifact(path)
            self.refresh_chat()
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            QMessageBox.warning(self, "Sweep", str(exc))

    def retry_chat_task(self, task, selected_sources=None):
        if task.get("source_tasks") and selected_sources is None:
            self.review_recovery(task)
            return
        if self.start_task(task["capability"], task["text"], retry_of=task["id"],
                           granted_paths=task.get("granted_paths", []), history=task.get("history", []),
                           source_tasks=task.get("source_tasks", []) if selected_sources is None else selected_sources,
                           source_output=task.get("source_output", False)):
            self.chat_store.append(self.thread_id, {"role": "assistant", "task_id": self.last_enqueued_id})

    def review_recovery(self, task):
        origin = self.thread_id
        sources = recovery_sources(self.task_store, origin, task["id"])
        dialog = QDialog(self)
        dialog.setWindowTitle("Review task recovery")
        area = self.screen().availableGeometry()
        dialog.resize(min(620, area.width() - 32), min(680, 220 + 130 * len(sources), area.height() - 60))
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(14)
        layout.addWidget(label("Continue with the right sources", "settingsTitle"))
        description = label("Keep completed work, or choose a completed retry below. If a source failed, retry it first, then return here. Each task keeps its normal permission checks.", "muted")
        description.setWordWrap(True)
        layout.addWidget(description)
        scroll = QScrollArea()
        scroll.setObjectName("recoveryScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        source_body = QWidget()
        source_body.setObjectName("recoveryBody")
        source_layout = QVBoxLayout(source_body)
        source_layout.setContentsMargins(0, 0, 0, 0)
        scroll.setWidget(source_body)
        layout.addWidget(scroll, 1)
        choices = []
        source_retry = []
        for number, source in enumerate(sources, 1):
            record = source["task"]
            card = QFrame()
            card.setObjectName("recoverySource")
            section = QVBoxLayout(card)
            heading = label(f"{number}. {record['text'][:140]}", "settingsSection")
            heading.setTextFormat(Qt.TextFormat.PlainText)
            heading.setWordWrap(True)
            section.addWidget(heading)
            line = QHBoxLayout()
            choice = QComboBox()
            choice.setMinimumWidth(0)
            choice.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            choice.setAccessibleName(f"Completed result for source {number}")
            choice.addItem("Choose a completed retry…", None)
            for option in source["options"]:
                title = "Keep original result" if option["original"] else "Completed retry · " + option["created"][:19].replace("T", " ") + " UTC"
                choice.addItem(title, option["id"])
                if option["original"]:
                    choice.setCurrentIndex(choice.count() - 1)
            line.addWidget(choice, 1)
            retry = QPushButton("Retry source")
            retry.setEnabled(record["state"] not in {"queued", "running"})
            retry.setToolTip("Create a new source task; original evidence is preserved")
            retry.clicked.connect(lambda checked=False, identifier=record["id"]:
                                  (source_retry.append(identifier), dialog.accept()))
            line.addWidget(retry)
            section.addLayout(line)
            excerpt = label("", "muted")
            excerpt.setTextFormat(Qt.TextFormat.PlainText)
            excerpt.setWordWrap(True)
            options = {item["id"]: item for item in source["options"]}
            source_state = record["state"]
            if source_state == "completed" and not any(item["original"] for item in options.values()):
                source_state = "saved result unavailable"

            def show_choice(index, combo=choice, view=excerpt, values=options, state=source_state):
                chosen = values.get(combo.currentData())
                view.setText(chosen["excerpt"][:300] if chosen else f"Original source: {state}. No replacement selected.")

            choice.currentIndexChanged.connect(show_choice)
            show_choice(0)
            section.addWidget(excerpt)
            source_layout.addWidget(card)
            choices.append(choice)
        source_layout.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Cancel)
        run = buttons.addButton("Retry with these sources", QDialogButtonBox.ButtonRole.AcceptRole)
        run.setObjectName("primary")
        run.setEnabled(all(choice.currentData() for choice in choices))
        for choice in choices:
            choice.currentIndexChanged.connect(lambda _: run.setEnabled(all(item.currentData() for item in choices)))
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        if self.thread_id != origin:
            raise ValueError("The conversation changed. Open recovery again in the original chat.")
        if source_retry:
            current = recovery_sources(self.task_store, origin, task["id"])
            source = next(item["task"] for item in current if item["task"]["id"] == source_retry[0])
            if source["state"] in {"queued", "running"}:
                raise ValueError("This source is already queued or running.")
            self.retry_chat_task(source)
        else:
            selected = validate_selection(self.task_store, origin, task["id"], [choice.currentData() for choice in choices])
            self.retry_chat_task(task, selected)

    def show_extracted_text(self, result):
        dialog = QDialog(self)
        dialog.setWindowTitle("Extracted text")
        dialog.resize(660, 520)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(22, 20, 22, 20)
        title = label(str(result.get("title") or "Extracted text"), "settingsSection")
        title.setTextFormat(Qt.TextFormat.PlainText)
        title.setWordWrap(True)
        layout.addWidget(title)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setAccessibleName("Extracted source text")
        view.setPlainText(str(result.get("text", ""))[:80000])
        layout.addWidget(view, 1)
        layout.addWidget(label("Source text · Content is displayed as text only", "muted"))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def show_artifact(self, path):
        """Preview generated files without invoking document macros or CSV formulas."""
        dialog = QDialog(self)
        dialog.setWindowTitle(path.name)
        dialog.resize(660, 500)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.addWidget(label(path.name, "settingsSection"))
        if path.suffix.lower() in {".csv", ".tsv", ".json", ".jsonl", ".txt", ".md", ".srt"}:
            with path.open("rb") as stream:
                raw = stream.read(500_001)
            preview = QPlainTextEdit()
            preview.setReadOnly(True)
            preview.setAccessibleName("Generated file contents")
            preview.setPlainText(raw[:500_000].decode("utf-8-sig", errors="replace"))
            layout.addWidget(preview, 1)
            if len(raw) > 500_000:
                layout.addWidget(label("Showing the first 500 KB. Save a copy for the complete file.", "muted"))
        else:
            thumbnail = granted_thumbnail(str(path), [str(path)], 600, 340)
            if thumbnail is not None:
                image = QLabel()
                image.setPixmap(thumbnail)
                layout.addWidget(image, 1)
            else:
                layout.addWidget(label("Your file is ready. Save a copy to use it in another application.", "muted"), 1)
        actions = QHBoxLayout()
        actions.addWidget(label("Original source file unchanged", "muted"), 1)
        save = QPushButton("Save a copy…")
        save.setObjectName("primary")

        def save_copy():
            destination, _ = QFileDialog.getSaveFileName(dialog, "Save a copy", path.name)
            if destination:
                try:
                    if Path(destination).resolve() != path:
                        shutil.copyfile(path, destination)
                    dialog.accept()
                except OSError as exc:
                    QMessageBox.warning(dialog, "Could not save file", str(exc))

        save.clicked.connect(save_copy)
        actions.addWidget(save)
        close = QPushButton("Close")
        close.clicked.connect(dialog.reject)
        actions.addWidget(close)
        layout.addLayout(actions)
        dialog.exec()

    def new_workspace(self):
        if not hasattr(self, "chat_store"):
            return
        self.thread_id = self.chat_store.create()["id"]
        self._scroll_to_latest = True
        self.settings.setValue("active_chat", self.thread_id)
        self.clear_attachment()
        self.prompt.clear()
        self.conversation.clear()
        self.refresh_chat()
        self.reveal()

    def show_history(self):
        self.reveal()
        dialog = QDialog(self)
        dialog.setWindowTitle("Your conversations")
        dialog.resize(480, 540)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(24, 22, 24, 20)
        layout.setSpacing(14)
        layout.addWidget(label("Pick up where you left off", "settingsTitle"))
        search = QLineEdit()
        search.setPlaceholderText("Search your conversations…")
        search.setAccessibleName("Search chat history")
        search.setClearButtonEnabled(True)
        layout.addWidget(search)
        listing = QListWidget()
        listing.setAccessibleName("Saved conversations")
        threads = self.chat_store.list()
        linked = set()
        for thread in threads:
            title = thread.get("title", "Chat")
            item = QListWidgetItem(title + "\n" + thread.get("created", "")[:10])
            item.setData(Qt.ItemDataRole.UserRole, thread["id"])
            item.setData(Qt.ItemDataRole.UserRole + 1, (title + " " + " ".join(turn.get("text", "") for turn in thread["turns"])).casefold())
            listing.addItem(item)
            linked.update(turn.get("task_id") for turn in thread["turns"])
        for task in self.task_store.list(limit=50):
            if task["id"] not in linked:
                item = QListWidgetItem(task["text"][:80] + "\nEarlier task · " + task["state"])
                item.setData(Qt.ItemDataRole.UserRole, "task:" + task["id"])
                item.setData(Qt.ItemDataRole.UserRole + 1, task["text"].casefold())
                listing.addItem(item)
        layout.addWidget(listing, 1)
        empty = label("No conversations match your search.", "muted")
        empty.hide()
        layout.addWidget(empty)

        def filter_history(query):
            visible = 0
            for index in range(listing.count()):
                item = listing.item(index)
                matches = query.casefold().strip() in item.data(Qt.ItemDataRole.UserRole + 1)
                item.setHidden(not matches)
                visible += matches
            empty.setVisible(not visible)

        def choose(item):
            selected = item.data(Qt.ItemDataRole.UserRole)
            if selected.startswith("task:"):
                task = self.task_store.get(selected[5:])
                self.thread_id = self.chat_store.create()["id"]
                self.chat_store.append(self.thread_id, {"role": "user", "text": task["text"]})
                self.chat_store.append(self.thread_id, {"role": "assistant", "task_id": task["id"]})
            else:
                self.thread_id = selected
            self.settings.setValue("active_chat", self.thread_id)
            self.clear_attachment()
            self.prompt.clear()
            self._scroll_to_latest = True
            self.refresh_chat()
            dialog.accept()

        search.textChanged.connect(filter_history)
        listing.itemClicked.connect(choose)
        listing.itemActivated.connect(choose)
        layout.addWidget(label("Click to open · Saved on this device", "muted"))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        search.setFocus()
        dialog.exec()

    def show_settings(self):
        self.reveal()
        dialog = QDialog(self)
        dialog.setWindowTitle("Sweep settings")
        available = self.screen().availableGeometry()
        dialog.resize(min(560, available.width() - 40), min(730, available.height() - 48))
        dialog_layout = QVBoxLayout(dialog)
        dialog_layout.setContentsMargins(12, 12, 12, 12)
        settings_scroll = QScrollArea()
        settings_scroll.setObjectName("settingsScroll")
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setFrameShape(QFrame.Shape.NoFrame)
        settings_body = QWidget()
        settings_body.setObjectName("settingsBody")
        settings_scroll.setWidget(settings_body)
        dialog_layout.addWidget(settings_scroll, 1)
        layout = QVBoxLayout(settings_body)
        layout.setContentsMargins(14, 12, 14, 10)
        layout.setSpacing(15)
        layout.addWidget(label("Make yourself at home", "settingsTitle"))
        introduction = label("Local intelligence. Your files, your conversations, your control.", "muted")
        introduction.setWordWrap(True)
        layout.addWidget(introduction)
        try:
            config = load_config(self.root)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(self, "Local processing", str(exc))
            return
        layout.addWidget(label("On this device", "settingsSection"))
        description = label("Chat and image understanding run on your computer. Web tasks contact public websites only when requested. Conversation history stays here.", "muted")
        description.setWordWrap(True)
        layout.addWidget(description)
        local_actions = QHBoxLayout()
        check = QPushButton("Check readiness")
        start = QPushButton("Start local processing")
        local_actions.addWidget(check)
        local_actions.addWidget(start)
        layout.addLayout(local_actions)
        resource_label = label("Chat resource use", "settingsSection")
        layout.addWidget(resource_label)
        resource_profile = QComboBox()
        resource_profile.setObjectName("resourceProfile")
        resource_profile.setAccessibleName("Resource use for local replies")
        resource_profile.addItem("Balanced", "balanced")
        resource_profile.addItem("Quiet — less CPU and GPU use", "efficient")
        resource_profile.setCurrentIndex(max(0, resource_profile.findData(config.get("resource_profile", "balanced"))))
        resource_label.setBuddy(resource_profile)
        layout.addWidget(resource_profile)
        resource_hint = label("Quiet limits local text replies to two CPU threads, avoids the GPU and releases the model sooner. Replies can take longer. Image analysis uses its own limits.", "muted")
        resource_hint.setWordWrap(True)
        layout.addWidget(resource_hint)
        from .media_setup import model_ready
        speech_ready = model_ready(self.root)
        speech_actions = QHBoxLayout()
        speech_status = label("English speech is ready on this device." if speech_ready else
                              "English speech needs a one-time setup download (about 40 MB).", "muted")
        speech_status.setWordWrap(True)
        speech_actions.addWidget(speech_status, 1)
        speech_setup = QPushButton("Speech ready" if speech_ready else "Set up speech")
        speech_setup.setEnabled(not speech_ready)
        speech_actions.addWidget(speech_setup)
        layout.addLayout(speech_actions)
        layout.addWidget(label("Your desktop", "settingsSection"))
        allow = QCheckBox("Remember permission for public web tasks")
        allow.setChecked(self.settings.value("allow_web", False, type=bool))
        layout.addWidget(allow)
        notifications = QCheckBox("Notify me when a background task finishes")
        notifications.setChecked(self.settings.value("notifications", True, type=bool))
        layout.addWidget(notifications)
        startup = QCheckBox("Open Sweep when I sign in")
        startup.setChecked(startup_enabled())
        layout.addWidget(startup)
        reduce_motion = QCheckBox("Reduce motion")
        reduce_motion.setChecked(self.settings.value("reduce_motion", False, type=bool))
        layout.addWidget(reduce_motion)
        reduce_transparency = QCheckBox("Reduce transparency (solid background)")
        reduce_transparency.setChecked(self.settings.value("reduce_transparency", False, type=bool))
        layout.addWidget(reduce_transparency)
        layout.addWidget(label("Ctrl + Alt + Space opens Sweep · Esc folds it away", "muted"))
        advanced_button = QPushButton("›  Advanced local settings")
        advanced_button.setObjectName("advanced")
        advanced_button.setCheckable(True)
        layout.addWidget(advanced_button)
        advanced = QWidget()
        advanced.setObjectName("advancedLocalSettings")
        form = QFormLayout(advanced)
        form.setContentsMargins(0, 0, 0, 0)
        fields = {}
        for key, title in (("model", "Conversation model"), ("vision_model", "Image model"),
                           ("ollama_base_url", "Local engine address")):
            field = QLineEdit(config.get(key, ""))
            fields[key] = field
            form.addRow(title, field)
        help_text = label("Installed model identifiers and the loopback engine address. These settings never enable cloud processing.", "muted")
        help_text.setWordWrap(True)
        form.addRow(help_text)
        advanced.hide()
        layout.addWidget(advanced)

        def toggle_advanced(checked):
            advanced.setVisible(checked)
            advanced_button.setText(("⌄" if checked else "›") + "  Advanced local settings")

        advanced_button.toggled.connect(toggle_advanced)
        layout.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        dialog_layout.addWidget(buttons)
        buttons.rejected.connect(dialog.reject)

        def save():
            try:
                values = {key: field.text().strip() for key, field in fields.items()}
                values.update(provider="ollama", vision_provider="ollama", resource_profile=resource_profile.currentData())
                save_config(self.root, values)
                for saved_key in self.settings.allKeys():
                    if saved_key.startswith("chat_permission/"):
                        self.settings.remove(saved_key)
                self.settings.setValue("allow_web", allow.isChecked())
                self.settings.setValue("notifications", notifications.isChecked())
                self.settings.setValue("reduce_motion", reduce_motion.isChecked())
                self.settings.setValue("reduce_transparency", reduce_transparency.isChecked())
                self.apply_appearance()
                if startup.isChecked() != startup_enabled():
                    set_startup(startup.isChecked())
                self.settings.sync()
                dialog.accept()
                return True
            except (OSError, RuntimeError, ValueError) as exc:
                QMessageBox.warning(dialog, "Could not save settings", str(exc))
                return False

        def local_task(capability, text):
            if save() and self.start_task(capability, text):
                self.chat_store.append(self.thread_id, {"role": "assistant", "task_id": self.last_enqueued_id})
                self._scroll_to_latest = True
                self.refresh_chat()

        check.clicked.connect(lambda: local_task("providers.check", "Check local processing readiness"))
        start.clicked.connect(lambda: local_task("providers.start", "Start local processing on this device"))
        speech_setup.clicked.connect(lambda: local_task("speech.setup", "Set up English speech recognition on this device"))
        buttons.accepted.connect(save)
        dialog.exec()

    def shutdown(self):
        self.dock_animation.stop()
        self.hover_timer.stop()
        self.collapse_timer.stop()
        super().shutdown()

    def closeEvent(self, event):
        if self.closing:
            event.accept()
        else:
            self.collapse()
            event.ignore()
