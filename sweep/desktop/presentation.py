"""Native chat cards and bounded, permission-bound image previews."""
from __future__ import annotations

import html
import re
from pathlib import Path
from urllib.parse import urlsplit

from PySide6.QtCore import QAbstractAnimation, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QImageReader, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGraphicsOpacityEffect,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .appearance import GlassCard
from .motion import MotionButton as QPushButton
from .motion import MotionMenu as QMenu
from .motion import Tween, reduced


def granted_thumbnail(path: str, grants: list[str], width: int = 480, height: int = 260) -> QPixmap | None:
    """Decode only an explicitly selected image, within bounded size limits."""
    try:
        if str(path).startswith(("\\\\", "//")):
            return None
        selected = Path(path).resolve(strict=True)
        if selected not in {Path(value).resolve() for value in grants}:
            return None
        if not selected.is_file() or selected.stat().st_size > 10_000_000:
            return None
        reader = QImageReader(str(selected))
        reader.setAllocationLimit(64)
        size = reader.size()
        if not size.isValid() or size.width() * size.height() > 25_000_000:
            return None
        reader.setScaledSize(size.scaled(width, height, Qt.AspectRatioMode.KeepAspectRatio))
        reader.setAutoTransform(True)
        image = reader.read()
        return QPixmap.fromImage(image) if not image.isNull() else None
    except (OSError, ValueError):
        return None


def rich_text(text: str) -> str:
    """A small safe Markdown subset; source HTML and image tags stay literal."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*([^\n]+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"`([^`\n]+)`", r'<span style="font-family: Consolas">\1</span>', escaped)
    return '<p style="margin:0; line-height:20px">' + escaped.replace("\n", "<br>") + '</p>'


def public_source(url: str) -> tuple[str, str] | None:
    """Validate display links without fetching or interpreting source content."""
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            return None
        return url, parsed.hostname
    except ValueError:
        return None


class DataPreview(QTableWidget):
    def showEvent(self, event):
        super().showEvent(event)
        # Inherited styling and header metrics are available once the card is
        # attached. Measure then so short previews do not clip their last row.
        self.setFixedHeight(min(220, self.horizontalHeader().height() +
                                sum(self.rowHeight(row) for row in range(self.rowCount())) + 4))


class ChatTranscript(QScrollArea):
    anchorClicked = Signal(QUrl)
    exampleRequested = Signal(str)
    surfacesChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setObjectName("transcript")
        self.viewport().setAutoFillBackground(False)
        self.setAccessibleName("Sweep conversation")
        self._plain_text = ""
        self._signature = None
        self._row_signatures = []
        self._stream_shapes = []
        self._message_labels = []
        self._following = True
        self._scroll_target = (False, 0)
        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.timeout.connect(self._restore_scroll)
        self._expanded_artifacts: set[tuple[str, ...]] = set()
        self.verticalScrollBar().rangeChanged.connect(self._range_changed)
        self.content = QWidget()
        self.content.setObjectName("chatContent")
        self.layout = QVBoxLayout(self.content)
        self.layout.setContentsMargins(10, 0, 10, 12)
        self.layout.setSpacing(12)
        self.setWidget(self.content)
        self.content.setAutoFillBackground(False)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_user_bubbles()
        self.surfacesChanged.emit()

    def floating_surfaces(self):
        """Only painted, interactive surfaces belong in the desktop hit region."""
        return [widget for widget in self.content.findChildren(QWidget)
                if widget.objectName() in {"userMessage", "assistantMessage", "suggestion"}]

    def _fit_user_bubbles(self):
        # Size from the actual viewport, including a visible scrollbar. A
        # resized dock should never leave a fixed-width bubble outside its edge.
        available = max(1, self.viewport().width() - 20)
        for card in self.content.findChildren(QFrame):
            if card.objectName() not in {"userMessage", "assistantMessage"}:
                continue
            width = max(1, int(available * .88)) if card.property("conversation") else available
            text = card.property("messagePlainText") or ""
            content = card.findChild(QLabel, "messageText")
            if (not card.property("conversation") or card.findChild(QLabel, "attachmentCaption")
                    or card.findChild(QLabel, "chatImage")):
                natural = width
            else:
                metrics = content.fontMetrics() if content else card.fontMetrics()
                natural = max((metrics.horizontalAdvance(line) for line in text.splitlines()), default=40) + 32
            card.setFixedWidth(min(width, 560, max(48, natural)))
        self.surfacesChanged.emit()

    def toPlainText(self):
        return self._plain_text

    def _range_changed(self, minimum, maximum):
        if self._following:
            self.verticalScrollBar().setValue(maximum)

    def _restore_scroll(self):
        self._fit_user_bubbles()
        following, position = self._scroll_target
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum() if following else min(position, bar.maximum()))
        self.surfacesChanged.emit()

    def _text(self, value: str, name="messageText") -> QLabel:
        widget = QLabel(rich_text(value))
        widget.setObjectName(name)
        widget.setTextFormat(Qt.TextFormat.RichText)
        widget.setWordWrap(True)
        widget.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.LinksAccessibleByMouse)
        widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        widget.linkActivated.connect(lambda url: self.anchorClicked.emit(QUrl(url)))
        return widget

    def _action(self, title: str, url: str, parent: QHBoxLayout, primary=False):
        button = QPushButton(title)
        button.setObjectName("cardPrimary" if primary else "cardAction")
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        button.clicked.connect(lambda: self.anchorClicked.emit(QUrl(url)))
        parent.addWidget(button)

    def _artifact(self, artifact: dict) -> QFrame:
        frame = QFrame()
        frame.setObjectName("artifactCard")
        line = QHBoxLayout(frame)
        line.setContentsMargins(13, 11, 13, 11)
        description = QVBoxLayout()
        name = QLabel(str(artifact.get("name", "Created file")))
        name.setTextFormat(Qt.TextFormat.PlainText)
        name.setWordWrap(True)
        description.addWidget(name)
        caption = QLabel(str(artifact.get("type", "File")).upper() + " · Created on this device")
        caption.setObjectName("attachmentCaption")
        caption.setTextFormat(Qt.TextFormat.PlainText)
        description.addWidget(caption)
        line.addLayout(description, 1)
        self._action("View file ↗", str(artifact["url"]), line)
        return frame

    def _artifacts(self, artifacts: list[dict], body: QVBoxLayout):
        if len(artifacts) <= 3:
            for artifact in artifacts:
                body.addWidget(self._artifact(artifact))
            return

        for artifact in artifacts[:2]:
            body.addWidget(self._artifact(artifact))
        key = tuple(str(artifact["url"]) for artifact in artifacts)
        count = len(artifacts) - 2
        expanded = key in self._expanded_artifacts
        toggle = QPushButton()
        toggle.setObjectName("cardAction")
        toggle.setProperty("artifactToggle", True)
        toggle.setCheckable(True)
        toggle.setChecked(expanded)
        toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        toggle.setAccessibleDescription("Show or hide additional files generated for this response.")
        body.addWidget(toggle, alignment=Qt.AlignmentFlag.AlignLeft)
        extra = QWidget()
        extra.setObjectName("extraArtifacts")
        extra_layout = QVBoxLayout(extra)
        extra_layout.setContentsMargins(0, 0, 0, 0)
        extra_layout.setSpacing(body.spacing())
        for artifact in artifacts[2:]:
            extra_layout.addWidget(self._artifact(artifact))
        body.addWidget(extra)

        def show_files(checked: bool):
            if checked:
                self._expanded_artifacts.add(key)
            else:
                self._expanded_artifacts.discard(key)
            title = f"Hide {count} extra files" if checked else f"Show {count} more files"
            toggle.setText(title)
            toggle.setAccessibleName(title)
            extra.setVisible(checked)

        toggle.toggled.connect(show_files)
        show_files(expanded)

    def _welcome(self):
        frame = QFrame()
        frame.setObjectName("welcome")
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        chips = QHBoxLayout()
        chips.setSpacing(6)
        chips.addStretch(1)
        for title, request in (
            ("Read my screen", "__screen__"),
            ("Add a file", "__attach__"),
        ):
            button = QPushButton(title)
            button.setObjectName("suggestion")
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.clicked.connect(lambda checked=False, value=request: self.exampleRequested.emit(value))
            chips.addWidget(button)
        layout.addLayout(chips)
        self.layout.addWidget(frame)
        self.layout.addStretch(1)
        self._plain_text = "Read my screen · Add a file"

    def _card(self, message: dict):
        user = message.get("role") == "user"
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        if user:
            row.addStretch(1)
        card = GlassCard()
        card.setObjectName("userMessage" if user else "assistantMessage")
        conversation = not any(message.get(key) for key in (
            "state_label", "task_title", "columns", "rows", "artifacts", "sources"
        )) and (message.get("state") not in {"running", "queued"}
                or message.get("kind") == "conversation")
        card.setProperty("conversation", conversation)
        card.setAccessibleName("Your message" if user else "Sweep reply" if conversation else "Sweep task result")
        card.setProperty("messagePlainText", str(message.get("text", "")))
        body = QVBoxLayout(card)
        body.setContentsMargins(14, 8, 14, 9) if conversation or user else body.setContentsMargins(14, 12, 14, 12)
        body.setSpacing(8)
        if not user and not conversation:
            heading = QHBoxLayout()
            from .owl import Owl
            owl = Owl()
            owl.setFixedSize(20, 20)
            owl.set_state({"running": "working", "completed": "success", "failed": "attention"}.get(message.get("state"), "idle"))
            heading.addWidget(owl)
            if message.get("state_label"):
                state = QLabel(message["state_label"])
                state.setObjectName("taskState")
                state.setProperty("state", message.get("state", ""))
                heading.addWidget(state)
            heading.addStretch(1)
            body.addLayout(heading)
        if message.get("task_title"):
            task_title = QLabel(message["task_title"])
            task_title.setObjectName("taskTitle")
            body.addWidget(task_title)
        preview = message.get("preview")
        if preview is not None and not preview.isNull():
            image = QLabel()
            image.setObjectName("chatImage")
            image.setPixmap(preview)
            image.setAlignment(Qt.AlignmentFlag.AlignLeft)
            image.setAccessibleName("Selected image preview")
            body.addWidget(image)
        if message.get("attachments"):
            body.addWidget(self._text(" · ".join(message["attachments"]), "attachmentCaption"))
        value = str(message.get("text", ""))
        text_label = None
        if value:
            text_label = self._text(value)
            body.addWidget(text_label)
            if conversation and not user:
                card.setContextMenuPolicy(Qt.ContextMenuPolicy.ActionsContextMenu)
                card.addAction("Copy response", lambda: QApplication.clipboard().setText(card.property("messagePlainText") or ""))
                text_label.setToolTip("Select text to copy, or right-click the bubble for the whole response")
        if message.get("state") == "running" and message.get("kind") != "conversation" and isinstance(message.get("progress"), int):
            progress = QProgressBar()
            progress.setAccessibleName("Task in progress")
            progress.setRange(0, 100)
            progress.setValue(max(0, min(100, message["progress"])))
            progress.setTextVisible(False)
            progress.setFixedHeight(3)
            body.addWidget(progress)
        sources = message.get("sources", [])
        if sources:
            source_card = QFrame()
            source_card.setObjectName("sourceCard")
            source_layout = QVBoxLayout(source_card)
            source_layout.setContentsMargins(13, 11, 13, 11)
            source_layout.setSpacing(9)
            caption = QLabel(f"SOURCES  ·  {len(sources)}")
            caption.setObjectName("eyebrow")
            source_layout.addWidget(caption)
            for source in sources:
                url = str(source.get("url", ""))
                link = public_source(url)
                if link is None:
                    continue
                title = str(source.get("title") or url)
                source_label = self._text("")
                source_label.setText(f'<a style="text-decoration:none" href="{html.escape(url, quote=True)}">{html.escape(title)} ↗</a><br><span style="font-size:11px">{html.escape(link[1])}</span>')
                source_layout.addWidget(source_label)
                if source.get("snippet"):
                    source_layout.addWidget(self._text(str(source["snippet"])[:220], "sourceSnippet"))
            body.addWidget(source_card)
        columns = message.get("columns", [])
        if columns:
            rows = message.get("rows", [])[:15]
            table = DataPreview(len(rows), len(columns))
            table.setObjectName("dataPreview")
            table.setAccessibleName("File data preview")
            table.setHorizontalHeaderLabels([str(value) for value in columns])
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.verticalHeader().hide()
            table.setVerticalScrollMode(QTableWidget.ScrollMode.ScrollPerPixel)
            for i, values in enumerate(rows):
                for j, cell in enumerate(values[:len(columns)]):
                    table.setItem(i, j, QTableWidgetItem(str(cell)))
            table.resizeColumnsToContents()
            for column in range(len(columns)):
                table.setColumnWidth(column, min(260, max(90, table.columnWidth(column))))
            if len(columns) <= 4:
                table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
            table.setFixedHeight(min(220, table.horizontalHeader().height() + sum(table.rowHeight(row) for row in range(len(rows))) + 4))
            body.addWidget(table)
        self._artifacts(message.get("artifacts", []), body)
        actions = message.get("actions", [])
        if actions or (value and not user and not conversation and message.get("state") not in {"running", "queued"}):
            buttons = QHBoxLayout()
            buttons.setSpacing(6)
            for title, url, primary in actions[:1]:
                self._action(title, url, buttons, primary)
            if len(actions) > 1:
                more = QPushButton("More")
                more.setObjectName("cardAction")
                more.setAccessibleName("More actions for this response")
                menu = QMenu(more)
                for title, url, _ in actions[1:]:
                    action = menu.addAction(title)
                    action.triggered.connect(lambda checked=False, target=url: self.anchorClicked.emit(QUrl(target)))
                more.setMenu(menu)
                buttons.addWidget(more)
            buttons.addStretch(1)
            if value and not user and message.get("state") not in {"running", "queued"}:
                copy = QPushButton("Copy")
                copy.setObjectName("cardAction")
                copy.setAccessibleName("Copy this response")
                copy.clicked.connect(lambda: QApplication.clipboard().setText(value))
                buttons.addWidget(copy)
            body.addLayout(buttons)
        row.addWidget(card, 0)
        if not user:
            row.addStretch(1)
        self.layout.addLayout(row)
        return text_label

    def render(self, messages: list[dict], *, scroll_to_latest=False):
        # Progress can arrive frequently. Keep native cards and text selection
        # stable unless visible content has actually changed.
        rows = [repr({key: value.cacheKey() if key == "preview" and value is not None else value
                      for key, value in message.items()}) for message in messages]
        stream_shapes = [repr({key: value for key, value in message.items() if key != "text"})
                         if message.get("kind") == "conversation" and message.get("state") == "running"
                         else None for message in messages]
        signature = tuple(rows)
        bar = self.verticalScrollBar()
        at_bottom = bool(messages) and (scroll_to_latest or bar.value() >= bar.maximum() - 24)
        self._following = at_bottom
        position = bar.value() if messages else 0
        if signature == self._signature:
            if scroll_to_latest:
                bar.setValue(bar.maximum())
            return
        self._expanded_artifacts.intersection_update(
            tuple(str(artifact["url"]) for artifact in message.get("artifacts", []))
            for message in messages if len(message.get("artifacts", [])) > 3
        )
        self._signature = signature
        old_count = len(self._row_signatures)
        # Streaming usually changes only the last card. Keep the unchanged
        # prefix (including selections, tables and expanded artifacts) alive
        # instead of allocating the whole conversation on every token preview.
        prefix = 0
        for previous, current in zip(self._row_signatures, rows, strict=False):
            if previous != current:
                # A streamed reply changes text, not its controls or identity.
                # Keep its native widgets alive instead of rebuilding the card
                # and a progress animation for each token batch.
                shape = stream_shapes[prefix]
                text_label = self._message_labels[prefix]
                if shape is None or shape != self._stream_shapes[prefix] or text_label is None:
                    break
                text_label.setText(rich_text(str(messages[prefix].get("text", ""))))
                text_label.parentWidget().setProperty("messagePlainText", str(messages[prefix].get("text", "")))
            prefix += 1
        self._row_signatures = rows
        self._stream_shapes = stream_shapes
        self._message_labels = self._message_labels[:prefix]
        while self.layout.count() > prefix:
            item = self.layout.takeAt(prefix)
            if item.widget():
                item.widget().hide()
                item.widget().deleteLater()
            elif item.layout():
                while item.layout().count():
                    child = item.layout().takeAt(0)
                    if child.widget():
                        child.widget().hide()
                        child.widget().deleteLater()
                item.layout().deleteLater()
        self._plain_text = "\n\n".join(str(message.get("text", "")) for message in messages)
        if not messages:
            self._welcome()
        for index, message in enumerate(messages[prefix:], start=prefix):
            text_label = self._card(message)
            self._message_labels.append(text_label)
            shell_motion = getattr(self.window(), "dock_animation", None)
            shell_moving = shell_motion and shell_motion.state() == QAbstractAnimation.State.Running
            if (not shell_moving and old_count and index >= old_count and text_label is not None
                    and self.isVisible() and at_bottom and not reduced(self)):
                card = text_label.parentWidget()
                effect = QGraphicsOpacityEffect(card)
                card.setGraphicsEffect(effect)
                effect.setOpacity(0)
                arrival = Tween(card, effect.setOpacity, 180, "easeOutCubic")
                arrival.finished.connect(lambda effect=effect: effect.setEnabled(False))
                # Qt owns both callback and animation: changing chats cancels it.
                QTimer.singleShot(0, card, lambda arrival=arrival: arrival.play(0, 1))
        if messages:
            self.layout.addStretch(1)
        self._fit_user_bubbles()
        self.content.adjustSize()
        bar.setValue(bar.maximum() if at_bottom else position)
        # Coalesce layout restores: an older empty-state callback must never
        # move a newly rendered answer back to the top. Qt owns timer lifetime.
        self._scroll_target = (at_bottom, position)
        self._scroll_timer.start(0)

    def copy_text(self):
        QApplication.clipboard().setText(self._plain_text)
