"""
Desktop batch transcription UI for Chandra OCR 2.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

from PySide6.QtCore import QEvent, QObject, QThread, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QCloseEvent, QFont, QFontDatabase, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QStyle,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ocr_core import INITIAL_DIR, SUPPORTED_IMAGE_SUFFIXES, configure_runtime_noise, load_model, transcribe


APP_STYLESHEET = """
QWidget {
    background: #f4f1ea;
    color: #243126;
    font-family: "Segoe UI";
    font-size: 10pt;
}

QMainWindow {
    background: #f4f1ea;
}

QFrame#Panel,
QPlainTextEdit,
QScrollArea,
QTabWidget::pane,
QStackedWidget {
    background: #fffdf8;
    border: 1px solid #d8d0c2;
    border-radius: 16px;
}

QFrame#DropZone {
    background: #f8f6f0;
    border: 2px dashed #56786b;
    border-radius: 20px;
}

QFrame#DropZone[active="true"] {
    background: #eef4f1;
    border-color: #2f5d50;
}

QFrame#DropZone[compact="true"] {
    border-radius: 14px;
}

QPushButton,
QToolButton {
    background: #355f51;
    border: none;
    border-radius: 12px;
    color: white;
    min-height: 18px;
    padding: 10px 16px;
}

QPushButton:hover,
QToolButton:hover {
    background: #2b4d42;
}

QPushButton:disabled,
QToolButton:disabled {
    background: #9aaba4;
    color: #eef2ef;
}

QProgressBar {
    background: #e5ddd0;
    border: none;
    border-radius: 8px;
    min-height: 12px;
    text-align: center;
}

QProgressBar::chunk {
    background: #56786b;
    border-radius: 8px;
}

QTabBar::tab {
    background: #ebe4d7;
    border: 1px solid #d8d0c2;
    border-bottom: none;
    border-top-left-radius: 10px;
    border-top-right-radius: 10px;
    padding: 10px 14px;
    margin-right: 4px;
}

QTabBar::tab:selected {
    background: #fffdf8;
}
"""


STATUS_QUEUED = "Queued"
STATUS_TRANSCRIBING = "Transcribing"
STATUS_READY = "Ready"
STATUS_ERROR = "Error"


@dataclass
class TranscriptionJob:
    path: Path
    status: str = STATUS_QUEUED
    markdown: str = ""
    error: str = ""
    saved: bool = False
    transcribed: bool = False


def is_supported_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES


def normalize_paths(paths: list[str | Path]) -> list[Path]:
    normalized: list[Path] = []
    seen: set[str] = set()
    for raw_path in paths:
        path = Path(raw_path).expanduser()
        if not path.exists() or not is_supported_image(path):
            continue
        resolved = path.resolve()
        key = str(resolved).lower()
        if key in seen:
            continue
        seen.add(key)
        normalized.append(resolved)
    return normalized


class DropZone(QFrame):
    filesDropped = Signal(list)
    browseRequested = Signal()

    def __init__(self, *, compact: bool = False) -> None:
        super().__init__()
        self.setObjectName("DropZone")
        self.setProperty("active", False)
        self.setProperty("compact", compact)
        self.setAcceptDrops(True)

        layout = QVBoxLayout(self)
        if compact:
            layout.setContentsMargins(14, 8, 14, 8)
            layout.setSpacing(2)
            title_text = "Drop Files"
            subtitle_text = "JPG, PNG, TIFF, BMP, WEBP"
            title_size = 11
            self.setMinimumSize(230, 56)
            self.setMaximumHeight(66)
        else:
            layout.setContentsMargins(28, 26, 28, 26)
            layout.setSpacing(10)
            title_text = "Drop handwritten note images here"
            subtitle_text = "Add one or more JPG, PNG, TIFF, BMP, or WEBP files, or click to browse."
            title_size = 15

        title = QLabel(title_text)
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title.setFont(QFont("Segoe UI Semibold", title_size))

        subtitle = QLabel(subtitle_text)
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        subtitle.setWordWrap(True)
        subtitle.setStyleSheet("color: #5b695e;")

        layout.addWidget(title)
        layout.addWidget(subtitle)

        if not compact:
            hint = QLabel("Each image gets its own tab with an editable markdown editor after transcription.")
            hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hint.setStyleSheet("color: #5b695e;")
            layout.addWidget(hint)

    def dragEnterEvent(self, event) -> None:
        paths = self._extract_paths(event.mimeData().urls())
        if paths:
            self.setProperty("active", True)
            self.style().unpolish(self)
            self.style().polish(self)
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._set_inactive()
        super().dragLeaveEvent(event)

    def dropEvent(self, event) -> None:
        self._set_inactive()
        paths = self._extract_paths(event.mimeData().urls())
        if paths:
            self.filesDropped.emit([str(path) for path in paths])
            event.acceptProposedAction()
        else:
            event.ignore()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.browseRequested.emit()
        super().mouseReleaseEvent(event)

    def _extract_paths(self, urls) -> list[Path]:
        local_paths = [Path(url.toLocalFile()) for url in urls if url.isLocalFile()]
        return normalize_paths(local_paths)

    def _set_inactive(self) -> None:
        self.setProperty("active", False)
        self.style().unpolish(self)
        self.style().polish(self)


class ImageScrollArea(QScrollArea):
    zoomRequested = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self._panning = False
        self._pan_start_pos = None
        self._start_h_value = 0
        self._start_v_value = 0

        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setWidgetResizable(False)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.viewport().installEventFilter(self)
        self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)

    def setWidget(self, widget) -> None:
        current_widget = self.widget()
        if current_widget is not None:
            current_widget.removeEventFilter(self)
        super().setWidget(widget)
        if widget is not None:
            widget.installEventFilter(self)
            widget.setCursor(Qt.CursorShape.OpenHandCursor)

    def eventFilter(self, watched, event):
        if watched in {self.viewport(), self.widget()}:
            event_type = event.type()

            if event_type == QEvent.Type.Wheel:
                if event.modifiers() & Qt.KeyboardModifier.ControlModifier and event.angleDelta().y() != 0:
                    self.zoomRequested.emit(event.angleDelta().y())
                    event.accept()
                    return True

            if event_type == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._panning = True
                self._pan_start_pos = event.position().toPoint()
                self._start_h_value = self.horizontalScrollBar().value()
                self._start_v_value = self.verticalScrollBar().value()
                self._set_hand_cursor(closed=True)
                event.accept()
                return True

            if event_type == QEvent.Type.MouseMove and self._panning and self._pan_start_pos is not None:
                delta = event.position().toPoint() - self._pan_start_pos
                self.pan_by(-delta.x(), -delta.y(), start_values=(self._start_h_value, self._start_v_value))
                event.accept()
                return True

            if event_type == QEvent.Type.MouseButtonRelease and self._panning and event.button() == Qt.MouseButton.LeftButton:
                self._panning = False
                self._pan_start_pos = None
                self._set_hand_cursor(closed=False)
                event.accept()
                return True

        return super().eventFilter(watched, event)

    def pan_by(self, delta_x: int, delta_y: int, *, start_values: tuple[int, int] | None = None) -> None:
        if start_values is None:
            start_h, start_v = self.horizontalScrollBar().value(), self.verticalScrollBar().value()
        else:
            start_h, start_v = start_values
        self.horizontalScrollBar().setValue(start_h + delta_x)
        self.verticalScrollBar().setValue(start_v + delta_y)

    def _set_hand_cursor(self, *, closed: bool) -> None:
        cursor = Qt.CursorShape.ClosedHandCursor if closed else Qt.CursorShape.OpenHandCursor
        self.viewport().setCursor(cursor)
        widget = self.widget()
        if widget is not None:
            widget.setCursor(cursor)


class ImageEditorPage(QWidget):
    markdownEdited = Signal(str)

    def __init__(self, job: TranscriptionJob) -> None:
        super().__init__()
        self.job = job
        self._syncing_editor = False
        self._source_pixmap = self._load_oriented_pixmap(job.path)
        self._fit_mode = True
        self._manual_zoom_factor = 1.0

        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(16, 16, 16, 16)
        root_layout.setSpacing(12)

        self.status_label = QLabel()
        self.status_label.setFont(QFont("Segoe UI Semibold", 12))

        self.meta_label = QLabel()
        self.meta_label.setWordWrap(True)
        self.meta_label.setStyleSheet("color: #5b695e;")

        content_splitter = QSplitter(Qt.Orientation.Horizontal)
        content_splitter.setChildrenCollapsible(False)
        content_splitter.setHandleWidth(10)

        image_panel = QFrame()
        image_panel.setObjectName("Panel")
        image_layout = QVBoxLayout(image_panel)
        image_layout.setContentsMargins(16, 16, 16, 16)
        image_layout.setSpacing(10)

        image_title = QLabel("Source image")
        image_title.setFont(QFont("Segoe UI Semibold", 11))

        image_hint = QLabel("Use the buttons or Ctrl + mouse wheel to zoom, then left-drag like a hand to move around the page.")
        image_hint.setWordWrap(True)
        image_hint.setStyleSheet("color: #5b695e;")

        zoom_row = QWidget()
        zoom_layout = QHBoxLayout(zoom_row)
        zoom_layout.setContentsMargins(0, 0, 0, 0)
        zoom_layout.setSpacing(8)

        self.zoom_out_button = QToolButton()
        self.zoom_out_button.setText("-")
        self.zoom_out_button.clicked.connect(self.zoom_out)

        self.zoom_in_button = QToolButton()
        self.zoom_in_button.setText("+")
        self.zoom_in_button.clicked.connect(self.zoom_in)

        self.zoom_actual_button = QToolButton()
        self.zoom_actual_button.setText("100%")
        self.zoom_actual_button.clicked.connect(self.show_actual_size)

        self.zoom_fit_button = QToolButton()
        self.zoom_fit_button.setText("Fit")
        self.zoom_fit_button.clicked.connect(self.show_fit_width)

        self.zoom_label = QLabel()
        self.zoom_label.setStyleSheet("color: #5b695e;")

        zoom_layout.addWidget(self.zoom_out_button)
        zoom_layout.addWidget(self.zoom_in_button)
        zoom_layout.addWidget(self.zoom_actual_button)
        zoom_layout.addWidget(self.zoom_fit_button)
        zoom_layout.addWidget(self.zoom_label)
        zoom_layout.addStretch(1)

        self.image_scroll = ImageScrollArea()
        self.image_scroll.zoomRequested.connect(self._handle_scroll_zoom)

        self.image_label = QLabel("Loading image preview...")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignHCenter)
        self.image_label.setStyleSheet(
            "background: #f8f4ec; border: 1px solid #ddd3c4; border-radius: 16px; color: #7a837b;"
        )
        self.image_scroll.setWidget(self.image_label)

        image_layout.addWidget(image_title)
        image_layout.addWidget(image_hint)
        image_layout.addWidget(zoom_row)
        image_layout.addWidget(self.image_scroll, 1)

        editor_panel = QFrame()
        editor_panel.setObjectName("Panel")
        editor_layout = QVBoxLayout(editor_panel)
        editor_layout.setContentsMargins(16, 16, 16, 16)
        editor_layout.setSpacing(10)

        editor_title = QLabel("Markdown editor")
        editor_title.setFont(QFont("Segoe UI Semibold", 11))

        editor_hint = QLabel("Review the OCR output here, fix mistakes, then save the current page or all pages.")
        editor_hint.setWordWrap(True)
        editor_hint.setStyleSheet("color: #5b695e;")

        self.editor = QPlainTextEdit()
        self.editor.setFrameShape(QFrame.Shape.NoFrame)
        self.editor.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self.editor.textChanged.connect(self._on_text_changed)

        editor_layout.addWidget(editor_title)
        editor_layout.addWidget(editor_hint)
        editor_layout.addWidget(self.editor, 1)

        content_splitter.addWidget(image_panel)
        content_splitter.addWidget(editor_panel)
        content_splitter.setSizes([560, 860])

        root_layout.addWidget(self.status_label)
        root_layout.addWidget(self.meta_label)
        root_layout.addWidget(content_splitter, 1)

        self.update_from_job(job)
        QTimer.singleShot(0, self._update_image_display)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_image_display()

    def update_from_job(self, job: TranscriptionJob) -> None:
        self.job = job
        self.status_label.setText(self._status_text())
        self.status_label.setStyleSheet(self._status_style())
        self.meta_label.setText(f"Status: {job.status} | Source: {job.path}")

        if job.transcribed:
            self.editor.setReadOnly(False)
            self.editor.setPlaceholderText("")
            self._set_editor_text(job.markdown)
        else:
            self.editor.setReadOnly(True)
            if job.status == STATUS_ERROR:
                self._set_editor_text(f"Transcription failed.\n\n{job.error}")
            elif job.status == STATUS_TRANSCRIBING:
                self._set_editor_text(
                    "Transcribing...\n\nEditable markdown will appear here as soon as this page is ready."
                )
            else:
                self._set_editor_text(
                    "This page is waiting in the queue. Start the batch to generate editable markdown."
                )

    def current_markdown(self) -> str:
        if not self.job.transcribed:
            return self.job.markdown
        return self.editor.toPlainText()

    def zoom_in(self) -> None:
        self._set_manual_zoom(self._current_scale_factor() * 1.25)

    def zoom_out(self) -> None:
        self._set_manual_zoom(self._current_scale_factor() / 1.25)

    def show_actual_size(self) -> None:
        self._set_manual_zoom(1.0)

    def show_fit_width(self) -> None:
        self._fit_mode = True
        self._update_image_display()

    def current_zoom_percent(self) -> int:
        return round(self._current_scale_factor() * 100)

    def _set_editor_text(self, text: str) -> None:
        if self.editor.toPlainText() == text:
            return
        self._syncing_editor = True
        self.editor.setPlainText(text)
        self._syncing_editor = False

    def _on_text_changed(self) -> None:
        if self._syncing_editor:
            return
        self.markdownEdited.emit(self.editor.toPlainText())

    def _handle_scroll_zoom(self, angle_delta_y: int) -> None:
        if angle_delta_y == 0:
            return
        steps = angle_delta_y / 120
        self._set_manual_zoom(self._current_scale_factor() * (1.2 ** steps))

    def _load_oriented_pixmap(self, path: Path) -> QPixmap:
        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        image = reader.read()
        if not image.isNull():
            return QPixmap.fromImage(image)
        return QPixmap(str(path))

    def _update_image_display(self) -> None:
        if self._source_pixmap.isNull():
            self.image_label.setText("Unable to render image preview")
            self.image_label.setPixmap(QPixmap())
            self.image_label.setMinimumSize(0, 0)
            self.zoom_label.setText("Zoom unavailable")
            return

        scale_factor = self._current_scale_factor()
        target_width = max(1, int(self._source_pixmap.width() * scale_factor))
        target_height = max(1, int(self._source_pixmap.height() * scale_factor))
        scaled = self._source_pixmap.scaled(
            target_width,
            target_height,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setText("")
        self.image_label.setPixmap(scaled)
        self.image_label.setFixedSize(scaled.size())
        mode_label = "Fit" if self._fit_mode else "Manual"
        self.zoom_label.setText(f"Zoom: {mode_label} {self.current_zoom_percent()}%")

    def _fit_scale_factor(self) -> float:
        if self._source_pixmap.isNull():
            return 1.0
        available_width = max(260, self.image_scroll.viewport().width() - 16)
        return min(1.0, available_width / self._source_pixmap.width())

    def _current_scale_factor(self) -> float:
        if self._fit_mode:
            return self._fit_scale_factor()
        return self._manual_zoom_factor

    def _set_manual_zoom(self, scale_factor: float) -> None:
        self._fit_mode = False
        self._manual_zoom_factor = max(0.15, min(6.0, scale_factor))
        self._update_image_display()

    def _status_text(self) -> str:
        if self.job.status == STATUS_ERROR and self.job.error:
            return f"Error - {self.job.error}"
        if self.job.transcribed:
            return "Ready - saved" if self.job.saved else "Ready - editable"
        return self.job.status

    def _status_style(self) -> str:
        if self.job.status == STATUS_ERROR:
            return "color: #8c3027;"
        if self.job.transcribed:
            return "color: #2b4d42;"
        return "color: #243126;"


class OcrWorker(QObject):
    statusMessage = Signal(str)
    fileStatusChanged = Signal(str, str)
    fileCompleted = Signal(str, str)
    fileFailed = Signal(str, str)
    batchProgress = Signal(int, int)
    batchFinished = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._model = None
        self._processor = None

    def process_batch(self, file_paths: list[str]) -> None:
        total = len(file_paths)
        if total == 0:
            self.batchFinished.emit()
            return

        try:
            configure_runtime_noise()
            if self._model is None or self._processor is None:
                self._model, self._processor = load_model(
                    status_callback=self.statusMessage.emit,
                    console=False,
                    use_spinner=False,
                )
        except Exception as exc:
            message = f"Failed to initialize OCR model: {exc}"
            self.statusMessage.emit(message)
            for path in file_paths:
                self.fileFailed.emit(path, message)
            self.batchFinished.emit()
            return

        completed = 0
        for index, file_path in enumerate(file_paths, start=1):
            file_name = Path(file_path).name
            self.fileStatusChanged.emit(file_path, STATUS_TRANSCRIBING)
            self.statusMessage.emit(f"Transcribing {file_name} ({index}/{total})...")
            try:
                markdown = transcribe(
                    file_path,
                    self._model,
                    self._processor,
                    status_callback=lambda message, item=file_name: self.statusMessage.emit(
                        f"{item}: {message}"
                    ),
                    console=False,
                    use_spinner=False,
                )
            except Exception as exc:
                self.fileFailed.emit(file_path, str(exc))
                self.statusMessage.emit(f"Failed on {file_name}: {exc}")
            else:
                self.fileCompleted.emit(file_path, markdown)
            completed += 1
            self.batchProgress.emit(completed, total)

        self.statusMessage.emit(f"Finished batch: {completed}/{total} files processed.")
        self.batchFinished.emit()


class TranscribeWindow(QMainWindow):
    startBatchRequested = Signal(list)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Chandra OCR Batch Transcriber")
        self.resize(1480, 940)

        self.jobs: dict[str, TranscriptionJob] = {}
        self.job_tabs: dict[str, ImageEditorPage] = {}
        self.processing = False
        self._last_batch_total = 0

        self._build_ui()
        self._setup_worker()
        self._refresh_workspace_state()
        self._refresh_controls()

    def _build_ui(self) -> None:
        root = QWidget()
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(20, 20, 20, 20)
        root_layout.setSpacing(16)

        header = QWidget()
        header_layout = QVBoxLayout(header)
        header_layout.setContentsMargins(0, 0, 0, 0)
        header_layout.setSpacing(4)

        title = QLabel("Batch handwriting transcription")
        title.setFont(QFont("Segoe UI Semibold", 20))

        subtitle = QLabel(
            "Queue multiple pages, zoom into the source image, and correct the markdown beside it before saving."
        )
        subtitle.setStyleSheet("color: #59675c;")
        subtitle.setWordWrap(True)

        header_layout.addWidget(title)
        header_layout.addWidget(subtitle)

        controls = QWidget()
        controls_layout = QHBoxLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setSpacing(10)

        self.browse_button = QPushButton("Browse Images")
        self.browse_button.clicked.connect(self.browse_files)

        self.transcribe_button = QPushButton("Transcribe Queue")
        self.transcribe_button.clicked.connect(self.start_transcription)

        self.drop_zone = DropZone(compact=True)
        self.drop_zone.filesDropped.connect(self.add_files)
        self.drop_zone.browseRequested.connect(self.browse_files)

        self.summary_label = QLabel()
        self.summary_label.setStyleSheet("color: #59675c;")
        self.summary_label.setWordWrap(True)

        controls_layout.addWidget(self.browse_button)
        controls_layout.addWidget(self.transcribe_button)
        controls_layout.addWidget(self.drop_zone)
        controls_layout.addStretch(1)
        controls_layout.addWidget(self.summary_label, 1)

        self.empty_state = QFrame()
        self.empty_state.setObjectName("Panel")
        empty_layout = QVBoxLayout(self.empty_state)
        empty_layout.setContentsMargins(32, 32, 32, 32)
        empty_layout.setSpacing(10)

        empty_title = QLabel("No images queued yet")
        empty_title.setFont(QFont("Segoe UI Semibold", 16))
        empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        empty_text = QLabel(
            "Use Browse Images or drop files into the strip above. Each page will open in its own tab with a zoomable image on the left and an editable markdown panel on the right."
        )
        empty_text.setWordWrap(True)
        empty_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_text.setStyleSheet("color: #59675c;")

        empty_layout.addStretch(1)
        empty_layout.addWidget(empty_title)
        empty_layout.addWidget(empty_text)
        empty_layout.addStretch(1)

        self.workspace_tabs = QTabWidget()

        self.workspace_stack = QStackedWidget()
        self.workspace_stack.addWidget(self.empty_state)
        self.workspace_stack.addWidget(self.workspace_tabs)

        footer = QWidget()
        footer_layout = QHBoxLayout(footer)
        footer_layout.setContentsMargins(0, 0, 0, 0)
        footer_layout.setSpacing(12)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Idle")

        self.status_label = QLabel("Ready.")
        self.status_label.setMinimumWidth(320)
        self.status_label.setStyleSheet("color: #425248;")
        self.status_label.setWordWrap(True)

        self.save_button = QToolButton()
        self.save_button.setText("Save")
        self.save_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)

        save_menu = QMenu(self.save_button)
        self.save_selected_action = QAction("Save Current Page...", self)
        self.save_selected_action.triggered.connect(self.save_selected)
        self.save_all_action = QAction("Save All...", self)
        self.save_all_action.triggered.connect(self.save_all)
        save_menu.addAction(self.save_selected_action)
        save_menu.addAction(self.save_all_action)

        self.save_button.setMenu(save_menu)
        self.save_button.clicked.connect(self.save_selected)

        footer_layout.addWidget(self.progress_bar, 1)
        footer_layout.addWidget(self.status_label, 2)
        footer_layout.addWidget(self.save_button)

        root_layout.addWidget(header)
        root_layout.addWidget(controls)
        root_layout.addWidget(self.workspace_stack, 1)
        root_layout.addWidget(footer)

        self.setCentralWidget(root)
        self.workspace_tabs.currentChanged.connect(self._on_current_tab_changed)

    def _setup_worker(self) -> None:
        self.worker = OcrWorker()
        self.worker_thread = QThread(self)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.start()

        self.startBatchRequested.connect(self.worker.process_batch)
        self.worker.statusMessage.connect(self._set_status_message)
        self.worker.fileStatusChanged.connect(self._on_file_status_changed)
        self.worker.fileCompleted.connect(self._on_file_completed)
        self.worker.fileFailed.connect(self._on_file_failed)
        self.worker.batchProgress.connect(self._on_batch_progress)
        self.worker.batchFinished.connect(self._on_batch_finished)

    def browse_files(self) -> None:
        selected, _ = QFileDialog.getOpenFileNames(
            self,
            "Select images to transcribe",
            INITIAL_DIR if Path(INITIAL_DIR).exists() else str(Path.cwd()),
            "Images (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp);;All files (*.*)",
        )
        if selected:
            self.add_files(selected)

    def add_files(self, paths: list[str]) -> None:
        new_paths = normalize_paths(paths)
        if not new_paths:
            QMessageBox.information(
                self,
                "No supported images",
                "Drop or choose image files in JPG, PNG, TIFF, BMP, or WEBP format.",
            )
            return

        first_new_page: ImageEditorPage | None = None
        had_image_tabs = bool(self.job_tabs)
        added = 0

        for path in new_paths:
            key = self._job_key(path)
            if key in self.jobs:
                continue

            job = TranscriptionJob(path=path)
            self.jobs[key] = job

            page = ImageEditorPage(job)
            page.markdownEdited.connect(lambda text, item_key=key: self._on_markdown_edited(item_key, text))
            self.job_tabs[key] = page

            index = self.workspace_tabs.addTab(page, job.path.name)
            self.workspace_tabs.setTabToolTip(index, str(job.path))
            self._refresh_tab(job)

            if first_new_page is None:
                first_new_page = page
            added += 1

        if added == 0:
            self._set_status_message("All selected files are already in the queue.")
        else:
            self._set_status_message(f"Added {added} file(s) to the queue.")

        self._refresh_workspace_state()
        if (not had_image_tabs or self.workspace_tabs.currentWidget() is None) and first_new_page is not None:
            self.workspace_tabs.setCurrentWidget(first_new_page)

        self._refresh_controls()

    def start_transcription(self) -> None:
        if self.processing:
            return

        pending = [job for job in self.jobs.values() if not job.transcribed]
        if not pending:
            self._set_status_message("Everything in the queue has already been transcribed.")
            self._refresh_controls()
            return

        for job in pending:
            job.status = STATUS_QUEUED
            job.error = ""
            self._refresh_job(job)

        self.processing = True
        self._last_batch_total = len(pending)
        self.progress_bar.setRange(0, len(pending))
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat(f"0 / {len(pending)}")
        self._set_status_message("Starting transcription queue...")
        self._refresh_controls()
        self.startBatchRequested.emit([str(job.path) for job in pending])

    def save_selected(self) -> None:
        job = self._current_job()
        if job is None or not job.transcribed:
            QMessageBox.information(
                self,
                "Nothing to save",
                "Open a transcribed image tab first, then save the current page.",
            )
            return

        output_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save markdown file",
            str(job.path.with_suffix(".md")),
            "Markdown (*.md);;Text files (*.txt);;All files (*.*)",
        )
        if not output_path:
            return

        destination = self.export_job(job, Path(output_path))
        self._refresh_controls()
        self._set_status_message(f"Saved {job.path.name} to {destination}.")

    def save_all(self) -> None:
        completed_jobs = [job for job in self.jobs.values() if job.transcribed]
        if not completed_jobs:
            QMessageBox.information(self, "Nothing to save", "There are no completed transcriptions yet.")
            return

        directory = QFileDialog.getExistingDirectory(self, "Choose export folder")
        if not directory:
            return

        output_dir = Path(directory)
        saved_paths = self.export_all_to(output_dir)
        self._refresh_controls()
        self._set_status_message(f"Saved {len(saved_paths)} markdown file(s) to {output_dir}.")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.processing:
            QMessageBox.warning(
                self,
                "Transcription in progress",
                "Wait for the current batch to finish before closing the application.",
            )
            event.ignore()
            return

        self.worker_thread.quit()
        self.worker_thread.wait(5000)
        super().closeEvent(event)

    def export_job(self, job: TranscriptionJob, destination: Path) -> Path:
        page = self.job_tabs.get(self._job_key(job.path))
        if page is not None and job.transcribed:
            job.markdown = page.current_markdown()

        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(job.markdown, encoding="utf-8")
        job.saved = True
        self._refresh_job(job)
        return destination

    def export_all_to(self, directory: Path) -> list[Path]:
        completed_jobs = [job for job in self.jobs.values() if job.transcribed]
        reserved: set[Path] = set()
        saved_paths: list[Path] = []
        for job in completed_jobs:
            destination = self._unique_output_path(directory, job.path.stem, reserved)
            saved_paths.append(self.export_job(job, destination))
        self._refresh_controls()
        return saved_paths

    def _set_status_message(self, message: str) -> None:
        self.status_label.setText(message)

    def _on_file_status_changed(self, file_path: str, status: str) -> None:
        job = self.jobs.get(self._job_key(file_path))
        if job is None:
            return
        job.status = status
        self._refresh_job(job)
        self._refresh_controls()

    def _on_file_completed(self, file_path: str, markdown_text: str) -> None:
        job = self.jobs.get(self._job_key(file_path))
        if job is None:
            return
        job.status = STATUS_READY
        job.markdown = markdown_text
        job.error = ""
        job.saved = False
        job.transcribed = True
        self._refresh_job(job)
        self._refresh_controls()

    def _on_file_failed(self, file_path: str, error_message: str) -> None:
        job = self.jobs.get(self._job_key(file_path))
        if job is None:
            return
        job.status = STATUS_ERROR
        job.error = error_message
        job.transcribed = False
        self._refresh_job(job)
        self._refresh_controls()

    def _on_markdown_edited(self, key: str, text: str) -> None:
        job = self.jobs.get(key)
        if job is None or not job.transcribed:
            return

        job.markdown = text
        if job.saved:
            job.saved = False
            self._refresh_job(job)
        self._refresh_controls()

    def _on_batch_progress(self, completed: int, total: int) -> None:
        self.progress_bar.setRange(0, max(total, 1))
        self.progress_bar.setValue(completed)
        self.progress_bar.setFormat(f"{completed} / {total}")

    def _on_batch_finished(self) -> None:
        self.processing = False
        self._refresh_controls()
        if self._last_batch_total == 0:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("Idle")
            return

        self.progress_bar.setRange(0, max(self._last_batch_total, 1))
        self.progress_bar.setValue(self.progress_bar.maximum())
        self.progress_bar.setFormat(f"{self.progress_bar.value()} / {self.progress_bar.maximum()}")

    def _refresh_job(self, job: TranscriptionJob) -> None:
        page = self.job_tabs.get(self._job_key(job.path))
        if page is not None:
            page.update_from_job(job)
        self._refresh_tab(job)
        self._refresh_workspace_state()

    def _refresh_tab(self, job: TranscriptionJob) -> None:
        page = self.job_tabs.get(self._job_key(job.path))
        if page is None:
            return
        index = self.workspace_tabs.indexOf(page)
        if index < 0:
            return
        self.workspace_tabs.setTabText(index, job.path.name)
        self.workspace_tabs.setTabIcon(index, self._status_icon(job))
        self.workspace_tabs.setTabToolTip(index, f"{job.path}\n{self._display_status(job)}")

    def _refresh_workspace_state(self) -> None:
        self.workspace_stack.setCurrentWidget(self.workspace_tabs if self.jobs else self.empty_state)

    def _display_status(self, job: TranscriptionJob) -> str:
        if job.status == STATUS_ERROR and job.error:
            return f"Error - {job.error}"
        if job.transcribed:
            return "Ready - saved" if job.saved else "Ready - editable"
        return job.status

    def _status_icon(self, job: TranscriptionJob):
        if job.status == STATUS_ERROR:
            return self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxCritical)
        if job.transcribed:
            return self.style().standardIcon(QStyle.StandardPixmap.SP_DialogApplyButton)
        if job.status == STATUS_TRANSCRIBING:
            return self.style().standardIcon(QStyle.StandardPixmap.SP_BrowserReload)
        return self.style().standardIcon(QStyle.StandardPixmap.SP_FileIcon)

    def _refresh_controls(self) -> None:
        ready_count = sum(1 for job in self.jobs.values() if job.transcribed)
        error_count = sum(1 for job in self.jobs.values() if job.status == STATUS_ERROR)
        queued_count = sum(
            1 for job in self.jobs.values() if not job.transcribed and job.status in {STATUS_QUEUED, STATUS_TRANSCRIBING}
        )

        self.transcribe_button.setEnabled(not self.processing and any(not job.transcribed for job in self.jobs.values()))
        self.save_button.setEnabled(ready_count > 0)

        current_job = self._current_job()
        self.save_selected_action.setEnabled(current_job is not None and current_job.transcribed)
        self.save_all_action.setEnabled(ready_count > 0)

        self.summary_label.setText(
            f"{len(self.jobs)} image(s) | {ready_count} editable | {queued_count} queued | {error_count} error"
        )

    def _on_current_tab_changed(self, index: int) -> None:
        del index
        self._refresh_controls()

    def _current_job(self) -> TranscriptionJob | None:
        page = self.workspace_tabs.currentWidget()
        if not isinstance(page, ImageEditorPage):
            return None
        return page.job

    def _job_key(self, path: str | Path) -> str:
        return str(Path(path).resolve()).lower()

    def _unique_output_path(self, directory: Path, stem: str, reserved: set[Path]) -> Path:
        candidate = directory / f"{stem}.md"
        counter = 2
        while candidate.exists() or candidate in reserved:
            candidate = directory / f"{stem}-{counter}.md"
            counter += 1
        reserved.add(candidate)
        return candidate


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch handwritten note transcription UI")
    parser.add_argument("files", nargs="*", help="Optional images to preload into the queue")
    parser.add_argument("--autostart", action="store_true", help="Start transcription immediately")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    app = QApplication(sys.argv if argv is None else [sys.argv[0], *argv])
    app.setStyleSheet(APP_STYLESHEET)
    app.setApplicationName("Chandra OCR Batch Transcriber")

    window = TranscribeWindow()
    window.show()

    if args.files:
        window.add_files(args.files)

    if args.autostart and args.files:
        QTimer.singleShot(0, window.start_transcription)

    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())