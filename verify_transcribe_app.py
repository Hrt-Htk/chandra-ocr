"""
End-to-end verification runner for the batch transcription UI.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication

from transcribe_app import APP_STYLESHEET, TranscribeWindow


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "Images"
ARTIFACT_DIR = ROOT / "verification_artifacts"
EXPORT_DIR = ROOT / "verification_exports"


def reset_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


class VerificationRunner:
    def __init__(self, app: QApplication) -> None:
        self.app = app
        self.window = TranscribeWindow()
        self.exit_code = 0
        self.verification_note = "Verification note: manual edit preserved."

    def start(self) -> None:
        image_paths = sorted(str(path) for path in IMAGE_DIR.iterdir() if path.is_file())
        if not image_paths:
            print("No images found to verify.")
            self.app.exit(1)
            return

        reset_directory(ARTIFACT_DIR)
        reset_directory(EXPORT_DIR)

        self.window.show()
        self.window.add_files(image_paths)
        if self.window.workspace_tabs.count() > 0:
            self.window.workspace_tabs.setCurrentIndex(0)
        self.app.processEvents()
        self.capture("01-loaded-tabs.png")

        self.window.start_transcription()
        QTimer.singleShot(1000, self.check_progress)

    def check_progress(self) -> None:
        self.app.processEvents()
        if self.window.processing:
            QTimer.singleShot(1000, self.check_progress)
            return

        jobs = list(self.window.jobs.values())
        failures = [job for job in jobs if not job.markdown]
        if failures:
            print("Verification failed: one or more jobs did not produce markdown.")
            for job in failures:
                print(f"{job.path.name} | {job.status} | {job.error}")
            self.exit_code = 1

        keys = list(self.window.job_tabs.keys())
        if keys:
            first_page = self.window.job_tabs[keys[0]]
            self.window.workspace_tabs.setCurrentWidget(first_page)
            self.app.processEvents()

            start_zoom = first_page.current_zoom_percent()
            wheel_event = QWheelEvent(
                QPointF(60, 60),
                QPointF(60, 60),
                QPoint(0, 0),
                QPoint(0, 120),
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.ControlModifier,
                Qt.ScrollPhase.ScrollUpdate,
                False,
            )
            QApplication.sendEvent(first_page.image_label, wheel_event)
            self.app.processEvents()
            print(f"ctrl_wheel_zoomed={first_page.current_zoom_percent() > start_zoom}")

            first_page.show_actual_size()
            self.app.processEvents()
            hbar = first_page.image_scroll.horizontalScrollBar()
            vbar = first_page.image_scroll.verticalScrollBar()
            hbar.setValue(hbar.maximum() // 2)
            vbar.setValue(vbar.maximum() // 2)
            start_scroll = (hbar.value(), vbar.value())

            press_event = QMouseEvent(
                QEvent.Type.MouseButtonPress,
                QPointF(140, 140),
                QPointF(140, 140),
                QPointF(140, 140),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            move_event = QMouseEvent(
                QEvent.Type.MouseMove,
                QPointF(90, 90),
                QPointF(90, 90),
                QPointF(90, 90),
                Qt.MouseButton.NoButton,
                Qt.MouseButton.LeftButton,
                Qt.KeyboardModifier.NoModifier,
            )
            release_event = QMouseEvent(
                QEvent.Type.MouseButtonRelease,
                QPointF(90, 90),
                QPointF(90, 90),
                QPointF(90, 90),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            QApplication.sendEvent(first_page.image_label, press_event)
            QApplication.sendEvent(first_page.image_label, move_event)
            QApplication.sendEvent(first_page.image_label, release_event)
            self.app.processEvents()
            print(f"drag_panned={(hbar.value(), vbar.value()) != start_scroll}")

            first_page.editor.setPlainText(f"{first_page.editor.toPlainText()}\n\n{self.verification_note}")
            self.app.processEvents()
            self.capture("02-first-image-edit.png")

        if len(keys) > 1:
            second_page = self.window.job_tabs[keys[1]]
            self.window.workspace_tabs.setCurrentWidget(second_page)
            self.app.processEvents()
            self.capture("03-second-image.png")

            first_page = self.window.job_tabs[keys[0]]
            self.window.workspace_tabs.setCurrentWidget(first_page)
            self.app.processEvents()
            edit_persisted = self.verification_note in first_page.editor.toPlainText()
            print(f"edit_persisted={edit_persisted}")

            selected_export = EXPORT_DIR / "selected-current.md"
            current_job = self.window._current_job()
            if current_job is not None:
                self.window.export_job(current_job, selected_export)
                print(f"selected_export={selected_export}")

        exported = self.window.export_all_to(EXPORT_DIR)
        self.app.processEvents()
        self.capture("04-after-save.png")

        print(f"ready_count={sum(1 for job in jobs if job.transcribed)}")
        print(f"exported_count={len(exported)}")
        print(f"artifact_dir={ARTIFACT_DIR}")
        print(f"export_dir={EXPORT_DIR}")
        first_export = EXPORT_DIR / f"{jobs[0].path.stem}.md"
        if first_export.exists():
            print(f"edited_export_contains_note={self.verification_note in first_export.read_text(encoding='utf-8')}")
        for job in jobs:
            print(f"{job.path.name} | {job.status} | markdown_chars={len(job.markdown)} | saved={job.saved}")

        self.window.close()
        self.app.exit(self.exit_code)

    def capture(self, file_name: str) -> None:
        output_path = ARTIFACT_DIR / file_name
        self.window.grab().save(str(output_path))
        print(f"screenshot={output_path}")


def main() -> int:
    app = QApplication(sys.argv)
    app.setStyleSheet(APP_STYLESHEET)
    runner = VerificationRunner(app)
    QTimer.singleShot(0, runner.start)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())