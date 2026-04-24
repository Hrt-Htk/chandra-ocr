"""
Transcribe a handwritten note using Chandra OCR 2.
First run downloads ~8-10GB of model weights (cached afterward).
"""

from pathlib import Path
import sys

from ocr_core import INITIAL_DIR, configure_runtime_noise, load_model, transcribe


def pick_image_path() -> Path:
    """Open a file dialog to choose an image; exit if the user cancels."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    selected = filedialog.askopenfilename(
        title="Select an image to transcribe",
        initialdir=INITIAL_DIR if Path(INITIAL_DIR).exists() else None,
        filetypes=[
            ("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
            ("All files", "*.*"),
        ],
    )
    root.destroy()
    if not selected:
        sys.exit("No file selected.")
    return Path(selected)


def main():
    configure_runtime_noise()

    img = pick_image_path()
    if not img.exists():
        sys.exit(f"ERROR: image not found at {img}")
    output_path = img.with_suffix(".md")

    model, processor = load_model()
    markdown = transcribe(str(img), model, processor)

    print("=" * 60)
    print("TRANSCRIPTION")
    print("=" * 60)
    print(markdown)
    print("=" * 60)

    output_path.write_text(markdown, encoding="utf-8")
    print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()