"""
caption_popart.py

Automatically generates Pop-Art style captions for every image
inside: datasets/popart/

Creates a matching .txt file for each .png/.jpg image.

These captions are intentionally short,
style-specific, and optimized for SDXL LoRA style learning.
"""

import os
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent.parent / "datasets" / "popart"

CAPTION_TEXT = (
    "pop-art portrait, flat 3-color comic ink style, thick black outlines, "
    "halftone dots, hard-edge shadows, graphic poster illustration"
)

def main():
    print(f"[INFO] Generating captions inside: {DATASET_DIR}")

    for file in os.listdir(DATASET_DIR):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            img_path = DATASET_DIR / file
            caption_path = img_path.with_suffix(".txt")

            with open(caption_path, "w", encoding="utf-8") as f:
                f.write(CAPTION_TEXT)

            print(f"[OK] {caption_path.name}")

    print("\n[DONE] Caption generation completed.")


if __name__ == "__main__":
    main()
