import os
import json
import random
from typing import List


def collect_image_files(root_dir: str) -> List[str]:
    """
    Collect all image files (png/jpg/jpeg/webp) directly under root_dir.
    Returns a sorted list of filenames (not full paths).
    """
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    files = []

    for name in os.listdir(root_dir):
        path = os.path.join(root_dir, name)
        if os.path.isfile(path):
            _, ext = os.path.splitext(name.lower())
            if ext in exts:
                files.append(name)

    files.sort()
    return files


def build_caption() -> str:
    """
    Build a Ghibli-style caption for a portrait.
    We keep text consistent & style-focused (good for style LoRA).
    """
    moods = [
        "gentle expression",
        "calm expression",
        "soft smile",
        "thoughtful look",
        "peaceful mood",
    ]

    backgrounds = [
        "soft forest background",
        "subtle nature background",
        "soft blurred greenery",
        "warm daylight atmosphere",
        "soft outdoor lighting",
    ]

    extras = [
        "thin line art",
        "soft pastel colors",
        "warm cel shading",
        "gentle anime proportions",
        "Studio Ghibli style",
        "soft watercolor feeling",
    ]

    mood = random.choice(moods)
    bg = random.choice(backgrounds)
    extra1 = random.choice(extras)
    extra2 = random.choice(extras)

    # Avoid duplicates in extras
    while extra2 == extra1 and len(extras) > 1:
        extra2 = random.choice(extras)

    caption = (
        f"Studio Ghibli style portrait of a person, {mood}, {bg}, "
        f"{extra1}, {extra2}"
    )
    return caption


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_dir = os.path.join(base_dir, "datasets", "ghibli")
    metadata_path = os.path.join(dataset_dir, "metadata.jsonl")

    print("[UltraStyleXL][Ghibli] Dataset dir:", dataset_dir)

    if not os.path.isdir(dataset_dir):
        raise SystemExit(
            f"[UltraStyleXL][Ghibli] ERROR: '{dataset_dir}' does not exist."
        )

    image_files = collect_image_files(dataset_dir)

    if not image_files:
        raise SystemExit(
            "[UltraStyleXL][Ghibli] ERROR: No image files found in the dataset folder."
        )

    print(f"[UltraStyleXL][Ghibli] Found {len(image_files)} image files.")

    # Confirm overwrite
    if os.path.exists(metadata_path):
        print(
            f"[UltraStyleXL][Ghibli] WARNING: '{metadata_path}' already exists and "
            f"will be overwritten."
        )

    with open(metadata_path, "w", encoding="utf-8") as f:
        for fname in image_files:
            record = {
                "file_name": fname,     # used by imagefolder dataset loader
                "text": build_caption() # caption column
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"[UltraStyleXL][Ghibli] Wrote metadata for {len(image_files)} images to:"
    )
    print(f"  {metadata_path}")
    print("[UltraStyleXL][Ghibli] Done.")


if __name__ == "__main__":
    main()
