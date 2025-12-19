import os
from pathlib import Path

def main():
    project_root = Path(__file__).resolve().parents[1]  # assumes script in UltraStyleXL/tools
    data_dir = project_root / "datasets" / "cyberpunk" / "1024"

    image_exts = {".png", ".jpg", ".jpeg"}
    images = [p for p in data_dir.iterdir() if p.suffix.lower() in image_exts]
    images.sort()

    print(f"Found {len(images)} images in {data_dir}")

    # Safety: create a backup text file with original names
    backup_list = data_dir / "original_filenames_cyberpunk.txt"
    with backup_list.open("w", encoding="utf-8") as f:
        for img in images:
            f.write(str(img.name) + "\n")

    # Rename sequentially
    for idx, img in enumerate(images, start=1):
        new_name = f"cyberpunk_{idx:04d}{img.suffix.lower()}"
        new_path = img.with_name(new_name)
        print(f"{img.name} -> {new_name}")
        img.rename(new_path)

    print("Renaming complete.")

if __name__ == "__main__":
    main()
