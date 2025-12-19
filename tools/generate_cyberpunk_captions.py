import os
from pathlib import Path

def main():
    """
    Generate 1 caption .txt file per cyberpunk training image.

    - Looks inside:  UltraStyleXL/datasets/cyberpunk/1024
    - For each image (png/jpg/jpeg), creates a .txt file with the same stem
      e.g., cyberpunk_0001.png -> cyberpunk_0001.txt
    - Skips .txt files that already exist (safe to re-run).
    """

    # Resolve project root assuming this file is in UltraStyleXL/tools/
    script_path = Path(__file__).resolve()
    project_root = script_path.parents[1]  # one level up from /tools
    data_dir = project_root / "datasets" / "cyberpunk" / "1024"

    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    print(f"[UltraStyleXL] Generating captions in: {data_dir}")

    # Allowed image extensions
    image_exts = {".png", ".jpg", ".jpeg"}

    # Short list of consistent cyberpunk style caption templates
    # All of these strictly match your required style.
    caption_templates = [
        "cyberpunk neon magenta and cyan oil painting portrait, wet reflective skin, rainy holographic city background, strong rim lighting, high contrast",
        "stylized cyberpunk bust portrait, magenta and cyan neon lights, glossy reflective skin, rainy futuristic street, digital oil paint texture, vivid contrast",
        "neon cyberpunk upper body portrait, cyan and magenta rim lights, wet skin shine, hologram-filled rainy alley, painterly brush strokes, high contrast lighting",
        "futuristic cyberpunk neon portrait, magenta and cyan glow, wet reflective face, rainy city street with holograms, digital oil painting style, dramatic lighting",
        "cyberpunk neon oil painting portrait, magenta and cyan highlights, glossy wet skin, rainy holographic street scene behind, strong rim light, intense contrast"
    ]

    images = [
        p for p in sorted(data_dir.iterdir())
        if p.suffix.lower() in image_exts
    ]

    if not images:
        print(f"[UltraStyleXL] No images found in {data_dir}")
        return

    print(f"[UltraStyleXL] Found {len(images)} images.")

    num_created = 0
    num_skipped = 0

    for idx, img_path in enumerate(images):
        txt_path = img_path.with_suffix(".txt")

        if txt_path.exists():
            num_skipped += 1
            continue

        # Pick a template in a round-robin fashion for mild variation
        template = caption_templates[idx % len(caption_templates)]

        # Write caption as a single line
        with txt_path.open("w", encoding="utf-8") as f:
            f.write(template.strip() + "\n")

        num_created += 1
        print(f"[UltraStyleXL] Caption created: {txt_path.name}")

    print(f"[UltraStyleXL] Done. Created: {num_created}, skipped existing: {num_skipped}")

if __name__ == "__main__":
    main()
