#!/usr/bin/env python
# coding: utf-8
"""
UltraStyleXL - SDXL LoRA Training Wrapper

This script is a *thin* wrapper around Hugging Face Diffusers'
official `train_text_to_image_lora_sdxl.py` SDXL LoRA trainer.

Responsibilities of THIS file:
- Parse simple UltraStyleXL-style CLI arguments:
    --style {popart, ghibli, cyberpunk}
    --dataset-dir
    --output-dir
    --epochs
    --batch-size
    --lr
    --mixed-precision
    --pretrained-model
    --rank
    --resolution
- Make sure the dataset folder has a `metadata.jsonl` with captions.
  If there are per-image .txt sidecar captions, use them.
- Construct a correct `accelerate launch ... train_text_to_image_lora_sdxl.py` command.
- Run training on your RTX 4090 with fp16 (or chosen mixed precision).

You should NOT need to edit the official HF trainer.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List


# -------------------------
# Style → Default caption
# -------------------------

def get_default_caption(style: str) -> str:
    """
    Return a style-specific default caption string for images
    that do NOT have their own .txt sidecar caption.

    Used as a fallback for pure style LoRA datasets.
    """
    style = style.lower()
    if style == "popart":
        return (
            "pop art portrait of a person, flat 3-4 color screenprint, "
            "red yellow blue and black, thick black outlines, halftone dots, "
            "hard-edge comic shadows, retro poster look"
        )
    elif style == "ghibli":
        return (
            "studio ghibli style forest portrait of a person, soft cel shading, "
            "warm pastel colors, thin line art, soft green forest background, "
            "gentle diffused sunlight, anime-style eyes, watercolor feel"
        )
    elif style == "cyberpunk":
        return (
            "cyberpunk neon oil painting portrait of a person, magenta blue cyan neon lights, "
            "heavy oil brush strokes, wet reflective surfaces, rainy futuristic city background, "
            "neon rim lighting on the face"
        )
    else:
        raise ValueError(f"Unknown style: {style}")


# -------------------------
# Dataset / metadata utils
# -------------------------

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def list_image_files(folder: Path) -> List[Path]:
    """Recursively list all image files under `folder`."""
    files: List[Path] = []
    for ext in IMAGE_EXTS:
        files.extend(folder.rglob(f"*{ext}"))
    return sorted(files)


def ensure_metadata_jsonl(dataset_dir: Path, style: str) -> None:
    """
    Ensure there is a `metadata.jsonl` under the dataset_dir.

    Priority:
    1. If an image has a sidecar .txt in the same folder with the same stem,
       read its first line and use that as the caption.
    2. Otherwise, fall back to a style-specific default caption.

    The diffusers SDXL LoRA trainer uses `datasets` with the "imagefolder"
    builder. For that builder, a `metadata.jsonl` file should contain lines of:
        {"file_name": "<relative/path/to/image.png>", "text": "<caption>"}
    """
    metadata_path = dataset_dir / "metadata.jsonl"

    if metadata_path.exists():
        print(f"[UltraStyleXL] Found existing metadata.jsonl at: {metadata_path}")
        return

    print(f"[WARNING] No metadata.jsonl found in {dataset_dir}.")
    print(
        "The official SDXL LoRA trainer expects an `imagefolder` dataset with\n"
        "a `metadata.jsonl` that provides captions for each image.\n"
        "We will create a metadata file where each image uses its own .txt\n"
        "caption if available, otherwise a style-specific default caption.\n"
        "This is ideal for pure *style* LoRA with consistent prompts."
    )

    images = list_image_files(dataset_dir)
    if not images:
        raise RuntimeError(f"No images found under dataset dir: {dataset_dir}")

    default_caption = get_default_caption(style)
    print(f"[UltraStyleXL] Default fallback caption (used when no .txt exists):\n  {default_caption}\n")

    # We store file paths relative to dataset_dir.
    rel_root = dataset_dir.resolve()
    count = 0
    used_sidecar = 0
    used_default = 0

    print(f"[UltraStyleXL] Creating metadata file: {metadata_path}")
    with metadata_path.open("w", encoding="utf-8") as f:
        for img_path in images:
            # Check for per-image .txt sidecar in same folder
            txt_path = img_path.with_suffix(".txt")
            if txt_path.exists():
                try:
                    with txt_path.open("r", encoding="utf-8") as tf:
                        # Use first non-empty line, strip whitespace
                        lines = [line.strip() for line in tf.readlines()]
                        caption = next((ln for ln in lines if ln), default_caption)
                    used_sidecar += 1
                except Exception as e:
                    print(f"[UltraStyleXL] Warning: failed to read {txt_path.name}: {e}")
                    caption = default_caption
                    used_default += 1
            else:
                caption = default_caption
                used_default += 1

            rel_path = img_path.resolve().relative_to(rel_root)
            record: Dict[str, str] = {
                "file_name": str(rel_path).replace("\\", "/"),
                "text": caption,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    print(
        f"[UltraStyleXL] Wrote {count} entries to metadata.jsonl in {dataset_dir} "
        f"(sidecar captions: {used_sidecar}, default fallback: {used_default})"
    )


# -------------------------
# Arg parsing
# -------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="UltraStyleXL SDXL LoRA training wrapper (Pop-Art, Ghibli, Cyberpunk)"
    )

    parser.add_argument(
        "--style",
        type=str,
        required=True,
        choices=["popart", "ghibli", "cyberpunk"],
        help="Which style to train: popart, ghibli, or cyberpunk.",
    )
    parser.add_argument(
        "--dataset-dir",
        type=str,
        required=True,
        help="Path to the style dataset directory (imagefolder layout).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="loras",
        help="Base output directory where the LoRA weights/checkpoints will be saved.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=8,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Train batch size per device.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-5,
        help="Learning rate.",
    )
    parser.add_argument(
        "--mixed-precision",
        type=str,
        default="fp16",
        choices=["no", "fp16", "bf16"],
        help="Mixed precision mode to pass to the HF trainer.",
    )

    # NEW: base model override (maps to --pretrained_model_name_or_path)
    parser.add_argument(
        "--pretrained-model",
        type=str,
        default="stabilityai/stable-diffusion-xl-base-1.0",
        help=(
            "Base SDXL model to fine-tune (passed as "
            "--pretrained_model_name_or_path to the HF trainer)."
        ),
    )

    # NEW: LoRA rank (maps to --rank)
    parser.add_argument(
        "--rank",
        type=int,
        default=32,
        help=(
            "LoRA rank (dimensionality of low-rank matrices). "
            "Passed as --rank to train_text_to_image_lora_sdxl.py. "
            "Default 32 for richer style capacity."
        ),
    )

    # NEW: training resolution (maps to --resolution)
    parser.add_argument(
        "--resolution",
        type=int,
        default=1024,
        help=(
            "Training resolution in pixels (images will be resized to this). "
            "Passed as --resolution to the HF trainer. Default: 1024."
        ),
    )

    return parser


# -------------------------
# Main
# -------------------------

def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    dataset_dir = (project_root / args.dataset_dir).resolve()
    output_base = (project_root / args.output_dir).resolve()

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    # Make sure output dir exists (we also create a style-specific subfolder).
    style_output_dir = output_base / args.style
    style_output_dir.mkdir(parents=True, exist_ok=True)

    # Ensure metadata.jsonl exists for this dataset (uses .txt captions if present)
    ensure_metadata_jsonl(dataset_dir, args.style)

    # Path to the official HF trainer script.
    train_script = project_root / "scripts" / "train_text_to_image_lora_sdxl.py"
    if not train_script.exists():
        raise FileNotFoundError(
            f"Expected trainer script not found at: {train_script}\n"
            "Please make sure you saved the official HuggingFace "
            "`train_text_to_image_lora_sdxl.py` script into the `scripts/` folder."
        )

    # Some style-specific validation prompts, just for sanity checks while training.
    if args.style == "popart":
        val_prompt = (
            "pop art portrait of a smiling man, flat 3 color screenprint, "
            "red yellow blue and black, thick black outlines, halftone dots"
        )
    elif args.style == "ghibli":
        val_prompt = (
            "studio ghibli forest portrait of a woman, soft cel shading, "
            "pastel colors, thin outlines, warm sunlight"
        )
    else:  # cyberpunk
        val_prompt = (
            "cyberpunk neon oil painting portrait of a man, close-up face, "
            "magenta and cyan neon rim light, wet rainy city background"
        )

    # Build the accelerate launch command for SDXL LoRA trainer.
    cmd: List[str] = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        str(train_script),

        # Base model + VAE
        f"--pretrained_model_name_or_path={args.pretrained_model}",
        "--pretrained_vae_model_name_or_path=madebyollin/sdxl-vae-fp16-fix",

        # Dataset setup
        f"--train_data_dir={str(dataset_dir)}",
        "--image_column=image",
        "--caption_column=text",

        # Resolution / augmentation
        f"--resolution={args.resolution}",
        "--random_flip",

        # Core training hyperparams
        f"--train_batch_size={args.batch_size}",
        f"--num_train_epochs={args.epochs}",
        f"--learning_rate={args.lr}",
        "--lr_scheduler=constant",
        "--lr_warmup_steps=0",
        "--gradient_accumulation_steps=1",

        # LoRA rank
        f"--rank={args.rank}",

        # Output / logging
        f"--output_dir={str(style_output_dir)}",
        "--report_to=all",
        f"--mixed_precision={args.mixed_precision}",
        "--checkpointing_steps=1000",

        # Validation
        "--validation_epochs=1",
        f"--validation_prompt={val_prompt}",
        "--num_validation_images=4",

        # Reproducibility
        "--seed=42",
    ]

    print("\n[UltraStyleXL] Launching SDXL LoRA training with command:\n")
    print(" ".join(cmd))
    print(
        "\n[UltraStyleXL] Training will run inside this venv. "
        "If it crashes, scroll up for the original error.\n"
    )

    # Actually run the training process.
    try:
        subprocess.run(cmd, check=True)
        print("\n[UltraStyleXL] LoRA training finished successfully.")
        print(f"[UltraStyleXL] Weights saved under: {style_output_dir}\n")
    except subprocess.CalledProcessError as e:
        print("\n[ERROR] LoRA training failed with a non-zero exit code.")
        print(f"Exit code: {e.returncode}")
        sys.exit(e.returncode)


if __name__ == "__main__":
    main()
