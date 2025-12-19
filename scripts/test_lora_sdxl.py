#!/usr/bin/env python
# coding: utf-8
"""
UltraStyleXL - SDXL LoRA Testing Script (txt2img + img2img)

Usage examples (PowerShell):

TXT2IMG:
  python .\scripts\test_lora_sdxl.py `
    --mode txt2img `
    --prompt "cyberpunk neon oil painting portrait of a person, wet reflective skin, rainy holographic city street, magenta and cyan rim lights" `
    --output .\outputs\previews\cyberpunk_txt2img_01.png `
    --lora-dir .\outputs\loras\cyberpunk `
    --lora-weights pytorch_lora_weights.safetensors `
    --steps 34 `
    --guidance-scale 7.0 `
    --lora-scale 1.0

IMG2IMG:
  python .\scripts\test_lora_sdxl.py `
    --mode img2img `
    --prompt "cyberpunk neon oil painting portrait, magenta and cyan rim lights, wet reflective skin, rainy holographic city street" `
    --init-image .\inputs\my_face_1024.png `
    --output .\outputs\previews\cyberpunk_img2img_01.png `
    --lora-dir .\outputs\loras\cyberpunk `
    --lora-weights pytorch_lora_weights.safetensors `
    --steps 32 `
    --guidance-scale 6.5 `
    --strength 0.55 `
    --lora-scale 1.0
"""

import argparse
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    StableDiffusionXLPipeline,
    StableDiffusionXLImg2ImgPipeline,
)
from PIL import Image


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="UltraStyleXL - Test SDXL LoRA (Cyberpunk / others)"
    )

    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["txt2img", "img2img"],
        help="Generation mode: txt2img or img2img.",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Positive prompt.",
    )
    parser.add_argument(
        "--negative-prompt",
        type=str,
        default=(
            "blurry, low quality, distorted face, extra limbs, text, watermark, logo, "
            "realistic photo, 3d render, anime, cartoon, desaturated, warm orange lighting, "
            "washed out, noise, grain, artifacts, bad anatomy, extra fingers"
        ),
        help="Negative prompt (optional, cyberpunk-safe default provided).",
    )

    parser.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output image path (PNG recommended).",
    )

    parser.add_argument(
        "--pretrained-model",
        type=str,
        default="stabilityai/stable-diffusion-xl-base-1.0",
        help="Base SDXL model id or path.",
    )

    parser.add_argument(
        "--vae",
        type=str,
        default="madebyollin/sdxl-vae-fp16-fix",
        help="VAE repo or path to match training.",
    )

    parser.add_argument(
        "--lora-dir",
        type=str,
        required=True,
        help="Directory containing LoRA weights (where pytorch_lora_weights.safetensors lives).",
    )
    parser.add_argument(
        "--lora-weights",
        type=str,
        default="pytorch_lora_weights.safetensors",
        help="LoRA weights filename inside lora-dir.",
    )
    parser.add_argument(
        "--lora-scale",
        type=float,
        default=1.0,
        help="LoRA strength / scaling factor.",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=34,
        help="Number of inference steps.",
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=7.0,
        help="Classifier-free guidance scale.",
    )

    # img2img-specific
    parser.add_argument(
        "--init-image",
        type=str,
        help="Path to init image for img2img mode.",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=0.55,
        help=(
            "How much to transform the init image. "
            "0.0 keeps it unchanged, 1.0 ignores it. "
            "Recommended: 0.45–0.6 for style transfer with identity preserved."
        ),
    )

    return parser


def load_image(image_path: Path) -> Image.Image:
    img = Image.open(image_path).convert("RGB")
    # For SDXL, larger resolutions are fine; we assume ~1024x1024 input.
    return img


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[UltraStyleXL] Using device: {device}")

    base_model_id = args.pretrained_model
    vae_model_id = args.vae

    lora_dir = Path(args.lora_dir).resolve()
    if not lora_dir.exists():
        raise FileNotFoundError(f"LoRA directory does not exist: {lora_dir}")

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Load VAE
    print(f"[UltraStyleXL] Loading VAE: {vae_model_id}")
    vae = AutoencoderKL.from_pretrained(
        vae_model_id,
        torch_dtype=torch.float16,
    )

    # Select pipeline type
    if args.mode == "txt2img":
        print(f"[UltraStyleXL] Loading SDXL txt2img pipeline: {base_model_id}")
        pipe = StableDiffusionXLPipeline.from_pretrained(
            base_model_id,
            vae=vae,
            torch_dtype=torch.float16,
            use_safetensors=True,
        )
    else:
        print(f"[UltraStyleXL] Loading SDXL img2img pipeline: {base_model_id}")
        pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            base_model_id,
            vae=vae,
            torch_dtype=torch.float16,
            use_safetensors=True,
        )

    pipe.to(device)

    # Enable memory-efficient attention if available
    try:
        pipe.enable_xformers_memory_efficient_attention()
        print("[UltraStyleXL] Enabled xFormers memory efficient attention.")
    except Exception as e:
        print(f"[UltraStyleXL] Could not enable xFormers attention (safe to ignore): {e}")

    # Load LoRA weights
    print(f"[UltraStyleXL] Loading LoRA from: {lora_dir}, weights: {args.lora_weights}")
    pipe.load_lora_weights(
        lora_dir,
        weight_name=args.lora_weights,
    )

    # If using diffusers >= 0.29, you can use adapters instead; here we fuse directly.
    try:
        pipe.fuse_lora(lora_scale=args.lora_scale)
        print(f"[UltraStyleXL] Fused LoRA with scale {args.lora_scale}.")
    except TypeError:
        # Older versions may not have lora_scale arg; fallback:
        pipe.fuse_lora()
        print(f"[UltraStyleXL] Fused LoRA (no scale arg supported by this diffusers version).")

    prompt = args.prompt
    negative_prompt = args.negative_prompt

    print(f"[UltraStyleXL] Prompt:\n  {prompt}")
    print(f"[UltraStyleXL] Negative prompt:\n  {negative_prompt}")
    print(f"[UltraStyleXL] Steps: {args.steps}, Guidance: {args.guidance_scale}")

    generator = torch.Generator(device=device).manual_seed(42)

    if args.mode == "txt2img":
        # Pure generation
        images = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        ).images
    else:
        if not args.init_image:
            raise ValueError("--init-image is required for img2img mode.")

        init_image_path = Path(args.init_image).resolve()
        if not init_image_path.exists():
            raise FileNotFoundError(f"Init image not found: {init_image_path}")

        init_image = load_image(init_image_path)
        print(f"[UltraStyleXL] Loaded init image: {init_image_path}")

        images = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            image=init_image,
            strength=args.strength,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        ).images

    out_img = images[0]
    out_img.save(output_path)
    print(f"[UltraStyleXL] Saved output to: {output_path}")


if __name__ == "__main__":
    main()
