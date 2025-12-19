import argparse
import torch
from diffusers import StableDiffusionXLImg2ImgPipeline
from diffusers.utils import load_image


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--lora-path", type=str, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--negative-prompt", type=str, default="")
    parser.add_argument("--init-image", type=str, required=True)
    parser.add_argument("--strength", type=float, default=0.35)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance-scale", type=float, default=6.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, required=True)

    args = parser.parse_args()

    print("[INFO] Loading SDXL Img2Img Pipeline (fp16, cuda)...")

    pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=torch.float16,
        variant="fp16",
        use_safetensors=True,
        safety_checker=None,  # optional: disable NSFW filter artifacts
    ).to("cuda")

    print("[INFO] Loading correct VAE...")
    pipe.vae = pipe.vae.from_pretrained(
        "madebyollin/sdxl-vae-fp16-fix",
        torch_dtype=torch.float16,
    ).to("cuda")

    print("[INFO] Loading LoRA:", args.lora_path)
    pipe.load_lora_weights(args.lora_path, adapter_name="cyberpunk")
    pipe.set_adapters(["cyberpunk"], adapter_weights=[1.0])

    generator = torch.Generator(device="cuda").manual_seed(args.seed)

    init_img = load_image(args.init_image).convert("RGB")

    print("[INFO] Generating...")
    result = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        image=init_img,
        strength=args.strength,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,  # ✅ fixed name
        generator=generator,
    ).images[0]

    result.save(args.output)
    print("[INFO] Saved:", args.output)


if __name__ == "__main__":
    main()
