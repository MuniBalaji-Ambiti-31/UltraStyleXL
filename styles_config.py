"""
styles_config.py

Central configuration for UltraStyleXL styles and their LoRA models.

Each style entry defines:
- human label
- LoRA weight file path
- default prompts
- negative prompts
- sampler hyperparameters (steps, guidance, strength)
"""

from pathlib import Path

# Base project paths
PROJECT_ROOT = Path(__file__).resolve().parent
LORAS_DIR = PROJECT_ROOT / "loras"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Make sure outputs folder exists (helpful if called before app.py)
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


STYLE_CONFIG = {
    "popart": {
        "label": "Pop-Art Screenprint",
        # LoRA file should be saved as: UltraStyleXL/loras/popart.safetensors
        "lora_path": str(LORAS_DIR / "popart.safetensors"),
        # Prompt is focused on graphic / flat inks / comic look
        "prompt": (
            "pop-art portrait of the same person, bust shot, facing camera, "
            "1960s comic book style, flat 3 to 4 color screenprint, red yellow blue and black inks only, "
            "thick black outlines on face hair and clothing, hard-edged shadows, bold shapes, "
            "halftone dot patterns in the background, geometric poster design, high contrast, clean graphic look"
        ),
        "negative_prompt": (
            "realistic, photo, photographic, soft shading, gradients, muddy colors, "
            "painterly brush strokes, extra limbs, distorted face, low contrast, blur"
        ),
        "num_inference_steps": 35,
        "guidance_scale": 6.5,
        # Default img2img strength for identity-preserving re-render
        "default_strength": 0.78,
    },
    "ghibli": {
        "label": "Ghibli Forest",
        # LoRA file should be saved as: UltraStyleXL/loras/ghibli.safetensors
        "lora_path": str(LORAS_DIR / "ghibli.safetensors"),
        "prompt": (
            "Studio Ghibli style forest portrait of the same person, half body, "
            "soft cel-shaded anime character, warm beige skin tones, pastel colors, "
            "thin clean outlines, subtle watercolor paper texture, "
            "background of lush green forest, trees, soft sunlight rays, depth haze, "
            "gentle warm lighting, calm atmosphere"
        ),
        "negative_prompt": (
            "realistic, photorealistic, harsh contrast, neon lights, cyberpunk, "
            "thick outlines, gritty, 3D render, low quality, deformed face, glitch"
        ),
        "num_inference_steps": 32,
        "guidance_scale": 6.0,
        "default_strength": 0.75,
    },
    "cyberpunk": {
        "label": "Cyberpunk Neon Oil-Paint",
        # LoRA file should be saved as: UltraStyleXL/loras/cyberpunk.safetensors
        "lora_path": str(LORAS_DIR / "cyberpunk.safetensors"),
        "prompt": (
            "cyberpunk neon oil painting portrait of the same person, bust shot, "
            "magenta blue and cyan neon color palette, rainy futuristic city street background, "
            "thick expressive oil paint brush strokes, heavy texture, "
            "wet highlights and reflections on skin and clothing, "
            "strong neon rim lighting on the face, glowing signs in the distance"
        ),
        "negative_prompt": (
            "flat comic style, halftone dots, cartoon cel shading, weak lighting, "
            "black and white, washed out colors, anime line art, low detail, blurry"
        ),
        "num_inference_steps": 40,
        "guidance_scale": 7.0,
        "default_strength": 0.8,
    },
}


def get_style_names() -> list[str]:
    """Return a list of all registered style keys."""
    return list(STYLE_CONFIG.keys())


def get_style_config(style_name: str) -> dict:
    """Safe accessor with a clear error if style is unknown."""
    if style_name not in STYLE_CONFIG:
        raise KeyError(f"Unknown style: {style_name!r}")
    return STYLE_CONFIG[style_name]
