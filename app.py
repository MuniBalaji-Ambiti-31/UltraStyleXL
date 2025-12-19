import os
import sys
import time
import subprocess
from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from io import BytesIO

# -------------------------------------------------------------------
# Paths & basic setup
# -------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INPUT_DIR = BASE_DIR / "inputs"
OUTPUT_DIR = BASE_DIR / "outputs"

# This must match your actual file in /scripts
SCRIPT_PATH = BASE_DIR / "scripts" / "test_lora_sdxl_img2img.py"

# Make sure folders exist
INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------------------------------
# Style configuration (LoRA paths + prompts + locked defaults)
# -------------------------------------------------------------------

STYLE_CONFIG: Dict[str, Dict] = {
    "ghibli": {
        "label": "Ghibli",
        "lora_path": BASE_DIR / "loras" / "ghibli" / "pytorch_lora_weights.safetensors",
        "prompt": (
            "Studio Ghibli style forest portrait of a person, soft cel-shaded shading, "
            "pastel colors, gentle warm lighting, expressive eyes, subtle watercolor texture, "
            "bust shot, green foliage background, detailed illustration"
        ),
        "negative_prompt": (
            "blurry, low quality, noisy, distorted face, deformed eyes, extra limbs, "
            "text, watermark, logo, 3d render, harsh contrast, neon cyberpunk lighting, "
            "photorealistic, oversaturated colors"
        ),
        "strength": 0.67,
        "steps": 38,
        "guidance_scale": 6.5,
        "seed": 42,
    },
    "popart": {
        "label": "Pop-Art",
        "lora_path": BASE_DIR / "loras" / "popart" / "pytorch_lora_weights.safetensors",
        "prompt": (
            "1960s Pop-Art screenprint portrait of a person, flat yellow red blue and black color palette, "
            "thick black outlines around face and hair, strong halftone dot shading, bold comic poster style, "
            "simple geometric shapes in the background, high contrast graphic look"
        ),
        "negative_prompt": (
            "realistic skin, smooth gradients, soft shading, painterly texture, low contrast, "
            "no halftone, no thick outlines, blurry, low quality, photo, 3d render, "
            "extra limbs, distorted face, text, watermark, logo"
        ),
        "strength": 0.85,
        "steps": 48,
        "guidance_scale": 8.5,
        "seed": 42,
    },
    "cyberpunk": {
        "label": "Cyberpunk",
        "lora_path": BASE_DIR / "loras" / "cyberpunk" / "pytorch_lora_weights.safetensors",
        "prompt": (
            "high-detail cyberpunk neon portrait of a person, close-up bust shot, realistic skin tones, "
            "magenta and cyan rim lights on the face, glossy highlights, wet neon street in the background, "
            "futuristic city, cinematic lighting, detailed facial features"
        ),
        "negative_prompt": (
            "blurry, low quality, distorted face, identity change, different ethnicity, "
            "extra limbs, extra fingers, text, watermark, logo, anime, cartoon, "
            "overly smooth plastic skin, washed out colors, warm yellow lighting, "
            "fisheye, stretched face, bad anatomy"
        ),
        "strength": 0.82,
        "steps": 40,
        "guidance_scale": 7.0,
        "seed": 42,
    },
}


def get_all_styles() -> List[str]:
    return list(STYLE_CONFIG.keys())


# -------------------------------------------------------------------
# FastAPI app
# -------------------------------------------------------------------

app = FastAPI(title="AI Style Studio - UltraStyleXL")

# CORS (for local dev; you can lock this down later)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static assets and generated outputs
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")


# -------------------------------------------------------------------
# Helper: run the SDXL img2img script for one style
# -------------------------------------------------------------------

def run_style_generation(
    style_name: str,
    input_path: Path,
    strength: float,
    steps: int,
    guidance_scale: float,
    seed: int,
) -> str:
    """
    Run the SDXL img2img LoRA script for a single style and return
    the relative URL path (e.g., /outputs/ghibli_123456.png).
    """
    if style_name not in STYLE_CONFIG:
        raise ValueError(f"Unknown style: {style_name}")

    cfg = STYLE_CONFIG[style_name]

    # Output file
    timestamp = int(time.time() * 1000)
    output_filename = f"{style_name}_{timestamp}.png"
    output_path = OUTPUT_DIR / output_filename

    # Use the same Python interpreter as this FastAPI app (so it uses the venv)
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--lora-path",
        str(cfg["lora_path"]),
        "--prompt",
        cfg["prompt"],
        "--negative-prompt",
        cfg["negative_prompt"],
        "--init-image",
        str(input_path),
        "--strength",
        str(strength),
        "--steps",
        str(steps),
        "--guidance-scale",
        str(guidance_scale),
        "--seed",
        str(seed),
        "--output",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print("Generation failed:", result.stderr)
        raise HTTPException(
            status_code=500,
            detail=f"Generation failed for style '{style_name}': {result.stderr}",
        )

    # URL path that frontend can use
    return f"/outputs/{output_filename}"


# -------------------------------------------------------------------
# Routes
# -------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    """
    Serve the front-end HTML page.
    """
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse(
            "<h1>AI Style Studio</h1><p>index.html not found in /static.</p>",
            status_code=500,
        )
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.post("/api/generate")
async def generate_image(
    image: UploadFile = File(...),
    style: str = Form(...),  # "ghibli", "popart", "cyberpunk", or "all"
    strength: float = Form(0.0),
    steps: int = Form(0),
    guidance_scale: float = Form(0.0),
    seed: int = Form(42),
):
    """
    Main generation endpoint.

    - If style is a single style (ghibli/popart/cyberpunk):
        use the slider values passed from the frontend.

    - If style == "all":
        ignore slider values and use locked defaults for each style.
    """
    if not image.filename:
        raise HTTPException(status_code=400, detail="No image uploaded.")

    # ------------------------------------------------------------------
    # Read & resize the uploaded image to 896x896 to avoid CUDA OOM
    # ------------------------------------------------------------------
    upload_bytes = await image.read()

    try:
        pil_image = Image.open(BytesIO(upload_bytes)).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}")

    target_size = (896, 896)  # safe SDXL resolution for 16GB VRAM
    pil_image = pil_image.resize(target_size, Image.LANCZOS)

    # Always save as PNG in /inputs
    input_filename = f"input_{int(time.time() * 1000)}.png"
    input_path = INPUT_DIR / input_filename
    pil_image.save(input_path, format="PNG")

    # Decide which styles to run
    if style == "all":
        styles_to_run = get_all_styles()
    else:
        if style not in STYLE_CONFIG:
            raise HTTPException(status_code=400, detail=f"Unknown style '{style}'.")
        styles_to_run = [style]

    results = {}

    for style_name in styles_to_run:
        cfg = STYLE_CONFIG[style_name]

        if style == "all":
            s = cfg["strength"]
            st = cfg["steps"]
            g = cfg["guidance_scale"]
            se = cfg["seed"]
        else:
            s = strength
            st = steps
            g = guidance_scale
            se = seed

        url = run_style_generation(
            style_name=style_name,
            input_path=input_path,
            strength=s,
            steps=st,
            guidance_scale=g,
            seed=se,
        )

        results[style_name] = {
            "url": url,
            "strength": s,
            "steps": st,
            "guidance_scale": g,
            "seed": se,
        }

    return {"results": results}
