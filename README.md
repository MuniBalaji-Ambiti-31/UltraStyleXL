# UltraStyleXL – AI Style Studio 🎨🤖

UltraStyleXL is a **local, offline AI portrait stylization web application** built using **Stable Diffusion XL (SDXL) with LoRA fine-tuning**.  
The project converts a single portrait image into multiple high‑quality artistic styles through a clean **FastAPI backend** and a simple web UI.

## Repository Policy

This repository is published for **academic review, learning reference, and demonstration only**.

Execution, reuse, redistribution, training, or commercial use of this project
or its components is **strictly prohibited** without explicit written permission
from the author.

Please read the LICENSE file carefully before proceeding.

---

## ✨ Key Features

- 🎭 **Multiple Artistic Styles**
  - Studio Ghibli–style portrait
  - 1960s Pop‑Art screen‑print portrait
  - Cyberpunk neon oil‑paint portrait
  - Optional *All‑3* combined output mode

- 🧠 **Custom‑trained LoRA models**
  - Each style trained independently on curated datasets
  - SDXL img2img pipeline for controlled stylization

- ⚙️ **FastAPI Backend**
  - Single `/api/generate` endpoint
  - Handles image upload, style selection, and inference

- 🌐 **Web UI**
  - Image upload
  - Style dropdown
  - Parameter sliders
  - Preview and download outputs

- 🔒 **Runs Completely Offline**
  - No external API calls during inference
  - Local GPU execution (RTX‑class recommended)

---

## 🏗️ Project Architecture

```
UltraStyleXL/
│
├── app.py                     # FastAPI backend entry point
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── LICENSE                    # Custom restrictive license
│
├── loras/                     # Trained LoRA weights
│   ├── ghibli/
│   ├── popart/
│   └── cyberpunk/
│
├── datasets/                  # Training datasets (excluded from repo)
│
├── scripts/
│   ├── train_lora_sdxl.py     # LoRA training script
│   └── test_img2img.py        # Standalone testing script
│
├── static/                    # Frontend assets (CSS/JS)
└── templates/                 # HTML templates
```

---

## 🚀 How It Works (High Level)

1. User uploads a portrait image via the web UI  
2. Selected style determines which LoRA weights are loaded  
3. SDXL img2img pipeline applies style transfer  
4. Generated images are returned and displayed  
5. Outputs can be downloaded locally  

---

## 🧪 Technologies Used

- **Python 3.10+**
- **Stable Diffusion XL**
- **LoRA (Low‑Rank Adaptation)**
- **Hugging Face Diffusers**
- **PyTorch**
- **FastAPI**
- **HTML / CSS / JavaScript**

---

## 📚 Academic Purpose

This project demonstrates:

- Practical use of diffusion models
- Fine‑tuning SDXL using LoRA
- End‑to‑end AI system design
- Backend–frontend integration for generative AI
- GPU memory optimization strategies

It is suitable for:
- Final year projects
- Master’s project demos
- Viva / technical interviews
- Research‑oriented evaluations

---

## 🔒 License & Usage

⚠️ **STRICT NOTICE** ⚠️

This repository is **NOT open‑source**.

- ❌ Commercial use is prohibited  
- ❌ Model reuse or redistribution is prohibited  
- ❌ Training code or LoRA weights may NOT be reused  
- ✅ Viewing and academic evaluation are allowed  

See the **LICENSE** file for full legal terms.

Any unauthorized use may result in legal action.

---

## 👨‍🎓 Author

**Muni Balaji Ambiti**  
Master’s in Computer Science  
University of Bridgeport  

---

## ⭐ Acknowledgements

- Stability AI – Stable Diffusion XL
- Hugging Face – Diffusers & Accelerate
- PyTorch Community

---

> If you are a professor, reviewer, or recruiter and would like a **live demo or explanation**, please contact the author.
