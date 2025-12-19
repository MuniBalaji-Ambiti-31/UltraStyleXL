import os
import json

# 1. Point this to your dataset folder
dataset_dir = r"datasets\cyberpunk\1024"   # or datasets\popart\1024 etc.

# 2. Put your style caption here
caption = (
    "cyberpunk neon oil painting portrait of a person, close-up face, "
    "magenta and cyan neon rim light, wet rainy city background, ultra-detailed, cinematic"
)

metadata_path = os.path.join(dataset_dir, "metadata.jsonl")

image_exts = {".png", ".jpg", ".jpeg", ".webp"}
files = [f for f in os.listdir(dataset_dir) if os.path.splitext(f)[1].lower() in image_exts]
files.sort()

with open(metadata_path, "w", encoding="utf-8") as f:
    for fname in files:
        line = {
            "file_name": fname,
            "text": caption
        }
        f.write(json.dumps(line, ensure_ascii=False) + "\n")

print(f"Wrote {len(files)} entries to {metadata_path}")
