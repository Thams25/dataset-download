import os
import random
import shutil
import pandas as pd
from datasets import load_dataset
from PIL import Image
from tqdm import tqdm

# ========================
# CONFIG
# ========================
BASE_DIR = "dataset"
AI_DIR = os.path.join(BASE_DIR, "ai")
REAL_DIR = os.path.join(BASE_DIR, "real")
SAMPLES_PER_CLASS = 500
IMAGE_SIZE = (224, 224)

os.makedirs(AI_DIR, exist_ok=True)
os.makedirs(REAL_DIR, exist_ok=True)

labels = []

def save_images(dataset, label_name, out_dir, start_idx):
    count = 0
    idx = start_idx

    for item in tqdm(dataset):
        if count >= SAMPLES_PER_CLASS:
            break

        img = item["image"]
        if img is None:
            continue

        img = img.convert("RGB").resize(IMAGE_SIZE)
        filename = f"{label_name}_{idx:05d}.jpg"
        path = os.path.join(out_dir, filename)
        img.save(path)

        labels.append([filename, label_name])
        idx += 1
        count += 1

    return idx

current_ai = 0
current_real = 0

# ========================
# DATASET 1
# Deepfake-vs-Real-v2
# ========================
ds1 = load_dataset("prithivMLmods/Deepfake-vs-Real-v2", split="train")
ai_ds1 = [x for x in ds1 if x["label"] == 1]
real_ds1 = [x for x in ds1 if x["label"] == 0]

random.shuffle(ai_ds1)
random.shuffle(real_ds1)

current_ai = save_images(ai_ds1, "ai", AI_DIR, current_ai)
current_real = save_images(real_ds1, "real", REAL_DIR, current_real)

# ========================
# DATASET 2
# Deepfake-vs-Real-60K
# ========================
ds2 = load_dataset("prithivMLmods/Deepfake-vs-Real-60K", split="train")
ai_ds2 = [x for x in ds2 if x["label"] == 1]
real_ds2 = [x for x in ds2 if x["label"] == 0]

random.shuffle(ai_ds2)
random.shuffle(real_ds2)

current_ai = save_images(ai_ds2, "ai", AI_DIR, current_ai)
current_real = save_images(real_ds2, "real", REAL_DIR, current_real)

# ========================
# DATASET 3
# DFBench
# ========================
ds3 = load_dataset("DFBench/DFBench_Image25", split="train")
ai_ds3 = [x for x in ds3 if x["label"] == 1]
real_ds3 = [x for x in ds3 if x["label"] == 0]

random.shuffle(ai_ds3)
random.shuffle(real_ds3)

current_ai = save_images(ai_ds3, "ai", AI_DIR, current_ai)
current_real = save_images(real_ds3, "real", REAL_DIR, current_real)

# ========================
# DATASET 4
# Real vs Fake Face 130K
# ========================
ds4 = load_dataset("GTS-AI/Real-vs-Fake-Face-130K", split="train")
ai_ds4 = [x for x in ds4 if x["label"] == "fake"]
real_ds4 = [x for x in ds4 if x["label"] == "real"]

random.shuffle(ai_ds4)
random.shuffle(real_ds4)

current_ai = save_images(ai_ds4, "ai", AI_DIR, current_ai)
current_real = save_images(real_ds4, "real", REAL_DIR, current_real)

# ========================
# SAVE LABELS
# ========================
df = pd.DataFrame(labels, columns=["filename", "label"])
df.to_csv(os.path.join(BASE_DIR, "labels.csv"), index=False)

print("✅ DATASET READY")
print(f"AI images: {len(os.listdir(AI_DIR))}")
print(f"Real images: {len(os.listdir(REAL_DIR))}")