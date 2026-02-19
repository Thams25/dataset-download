import os
import time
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
MAX_RETRIES = 5

os.makedirs(AI_DIR, exist_ok=True)
os.makedirs(REAL_DIR, exist_ok=True)

def save_images_streaming(dataset_name, split, ai_label, real_label,
                          ai_dir, real_dir, ai_start, real_start,
                          samples_per_class):
    """
    Stream a dataset and save images without downloading the full dataset first.
    This avoids rate limiting from HuggingFace.
    """
    ai_count = 0
    real_count = 0
    ai_idx = ai_start
    real_idx = real_start

    print(f"  Streaming dataset: {dataset_name}...")

    retries = 0
    ds = None
    while retries < MAX_RETRIES:
        try:
            ds = load_dataset(dataset_name, split=split, streaming=True)
            break
        except Exception as e:
            retries += 1
            wait = 2 ** retries * 10
            print(f"  Retry {retries}/{MAX_RETRIES} after error: {e}")
            print(f"  Waiting {wait}s before retry...")
            time.sleep(wait)
    
    if ds is None:
        print(f"  FAILED to load {dataset_name} after {MAX_RETRIES} retries. Skipping.")
        return ai_idx, real_idx

    try:
        for item in tqdm(ds, desc=f"  {dataset_name}"):
            if ai_count >= samples_per_class and real_count >= samples_per_class:
                break

            try:
                label = item["label"]
                img = item.get("image")
                if img is None:
                    continue

                if label == ai_label and ai_count < samples_per_class:
                    filename = f"ai_{ai_idx:05d}.jpg"
                    path = os.path.join(ai_dir, filename)
                    
                    if os.path.exists(path):
                        # Skip existing file (resume mode)
                        ai_idx += 1
                        ai_count += 1
                        continue
                        
                    img = img.convert("RGB").resize(IMAGE_SIZE)
                    img.save(path)
                    ai_idx += 1
                    ai_count += 1
                    
                elif label == real_label and real_count < samples_per_class:
                    filename = f"real_{real_idx:05d}.jpg"
                    path = os.path.join(real_dir, filename)
                    
                    if os.path.exists(path):
                        # Skip existing file (resume mode)
                        real_idx += 1
                        real_count += 1
                        continue
                        
                    img = img.convert("RGB").resize(IMAGE_SIZE)
                    img.save(path)
                    real_idx += 1
                    real_count += 1
            except Exception as e:
                # Skip problematic images
                continue
    except Exception as e:
        print(f"  Stream interrupted for {dataset_name}: {e}")

    print(f"  Processed {ai_count} AI + {real_count} Real from {dataset_name}")
    return ai_idx, real_idx


current_ai = 0
current_real = 0

# ========================
# DATASET 1: Deepfake-vs-Real-v2
# ========================
print("[1/4] Loading Dataset 1: Deepfake-vs-Real-v2...")
current_ai, current_real = save_images_streaming(
    "prithivMLmods/Deepfake-vs-Real-v2", "train",
    ai_label=1, real_label=0,
    ai_dir=AI_DIR, real_dir=REAL_DIR,
    ai_start=current_ai, real_start=current_real,
    samples_per_class=SAMPLES_PER_CLASS
)

# ========================
# DATASET 2: Deepfake-vs-Real-60K
# ========================
print("[2/4] Loading Dataset 2: Deepfake-vs-Real-60K...")
current_ai, current_real = save_images_streaming(
    "prithivMLmods/Deepfake-vs-Real-60K", "train",
    ai_label=1, real_label=0,
    ai_dir=AI_DIR, real_dir=REAL_DIR,
    ai_start=current_ai, real_start=current_real,
    samples_per_class=SAMPLES_PER_CLASS
)

# ========================
# DATASET 3: DFBench
# ========================
print("[3/4] Loading Dataset 3: DFBench_Image25...")
current_ai, current_real = save_images_streaming(
    "DFBench/DFBench_Image25", "train",
    ai_label=1, real_label=0,
    ai_dir=AI_DIR, real_dir=REAL_DIR,
    ai_start=current_ai, real_start=current_real,
    samples_per_class=SAMPLES_PER_CLASS
)

# ========================
# DATASET 4: Real vs Fake Face 130K
# ========================
print("[4/4] Loading Dataset 4: Real-vs-Fake-Face-130K...")
current_ai, current_real = save_images_streaming(
    "GTS-AI/Real-vs-Fake-Face-130K", "train",
    ai_label="fake", real_label="real",
    ai_dir=AI_DIR, real_dir=REAL_DIR,
    ai_start=current_ai, real_start=current_real,
    samples_per_class=SAMPLES_PER_CLASS
)

# ========================
# SAVE LABELS
# ========================
print("Generating labels.csv...")
labels = []
for f in os.listdir(AI_DIR):
    if f.endswith((".jpg", ".png", ".jpeg")):
        labels.append([f, "ai"])
for f in os.listdir(REAL_DIR):
    if f.endswith((".jpg", ".png", ".jpeg")):
        labels.append([f, "real"])
        
df = pd.DataFrame(labels, columns=["filename", "label"])
df.to_csv(os.path.join(BASE_DIR, "labels.csv"), index=False)

print("[DONE] DATASET READY")
print(f"AI images: {len(labels)//2 if len(labels)>0 else 0} expected (approx)")
print(f"Total labeled: {len(labels)}")
