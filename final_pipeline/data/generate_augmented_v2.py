"""
Generate dataset_augmented2/<class>/ from splits_v2/train_originals.json ONLY.

Mirrors the existing dataset_augmented/ procedure (MNIST10000/data.ipynb):
  - Copy each training original to dataset_augmented2/<class>/{image_id}.jpg
  - Generate aug_<N>_<ORIGINAL_ID>.jpg files (random source from the SAME
    training class) until the class reaches TARGET_SAMPLES_PER_CLASS.

NO val/test originals are touched. dataset_raw/ and dataset_augmented/ are
NEVER written to.
"""
import os, sys, json, shutil, random, time

from PIL import Image
from torchvision import transforms
from tqdm import tqdm

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from configs.base_config import (
    DATA_DIR_RAW, CLASS_NAMES, TARGET_SAMPLES_PER_CLASS, SEED,
)

AUG2_DIR    = os.path.join(REPO_ROOT, "dataset_augmented2")
SPLITS_DIR  = os.path.join(REPO_ROOT, "splits_v2")
MANIFEST    = os.path.join(SPLITS_DIR, "train_originals.json")

# Pipeline IDENTICAL to MNIST10000/data.ipynb (the script that built the
# existing dataset_augmented/). Reproduced verbatim here.
augment_pipeline = transforms.Compose([
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomVerticalFlip(p=0.5),
    transforms.RandomRotation(degrees=45),
    transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
])


def build_image_path_index():
    index = {}
    for sub in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
        d = os.path.join(DATA_DIR_RAW, sub)
        for fn in os.listdir(d):
            if fn.lower().endswith(".jpg"):
                index[os.path.splitext(fn)[0]] = os.path.join(d, fn)
    return index


def generate(target: int = TARGET_SAMPLES_PER_CLASS, seed: int = SEED):
    os.makedirs(AUG2_DIR, exist_ok=True)

    with open(MANIFEST) as f:
        manifest = json.load(f)
    train_by_class = {c: manifest[c] for c in CLASS_NAMES}

    img_paths = build_image_path_index()

    # Seed everything once, then proceed class-by-class.
    # We additionally re-seed per class for stable per-class regen behavior.
    summary = {}
    grand_start = time.time()

    for cls_idx, cls in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(AUG2_DIR, cls)
        os.makedirs(cls_dir, exist_ok=True)

        train_ids = train_by_class[cls]
        n_orig = len(train_ids)

        # Per-class deterministic seed (so regenerating one class is reproducible)
        random.seed(seed + cls_idx)
        import torch, numpy as np
        torch.manual_seed(seed + cls_idx)
        np.random.seed(seed + cls_idx)

        print(f"\n[{cls}] training originals = {n_orig}")

        # 1) Copy originals
        for img_id in tqdm(train_ids, desc=f"copy   {cls}", leave=False):
            src = img_paths.get(img_id)
            if src is None:
                raise FileNotFoundError(f"Missing raw image for {img_id}")
            dst = os.path.join(cls_dir, f"{img_id}.jpg")
            if not os.path.exists(dst):
                shutil.copy2(src, dst)

        # 2) Augment to target
        n_needed = max(0, target - n_orig)
        if n_needed == 0:
            print(f"  no augmentation needed (>= {target})")
        else:
            print(f"  generating {n_needed} augmented copies")
            for i in tqdm(range(n_needed), desc=f"aug    {cls}", leave=False):
                src_id = random.choice(train_ids)
                src = img_paths[src_id]
                img = Image.open(src).convert("RGB")
                aug = augment_pipeline(img)
                aug.save(os.path.join(cls_dir, f"aug_{i}_{src_id}.jpg"))

        n_total = len(os.listdir(cls_dir))
        summary[cls] = {
            "train_originals": n_orig,
            "aug_generated":   n_needed,
            "total_files":     n_total,
        }

    grand_elapsed = time.time() - grand_start

    out = {
        "_meta": {
            "seed": seed,
            "target_per_class": target,
            "pipeline": "RandomHorizontalFlip(0.5), RandomVerticalFlip(0.5), "
                        "RandomRotation(45), ColorJitter(0.1, 0.1, 0.1)",
            "elapsed_sec": round(grand_elapsed, 1),
        },
        "per_class": summary,
    }
    with open(os.path.join(AUG2_DIR, "_generation_manifest.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDone in {grand_elapsed/60:.1f} min. Manifest -> {AUG2_DIR}/_generation_manifest.json")
    return summary


if __name__ == "__main__":
    generate()
