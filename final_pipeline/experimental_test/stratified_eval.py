"""
Experimental: Stratified Test Evaluation (150/class, no train leakage)
=======================================================================
Strategy:
  - For each class, take images from the ORIGINAL held-out test set first
  - If a class has >= 150 in test set: randomly sample exactly 150
  - If a class has < 150 in test set: take all test images + supplement
    the deficit from the VALIDATION set (never from train)

Class deficits from original test set:
  df:   131 → needs 19 from val
  mel:  143 → needs  7 from val
  vasc: 144 → needs  6 from val

Val was used only for early stopping, never for gradient updates.
Train images are never touched.

Results saved to: experimental_test/results/
"""

import os, sys, json, random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms as T
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

# ── Path setup ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from configs.base_config import (
    DATA_DIR_AUG, CLASS_NAMES, NUM_CLASSES,
    NORMALIZE_MEAN, NORMALIZE_STD, IMAGE_SIZE,
    SAVED_MODELS_DIR, SEED,
)
from models.hybrid_model_v2_fusion import HybridModelV2Fusion

RESULTS_DIR       = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
MODEL_PATH        = os.path.join(SAVED_MODELS_DIR, "C0_no_clahe_best.pth")
TEST_INDICES_PATH = os.path.join(ROOT, "data", "test_indices.json")
SAMPLES_PER_CLASS = 150
SEED_SAMPLE       = 42   # for reproducible sampling within test/val pools
os.makedirs(RESULTS_DIR, exist_ok=True)

CLASS_FULLNAMES = {
    "akiec": "Actinic Keratosis",
    "bcc":   "Basal Cell Carcinoma",
    "bkl":   "Benign Keratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic Nevi",
    "vasc":  "Vascular Lesion",
}


# ── Dataset ──────────────────────────────────────────────────────────────────

class SkinLesionDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples   = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ── Reconstruct original train/val/test split ────────────────────────────────

def reconstruct_split(data_dir, test_indices_path):
    """
    Reproduces the exact same all_samples list and split from dataset.py.
    Returns dicts: test_by_class, val_by_class  →  {cls_name: [(path, cls_idx), ...]}
    """
    # Build all_samples in the same order as dataset.py
    all_samples = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(data_dir, cls_name)
        files = sorted(os.listdir(cls_dir))
        # nv downsampled exactly as in dataset.py
        if cls_name == "nv" and len(files) > 1500:
            files = random.Random(SEED).sample(files, 1500)
        for fname in files:
            all_samples.append((os.path.join(cls_dir, fname), cls_idx, cls_name))

    n = len(all_samples)
    indices = list(range(n))
    rng = random.Random(SEED)
    rng.shuffle(indices)

    # Load saved test indices
    with open(test_indices_path) as f:
        saved = json.load(f)
    test_idx_set = set(saved["test_indices"])

    remaining = [i for i in indices if i not in test_idx_set]
    n_val = int(len(remaining) * (0.20 / 0.90))
    val_idx_set = set(remaining[:n_val])

    # Bucket by class
    test_by_class = {c: [] for c in CLASS_NAMES}
    val_by_class  = {c: [] for c in CLASS_NAMES}

    for i, (path, cls_idx, cls_name) in enumerate(all_samples):
        if i in test_idx_set:
            test_by_class[cls_name].append((path, cls_idx))
        elif i in val_idx_set:
            val_by_class[cls_name].append((path, cls_idx))

    return test_by_class, val_by_class


# ── Build 150/class stratified set ──────────────────────────────────────────

def build_150_per_class(test_by_class, val_by_class, samples_per_class, seed):
    rng = random.Random(seed)
    final_samples = []
    source_report = {}

    for cls_name in CLASS_NAMES:
        test_pool = test_by_class[cls_name]
        val_pool  = val_by_class[cls_name]

        n_test_available = len(test_pool)

        if n_test_available >= samples_per_class:
            # Enough in test — sample exactly 150
            chosen = rng.sample(test_pool, samples_per_class)
            from_test = samples_per_class
            from_val  = 0
        else:
            # Take all test + supplement deficit from val
            deficit = samples_per_class - n_test_available
            val_chosen = rng.sample(val_pool, deficit)
            chosen = test_pool + val_chosen
            from_test = n_test_available
            from_val  = deficit

        final_samples.extend(chosen)
        source_report[cls_name] = {
            "total": len(chosen),
            "from_test": from_test,
            "from_val":  from_val,
        }

    return final_samples, source_report


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # 1. Reconstruct original split
    print("\nReconstructing original train/val/test split...")
    test_by_class, val_by_class = reconstruct_split(DATA_DIR_AUG, TEST_INDICES_PATH)
    print("Original test set per class:")
    for cls in CLASS_NAMES:
        print(f"  {cls:6s}: {len(test_by_class[cls])} test  |  {len(val_by_class[cls])} val")

    # 2. Build 150/class test set
    print(f"\nBuilding stratified test set ({SAMPLES_PER_CLASS}/class)...")
    final_samples, source_report = build_150_per_class(
        test_by_class, val_by_class, SAMPLES_PER_CLASS, SEED_SAMPLE
    )

    print(f"\nFinal test set composition (total: {len(final_samples)}):")
    total_from_test = 0
    total_from_val  = 0
    for cls, info in source_report.items():
        tag = f"  [{info['from_val']} from val]" if info["from_val"] > 0 else ""
        print(f"  {cls:6s}: {info['from_test']} from test + {info['from_val']} from val = {info['total']}{tag}")
        total_from_test += info["from_test"]
        total_from_val  += info["from_val"]
    print(f"\n  Total from test: {total_from_test}  |  Total from val: {total_from_val}")
    print(f"  Train images used: 0 (no leakage)")

    # Save source info
    info_out = {
        "samples_per_class": SAMPLES_PER_CLASS,
        "total": len(final_samples),
        "total_from_test": total_from_test,
        "total_from_val": total_from_val,
        "total_from_train": 0,
        "per_class": source_report,
    }
    with open(os.path.join(RESULTS_DIR, "stratified_150_source_info.json"), "w") as f:
        json.dump(info_out, f, indent=2)

    # 3. DataLoader
    transform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])
    test_ds     = SkinLesionDataset(final_samples, transform=transform)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False,
                             num_workers=0, pin_memory=(device.type == "cuda"))

    # 4. Load model
    print(f"\nLoading model: {MODEL_PATH}")
    model = HybridModelV2Fusion(fusion_type="concat").to(device)
    state = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    print("Model loaded.")

    # 5. Inference
    print("\nRunning inference...")
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch_idx, (imgs, labels) in enumerate(test_loader):
            imgs   = imgs.to(device)
            preds  = model(imgs).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
            if (batch_idx + 1) % 5 == 0:
                print(f"  Batch {batch_idx+1}/{len(test_loader)}")

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)

    # 6. Metrics
    accuracy = (all_preds == all_labels).mean() * 100
    print(f"\n{'='*52}")
    print(f"  STRATIFIED 150/CLASS ACCURACY : {accuracy:.2f}%")
    print(f"  Original test accuracy (1050) : 94.57%")
    print(f"  Difference                    : {accuracy - 94.57:+.2f}pp")
    print(f"{'='*52}")

    report = classification_report(all_labels, all_preds, target_names=CLASS_NAMES, digits=4)
    print("\nPer-class report:")
    print(report)

    # Save classification report as txt
    report_path = os.path.join(RESULTS_DIR, "stratified_150_classification_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Stratified Test Set (150/class x 7 = 1050 images)\n")
        f.write(f"Overall Accuracy: {accuracy:.4f}%\n")
        f.write(f"{'='*52}\n\n")
        f.write(report)
    print(f"Classification report saved to {report_path}")

    # Per-class metrics dict for JSON
    report_dict = classification_report(
        all_labels, all_preds, target_names=CLASS_NAMES, digits=4, output_dict=True
    )
    per_class_metrics = {
        cls: {
            "precision": round(report_dict[cls]["precision"], 4),
            "recall":    round(report_dict[cls]["recall"],    4),
            "f1_score":  round(report_dict[cls]["f1-score"],  4),
            "support":   int(report_dict[cls]["support"]),
        }
        for cls in CLASS_NAMES
    }

    # 7. Save JSON results
    results = {
        "stratified_150_accuracy_pct": round(float(accuracy), 4),
        "original_accuracy_pct": 94.57,
        "difference_pp": round(float(accuracy) - 94.57, 4),
        "total_test_images": len(final_samples),
        "from_test_set": total_from_test,
        "from_val_set": total_from_val,
        "from_train_set": 0,
        "macro_avg": {
            "precision": round(report_dict["macro avg"]["precision"], 4),
            "recall":    round(report_dict["macro avg"]["recall"],    4),
            "f1_score":  round(report_dict["macro avg"]["f1-score"],  4),
        },
        "weighted_avg": {
            "precision": round(report_dict["weighted avg"]["precision"], 4),
            "recall":    round(report_dict["weighted avg"]["recall"],    4),
            "f1_score":  round(report_dict["weighted avg"]["f1-score"],  4),
        },
        "per_class": per_class_metrics,
    }
    with open(os.path.join(RESULTS_DIR, "stratified_150_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {RESULTS_DIR}/stratified_150_results.json")

    # 8. Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(
        f"Test Set Confusion Matrix\nAccuracy: {accuracy:.2f}%",
        fontsize=13,
    )
    plt.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, "stratified_150_confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {cm_path}")

    # 9. Per-class accuracy bar chart
    per_class_acc = []
    for i in range(NUM_CLASSES):
        mask  = all_labels == i
        acc_i = (all_preds[mask] == i).mean() * 100 if mask.sum() > 0 else 0.0
        per_class_acc.append(acc_i)

    colors = ["#e07b54" if source_report[c]["from_val"] > 0 else "#028090"
              for c in CLASS_NAMES]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(CLASS_NAMES, per_class_acc, color=colors)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Accuracy (%)")
    ax.set_title(
        f"Per-Class Accuracy - Stratified Test (150/class) | Overall: {accuracy:.2f}%\n"
        f"Orange bars = supplemented with val images"
    )
    for bar, val in zip(bars, per_class_acc):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=10)
    plt.tight_layout()
    bar_path = os.path.join(RESULTS_DIR, "stratified_150_per_class_accuracy.png")
    plt.savefig(bar_path, dpi=150)
    plt.close()
    print(f"Per-class bar chart saved to {bar_path}")

    # 10. Summary
    print("\nSUMMARY")
    print(f"  Test set      : 150/class x 7 = 1050 images")
    print(f"  From test set : {total_from_test} images ({total_from_test/10.5:.1f}%)")
    print(f"  From val set  : {total_from_val} images ({total_from_val/10.5:.1f}%) [df+mel+vasc deficit]")
    print(f"  From train    : 0 images (no leakage)")
    print(f"\n  Stratified accuracy : {accuracy:.2f}%")
    print(f"  Original accuracy   : 94.57%")
    print(f"  Delta               : {accuracy - 94.57:+.2f}pp")


if __name__ == "__main__":
    main()
