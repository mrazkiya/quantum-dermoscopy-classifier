"""
Phase 5: Online vs Offline Augmentation Study.

Aug0 — Offline (current): pre-augmented data, standard transforms
Aug1 — Online basic:  raw data + basic random transforms + CLAHE
Aug2 — Online enhanced: raw data + full QDBNN-style augmentation
Aug3 — Online RandAugment: raw data + RandAugment

Results saved to results/phase5_augmentation/
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from configs.base_config import (
    RESULTS_DIR, IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD,
)
from data.dataset import load_balanced_offline, load_balanced_online
from data.transforms import (
    CLAHETransform, val_transforms,
    online_train_transforms, online_val_transforms,
)
from models.hybrid_model_v2_fusion import get_model_v2
from training.trainer import train_and_evaluate
import torchvision.transforms as T

OUT_DIR = os.path.join(RESULTS_DIR, "phase5_augmentation")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_INDICES_PATH_OFFLINE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices.json"
)
TEST_INDICES_PATH_ONLINE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices_online.json"
)


def _aug1_train():
    return T.Compose([
        CLAHETransform(2.0, (8, 8)),
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.5),
        T.RandomRotation(30),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
        T.ToTensor(),
        T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def _aug3_train():
    return T.Compose([
        CLAHETransform(2.0, (8, 8)),
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.RandAugment(num_ops=2, magnitude=9),
        T.ToTensor(),
        T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def make_diversity_viz(raw_img_path, out_dir):
    """Show 10 random augmentations of the same image."""
    img = Image.open(raw_img_path).convert("RGB")
    tfm = online_train_transforms
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    for ax in axes.flat:
        ax.imshow(tfm(img).permute(1, 2, 0).clip(0, 1).numpy())
        ax.axis("off")
    fig.suptitle("Online augmentation diversity (same image, 10 samples)", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "augmentation_diversity_viz.png"), dpi=150)
    plt.close()
    print("Diversity viz saved.")


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    from configs.base_config import DATA_DIR_AUG, CLASS_NAMES
    # Sample image for diversity viz
    for cls in CLASS_NAMES:
        cls_dir = os.path.join(DATA_DIR_AUG, cls)
        files = sorted(os.listdir(cls_dir))
        if files:
            sample_path = os.path.join(cls_dir, files[5])
            break
    make_diversity_viz(sample_path, OUT_DIR)

    results = []

    # Aug0: offline
    print(f"\n{'#'*60}")
    print("# Running: Aug0_offline")
    train_l, val_l, test_l, _ = load_balanced_offline(
        test_indices_path=TEST_INDICES_PATH_OFFLINE
    )
    model = get_model_v2(fusion_type="concat")
    summary, _ = train_and_evaluate(
        model, train_l, val_l, test_l,
        experiment_name="Aug0_offline",
        output_dir=OUT_DIR, device=device,
    )
    results.append({"name": "Aug0_offline", "mode": "offline",
                    "val_acc": summary["best_val_acc"],
                    "test_acc": summary["test_acc"],
                    "macro_f1": summary["test_macro_f1"],
                    "best_epoch": summary["best_epoch"]})

    # Aug1: online basic
    print(f"\n{'#'*60}")
    print("# Running: Aug1_online_basic")
    train_l, val_l, test_l, _ = load_balanced_online(
        train_transform=_aug1_train(),
        val_transform=online_val_transforms,
        test_transform=val_transforms,
        test_indices_path=TEST_INDICES_PATH_ONLINE,
    )
    model = get_model_v2(fusion_type="concat")
    summary, _ = train_and_evaluate(
        model, train_l, val_l, test_l,
        experiment_name="Aug1_online_basic",
        output_dir=OUT_DIR, device=device,
    )
    results.append({"name": "Aug1_online_basic", "mode": "online",
                    "val_acc": summary["best_val_acc"],
                    "test_acc": summary["test_acc"],
                    "macro_f1": summary["test_macro_f1"],
                    "best_epoch": summary["best_epoch"]})

    # Aug2: online enhanced (full QDBNN-style)
    print(f"\n{'#'*60}")
    print("# Running: Aug2_online_enhanced")
    train_l, val_l, test_l, _ = load_balanced_online(
        train_transform=online_train_transforms,
        val_transform=online_val_transforms,
        test_transform=val_transforms,
        test_indices_path=TEST_INDICES_PATH_ONLINE,
    )
    model = get_model_v2(fusion_type="concat")
    summary, _ = train_and_evaluate(
        model, train_l, val_l, test_l,
        experiment_name="Aug2_online_enhanced",
        output_dir=OUT_DIR, device=device,
    )
    results.append({"name": "Aug2_online_enhanced", "mode": "online",
                    "val_acc": summary["best_val_acc"],
                    "test_acc": summary["test_acc"],
                    "macro_f1": summary["test_macro_f1"],
                    "best_epoch": summary["best_epoch"]})

    # Aug3: RandAugment
    print(f"\n{'#'*60}")
    print("# Running: Aug3_online_randaugment")
    train_l, val_l, test_l, _ = load_balanced_online(
        train_transform=_aug3_train(),
        val_transform=online_val_transforms,
        test_transform=val_transforms,
        test_indices_path=TEST_INDICES_PATH_ONLINE,
    )
    model = get_model_v2(fusion_type="concat")
    summary, _ = train_and_evaluate(
        model, train_l, val_l, test_l,
        experiment_name="Aug3_online_randaugment",
        output_dir=OUT_DIR, device=device,
    )
    results.append({"name": "Aug3_online_randaugment", "mode": "online",
                    "val_acc": summary["best_val_acc"],
                    "test_acc": summary["test_acc"],
                    "macro_f1": summary["test_macro_f1"],
                    "best_epoch": summary["best_epoch"]})

    # ── Summary ──────────────────────────────────────────────────────────
    md_rows = [
        f"| {r['name']} | {r['mode']} | {r['val_acc']:.4f} | "
        f"{r['test_acc']:.4f} | {r['macro_f1']:.4f} |"
        for r in results
    ]
    with open(os.path.join(OUT_DIR, "augmentation_comparison.md"), "w") as f:
        f.write("# Phase 5: Augmentation Strategy Comparison\n\n")
        f.write("| Config | Mode | Val Acc | Test Acc | Macro F1 |\n")
        f.write("|--------|------|---------|----------|----------|\n")
        f.write("\n".join(md_rows) + "\n")

    names     = [r["name"].replace("_", "\n") for r in results]
    test_accs = [r["test_acc"] for r in results]
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["steelblue"] + ["tomato"] * 3
    bars = ax.bar(range(len(names)), test_accs, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Phase 5: Augmentation Strategy Comparison")
    ax.set_ylim(min(test_accs) - 0.02, max(test_accs) + 0.02)
    for bar, acc in zip(bars, test_accs):
        ax.text(bar.get_x() + bar.get_width()/2, acc + 0.001, f"{acc:.4f}",
                ha="center", fontsize=9)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="steelblue", label="Offline"),
                        Patch(facecolor="tomato", label="Online")])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "augmentation_comparison.png"), dpi=150)
    plt.close()

    with open(os.path.join(OUT_DIR, "phase5_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAll Phase 5 results saved to: {OUT_DIR}")
    return results


if __name__ == "__main__":
    run()
