"""
Phase 4: CLAHE Preprocessing Study.

C0 — No CLAHE (standard transforms)
C1 — CLAHE(clipLimit=2.0, grid=8×8)   default
C2 — CLAHE(clipLimit=4.0, grid=8×8)   aggressive
C3 — CLAHE(clipLimit=2.0, grid=16×16) fine-grained
C4 — Histogram Equalization

Results saved to results/phase4_clahe/
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from configs.base_config import RESULTS_DIR, DATA_DIR_AUG, CLASS_NAMES, IMAGE_SIZE
from configs.base_config import NORMALIZE_MEAN, NORMALIZE_STD
from data.dataset import load_balanced_offline
from data.transforms import (
    CLAHETransform, HistogramEqualization, val_transforms, make_clahe_transforms
)
from models.hybrid_model_v2_fusion import get_model_v2
from training.trainer import train_and_evaluate

import torchvision.transforms as T

OUT_DIR = os.path.join(RESULTS_DIR, "phase4_clahe")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_INDICES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices.json"
)


def _make_standard_train():
    return T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.5),
        T.RandomRotation(30),
        T.ToTensor(),
        T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])


def _make_heq_transforms():
    train = T.Compose([
        HistogramEqualization(),
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.RandomHorizontalFlip(0.5),
        T.RandomVerticalFlip(0.5),
        T.RandomRotation(30),
        T.ToTensor(),
        T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])
    val = T.Compose([
        HistogramEqualization(),
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])
    return train, val


CLAHE_CONFIGS = [
    ("C0_no_clahe",        None),                       # (train_tfm, val_tfm)
    ("C1_clahe_2_8",       (2.0, (8, 8))),
    ("C2_clahe_4_8",       (4.0, (8, 8))),
    ("C3_clahe_2_16",      (2.0, (16, 16))),
    ("C4_hist_eq",         "heq"),
]


def make_visual_comparison(sample_paths, out_dir):
    """Show 5 sample images under each preprocessing method."""
    methods = {
        "Original":            None,
        "CLAHE(2,8×8)":        CLAHETransform(2.0, (8, 8)),
        "CLAHE(4,8×8)":        CLAHETransform(4.0, (8, 8)),
        "CLAHE(2,16×16)":      CLAHETransform(2.0, (16, 16)),
        "HistEq":              HistogramEqualization(),
    }
    n_img = len(sample_paths)
    n_meth = len(methods)
    fig, axes = plt.subplots(n_img, n_meth, figsize=(3 * n_meth, 3 * n_img))
    for row, path in enumerate(sample_paths):
        img = Image.open(path).convert("RGB")
        img_resized = img.resize((224, 224))
        for col, (method_name, transform) in enumerate(methods.items()):
            ax = axes[row, col] if n_img > 1 else axes[col]
            if transform is None:
                show = img_resized
            else:
                show = transform(img_resized)
            ax.imshow(show)
            ax.axis("off")
            if row == 0:
                ax.set_title(method_name, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "clahe_visual_comparison.png"), dpi=150)
    plt.close()
    print("Visual comparison saved.")


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Gather sample images for visual comparison (one per class)
    sample_paths = []
    for cls in ["bkl", "mel", "nv", "akiec", "bcc"]:
        cls_dir = os.path.join(DATA_DIR_AUG, cls)
        files = sorted(os.listdir(cls_dir))
        if files:
            sample_paths.append(os.path.join(cls_dir, files[0]))
    make_visual_comparison(sample_paths, OUT_DIR)

    results = []

    for exp_name, clahe_cfg in CLAHE_CONFIGS:
        print(f"\n{'#'*60}")
        print(f"# Running: {exp_name}")
        print(f"{'#'*60}")

        if clahe_cfg is None:
            train_tfm = _make_standard_train()
            val_tfm   = val_transforms
        elif clahe_cfg == "heq":
            train_tfm, val_tfm = _make_heq_transforms()
        else:
            clip_limit, grid = clahe_cfg
            train_tfm, val_tfm = make_clahe_transforms(clip_limit, grid)

        train_l, val_l, test_l, _ = load_balanced_offline(
            train_transform=train_tfm,
            val_transform=val_tfm,
            test_transform=val_tfm,
            test_indices_path=TEST_INDICES_PATH,
        )

        model = get_model_v2(fusion_type="concat")
        summary, _ = train_and_evaluate(
            model, train_l, val_l, test_l,
            experiment_name=exp_name,
            output_dir=OUT_DIR,
            device=device,
        )
        results.append({
            "name":       exp_name,
            "clahe_cfg":  str(clahe_cfg),
            "val_acc":    summary["best_val_acc"],
            "test_acc":   summary["test_acc"],
            "macro_f1":   summary["test_macro_f1"],
            "best_epoch": summary["best_epoch"],
        })

    # ── Summary ──────────────────────────────────────────────────────────
    md_rows = []
    for r in results:
        md_rows.append(
            f"| {r['name']} | {r['clahe_cfg']} | {r['val_acc']:.4f} | "
            f"{r['test_acc']:.4f} | {r['macro_f1']:.4f} |"
        )

    with open(os.path.join(OUT_DIR, "clahe_comparison.md"), "w") as f:
        f.write("# Phase 4: CLAHE Preprocessing Comparison\n\n")
        f.write("| Config | CLAHE Params | Val Acc | Test Acc | Macro F1 |\n")
        f.write("|--------|-------------|---------|----------|----------|\n")
        f.write("\n".join(md_rows) + "\n")

    # Bar chart
    names     = [r["name"].replace("_", "\n") for r in results]
    test_accs = [r["test_acc"] for r in results]
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(range(len(names)), test_accs,
                  color=["steelblue" if i == 0 else "tomato" for i in range(len(names))])
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Phase 4: CLAHE Preprocessing Comparison")
    ax.set_ylim(min(test_accs) - 0.02, max(test_accs) + 0.02)
    for bar, acc in zip(bars, test_accs):
        ax.text(bar.get_x() + bar.get_width()/2, acc + 0.001, f"{acc:.4f}",
                ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "clahe_comparison.png"), dpi=150)
    plt.close()

    with open(os.path.join(OUT_DIR, "phase4_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAll Phase 4 results saved to: {OUT_DIR}")
    return results


if __name__ == "__main__":
    run()
