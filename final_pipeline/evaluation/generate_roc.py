"""
Generate multi-class ROC curves for the best model (C0_no_clahe).

Loads saved_models/C0_no_clahe_best.pth, runs inference on the test set,
and produces one-vs-rest ROC curves for all 7 classes.

Output:
    results/phase8_roc/roc_curves.png
    results/phase8_roc/roc_auc.json
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

from configs.base_config import RESULTS_DIR, CLASS_NAMES, SAVED_MODELS_DIR
from data.dataset import load_balanced_offline
from models.hybrid_model_v2_fusion import HybridModelV2Fusion

OUT_DIR = os.path.join(RESULTS_DIR, "phase8_roc")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_INDICES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices.json",
)


def collect_probs(model, loader, device):
    """Return (all_probs [N, C], all_labels [N]) for the full loader."""
    model.eval()
    all_probs, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            all_labels.append(labels.numpy())
    return np.vstack(all_probs), np.concatenate(all_labels)


def plot_roc(probs, labels, class_names, out_path):
    n_classes = len(class_names)
    # Binarise labels for one-vs-rest
    y_bin = label_binarize(labels, classes=list(range(n_classes)))

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], probs[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # Macro-average
    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        mean_tpr += np.interp(all_fpr, fpr[i], tpr[i])
    mean_tpr /= n_classes
    fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
    roc_auc["macro"] = auc(all_fpr, mean_tpr)

    # ── Plot ──────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))

    colors = ["#4e79a7", "#f28e2b", "#e15759", "#76b7b2",
              "#59a14f", "#edc948", "#b07aa1"]

    for i, name in enumerate(class_names):
        ax.plot(fpr[i], tpr[i], color=colors[i], lw=1.5,
                label=f"{name.upper()}  (AUC = {roc_auc[i]:.3f})")

    ax.plot(fpr["macro"], tpr["macro"], color="#333333", lw=2,
            linestyle="--", label=f"Macro avg  (AUC = {roc_auc['macro']:.3f})")

    ax.plot([0, 1], [0, 1], color="#cccccc", lw=1, linestyle=":")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curves — Hybrid QNN Model (C0 No CLAHE)", fontsize=12)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.85)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="both", linestyle="--", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved ROC figure -> {out_path}")

    return roc_auc


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load data ─────────────────────────────────────────────────────────
    _, _, test_loader, _ = load_balanced_offline(
        test_indices_path=TEST_INDICES_PATH
    )

    # ── Load model ────────────────────────────────────────────────────────
    model = HybridModelV2Fusion(fusion_type="concat")
    weights_path = os.path.join(SAVED_MODELS_DIR, "C0_no_clahe_best.pth")
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print(f"Loaded weights: {weights_path}")
    else:
        print(f"[Warning] Weights not found at {weights_path} — using random init")
    model = model.to(device)

    # ── Inference ─────────────────────────────────────────────────────────
    print("Running inference on test set...")
    probs, labels = collect_probs(model, test_loader, device)
    print(f"Collected {len(labels)} samples, {probs.shape[1]} classes")

    # ── ROC curves ────────────────────────────────────────────────────────
    fig_path = os.path.join(OUT_DIR, "roc_curves.png")
    roc_auc  = plot_roc(probs, labels, CLASS_NAMES, fig_path)

    # ── Save AUC values ───────────────────────────────────────────────────
    auc_dict = {CLASS_NAMES[i]: round(roc_auc[i], 4) for i in range(len(CLASS_NAMES))}
    auc_dict["macro_avg"] = round(roc_auc["macro"], 4)
    json_path = os.path.join(OUT_DIR, "roc_auc.json")
    with open(json_path, "w") as f:
        json.dump(auc_dict, f, indent=2)
    print(f"Saved AUC values  -> {json_path}")

    print("\nPer-class AUC:")
    for cls, val in auc_dict.items():
        print(f"  {cls:<12} {val:.4f}")


if __name__ == "__main__":
    run()
