"""
Phase 2: Ablation Study (A1–A8).
Isolates each component's contribution step by step.

A1: ALL frozen + direct 2048→4 → QNN → cls (unbalanced)
A2: A1 + unfreeze layer4
A3: A2 + hidden 512 bridge
A4: A3 + unfreeze layer3
A5: A4 + balanced (nv→1500)
A6: A5 + ReduceLROnPlateau
A7: A6 + Dropout(0.3)                   = v1
A8: A7 + Weighted Feature Fusion        = v2

Results saved to results/phase2_ablation/
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import pennylane as qml
from torchvision import models
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from configs.base_config import (
    RESULTS_DIR, N_QUBITS, Q_DEPTH, NUM_CLASSES, DROPOUT_RATE,
    DATA_DIR_AUG, CLASS_NAMES, BATCH_SIZE, SEED,
)
from data.dataset import load_balanced_offline, SkinLesionDataset
from training.trainer import train_and_evaluate, _evaluate

OUT_DIR = os.path.join(RESULTS_DIR, "phase2_ablation")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_INDICES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices.json"
)


# ── Quantum circuit ────────────────────────────────────────────────────────

dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def qcircuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

qlayer = qml.qnn.TorchLayer(qcircuit, {"weights": (Q_DEPTH, N_QUBITS, 3)})


# ── Ablation model builder ────────────────────────────────────────────────

class AblationModel(nn.Module):
    """Flexible model for ablation steps A1–A8."""

    def __init__(self, config: dict):
        """
        config keys:
          freeze_all   : bool  — freeze ALL resnet layers (A1)
          unfreeze_l4  : bool  — unfreeze layer4
          unfreeze_l3  : bool  — unfreeze layer3
          use_bridge   : bool  — use 2048→512→N_QUBITS bridge (else direct 2048→N_QUBITS)
          dropout      : float — bridge dropout (0 = no dropout)
          use_fusion   : bool  — weighted feature fusion
        """
        super().__init__()
        cfg = config

        # Backbone
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

        if cfg.get("freeze_all", False):
            for p in resnet.parameters():
                p.requires_grad = False
        else:
            for name, p in resnet.named_parameters():
                if "layer1" in name or "layer2" in name:
                    p.requires_grad = False

        if cfg.get("unfreeze_l4", False):
            for p in resnet.layer4.parameters():
                p.requires_grad = True
        if cfg.get("unfreeze_l3", False):
            for p in resnet.layer3.parameters():
                p.requires_grad = True

        resnet.fc = nn.Identity()
        self.backbone = resnet

        dropout = cfg.get("dropout", 0.0)
        if cfg.get("use_bridge", False):
            self.bridge = nn.Sequential(
                nn.Linear(2048, 512),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(512, N_QUBITS),
            )
        else:
            self.bridge = nn.Linear(2048, N_QUBITS)

        self.qlayer = qlayer
        self.use_fusion = cfg.get("use_fusion", False)

        if self.use_fusion:
            self.fusion_weight = nn.Parameter(torch.zeros(1))

        self.classifier = nn.Linear(N_QUBITS, NUM_CLASSES)

    def forward(self, x):
        feat      = self.backbone(x)
        classical = self.bridge(feat)
        q_input   = torch.tanh(classical) * torch.pi
        quantum   = self.qlayer(q_input)

        if self.use_fusion:
            alpha = torch.sigmoid(self.fusion_weight)
            fused = alpha * classical + (1.0 - alpha) * quantum
        else:
            fused = quantum

        return self.classifier(fused)

    def get_alpha(self):
        if self.use_fusion:
            return torch.sigmoid(self.fusion_weight).item()
        return float("nan")


# ── Unbalanced dataset loader (for A1–A4) ────────────────────────────────

def load_unbalanced_offline(test_indices_path=None):
    """Load ALL classes without downsampling nv. Same test split."""
    import random, os, json
    from torchvision import transforms as T
    from configs.base_config import NORMALIZE_MEAN, NORMALIZE_STD, IMAGE_SIZE

    tform = T.Compose([
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])

    all_samples = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(DATA_DIR_AUG, cls_name)
        for fname in sorted(os.listdir(cls_dir)):
            all_samples.append((os.path.join(cls_dir, fname), cls_idx))

    n = len(all_samples)
    indices = list(range(n))
    rng = random.Random(SEED)
    rng.shuffle(indices)
    n_test = int(n * 0.10)

    if test_indices_path and os.path.exists(test_indices_path):
        with open(test_indices_path) as f:
            saved = json.load(f)
        # Use same test indices but trim to available range
        test_idx = [i for i in saved["test_indices"] if i < n]
        remaining = [i for i in indices if i not in set(test_idx)]
    else:
        test_idx  = indices[:n_test]
        remaining = indices[n_test:]

    n_val    = int(len(remaining) * (0.20 / 0.90))
    val_idx  = remaining[:n_val]
    train_idx = remaining[n_val:]

    from torch.utils.data import DataLoader
    train_ds = SkinLesionDataset([all_samples[i] for i in train_idx], transform=tform)
    val_ds   = SkinLesionDataset([all_samples[i] for i in val_idx],   transform=tform)
    test_ds  = SkinLesionDataset([all_samples[i] for i in test_idx],  transform=tform)

    train_l = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=4, pin_memory=True)
    val_l   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    test_l  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)
    print(f"[Unbalanced] train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")
    return train_l, val_l, test_l


# ── Ablation configs ─────────────────────────────────────────────────────

ABLATION_CONFIGS = [
    ("A1_all_frozen_no_bridge",   {"freeze_all": True,  "unfreeze_l4": False, "unfreeze_l3": False, "use_bridge": False, "dropout": 0.0, "use_fusion": False}, "unbalanced"),
    ("A2_unfreeze_l4",            {"freeze_all": True,  "unfreeze_l4": True,  "unfreeze_l3": False, "use_bridge": False, "dropout": 0.0, "use_fusion": False}, "unbalanced"),
    ("A3_add_bridge",             {"freeze_all": True,  "unfreeze_l4": True,  "unfreeze_l3": False, "use_bridge": True,  "dropout": 0.0, "use_fusion": False}, "unbalanced"),
    ("A4_unfreeze_l3",            {"freeze_all": True,  "unfreeze_l4": True,  "unfreeze_l3": True,  "use_bridge": True,  "dropout": 0.0, "use_fusion": False}, "unbalanced"),
    ("A5_balanced",               {"freeze_all": False, "unfreeze_l4": True,  "unfreeze_l3": True,  "use_bridge": True,  "dropout": 0.0, "use_fusion": False}, "balanced"),
    ("A6_scheduler",              {"freeze_all": False, "unfreeze_l4": True,  "unfreeze_l3": True,  "use_bridge": True,  "dropout": 0.0, "use_fusion": False}, "balanced"),
    ("A7_dropout_v1",             {"freeze_all": False, "unfreeze_l4": True,  "unfreeze_l3": True,  "use_bridge": True,  "dropout": DROPOUT_RATE, "use_fusion": False}, "balanced"),
    ("A8_fusion_v2",              {"freeze_all": False, "unfreeze_l4": True,  "unfreeze_l3": True,  "use_bridge": True,  "dropout": DROPOUT_RATE, "use_fusion": True},  "balanced"),
]


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Pre-load both dataset variants
    balanced_loaders   = load_balanced_offline(test_indices_path=TEST_INDICES_PATH)
    unbalanced_loaders = load_unbalanced_offline(test_indices_path=TEST_INDICES_PATH)

    results = []

    for exp_name, cfg, split in ABLATION_CONFIGS:
        print(f"\n{'#'*60}")
        print(f"# Running: {exp_name}  (split={split})")
        print(f"{'#'*60}")

        if split == "balanced":
            train_l, val_l, test_l, _ = balanced_loaders
        else:
            train_l, val_l, test_l = unbalanced_loaders

        model = AblationModel(cfg)
        summary, _ = train_and_evaluate(
            model, train_l, val_l, test_l,
            experiment_name=exp_name,
            output_dir=OUT_DIR,
            device=device,
        )
        results.append({
            "name":       exp_name,
            "config":     cfg,
            "split":      split,
            "val_acc":    summary["best_val_acc"],
            "test_acc":   summary["test_acc"],
            "macro_f1":   summary["test_macro_f1"],
            "best_epoch": summary["best_epoch"],
        })

    # ── Table ─────────────────────────────────────────────────────────────
    print("\n\n=== Phase 2 Ablation Results ===")
    base_acc = results[0]["test_acc"]
    md_rows = []
    for r in results:
        delta = (r["test_acc"] - base_acc) * 100
        sign  = "+" if delta >= 0 else ""
        md_rows.append(
            f"| {r['name']} | {r['split']} | {r['val_acc']:.4f} | "
            f"{r['test_acc']:.4f} | {r['macro_f1']:.4f} | {sign}{delta:.2f}pp |"
        )
        print(f"  {r['name']:<30} val={r['val_acc']:.4f} test={r['test_acc']:.4f}  delta={sign}{delta:.2f}pp")

    with open(os.path.join(OUT_DIR, "ablation_table.md"), "w") as f:
        f.write("# Phase 2: Ablation Study\n\n")
        f.write("| Config | Split | Val Acc | Test Acc | Macro F1 | Delta from A1 |\n")
        f.write("|--------|-------|---------|----------|----------|---------------|\n")
        f.write("\n".join(md_rows) + "\n")

    # ── Waterfall chart ───────────────────────────────────────────────────
    names     = [r["name"].replace("_", "\n") for r in results]
    test_accs = [r["test_acc"] for r in results]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(names)), test_accs, color=plt.cm.viridis(np.linspace(0.2, 0.9, len(names))))
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Phase 2: Ablation Study — Incremental Accuracy")
    ax.set_ylim(0, 1.0)
    for i, (bar, acc) in enumerate(zip(bars, test_accs)):
        ax.text(bar.get_x() + bar.get_width()/2, acc + 0.005, f"{acc:.3f}",
                ha="center", fontsize=8, rotation=45)
    # Draw incremental arrows
    for i in range(1, len(test_accs)):
        delta = test_accs[i] - test_accs[i - 1]
        color = "green" if delta >= 0 else "red"
        ax.annotate(f"{'+' if delta>=0 else ''}{delta*100:.1f}pp",
                    xy=(i, test_accs[i]), xytext=(i - 0.5, max(test_accs[i], test_accs[i-1]) + 0.03),
                    fontsize=7, color=color, ha="center")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "ablation_waterfall.png"), dpi=150)
    plt.close()

    with open(os.path.join(OUT_DIR, "phase2_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAll Phase 2 results saved to: {OUT_DIR}")
    return results


if __name__ == "__main__":
    run()
