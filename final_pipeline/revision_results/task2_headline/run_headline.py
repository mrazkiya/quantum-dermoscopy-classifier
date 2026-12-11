"""
Task 2 — Regenerate the paper's FINAL/optimised configuration against the
corrected lesion-level pipeline (load_balanced_offline_v2), multi-seed.

Config (unchanged from the submitted final model except the data loader):
  loader   : load_balanced_offline_v2  (lesion-level splits_v2/)
  fusion   : concatenation
  CLAHE    : off
  augment  : offline (baked into dataset_augmented2/)
  backbone : ResNet50, layer1+2 frozen / layer3+4 trainable
  VQC      : 4 qubits, depth 3 (36 params), StronglyEntanglingLayers
  optim    : Adam, lr 1e-4
  sched    : ReduceLROnPlateau(mode=max, factor=0.5, patience=2)
  stop     : early stopping, patience 5, max 30 epochs
  loss     : CrossEntropyLoss   batch 32

Usage:
  python run_headline.py --seeds 13 21 42 87 100
  python run_headline.py --seeds 42 --epochs 1        # timing probe
"""
import os, sys, json, time, argparse, random
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix, classification_report,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from configs.base_config import (
    CLASS_NAMES, NUM_CLASSES, N_QUBITS, Q_DEPTH, IMAGE_SIZE,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE, LR_FACTOR, LR_PATIENCE,
    DROPOUT_RATE,
)
from data.dataset import load_balanced_offline_v2
from models.hybrid_model_v2_fusion import get_model_v2

OUT_ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS_DEFAULT = [13, 21, 42, 87, 100]


# ── Reproducibility ─────────────────────────────────────────────────────

def set_all_seeds(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # warn_only: ResNet/pooling backward lacks deterministic kernels for some
    # ops; we still pin every RNG above, so runs are reproducible in practice.
    torch.use_deterministic_algorithms(True, warn_only=True)


# ── Wilson score interval ───────────────────────────────────────────────

def wilson_ci(k: int, n: int, z: float = 1.96):
    """95% Wilson interval for a binomial proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


# ── Train / evaluate ────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    for images, y in loader:
        out = model(images.to(device))
        preds.extend(out.argmax(1).cpu().numpy().tolist())
        labels.extend(y.numpy().tolist())
    return np.array(labels), np.array(preds)


def per_class_metrics(labels, preds):
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    out = OrderedDict()
    for i, cls in enumerate(CLASS_NAMES):
        tp = int(cm[i, i])
        support = int(cm[i, :].sum())          # true count of class i
        pred_count = int(cm[:, i].sum())        # predicted-as-i count
        fn = support - tp
        fp = pred_count - tp
        rec_p, rec_lo, rec_hi = wilson_ci(tp, support)
        pre_p, pre_lo, pre_hi = wilson_ci(tp, pred_count)
        out[cls] = {
            "support": support, "tp": tp, "fp": fp, "fn": fn,
            "recall": rec_p, "recall_ci95": [rec_lo, rec_hi],
            "precision": pre_p, "precision_ci95": [pre_lo, pre_hi],
        }
    return out, cm


def dump_config(seed, path):
    cfg = {
        "task": "task2_headline_regen",
        "loader": "load_balanced_offline_v2 (lesion-level splits_v2/)",
        "fusion_type": "concat",
        "clahe": False,
        "augmentation": "offline (dataset_augmented2/)",
        "backbone": "resnet50",
        "frozen_layers": ["layer1", "layer2"],
        "trainable_layers": ["layer3", "layer4", "fc-bridge", "qlayer", "classifier"],
        "n_qubits": N_QUBITS, "q_depth": Q_DEPTH, "vqc_params": Q_DEPTH * N_QUBITS * 3,
        "ansatz": "StronglyEntanglingLayers", "embedding": "AngleEmbedding-Y",
        "image_size": IMAGE_SIZE,
        "optimizer": {"name": "Adam", "lr": LEARNING_RATE},
        "scheduler": {"name": "ReduceLROnPlateau", "mode": "max",
                      "factor": LR_FACTOR, "patience": LR_PATIENCE},
        "early_stopping_patience": PATIENCE,
        "max_epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "dropout": DROPOUT_RATE,
        "loss": "CrossEntropyLoss",
        "seed": seed,
    }
    with open(path, "w") as f:
        json.dump(cfg, f, indent=2)
    return cfg


def train_one_seed(seed, epochs, device):
    seed_dir = os.path.join(OUT_ROOT, f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)
    dump_config(seed, os.path.join(seed_dir, "config.json"))

    set_all_seeds(seed)
    train_l, val_l, test_l, _ = load_balanced_offline_v2(
        batch_size=BATCH_SIZE, seed=seed)

    set_all_seeds(seed)                       # re-pin before model init
    model = get_model_v2(fusion_type="concat").to(device)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    vqc_params = sum(p.numel() for n, p in model.named_parameters()
                     if "qlayer" in n and p.requires_grad)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()),
                     lr=LEARNING_RATE)
    scheduler = ReduceLROnPlateau(optimizer, mode="max",
                                  factor=LR_FACTOR, patience=LR_PATIENCE)

    history = {"train_loss": [], "val_loss": [], "train_acc": [],
               "val_acc": [], "lr": []}
    best_val, best_epoch, patience_ctr = 0.0, 0, 0
    ckpt = os.path.join(seed_dir, f"headline_seed{seed}_best.pth")

    print(f"\n{'='*64}\n  seed={seed}  trainable={n_trainable:,}  "
          f"vqc_params={vqc_params}  device={device}\n{'='*64}")

    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_l, criterion, optimizer, device, True)
        vl, va = run_epoch(model, val_l, criterion, optimizer, device, False)
        scheduler.step(va)
        lr_now = optimizer.param_groups[0]["lr"]
        for k, v in zip(history, (tl, vl, ta, va, lr_now)):
            history[k].append(v)
        print(f"  ep{epoch:02d}/{epochs}  tl={tl:.4f} ta={ta:.4f}  "
              f"vl={vl:.4f} va={va:.4f}  lr={lr_now:.1e}  "
              f"[{time.time()-t0:.1f}s]")
        if va > best_val:
            best_val, best_epoch, patience_ctr = va, epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"  [early stop @ epoch {epoch}]")
                break
    train_secs = time.time() - t_start

    # Best-weight test evaluation
    model.load_state_dict(torch.load(ckpt, map_location=device))
    labels, preds = evaluate(model, test_l, device)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    pcm, cm = per_class_metrics(labels, preds)

    # Confusion matrix figure
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — headline seed {seed} (lesion-level)")
    plt.tight_layout()
    plt.savefig(os.path.join(seed_dir, f"confusion_matrix_seed{seed}.png"), dpi=150)
    plt.close(fig)

    metrics = {
        "seed": seed,
        "test_size": int(len(labels)),
        "test_accuracy": acc,
        "macro_f1": f1,
        "melanoma_recall": pcm["mel"]["recall"],
        "melanoma_recall_ci95": pcm["mel"]["recall_ci95"],
        "best_val_acc": best_val,
        "best_epoch": best_epoch,
        "epochs_ran": len(history["train_loss"]),
        "train_seconds": round(train_secs, 1),
        "trainable_params": n_trainable,
        "vqc_params": vqc_params,
        "per_class": pcm,
        "history": history,
    }
    with open(os.path.join(seed_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(seed_dir, f"report_seed{seed}.txt"), "w") as f:
        f.write(classification_report(labels, preds,
                labels=list(range(NUM_CLASSES)), target_names=CLASS_NAMES,
                zero_division=0))

    print(f"  seed={seed}  TEST acc={acc:.4f}  macroF1={f1:.4f}  "
          f"mel_recall={pcm['mel']['recall']:.4f}  ({train_secs/60:.1f} min)")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_metrics = []
    for s in args.seeds:
        all_metrics.append(train_one_seed(s, args.epochs, device))

    # Save a roll-up of whatever seeds ran in this invocation
    with open(os.path.join(OUT_ROOT, "_last_run_seeds.json"), "w") as f:
        json.dump([m["seed"] for m in all_metrics], f)
    print("\nDone. Seeds:", [m["seed"] for m in all_metrics])


if __name__ == "__main__":
    main()
