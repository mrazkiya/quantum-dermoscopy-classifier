"""
Task 3 — parametrized 5-seed runner for the honest improvement sweep.

Every run uses the lesion-level load_balanced_offline_v2(). The test set
(517 originals) and the evaluation procedure are never changed; only the
architecture / training knobs vary. TTA (when enabled) is inference-only.

Example:
  python run_config.py --name A_unfreeze_l234 --backbone resnet50 \
        --unfreeze l234 --loss ce --scheduler plateau --seeds 13 21 42 87 100
  python run_config.py --name B_full_disc_lr --backbone resnet50 \
        --unfreeze all --discriminative-lr 1e-5 1e-4 --loss ce
"""
import os, sys, json, time, argparse, random
from collections import OrderedDict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from configs.base_config import (
    CLASS_NAMES, NUM_CLASSES, N_QUBITS, Q_DEPTH, IMAGE_SIZE,
    BATCH_SIZE, EPOCHS, LEARNING_RATE, PATIENCE, LR_FACTOR, LR_PATIENCE, DROPOUT_RATE,
)
from data.dataset import load_balanced_offline_v2
from models.hybrid_configurable import HybridConfigurable

OUT_ROOT = os.path.dirname(os.path.abspath(__file__))
SEEDS_DEFAULT = [13, 21, 42, 87, 100]


def set_all_seeds(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        p = logp.exp()
        ce = F.nll_loss(logp, target, weight=self.weight, reduction="none")
        pt = p.gather(1, target.unsqueeze(1)).squeeze(1)
        return ((1 - pt) ** self.gamma * ce).mean()


def build_criterion(loss_name, train_loader, device, gamma=2.0):
    weight = None
    if loss_name in ("weighted_ce", "focal_weighted"):
        labels = [lbl for _, lbl in train_loader.dataset.samples]
        counts = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
        inv = counts.sum() / (counts * NUM_CLASSES + 1e-9)   # inverse freq, mean~1
        weight = torch.tensor(inv, dtype=torch.float32, device=device)
    if loss_name == "ce":
        return nn.CrossEntropyLoss(), None
    if loss_name == "weighted_ce":
        return nn.CrossEntropyLoss(weight=weight), weight.cpu().tolist()
    if loss_name == "focal":
        return FocalLoss(gamma=gamma), None
    if loss_name == "focal_weighted":
        return FocalLoss(gamma=gamma, weight=weight), weight.cpu().tolist()
    raise ValueError(loss_name)


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train(train)
    tot_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            out = model(images)
            loss = criterion(out, labels)
            if train:
                loss.backward(); optimizer.step()
            tot_loss += loss.item() * images.size(0)
            correct += (out.argmax(1) == labels).sum().item()
            total += images.size(0)
    return tot_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device, tta=False):
    model.eval()
    preds, labels = [], []
    for images, y in loader:
        images = images.to(device)
        if tta:
            views = [images, torch.flip(images, dims=[-1]), torch.flip(images, dims=[-2])]
            prob = sum(F.softmax(model(v), dim=1) for v in views) / len(views)
        else:
            prob = F.softmax(model(images), dim=1)
        preds.extend(prob.argmax(1).cpu().numpy().tolist())
        labels.extend(y.numpy().tolist())
    return np.array(labels), np.array(preds)


def per_class_metrics(labels, preds):
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    out = OrderedDict()
    for i, cls in enumerate(CLASS_NAMES):
        tp = int(cm[i, i]); support = int(cm[i, :].sum()); pred_count = int(cm[:, i].sum())
        rp, rlo, rhi = wilson_ci(tp, support)
        pp, plo, phi = wilson_ci(tp, pred_count)
        out[cls] = {"support": support, "tp": tp, "fp": pred_count - tp, "fn": support - tp,
                    "recall": rp, "recall_ci95": [rlo, rhi],
                    "precision": pp, "precision_ci95": [plo, phi]}
    return out, cm


def train_one_seed(seed, args, device):
    out_root = args.out_root if args.out_root else OUT_ROOT
    cfg_dir = os.path.join(out_root, args.name)
    seed_dir = os.path.join(cfg_dir, f"seed_{seed}")
    os.makedirs(seed_dir, exist_ok=True)

    set_all_seeds(seed)
    if args.protocol == "old":
        # Pre-revision leaky loader: split drawn from the augmented pool
        # (dataset_augmented/, test_indices.json). Fixed leaky split shared
        # across seeds; per-seed randomness is re-pinned below for init/shuffle.
        from data.dataset import load_balanced_offline
        train_l, val_l, test_l, _ = load_balanced_offline(batch_size=BATCH_SIZE)
    else:
        train_l, val_l, test_l, _ = load_balanced_offline_v2(batch_size=BATCH_SIZE, seed=seed)

    set_all_seeds(seed)
    model = HybridConfigurable(backbone=args.backbone, unfreeze=args.unfreeze,
                               second_branch=args.second_branch).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    branch_params = model.second_branch_param_count()

    criterion, weight_used = build_criterion(args.loss, train_l, device, args.gamma)

    if args.discriminative_lr:
        bb_lr, head_lr = args.discriminative_lr
        optimizer = Adam(model.param_groups(bb_lr, head_lr))
    else:
        optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()),
                         lr=LEARNING_RATE)

    if args.scheduler == "plateau":
        scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=LR_FACTOR,
                                      patience=LR_PATIENCE)
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Config dump
    cfg = {
        "name": args.name, "backbone": args.backbone, "unfreeze": args.unfreeze,
        "second_branch": args.second_branch, "second_branch_params": branch_params,
        "fusion": "concat", "n_qubits": N_QUBITS, "q_depth": Q_DEPTH,
        "vqc_params": Q_DEPTH * N_QUBITS * 3, "loss": args.loss, "gamma": args.gamma,
        "class_weights": weight_used,
        "optimizer": "Adam",
        "lr": (None if args.discriminative_lr else LEARNING_RATE),
        "discriminative_lr": args.discriminative_lr,
        "scheduler": args.scheduler, "early_stopping_patience": args.patience,
        "max_epochs": args.epochs, "batch_size": BATCH_SIZE, "dropout": DROPOUT_RATE,
        "tta": args.tta, "protocol": args.protocol,
        "loader": ("load_balanced_offline (OLD/leaky augmented-pool)"
                   if args.protocol == "old"
                   else "load_balanced_offline_v2 (NEW/lesion-level)"),
        "trainable_params": n_trainable, "seed": seed,
    }
    with open(os.path.join(seed_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "lr": []}
    best_val, best_epoch, patience_ctr = 0.0, 0, 0
    ckpt = os.path.join(seed_dir, f"{args.name}_seed{seed}_best.pth")

    print(f"\n{'='*64}\n  {args.name}  seed={seed}  backbone={args.backbone} "
          f"unfreeze={args.unfreeze} loss={args.loss}\n  branch={args.second_branch} "
          f"(branch_params={branch_params})  trainable={n_trainable:,}  "
          f"sched={args.scheduler} patience={args.patience} tta={args.tta}\n{'='*64}")

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        te = time.time()
        tl, ta = run_epoch(model, train_l, criterion, optimizer, device, True)
        vl, va = run_epoch(model, val_l, criterion, optimizer, device, False)
        scheduler.step(va) if args.scheduler == "plateau" else scheduler.step()
        lr_now = optimizer.param_groups[-1]["lr"]
        for k, v in zip(history, (tl, vl, ta, va, lr_now)):
            history[k].append(v)
        print(f"  ep{epoch:02d}/{args.epochs}  tl={tl:.4f} ta={ta:.4f}  "
              f"vl={vl:.4f} va={va:.4f}  lr={lr_now:.1e}  [{time.time()-te:.1f}s]")
        if va > best_val:
            best_val, best_epoch, patience_ctr = va, epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            patience_ctr += 1
            if patience_ctr >= args.patience:
                print(f"  [early stop @ {epoch}]"); break
    train_secs = time.time() - t0

    model.load_state_dict(torch.load(ckpt, map_location=device))
    labels, preds = evaluate(model, test_l, device, tta=args.tta)
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    pcm, cm = per_class_metrics(labels, preds)

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"{args.name} seed {seed}")
    plt.tight_layout()
    plt.savefig(os.path.join(seed_dir, f"cm_seed{seed}.png"), dpi=130); plt.close(fig)

    metrics = {
        "name": args.name, "seed": seed, "test_size": int(len(labels)),
        "test_accuracy": acc, "macro_f1": f1,
        "melanoma_recall": pcm["mel"]["recall"],
        "melanoma_recall_ci95": pcm["mel"]["recall_ci95"],
        "akiec_recall": pcm["akiec"]["recall"], "df_recall": pcm["df"]["recall"],
        "vasc_recall": pcm["vasc"]["recall"],
        "best_val_acc": best_val, "best_epoch": best_epoch,
        "epochs_ran": len(history["train_loss"]), "train_seconds": round(train_secs, 1),
        "trainable_params": n_trainable, "per_class": pcm, "history": history,
    }
    with open(os.path.join(seed_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with open(os.path.join(seed_dir, f"report_seed{seed}.txt"), "w", encoding="utf-8") as f:
        f.write(classification_report(labels, preds, labels=list(range(NUM_CLASSES)),
                target_names=CLASS_NAMES, zero_division=0))
    print(f"  {args.name} seed={seed}  acc={acc:.4f} f1={f1:.4f} "
          f"mel={pcm['mel']['recall']:.3f} akiec={pcm['akiec']['recall']:.3f} "
          f"({train_secs/60:.1f}m)")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--backbone", default="resnet50",
                    choices=["resnet50", "efficientnet_b4", "vit_b16"])
    ap.add_argument("--unfreeze", default="l34", choices=["l34", "l234", "all"])
    ap.add_argument("--second-branch", default="vqc",
                    choices=["vqc", "mlp_matched", "mlp_classical"])
    ap.add_argument("--loss", default="ce",
                    choices=["ce", "weighted_ce", "focal", "focal_weighted"])
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--scheduler", default="plateau", choices=["plateau", "cosine"])
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--discriminative-lr", type=float, nargs=2, default=None,
                    metavar=("BACKBONE_LR", "HEAD_LR"))
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--out-root", default=None,
                    help="Output root dir (default: task3_improvement/)")
    ap.add_argument("--protocol", default="new", choices=["old", "new"],
                    help="old = leaky augmented-pool split; new = lesion-level v2")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for s in args.seeds:
        train_one_seed(s, args, device)
    print(f"\nDone: {args.name}  seeds={args.seeds}")


if __name__ == "__main__":
    main()
