"""
Task 4 Part B — VQC parameter-shift gradient variance: offline vs online aug.

Trains the Config I hybrid (ResNet50 layer2+3+4, concat fusion, 4q/depth-3
VQC, focal loss) under two conditions that differ ONLY in augmentation mode:

  offline : training pool = dataset_augmented2/ (pre-generated augmented
            copies of the training-split images), no per-step randomness.
  online  : training pool = the SAME training-split originals
            (splits_v2/train_originals.json) read from dataset_raw/, with
            the SAME augmentation pipeline applied fresh every step
            (RandomHFlip, RandomVFlip, RandomRotation(45),
             ColorJitter(0.1,0.1,0.1)) — i.e. stochastic inputs.

Val/test are the lesion-level originals (unchanged, no leakage). At every
optimizer step we record the 36 VQC parameter gradients and log their L2
norm and the variance across the 36 components. 3 seeds per condition.

Output: gradvar_steps.csv (per-step), gradvar_summary.json,
gradvar.png (grad variance vs step, offline vs online, seed spread).
"""
import os, sys, json, random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
import torchvision.transforms as T
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from configs.base_config import (
    CLASS_NAMES, DATA_DIR_RAW, BATCH_SIZE, IMAGE_SIZE,
    NORMALIZE_MEAN, NORMALIZE_STD,
)
from data.dataset import (
    load_balanced_offline_v2, SkinLesionDataset, _seed_worker, set_seed,
)
from models.hybrid_configurable import HybridConfigurable

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SEEDS = [13, 21, 42]
MAX_STEPS = 400          # optimizer steps to log per run
LOG_EVERY = 1

# Online transform = the SAME pipeline used to build dataset_augmented2/
online_train_tf = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.RandomHorizontalFlip(0.5),
    T.RandomVerticalFlip(0.5),
    T.RandomRotation(45),
    T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
    T.ToTensor(),
    T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__(); self.gamma = gamma
    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        ce = F.nll_loss(logp, target, reduction="none")
        pt = logp.exp().gather(1, target.unsqueeze(1)).squeeze(1)
        return ((1 - pt) ** self.gamma * ce).mean()


def set_all(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_online_train_loader(seed):
    """Training-split originals from the lesion-level manifest, online aug."""
    splits_dir = os.path.join(REPO_ROOT, "splits_v2")
    with open(os.path.join(splits_dir, "train_originals.json"), encoding="utf-8") as f:
        manifest = json.load(f)
    raw_index = {}
    for sub in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
        d = os.path.join(DATA_DIR_RAW, sub)
        for fn in os.listdir(d):
            if fn.lower().endswith(".jpg"):
                raw_index[os.path.splitext(fn)[0]] = os.path.join(d, fn)
    samples = []
    for ci, cls in enumerate(CLASS_NAMES):
        for img_id in manifest[cls]:
            samples.append((raw_index[img_id], ci))
    ds = SkinLesionDataset(samples, transform=online_train_tf)
    g = torch.Generator(); g.manual_seed(seed)
    return torch.utils.data.DataLoader(
        ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4,
        pin_memory=True, generator=g, worker_init_fn=_seed_worker)


def vqc_grad_vector(model):
    """Flattened gradient of the 36 VQC parameters."""
    gs = [p.grad.detach().flatten() for p in model.qlayer.parameters()
          if p.grad is not None]
    return torch.cat(gs).cpu().numpy() if gs else np.zeros(36)


def run_condition(mode, seed, device):
    set_all(seed)
    if mode == "offline":
        train_l, _, _, _ = load_balanced_offline_v2(batch_size=BATCH_SIZE, seed=seed)
    else:
        set_seed(seed)
        train_l = build_online_train_loader(seed)

    set_all(seed)
    model = HybridConfigurable(backbone="resnet50", unfreeze="l234",
                               second_branch="vqc").to(device)
    criterion = FocalLoss(2.0)
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-4)

    rows = []
    step = 0
    model.train()
    while step < MAX_STEPS:
        for images, labels in train_l:
            if step >= MAX_STEPS:
                break
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            gvec = vqc_grad_vector(model)
            optimizer.step()
            if step % LOG_EVERY == 0:
                rows.append({"mode": mode, "seed": seed, "step": step,
                             "loss": float(loss.item()),
                             "grad_norm": float(np.linalg.norm(gvec)),
                             "grad_var": float(np.var(gvec))})
            step += 1
    print(f"  {mode:7s} seed={seed}: {len(rows)} steps logged, "
          f"final grad_norm={rows[-1]['grad_norm']:.3e}")
    return rows


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_rows = []
    for mode in ("offline", "online"):
        for s in SEEDS:
            all_rows.extend(run_condition(mode, s, device))

    # CSV
    csv_path = os.path.join(OUT_DIR, "gradvar_steps.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("mode,seed,step,loss,grad_norm,grad_var\n")
        for r in all_rows:
            f.write(f"{r['mode']},{r['seed']},{r['step']},{r['loss']:.6f},"
                    f"{r['grad_norm']:.6e},{r['grad_var']:.6e}\n")

    # Aggregate per mode: mean across seeds at each step + across-seed variance
    def agg(mode, key):
        steps = sorted(set(r["step"] for r in all_rows if r["mode"] == mode))
        means, lo, hi = [], [], []
        for st in steps:
            vals = [r[key] for r in all_rows if r["mode"] == mode and r["step"] == st]
            a = np.array(vals)
            means.append(a.mean()); lo.append(a.min()); hi.append(a.max())
        return steps, np.array(means), np.array(lo), np.array(hi)

    summary = {}
    for mode in ("offline", "online"):
        gn = [r["grad_norm"] for r in all_rows if r["mode"] == mode]
        gv = [r["grad_var"] for r in all_rows if r["mode"] == mode]
        # across-seed variance of grad_norm at matched steps
        steps, mn, _, _ = agg(mode, "grad_norm")
        cross_seed_var = []
        for st in steps:
            vals = [r["grad_norm"] for r in all_rows
                    if r["mode"] == mode and r["step"] == st]
            cross_seed_var.append(np.var(vals))
        summary[mode] = {
            "grad_norm_mean": float(np.mean(gn)), "grad_norm_std": float(np.std(gn)),
            "grad_var_mean": float(np.mean(gv)),
            "mean_cross_seed_var_of_norm": float(np.mean(cross_seed_var)),
        }
    with open(os.path.join(OUT_DIR, "gradvar_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for mode, color in (("offline", "tab:blue"), ("online", "tab:red")):
        steps, mn, lo, hi = agg(mode, "grad_norm")
        axes[0].plot(steps, mn, color=color, label=mode)
        axes[0].fill_between(steps, lo, hi, color=color, alpha=0.2)
        steps, mn, lo, hi = agg(mode, "grad_var")
        axes[1].plot(steps, mn, color=color, label=mode)
        axes[1].fill_between(steps, lo, hi, color=color, alpha=0.2)
    axes[0].set_title("VQC gradient L2 norm vs step"); axes[0].set_xlabel("step")
    axes[0].set_ylabel("‖grad‖₂"); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].set_title("Variance across the 36 VQC grads vs step")
    axes[1].set_xlabel("step"); axes[1].set_ylabel("Var(grad)")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    fig.suptitle("Part B — VQC parameter-shift gradient stability: offline vs online aug "
                 "(band = seed min–max, 3 seeds)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "gradvar.png"), dpi=140); plt.close(fig)

    print("\nSummary:", json.dumps(summary, indent=2))
    print(f"Saved -> {csv_path}, gradvar.png, gradvar_summary.json")
    return summary


if __name__ == "__main__":
    run()
