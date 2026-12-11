"""
Config I — Test-Time Augmentation (inference only).

TTA changes nothing about training, so instead of retraining we re-evaluate
the Config D (ResNet50 + focal) checkpoints with flip-averaging:
predictions are averaged over {original, horizontal-flip, vertical-flip}.
No leakage: the test set (517 lesion-level originals) is unchanged; flips
are applied to the input tensor at inference only.

Writes I_tta/seed_<s>/metrics.json in the same schema as run_config.py so
aggregate_task3.py works unchanged.
"""
import os, sys, json
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from configs.base_config import CLASS_NAMES, NUM_CLASSES, BATCH_SIZE
from data.dataset import load_balanced_offline_v2
from models.hybrid_configurable import HybridConfigurable

OUT_ROOT = os.path.dirname(os.path.abspath(__file__))
D_DIR = os.path.join(OUT_ROOT, "D_focal_g2")
SEEDS = [13, 21, 42, 87, 100]


def set_all_seeds(seed):
    import random
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / den
    return (p, max(0.0, c - h), min(1.0, c + h))


@torch.no_grad()
def tta_eval(model, loader, device):
    model.eval()
    preds, labels = [], []
    for images, y in loader:
        images = images.to(device)
        views = [images, torch.flip(images, dims=[-1]), torch.flip(images, dims=[-2])]
        prob = sum(F.softmax(model(v), dim=1) for v in views) / len(views)
        preds.extend(prob.argmax(1).cpu().numpy().tolist())
        labels.extend(y.numpy().tolist())
    return np.array(labels), np.array(preds)


def per_class_metrics(labels, preds):
    cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
    out = OrderedDict()
    for i, cls in enumerate(CLASS_NAMES):
        tp = int(cm[i, i]); sup = int(cm[i, :].sum()); pc = int(cm[:, i].sum())
        rp, rlo, rhi = wilson_ci(tp, sup)
        pp, plo, phi = wilson_ci(tp, pc)
        out[cls] = {"support": sup, "tp": tp, "fp": pc - tp, "fn": sup - tp,
                    "recall": rp, "recall_ci95": [rlo, rhi],
                    "precision": pp, "precision_ci95": [plo, phi]}
    return out, cm


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in SEEDS:
        set_all_seeds(seed)
        _, _, test_l, _ = load_balanced_offline_v2(batch_size=BATCH_SIZE, seed=seed)
        model = HybridConfigurable(backbone="resnet50", unfreeze="l234").to(device)
        ckpt = os.path.join(D_DIR, f"seed_{seed}", f"D_focal_g2_seed{seed}_best.pth")
        model.load_state_dict(torch.load(ckpt, map_location=device))

        labels, preds = tta_eval(model, test_l, device)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds, average="macro", zero_division=0)
        pcm, cm = per_class_metrics(labels, preds)

        sd = os.path.join(OUT_ROOT, "I_tta", f"seed_{seed}")
        os.makedirs(sd, exist_ok=True)
        metrics = {
            "name": "I_tta", "seed": seed, "test_size": int(len(labels)),
            "test_accuracy": acc, "macro_f1": f1,
            "melanoma_recall": pcm["mel"]["recall"],
            "melanoma_recall_ci95": pcm["mel"]["recall_ci95"],
            "akiec_recall": pcm["akiec"]["recall"], "df_recall": pcm["df"]["recall"],
            "vasc_recall": pcm["vasc"]["recall"],
            "source_checkpoint": ckpt, "tta": True, "per_class": pcm,
        }
        with open(os.path.join(sd, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        with open(os.path.join(sd, "config.json"), "w", encoding="utf-8") as f:
            json.dump({"name": "I_tta", "backbone": "resnet50", "unfreeze": "l234",
                       "loss": "focal", "gamma": 2.0, "tta": True,
                       "note": "inference-only TTA on Config D checkpoint",
                       "seed": seed}, f, indent=2)
        print(f"  I_tta seed={seed}  acc={acc:.4f} f1={f1:.4f} "
              f"mel={pcm['mel']['recall']:.3f} akiec={pcm['akiec']['recall']:.3f}")
    print("Done: I_tta")


if __name__ == "__main__":
    main()
