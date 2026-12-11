"""
Regenerate final-model (Config I) per-class metrics + paper figures from the
EXISTING seeded checkpoints. NO retraining.

Config I = ResNet50 (layer2+3+4) + concat fusion + 4q/depth-3 VQC + focal γ=2,
re-evaluated with inference-only TTA (flip-averaged softmax over
{original, h-flip, v-flip}) — exactly as revision_results/task3_improvement/tta_eval.py.

Weights:  task3_improvement/D_focal_g2/seed_<s>/D_focal_g2_seed<s>_best.pth
Loader :  load_balanced_offline_v2 (lesion-level), test = 517 originals.
Seeds  :  13, 21, 42, 87, 100.

Outputs (this folder only; originals untouched):
  per_seed/seed_<s>_probs.npy, _labels.npy, _confusion.csv
  per_class_metrics_configI.csv / .json   (precision/recall/F1 + Wilson CI + OVR AUC)
  confusion_matrix_configI.png  + confusion_counts_configI.csv (summed over 5 seeds)
  roc_configI.png
  training_history_configI.png
  VERDICT.txt
"""
import os, sys, json
from collections import OrderedDict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from configs.base_config import CLASS_NAMES, NUM_CLASSES, BATCH_SIZE
from data.dataset import load_balanced_offline_v2
from models.hybrid_configurable import HybridConfigurable

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PER_SEED_DIR = os.path.join(OUT_DIR, "per_seed")
T3 = os.path.join(REPO_ROOT, "revision_results", "task3_improvement")
D_DIR = os.path.join(T3, "D_focal_g2")
SEEDS = [13, 21, 42, 87, 100]

# Sanity guards: leaked-split signatures that must NOT appear for Config I.
LEAKED_MEL_RECALL = 0.907
LEAKED_MACRO_F1 = 0.946
REPORT_BASELINE_RECALL = {  # Task-2 baseline per-class recall (%) for regime check
    "akiec": 52.4, "bcc": 87.3, "bkl": 78.1, "df": 84.4,
    "mel": 63.0, "nv": 83.3, "vasc": 91.4,
}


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
def tta_infer(model, loader, device):
    """Return (labels, probs) with TTA flip-averaged softmax — exactly the
    Config I inference. probs shape (N, 7), rows sum to 1."""
    model.eval()
    all_labels, all_probs = [], []
    for images, y in loader:
        images = images.to(device)
        views = [images, torch.flip(images, dims=[-1]), torch.flip(images, dims=[-2])]
        prob = sum(F.softmax(model(v), dim=1) for v in views) / len(views)
        all_probs.append(prob.cpu().numpy())
        all_labels.append(y.numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def step12_inference(device):
    """Steps 1-2: per-seed checkpoint -> TTA inference -> save probs/labels/cm."""
    os.makedirs(PER_SEED_DIR, exist_ok=True)
    per_seed = {}
    print("== Step 1-2: per-seed TTA inference from Config D checkpoints ==")
    for seed in SEEDS:
        set_all_seeds(seed)
        _, _, test_l, _ = load_balanced_offline_v2(batch_size=BATCH_SIZE, seed=seed)
        model = HybridConfigurable(backbone="resnet50", unfreeze="l234").to(device)
        ckpt = os.path.join(D_DIR, f"seed_{seed}", f"D_focal_g2_seed{seed}_best.pth")
        assert os.path.isfile(ckpt), f"missing checkpoint {ckpt}"
        model.load_state_dict(torch.load(ckpt, map_location=device))

        labels, probs = tta_infer(model, test_l, device)
        preds = probs.argmax(1)
        cm = confusion_matrix(labels, preds, labels=list(range(NUM_CLASSES)))
        acc = float((preds == labels).mean())

        np.save(os.path.join(PER_SEED_DIR, f"seed_{seed}_probs.npy"), probs)
        np.save(os.path.join(PER_SEED_DIR, f"seed_{seed}_labels.npy"), labels)
        np.savetxt(os.path.join(PER_SEED_DIR, f"seed_{seed}_confusion.csv"),
                   cm, fmt="%d", delimiter=",",
                   header=",".join(CLASS_NAMES), comments="")
        per_seed[seed] = {"labels": labels, "probs": probs, "cm": cm, "acc": acc,
                          "checkpoint": ckpt, "n": int(len(labels))}
        print(f"  seed {seed}: n={len(labels)} acc={acc:.4f} ckpt OK")
    return per_seed


def step345_pool(per_seed):
    """Steps 3-5 data: pool labels/probs (concatenate over seeds) and sum CMs."""
    labels = np.concatenate([per_seed[s]["labels"] for s in SEEDS])
    probs = np.concatenate([per_seed[s]["probs"] for s in SEEDS])
    cm_sum = np.sum([per_seed[s]["cm"] for s in SEEDS], axis=0)
    np.save(os.path.join(OUT_DIR, "pooled_labels.npy"), labels)
    np.save(os.path.join(OUT_DIR, "pooled_probs.npy"), probs)
    return labels, probs, cm_sum


def per_class_table(labels, probs, cm_sum):
    """Step 3: pooled per-class precision/recall/F1 + Wilson CIs + OVR AUC."""
    rows = OrderedDict()
    aucs = {}
    for i, cls in enumerate(CLASS_NAMES):
        tp = int(cm_sum[i, i]); support = int(cm_sum[i, :].sum())
        pred_count = int(cm_sum[:, i].sum())
        rp, rlo, rhi = wilson_ci(tp, support)
        pp, plo, phi = wilson_ci(tp, pred_count)
        f1 = (2 * pp * rp / (pp + rp)) if (pp + rp) > 0 else 0.0
        y_true = (labels == i).astype(int)
        auc = float(roc_auc_score(y_true, probs[:, i]))
        aucs[cls] = auc
        rows[cls] = {
            "support_pooled": support, "tp": tp, "fp": pred_count - tp, "fn": support - tp,
            "recall": rp, "recall_ci95": [rlo, rhi],
            "precision": pp, "precision_ci95": [plo, phi],
            "f1": f1, "auc_ovr": auc,
        }
    macro = {
        "precision": float(np.mean([rows[c]["precision"] for c in CLASS_NAMES])),
        "recall": float(np.mean([rows[c]["recall"] for c in CLASS_NAMES])),
        "f1": float(np.mean([rows[c]["f1"] for c in CLASS_NAMES])),
        "auc_ovr": float(np.mean([aucs[c] for c in CLASS_NAMES])),
    }
    # sklearn macro AUC as cross-check
    macro["auc_ovr_sklearn"] = float(
        roc_auc_score(labels, probs, multi_class="ovr", average="macro"))
    return rows, macro, aucs


def save_table(rows, macro, n_pooled):
    csv = os.path.join(OUT_DIR, "per_class_metrics_configI.csv")
    with open(csv, "w", encoding="utf-8") as f:
        f.write("class,support_pooled,tp,fp,fn,precision,precision_lo,precision_hi,"
                "recall,recall_lo,recall_hi,f1,auc_ovr\n")
        for cls, r in rows.items():
            f.write(f"{cls},{r['support_pooled']},{r['tp']},{r['fp']},{r['fn']},"
                    f"{r['precision']:.4f},{r['precision_ci95'][0]:.4f},{r['precision_ci95'][1]:.4f},"
                    f"{r['recall']:.4f},{r['recall_ci95'][0]:.4f},{r['recall_ci95'][1]:.4f},"
                    f"{r['f1']:.4f},{r['auc_ovr']:.4f}\n")
        f.write(f"MACRO,{n_pooled},,,,"
                f"{macro['precision']:.4f},,,{macro['recall']:.4f},,,"
                f"{macro['f1']:.4f},{macro['auc_ovr']:.4f}\n")
    with open(os.path.join(OUT_DIR, "per_class_metrics_configI.json"), "w",
              encoding="utf-8") as f:
        json.dump({"per_class": rows, "macro": macro, "n_pooled": n_pooled,
                   "note": "Config I (ResNet50 l234 + focal g2 + concat VQC + TTA), "
                           "lesion-level split, pooled over seeds 13/21/42/87/100 "
                           "(5x517=2585). Counts summed; AUC over concatenated probs."},
                  f, indent=2)
    return csv


def print_table(rows, macro, n_pooled):
    print("\n== Step 3: pooled per-class metrics (Config I, n={}=5x517) ==".format(n_pooled))
    hdr = (f"  {'class':<6} {'sup':>4} {'prec':>6} {'prec CI95':>15} "
           f"{'recall':>7} {'recall CI95':>15} {'F1':>6} {'AUC':>6}")
    print(hdr); print("  " + "-" * (len(hdr) - 2))
    for cls, r in rows.items():
        print(f"  {cls:<6} {r['support_pooled']:>4} "
              f"{r['precision']*100:>5.1f} "
              f"[{r['precision_ci95'][0]*100:>4.1f}-{r['precision_ci95'][1]*100:>4.1f}] "
              f"{r['recall']*100:>6.1f} "
              f"[{r['recall_ci95'][0]*100:>4.1f}-{r['recall_ci95'][1]*100:>4.1f}] "
              f"{r['f1']*100:>5.1f} {r['auc_ovr']:>6.3f}")
    print("  " + "-" * (len(hdr) - 2))
    print(f"  {'MACRO':<6} {'':>4} {macro['precision']*100:>5.1f} {'':>15} "
          f"{macro['recall']*100:>6.1f} {'':>15} {macro['f1']*100:>5.1f} "
          f"{macro['auc_ovr']:>6.3f}  (sklearn macro AUC {macro['auc_ovr_sklearn']:.3f})")


def fig_confusion(cm_sum):
    """Step 4: aggregate CM (summed over 5 seeds), row-normalized by true class."""
    np.savetxt(os.path.join(OUT_DIR, "confusion_counts_configI.csv"),
               cm_sum, fmt="%d", delimiter=",",
               header=",".join(CLASS_NAMES), comments="")
    row_sums = cm_sum.sum(axis=1, keepdims=True)
    cm_norm = cm_sum / np.clip(row_sums, 1, None)
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax,
                cbar_kws={"label": "row-normalized (recall)"})
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Config I — confusion matrix (summed over 5 seeds, row-normalized)\n"
                 "ResNet50 l2+3+4 + focal γ=2 + concat-VQC + TTA, lesion-level test (517×5)")
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "confusion_matrix_configI.png")
    plt.savefig(p, dpi=150); plt.close(fig)
    print(f"\n== Step 4: saved {os.path.basename(p)} (counts summed over 5 seeds, "
          f"row-normalized by true class) + confusion_counts_configI.csv ==")


def fig_roc(labels, probs, aucs, macro):
    """Step 5: one-vs-rest ROC for 7 classes from pooled probs."""
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    for i, cls in enumerate(CLASS_NAMES):
        y_true = (labels == i).astype(int)
        fpr, tpr, _ = roc_curve(y_true, probs[:, i])
        ax.plot(fpr, tpr, lw=1.8, label=f"{cls}  (AUC {aucs[cls]:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
    ax.set_title(f"Config I — one-vs-rest ROC (pooled 5 seeds)\nmacro AUC = "
                 f"{macro['auc_ovr']:.3f}")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "roc_configI.png")
    plt.savefig(p, dpi=150); plt.close(fig)
    print(f"== Step 5: saved {os.path.basename(p)}  macro AUC={macro['auc_ovr']:.3f} ==")


def fig_history():
    """Step 6: train/val loss + val acc vs epoch, mean line + seed min-max band.
    History is read from Config D metrics.json (Config I shares D's training)."""
    hist = {}
    for s in SEEDS:
        d = json.load(open(os.path.join(D_DIR, f"seed_{s}", "metrics.json")))
        hist[s] = d["history"]
    max_ep = max(len(hist[s]["val_acc"]) for s in SEEDS)

    def band(key):
        # at each epoch, aggregate over seeds that reached that epoch
        means, los, his, ns = [], [], [], []
        for e in range(max_ep):
            vals = [hist[s][key][e] for s in SEEDS if e < len(hist[s][key])]
            means.append(np.mean(vals)); los.append(np.min(vals))
            his.append(np.max(vals)); ns.append(len(vals))
        return np.array(means), np.array(los), np.array(his), np.array(ns)

    epochs = np.arange(1, max_ep + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    # losses
    for key, color, lbl in [("train_loss", "tab:blue", "train loss"),
                            ("val_loss", "tab:orange", "val loss")]:
        m, lo, hi, _ = band(key)
        axes[0].plot(epochs, m, color=color, label=lbl)
        axes[0].fill_between(epochs, lo, hi, color=color, alpha=0.18)
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss")
    axes[0].set_title("Loss (mean ± seed min–max)"); axes[0].legend(); axes[0].grid(alpha=0.3)
    # val acc
    m, lo, hi, ns = band("val_acc")
    axes[1].plot(epochs, m, color="tab:green", label="val accuracy")
    axes[1].fill_between(epochs, lo, hi, color="tab:green", alpha=0.18)
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("val accuracy")
    axes[1].set_title("Validation accuracy (mean ± seed min–max)")
    axes[1].legend(); axes[1].grid(alpha=0.3)
    # annotate where #seeds drops (early stopping)
    drop = np.argmax(ns < len(SEEDS)) if np.any(ns < len(SEEDS)) else None
    fig.suptitle("Config I training history (5 seeds; early-stopped at "
                 f"epochs {[len(hist[s]['val_acc']) for s in SEEDS]})  — band = seed min–max")
    plt.tight_layout()
    p = os.path.join(OUT_DIR, "training_history_configI.png")
    plt.savefig(p, dpi=150); plt.close(fig)
    print(f"== Step 6: history WAS logged (Config D metrics.json). Saved "
          f"{os.path.basename(p)}.  per-seed epochs="
          f"{[len(hist[s]['val_acc']) for s in SEEDS]} ==")
    return [len(hist[s]['val_acc']) for s in SEEDS]


def sanity_and_verdict(per_seed, rows, macro, labels):
    """Steps 7-8."""
    mel_recall = rows["mel"]["recall"]
    macro_f1 = macro["f1"]
    pooled_acc = float(np.mean([per_seed[s]["acc"] for s in SEEDS]))
    # overall pooled accuracy = total correct / total
    total_correct = sum(int(per_seed[s]["cm"].trace()) for s in SEEDS)
    total_n = sum(per_seed[s]["n"] for s in SEEDS)
    pooled_acc_overall = total_correct / total_n

    print("\n== Step 7: sanity check vs Task-2 baseline recall & leaked guard ==")
    print(f"  {'class':<6} {'Config I':>9} {'T2 baseline':>12}")
    for cls in CLASS_NAMES:
        print(f"  {cls:<6} {rows[cls]['recall']*100:>8.1f} "
              f"{REPORT_BASELINE_RECALL[cls]:>11.1f}")
    leaked = (abs(mel_recall - LEAKED_MEL_RECALL) < 0.03 or
              abs(macro_f1 - LEAKED_MACRO_F1) < 0.03)
    if leaked:
        msg = (f"FATAL: mel_recall={mel_recall:.3f} / macro_F1={macro_f1:.3f} match the "
               f"LEAKED signature (mel~{LEAKED_MEL_RECALL}, F1~{LEAKED_MACRO_F1}). "
               f"A leaked-split checkpoint was loaded. STOPPING.")
        print("\n" + msg)
        with open(os.path.join(OUT_DIR, "VERDICT.txt"), "w", encoding="utf-8") as f:
            f.write(msg + "\n")
        sys.exit(1)

    verdict = (
        "VERDICT: Config I lesion-level numbers CONFIRMED (not leaked).\n"
        f"  pooled per-seed mean acc = {pooled_acc*100:.2f}%  "
        f"(overall pooled acc {pooled_acc_overall*100:.2f}%)\n"
        f"  macro F1 (pooled) = {macro_f1:.4f}   macro recall = {macro['recall']:.4f}   "
        f"macro precision = {macro['precision']:.4f}\n"
        f"  melanoma recall (pooled) = {mel_recall*100:.2f}%  "
        f"[{rows['mel']['recall_ci95'][0]*100:.1f}-{rows['mel']['recall_ci95'][1]*100:.1f}]\n"
        f"  macro AUC-ROC (OVR) = {macro['auc_ovr']:.4f}\n"
        f"  cross-check vs manuscript: acc target ~78.4% (aggregate.json acc_mean "
        f"0.7841), macro F1 ~0.80.\n"
        "  Files: per_class_metrics_configI.{csv,json}, confusion_matrix_configI.png, "
        "confusion_counts_configI.csv, roc_configI.png, training_history_configI.png, "
        "pooled_probs.npy, pooled_labels.npy, per_seed/."
    )
    print("\n== Step 8 ==\n" + verdict)
    with open(os.path.join(OUT_DIR, "VERDICT.txt"), "w", encoding="utf-8") as f:
        f.write(verdict + "\n")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}")
    per_seed = step12_inference(device)
    labels, probs, cm_sum = step345_pool(per_seed)
    rows, macro, aucs = per_class_table(labels, probs, cm_sum)
    print_table(rows, macro, int(len(labels)))
    save_table(rows, macro, int(len(labels)))
    fig_confusion(cm_sum)
    fig_roc(labels, probs, aucs, macro)
    fig_history()
    sanity_and_verdict(per_seed, rows, macro, labels)


if __name__ == "__main__":
    main()
