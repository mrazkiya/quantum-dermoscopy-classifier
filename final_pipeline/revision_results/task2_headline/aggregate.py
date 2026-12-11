"""
Task 2 aggregation — combine the per-seed metrics into the corrected
headline table with mean +/- std across seeds, pooled per-class Wilson CIs,
and a pre/post-correction comparison against the submitted 94.57% figure.
"""
import os, sys, json, glob
from collections import OrderedDict, defaultdict

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from configs.base_config import CLASS_NAMES

OUT_ROOT = os.path.dirname(os.path.abspath(__file__))
SUBMITTED_LEAKED_ACC = 0.9457   # pre-correction headline (image-pool leakage)


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def load_seed_metrics():
    rows = []
    for d in sorted(glob.glob(os.path.join(OUT_ROOT, "seed_*"))):
        mp = os.path.join(d, "metrics.json")
        if os.path.exists(mp):
            with open(mp) as f:
                rows.append(json.load(f))
    return rows


def ms(values):
    a = np.array(values, dtype=float)
    return a.mean(), a.std(ddof=1) if len(a) > 1 else 0.0


def main():
    seeds = load_seed_metrics()
    if not seeds:
        print("No per-seed metrics found. Run run_headline.py first.")
        sys.exit(1)
    seeds = sorted(seeds, key=lambda m: m["seed"])
    seed_ids = [m["seed"] for m in seeds]

    acc_m, acc_s = ms([m["test_accuracy"] for m in seeds])
    f1_m, f1_s = ms([m["macro_f1"] for m in seeds])
    mel_m, mel_s = ms([m["melanoma_recall"] for m in seeds])

    # Pooled per-class CIs: sum TP and support across seeds → tighter, honest CI
    pooled = OrderedDict()
    for cls in CLASS_NAMES:
        tp = sum(m["per_class"][cls]["tp"] for m in seeds)
        support = sum(m["per_class"][cls]["support"] for m in seeds)
        pred_count = sum(m["per_class"][cls]["tp"] + m["per_class"][cls]["fp"]
                         for m in seeds)
        rec_p, rec_lo, rec_hi = wilson_ci(tp, support)
        pre_p, pre_lo, pre_hi = wilson_ci(tp, pred_count)
        # also per-seed mean±std recall
        rec_vals = [m["per_class"][cls]["recall"] for m in seeds]
        rmean, rstd = ms(rec_vals)
        pooled[cls] = {
            "support_per_seed": seeds[0]["per_class"][cls]["support"],
            "recall_mean": rmean, "recall_std": rstd,
            "recall_pooled": rec_p, "recall_ci95": [rec_lo, rec_hi],
            "precision_pooled": pre_p, "precision_ci95": [pre_lo, pre_hi],
        }

    # Melanoma pooled recall CI
    mel_tp = sum(m["per_class"]["mel"]["tp"] for m in seeds)
    mel_sup = sum(m["per_class"]["mel"]["support"] for m in seeds)
    mel_pool_p, mel_pool_lo, mel_pool_hi = wilson_ci(mel_tp, mel_sup)

    summary = {
        "seeds": seed_ids,
        "n_seeds": len(seeds),
        "test_size": seeds[0]["test_size"],
        "accuracy_mean": acc_m, "accuracy_std": acc_s,
        "macro_f1_mean": f1_m, "macro_f1_std": f1_s,
        "melanoma_recall_mean": mel_m, "melanoma_recall_std": mel_s,
        "melanoma_recall_pooled": mel_pool_p,
        "melanoma_recall_pooled_ci95": [mel_pool_lo, mel_pool_hi],
        "submitted_leaked_accuracy": SUBMITTED_LEAKED_ACC,
        "per_class_pooled": pooled,
        "per_seed": [{"seed": m["seed"], "acc": m["test_accuracy"],
                      "macro_f1": m["macro_f1"],
                      "mel_recall": m["melanoma_recall"],
                      "epochs_ran": m["epochs_ran"],
                      "best_epoch": m["best_epoch"]} for m in seeds],
    }
    with open(os.path.join(OUT_ROOT, "aggregate.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # ── Markdown ──
    L = []
    L.append("# Task 2 — Corrected Headline (lesion-level, multi-seed)\n")
    L.append(f"Seeds: {seed_ids}  |  Test set: {seeds[0]['test_size']} images "
             f"(originals, lesion-level)\n")

    L.append("## Per-seed\n")
    L.append("| Seed | Test acc | Macro F1 | Mel recall | Epochs (best) |")
    L.append("|---|---:|---:|---:|---:|")
    for m in seeds:
        L.append(f"| {m['seed']} | {m['test_accuracy']*100:.2f}% | "
                 f"{m['macro_f1']:.4f} | {m['melanoma_recall']*100:.2f}% | "
                 f"{m['epochs_ran']} ({m['best_epoch']}) |")
    L.append("")

    L.append("## Headline (corrected) vs submitted\n")
    L.append("| Metric | Corrected (mean ± std, n=5) | Pre-correction (submitted) |")
    L.append("|---|---:|---:|")
    L.append(f"| Test accuracy | **{acc_m*100:.2f}% ± {acc_s*100:.2f}** | "
             f"94.57% *(leaked, image-pool split)* |")
    L.append(f"| Macro F1 | {f1_m:.4f} ± {f1_s:.4f} | 0.9465 *(leaked)* |")
    L.append(f"| Melanoma recall | {mel_m*100:.2f}% ± {mel_s*100:.2f} | — |")
    L.append("")
    L.append(f"Pooled melanoma recall across all seeds: "
             f"{mel_pool_p*100:.2f}% "
             f"(95% Wilson CI {mel_pool_lo*100:.1f}–{mel_pool_hi*100:.1f}).\n")

    L.append("## Per-class recall — pooled across seeds with Wilson 95% CI\n")
    L.append("| Class | Test n/seed | Recall (mean±std) | Recall pooled [95% CI] | Precision pooled [95% CI] |")
    L.append("|---|---:|---:|---:|---:|")
    for cls, d in pooled.items():
        flag = " ⚠" if d["support_per_seed"] < 40 else ""
        L.append(f"| {cls}{flag} | {d['support_per_seed']} | "
                 f"{d['recall_mean']*100:.1f}±{d['recall_std']*100:.1f} | "
                 f"{d['recall_pooled']*100:.1f} "
                 f"[{d['recall_ci95'][0]*100:.1f}–{d['recall_ci95'][1]*100:.1f}] | "
                 f"{d['precision_pooled']*100:.1f} "
                 f"[{d['precision_ci95'][0]*100:.1f}–{d['precision_ci95'][1]*100:.1f}] |")
    L.append("")
    L.append("⚠ = test support < 40/seed; cite CI, not point estimate.")

    md = "\n".join(L) + "\n"
    with open(os.path.join(OUT_ROOT, "headline_table.md"), "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print("Saved aggregate.json and headline_table.md")


if __name__ == "__main__":
    main()
