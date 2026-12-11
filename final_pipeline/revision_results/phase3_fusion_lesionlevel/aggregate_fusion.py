"""
Aggregate the clean Phase 3 fusion-strategy comparison.

Inputs
  weighted, gated, none : revision_results/phase3_fusion_lesionlevel/<v>/seed_*/metrics.json
  concat                : revision_results/task3_improvement/I_tta/seed_*/metrics.json
                          (Config I, reused as-is — not retrained)

Outputs
  results/phase3_fusion_lesionlevel.csv             (one row per variant x seed)
  revision_results/phase3_fusion_lesionlevel/aggregate.json
  revision_results/phase3_fusion_lesionlevel/summary.md
  stdout                                             (compact summary table)

Statistics
  - per-variant mean +/- std over 5 seeds (test_acc, macro_f1, mel_recall)
  - paired t-test AND Wilcoxon signed-rank: concat (Config I) vs each of
    weighted, gated, none, across the 5 paired seeds. n=5 means Wilcoxon's
    smallest achievable two-sided p is 2/2^5 = 0.0625 (the "n=5 floor").
  - best variant: per-class Wilson 95% CI on the pooled 517-image test set
    (pooled TP / support across the 5 seeds, same protocol as aggregate_task3).
"""
import os, sys, json, glob, csv
from collections import OrderedDict

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
TASK3_DIR = os.path.join(os.path.dirname(HERE), "task3_improvement")
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO_ROOT)
from configs.base_config import CLASS_NAMES

SEEDS = [13, 21, 42, 87, 100]
VARIANTS = ["concat", "weighted", "gated", "none"]


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def load_variant(variant):
    """Return ordered dict {seed: metrics_dict}."""
    if variant == "concat":
        root = os.path.join(TASK3_DIR, "I_tta")
    else:
        root = os.path.join(HERE, variant)
    rows = OrderedDict()
    for seed in SEEDS:
        mp = os.path.join(root, f"seed_{seed}", "metrics.json")
        if not os.path.exists(mp):
            continue
        with open(mp) as f:
            rows[seed] = json.load(f)
    return rows


def ms(vals):
    a = np.asarray(vals, float)
    return float(a.mean()), float(a.std(ddof=1)) if len(a) > 1 else 0.0


def per_variant_summary(rows):
    seeds = list(rows.keys())
    accs = [rows[s]["test_accuracy"] for s in seeds]
    f1s = [rows[s]["macro_f1"] for s in seeds]
    mels = [rows[s]["melanoma_recall"] for s in seeds]
    acc_m, acc_s = ms(accs)
    f1_m, f1_s = ms(f1s)
    mel_m, mel_s = ms(mels)
    return {
        "seeds": seeds, "accs": accs, "f1s": f1s, "mels": mels,
        "acc_mean": acc_m, "acc_std": acc_s,
        "f1_mean": f1_m, "f1_std": f1_s,
        "mel_mean": mel_m, "mel_std": mel_s,
    }


def paired_vs_concat(target_summary, concat_summary):
    """Paired t-test + Wilcoxon for target vs concat across shared seeds."""
    shared = [s for s in target_summary["seeds"] if s in concat_summary["seeds"]]
    if len(shared) < 2:
        return None
    idx_t = [target_summary["seeds"].index(s) for s in shared]
    idx_c = [concat_summary["seeds"].index(s) for s in shared]
    a = np.array([target_summary["accs"][i] for i in idx_t])
    b = np.array([concat_summary["accs"][i] for i in idx_c])
    diff = a - b                                 # target - concat
    t_p = stats.ttest_rel(a, b).pvalue if np.any(diff) else 1.0
    try:
        w_p = stats.wilcoxon(a, b).pvalue
    except ValueError:
        w_p = float("nan")
    md = float(diff.mean())
    sd = float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    half = 1.96 * sd / np.sqrt(len(diff))
    return {
        "n": len(shared),
        "shared_seeds": shared,
        "mean_diff": md,
        "ci95": [md - half, md + half],
        "ttest_p": float(t_p),
        "wilcoxon_p": float(w_p),
        "wilcoxon_n5_floor": 2.0 / (2 ** 5),       # 0.0625
    }


def per_class_pooled(rows):
    """Pooled TP and support across seeds for one variant; returns per-class
    pooled recall + Wilson 95% CI on the 517-image test set."""
    seeds = list(rows.keys())
    out = OrderedDict()
    for cls in CLASS_NAMES:
        tp = sum(rows[s]["per_class"][cls]["tp"] for s in seeds)
        sup = sum(rows[s]["per_class"][cls]["support"] for s in seeds)
        pred = sum(rows[s]["per_class"][cls]["tp"] + rows[s]["per_class"][cls]["fp"]
                   for s in seeds)
        rp, rlo, rhi = wilson_ci(tp, sup)
        pp, plo, phi = wilson_ci(tp, pred)
        out[cls] = {
            "per_seed_support": rows[seeds[0]]["per_class"][cls]["support"],
            "pooled_tp": tp, "pooled_support": sup, "pooled_pred": pred,
            "recall_pooled": rp, "recall_ci95": [rlo, rhi],
            "precision_pooled": pp, "precision_ci95": [plo, phi],
        }
    return out


def write_csv(all_rows, out_csv):
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["variant", "seed", "test_acc", "macro_f1", "mel_recall",
                    "best_epoch", "source"])
        for r in all_rows:
            w.writerow([r["variant"], r["seed"],
                        f"{r['test_acc']:.6f}",
                        f"{r['macro_f1']:.6f}",
                        f"{r['mel_recall']:.6f}",
                        r.get("best_epoch") if r.get("best_epoch") is not None else "",
                        r.get("source", "")])


def main():
    variants_present = []
    summaries = {}
    all_rows = []
    raw = {}
    for v in VARIANTS:
        rows = load_variant(v)
        if not rows:
            print(f"  [skip] {v}: no metrics found")
            continue
        raw[v] = rows
        summaries[v] = per_variant_summary(rows)
        variants_present.append(v)
        for s in summaries[v]["seeds"]:
            m = rows[s]
            all_rows.append({
                "variant": v, "seed": s,
                "test_acc": m["test_accuracy"],
                "macro_f1": m["macro_f1"],
                "mel_recall": m["melanoma_recall"],
                "best_epoch": m.get("best_epoch"),
                "source": "config_I_tta_reused" if v == "concat" else "phase3_fusion_lesionlevel",
            })

    csv_path = os.path.join(REPO_ROOT, "results", "phase3_fusion_lesionlevel.csv")
    write_csv(all_rows, csv_path)

    # Per-variant table
    print()
    print("=" * 86)
    print("  Phase 3 fusion-strategy comparison (lesion-level pipeline) — SUMMARY")
    print("=" * 86)
    print(f"  {'variant':<10}{'n':>3}  {'acc mean+-std (%)':>22}  "
          f"{'macro F1 mean+-std':>22}  {'mel rec mean+-std':>22}")
    for v in variants_present:
        S = summaries[v]
        print(f"  {v:<10}{len(S['seeds']):>3}  "
              f"{S['acc_mean']*100:>10.2f} ± {S['acc_std']*100:<8.2f}  "
              f"{S['f1_mean']:>10.4f} ± {S['f1_std']:<8.4f}  "
              f"{S['mel_mean']*100:>10.2f} ± {S['mel_std']*100:<8.2f}")

    # Paired tests vs concat
    print()
    print("  Significance vs concat (paired across the same 5 seeds):")
    print(f"  {'variant':<10}{'d acc (pp)':>12}  {'95% CI of d':>22}  "
          f"{'paired t-p':>12}  {'Wilcoxon p':>12}")
    paired = {}
    if "concat" in summaries:
        for v in variants_present:
            if v == "concat":
                continue
            pv = paired_vs_concat(summaries[v], summaries["concat"])
            paired[v] = pv
            if pv is None:
                continue
            print(f"  {v:<10}{pv['mean_diff']*100:>+10.2f}  "
                  f"[{pv['ci95'][0]*100:>+6.2f}, {pv['ci95'][1]*100:>+6.2f}]      "
                  f"{pv['ttest_p']:>10.4f}  {pv['wilcoxon_p']:>10.4f}")
        print(f"  (n=5 Wilcoxon floor = 0.0625 -- two-sided p cannot drop below this)")

    # Best variant + per-class Wilson CI on pooled 517-set
    best_v = max(variants_present, key=lambda v: summaries[v]["acc_mean"])
    print()
    print(f"  Best variant by mean test accuracy: {best_v}")
    pc = per_class_pooled(raw[best_v])
    print(f"  Per-class recall on pooled test predictions ({best_v}, 5 seeds):")
    print(f"  {'class':<8}{'per-seed support':>18}{'pooled TP/support':>20}"
          f"{'recall':>12}{'95% Wilson CI':>22}")
    for cls in CLASS_NAMES:
        d = pc[cls]
        print(f"  {cls:<8}{d['per_seed_support']:>18}"
              f"{str(d['pooled_tp'])+'/'+str(d['pooled_support']):>20}"
              f"{d['recall_pooled']*100:>10.2f}%  "
              f"[{d['recall_ci95'][0]*100:>5.2f}, {d['recall_ci95'][1]*100:>5.2f}]")
    print("=" * 86)

    out = {
        "variants": variants_present,
        "summaries": summaries,
        "paired_vs_concat": paired,
        "best_variant": best_v,
        "best_per_class": pc,
        "csv_path": csv_path,
    }
    with open(os.path.join(HERE, "aggregate.json"), "w") as f:
        json.dump(out, f, indent=2, default=str)

    # markdown summary
    L = ["# Phase 3 fusion-strategy comparison (lesion-level)\n",
         "All variants are trained on the lesion-level v2 split "
         "(4152 train / 522 val / 517 test, 0 image_id / lesion_id overlap), "
         "with focal loss gamma=2, plateau scheduler patience 5 / 30 epochs, "
         "lr 1e-4, ResNet50 unfreeze=l234, VQC 4 qubits / depth 3, and "
         "TTA flip-averaging applied at inference (= Config I pattern).",
         "Concat = Config I (5 seeds, reused as-is, NOT retrained).",
         "",
         "## Per-variant summary",
         "| Variant | n | Acc mean±std (%) | Macro F1 | Mel recall |",
         "|---|---:|---:|---:|---:|"]
    for v in variants_present:
        S = summaries[v]
        L.append(f"| {v} | {len(S['seeds'])} | "
                 f"{S['acc_mean']*100:.2f} ± {S['acc_std']*100:.2f} | "
                 f"{S['f1_mean']:.4f} ± {S['f1_std']:.4f} | "
                 f"{S['mel_mean']*100:.2f} ± {S['mel_std']*100:.2f} |")
    if paired:
        L.append("\n## Significance vs concat (paired, same 5 seeds)")
        L.append("| Variant | Δ acc (pp) | 95% CI of Δ | paired t-p | Wilcoxon p |")
        L.append("|---|---:|---:|---:|---:|")
        for v in variants_present:
            if v == "concat" or v not in paired or paired[v] is None:
                continue
            pv = paired[v]
            L.append(f"| {v} | {pv['mean_diff']*100:+.2f} | "
                     f"[{pv['ci95'][0]*100:+.2f}, {pv['ci95'][1]*100:+.2f}] | "
                     f"{pv['ttest_p']:.4f} | {pv['wilcoxon_p']:.4f} |")
        L.append("\nn=5 Wilcoxon two-sided floor = 0.0625 "
                 "(can't be less even if every seed moves the same way).")
    L.append(f"\n## Best variant: **{best_v}** — per-class Wilson 95% CI (pooled 517-set, 5 seeds)\n")
    L.append("| Class | Per-seed support | Pooled TP / support | Recall | 95% Wilson CI |")
    L.append("|---|---:|---:|---:|---:|")
    for cls in CLASS_NAMES:
        d = pc[cls]
        L.append(f"| {cls} | {d['per_seed_support']} | "
                 f"{d['pooled_tp']}/{d['pooled_support']} | "
                 f"{d['recall_pooled']*100:.2f}% | "
                 f"[{d['recall_ci95'][0]*100:.2f}, {d['recall_ci95'][1]*100:.2f}] |")
    with open(os.path.join(HERE, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")

    print(f"\n  wrote: {csv_path}")
    print(f"  wrote: {os.path.join(HERE, 'aggregate.json')}")
    print(f"  wrote: {os.path.join(HERE, 'summary.md')}")


if __name__ == "__main__":
    main()
