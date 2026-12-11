"""
Task 3 aggregation.

  python aggregate_task3.py <config_dir_name> [<config_dir_name> ...]
      Aggregate one or more config dirs; print per-config mean±std,
      pooled per-class Wilson CIs, and a paired t-test + Wilcoxon vs the
      Task 2 baseline (seeds aligned).

  python aggregate_task3.py --summary <name1> <name2> ...
      Build the master comparison table (summary.md) across configs:
      accuracy mean±std, Δ vs baseline, paired-t p-value, significance.

Baseline = revision_results/task2_headline/seed_*/metrics.json (76.2%).
"""
import os, sys, json, glob
from collections import OrderedDict

import numpy as np
from scipy import stats

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from configs.base_config import CLASS_NAMES

OUT_ROOT = os.path.dirname(os.path.abspath(__file__))
BASELINE_DIR = os.path.join(os.path.dirname(OUT_ROOT), "task2_headline")


def load_metrics(cfg_dir):
    rows = {}
    for d in sorted(glob.glob(os.path.join(cfg_dir, "seed_*"))):
        mp = os.path.join(d, "metrics.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                m = json.load(f)
            rows[m["seed"]] = m
    return rows


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)) / denom
    return (p, max(0.0, centre - half), min(1.0, centre + half))


def ms(vals):
    a = np.array(vals, float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def aggregate_one(name):
    rows = load_metrics(os.path.join(OUT_ROOT, name))
    if not rows:
        return None
    seeds = sorted(rows)
    accs = [rows[s]["test_accuracy"] for s in seeds]
    f1s = [rows[s]["macro_f1"] for s in seeds]
    mels = [rows[s]["melanoma_recall"] for s in seeds]

    pooled = OrderedDict()
    for cls in CLASS_NAMES:
        tp = sum(rows[s]["per_class"][cls]["tp"] for s in seeds)
        sup = sum(rows[s]["per_class"][cls]["support"] for s in seeds)
        predc = sum(rows[s]["per_class"][cls]["tp"] + rows[s]["per_class"][cls]["fp"] for s in seeds)
        rp, rlo, rhi = wilson_ci(tp, sup)
        pp, plo, phi = wilson_ci(tp, predc)
        rmean, rstd = ms([rows[s]["per_class"][cls]["recall"] for s in seeds])
        pooled[cls] = {"support_per_seed": rows[seeds[0]]["per_class"][cls]["support"],
                       "recall_mean": rmean, "recall_std": rstd,
                       "recall_pooled": rp, "recall_ci95": [rlo, rhi],
                       "precision_pooled": pp, "precision_ci95": [plo, phi]}

    acc_m, acc_s = ms(accs)
    f1_m, f1_s = ms(f1s)
    mel_m, mel_s = ms(mels)
    return {"name": name, "seeds": seeds, "accs": accs,
            "acc_mean": acc_m, "acc_std": acc_s,
            "f1_mean": f1_m, "f1_std": f1_s,
            "mel_mean": mel_m, "mel_std": mel_s,
            "akiec_mean": ms([rows[s]["akiec_recall"] for s in seeds])[0],
            "df_mean": ms([rows[s]["df_recall"] for s in seeds])[0],
            "vasc_mean": ms([rows[s]["vasc_recall"] for s in seeds])[0],
            "per_class": pooled}


def baseline_accs_by_seed():
    rows = {}
    for d in sorted(glob.glob(os.path.join(BASELINE_DIR, "seed_*"))):
        mp = os.path.join(d, "metrics.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                m = json.load(f)
            rows[m["seed"]] = m["test_accuracy"]
    return rows


def paired_vs_baseline(cfg):
    base = baseline_accs_by_seed()
    shared = [s for s in cfg["seeds"] if s in base]
    if len(shared) < 2:
        return None
    a = np.array([base[s] for s in shared])
    b = np.array([cfg["accs"][cfg["seeds"].index(s)] for s in shared])
    diff = b - a
    t_p = stats.ttest_rel(b, a).pvalue
    try:
        w_p = stats.wilcoxon(b, a).pvalue
    except ValueError:
        w_p = float("nan")
    md = diff.mean()
    sd = diff.std(ddof=1) if len(diff) > 1 else 0.0
    ci_half = 1.96 * sd / np.sqrt(len(diff))
    return {"n": len(shared), "mean_diff": md, "ci95": [md - ci_half, md + ci_half],
            "ttest_p": t_p, "wilcoxon_p": w_p}


def print_one(name):
    cfg = aggregate_one(name)
    if cfg is None:
        print(f"[{name}] no metrics yet"); return
    pv = paired_vs_baseline(cfg)
    print(f"\n=== {name} ===")
    print(f"  seeds {cfg['seeds']}")
    print(f"  acc  {cfg['acc_mean']*100:.2f} +/- {cfg['acc_std']*100:.2f}")
    print(f"  f1   {cfg['f1_mean']:.4f} +/- {cfg['f1_std']:.4f}")
    print(f"  mel  {cfg['mel_mean']*100:.2f} +/- {cfg['mel_std']*100:.2f}  | "
          f"akiec {cfg['akiec_mean']*100:.1f}  df {cfg['df_mean']*100:.1f}  "
          f"vasc {cfg['vasc_mean']*100:.1f}")
    if pv:
        print(f"  vs baseline: d={pv['mean_diff']*100:+.2f} pp  "
              f"[{pv['ci95'][0]*100:+.2f},{pv['ci95'][1]*100:+.2f}]  "
              f"t-p={pv['ttest_p']:.4f}  wilcoxon-p={pv['wilcoxon_p']:.4f}")
    with open(os.path.join(OUT_ROOT, name, "aggregate.json"), "w", encoding="utf-8") as f:
        json.dump({"config": cfg, "vs_baseline": pv}, f, indent=2)


def build_summary(names):
    base = baseline_accs_by_seed()
    base_m, base_s = ms(list(base.values()))
    L = ["# Task 3 — Honest Improvement Sweep: master summary\n",
         f"Baseline (Task 2, lesion-level): **{base_m*100:.2f}% ± {base_s*100:.2f}** "
         f"(seeds {sorted(base)})\n",
         "| Config | Acc mean±std | Δ vs base (pp) | 95% CI of Δ | paired t-p | Wilcoxon p | sig? | Macro F1 | mel rec | akiec rec |",
         "|---|---:|---:|---:|---:|---:|:--:|---:|---:|---:|",
         f"| **baseline (T2)** | {base_m*100:.2f} ± {base_s*100:.2f} | — | — | — | — | — | — | — | — |"]
    rows_data = []
    for name in names:
        cfg = aggregate_one(name)
        if cfg is None:
            L.append(f"| {name} | (pending) | | | | | | | | |"); continue
        pv = paired_vs_baseline(cfg)
        sig = ""
        if pv:
            sig = "yes" if pv["ttest_p"] < 0.05 else "no"
        dpp = f"{pv['mean_diff']*100:+.2f}" if pv else ""
        ci = f"[{pv['ci95'][0]*100:+.2f},{pv['ci95'][1]*100:+.2f}]" if pv else ""
        tp = f"{pv['ttest_p']:.4f}" if pv else ""
        wp = f"{pv['wilcoxon_p']:.4f}" if pv else ""
        L.append(f"| {name} | {cfg['acc_mean']*100:.2f} ± {cfg['acc_std']*100:.2f} | "
                 f"{dpp} | {ci} | {tp} | {wp} | {sig} | {cfg['f1_mean']:.4f} | "
                 f"{cfg['mel_mean']*100:.1f} | {cfg['akiec_mean']*100:.1f} |")
        rows_data.append((name, cfg, pv))
    md = "\n".join(L) + "\n"
    with open(os.path.join(OUT_ROOT, "summary.md"), "w", encoding="utf-8") as f:
        f.write(md)
    # also try printing (ascii-safe)
    try:
        print(md)
    except Exception:
        print("summary.md written")
    return rows_data


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--summary":
        build_summary(args[1:])
    else:
        for n in args:
            print_one(n)
