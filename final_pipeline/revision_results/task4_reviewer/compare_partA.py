"""
Task 4 Part A — classical-control comparison.

Hybrid (VQC) vs J (parameter-matched 36-param MLP) vs K (292-param
classical MLP). All three trained through the identical Config I harness
(ResNet50 l2+3+4, focal, TTA, concat fusion) on the same 5 seeds.

Paired tests (seed-aligned): hybrid vs J, hybrid vs K — accuracy Δ with
95% CI, paired t-test, Wilcoxon. Also macro F1 and melanoma recall, plus
pooled per-class Wilson CIs.
"""
import os, sys, json, glob
from collections import OrderedDict
import numpy as np
from scipy import stats

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from configs.base_config import CLASS_NAMES, NUM_CLASSES

PARTA = os.path.dirname(os.path.abspath(__file__)) + "/partA"
CONFIGS = ["I_rerun_vqc", "J_mlp_matched", "K_mlp_classical"]


def load(cfg):
    rows = {}
    for d in sorted(glob.glob(os.path.join(PARTA, cfg, "seed_*"))):
        mp = os.path.join(d, "metrics.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                m = json.load(f)
            rows[m["seed"]] = m
    return rows


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"),) * 3
    p = k / n; den = 1 + z*z/n
    c = (p + z*z/(2*n))/den
    h = (z*((p*(1-p)/n + z*z/(4*n*n))**0.5))/den
    return p, max(0, c-h), min(1, c+h)


def ms(v):
    a = np.array(v, float); return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def pooled_pc(rows, seeds):
    out = OrderedDict()
    for cls in CLASS_NAMES:
        tp = sum(rows[s]["per_class"][cls]["tp"] for s in seeds)
        sup = sum(rows[s]["per_class"][cls]["support"] for s in seeds)
        pc = sum(rows[s]["per_class"][cls]["tp"] + rows[s]["per_class"][cls]["fp"] for s in seeds)
        rp, rlo, rhi = wilson(tp, sup); pp, plo, phi = wilson(tp, pc)
        out[cls] = {"support_per_seed": rows[seeds[0]]["per_class"][cls]["support"],
                    "recall_pooled": rp, "recall_ci95": [rlo, rhi],
                    "precision_pooled": pp, "precision_ci95": [plo, phi]}
    return out


def paired(a_by_seed, b_by_seed):
    shared = sorted(set(a_by_seed) & set(b_by_seed))
    a = np.array([a_by_seed[s] for s in shared])
    b = np.array([b_by_seed[s] for s in shared])
    diff = a - b
    md, sd = diff.mean(), (diff.std(ddof=1) if len(diff) > 1 else 0.0)
    ci = 1.96 * sd / np.sqrt(len(diff))
    tp = stats.ttest_rel(a, b).pvalue
    try:
        wp = stats.wilcoxon(a, b).pvalue
    except ValueError:
        wp = float("nan")
    return {"n": len(shared), "mean_diff": float(md),
            "ci95": [float(md-ci), float(md+ci)],
            "ttest_p": float(tp), "wilcoxon_p": float(wp)}


def main():
    data = {c: load(c) for c in CONFIGS}
    seeds = sorted(set.intersection(*[set(data[c]) for c in CONFIGS]))

    stat = {}
    for c in CONFIGS:
        accs = [data[c][s]["test_accuracy"] for s in seeds]
        f1s = [data[c][s]["macro_f1"] for s in seeds]
        mels = [data[c][s]["melanoma_recall"] for s in seeds]
        am, asd = ms(accs); fm, fsd = ms(f1s); mm, msd = ms(mels)
        branch_params = json.load(open(os.path.join(PARTA, c, f"seed_{seeds[0]}",
                                   "config.json"), encoding="utf-8"))["second_branch_params"]
        stat[c] = {"acc": accs, "acc_mean": am, "acc_std": asd,
                   "f1_mean": fm, "f1_std": fsd, "mel_mean": mm, "mel_std": msd,
                   "branch_params": branch_params,
                   "per_class": pooled_pc(data[c], seeds)}

    hyb = {s: data["I_rerun_vqc"][s]["test_accuracy"] for s in seeds}
    J = {s: data["J_mlp_matched"][s]["test_accuracy"] for s in seeds}
    K = {s: data["K_mlp_classical"][s]["test_accuracy"] for s in seeds}
    vs_J = paired(hyb, J)
    vs_K = paired(hyb, K)

    out = {"seeds": seeds, "configs": stat,
           "hybrid_vs_J": vs_J, "hybrid_vs_K": vs_K}
    with open(os.path.join(os.path.dirname(PARTA), "partA_comparison.json"),
              "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    # Print
    print(f"seeds: {seeds}\n")
    print(f"{'config':16s} {'branch_p':>8s} {'acc mean+/-std':>16s} {'macroF1':>9s} {'mel rec':>8s}")
    names = {"I_rerun_vqc": "Hybrid (VQC)", "J_mlp_matched": "J MLP-matched",
             "K_mlp_classical": "K MLP-classical"}
    for c in CONFIGS:
        s = stat[c]
        print(f"{names[c]:16s} {s['branch_params']:>8d} "
              f"{s['acc_mean']*100:>7.2f} +/- {s['acc_std']*100:4.2f}   "
              f"{s['f1_mean']:>7.4f}  {s['mel_mean']*100:>6.2f}")
    print()
    for label, pv in [("Hybrid vs J", vs_J), ("Hybrid vs K", vs_K)]:
        print(f"{label}: d={pv['mean_diff']*100:+.2f} pp "
              f"[{pv['ci95'][0]*100:+.2f},{pv['ci95'][1]*100:+.2f}]  "
              f"t-p={pv['ttest_p']:.4f}  wilcoxon-p={pv['wilcoxon_p']:.4f}")


if __name__ == "__main__":
    main()
