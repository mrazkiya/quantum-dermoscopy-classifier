"""
Task 5 — assemble the OLD vs NEW protocol comparison table.

NEW-protocol cells are reused from earlier tasks (same harness, same seeds):
  baseline NEW -> revision_results/task2_headline/seed_*
  I NEW        -> revision_results/task4_reviewer/partA/I_rerun_vqc/seed_*
  J NEW        -> revision_results/task4_reviewer/partA/J_mlp_matched/seed_*
OLD-protocol cells come from revision_results/task5_protocol/OLD/*.
"""
import os, sys, json, glob
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
RR = os.path.dirname(OUT_DIR)   # revision_results/

CELLS = {
    ("baseline", "OLD"): os.path.join(OUT_DIR, "OLD", "baseline_OLD"),
    ("baseline", "NEW"): os.path.join(RR, "task2_headline"),
    ("I",        "OLD"): os.path.join(OUT_DIR, "OLD", "I_OLD"),
    ("I",        "NEW"): os.path.join(RR, "task4_reviewer", "partA", "I_rerun_vqc"),
    ("J",        "OLD"): os.path.join(OUT_DIR, "OLD", "J_OLD"),
    ("J",        "NEW"): os.path.join(RR, "task4_reviewer", "partA", "J_mlp_matched"),
}


def load_cell(path):
    rows = {}
    for d in sorted(glob.glob(os.path.join(path, "seed_*"))):
        mp = os.path.join(d, "metrics.json")
        if os.path.exists(mp):
            with open(mp, encoding="utf-8") as f:
                m = json.load(f)
            rows[m["seed"]] = m
    return rows


def ms(v):
    a = np.array(v, float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def main():
    audit = json.load(open(os.path.join(OUT_DIR, "leakage_audit.json"), encoding="utf-8"))
    configs = ["baseline", "I", "J"]
    protocols = ["OLD", "NEW"]

    data = {}
    for cfg in configs:
        for proto in protocols:
            rows = load_cell(CELLS[(cfg, proto)])
            if not rows:
                data[(cfg, proto)] = None
                continue
            seeds = sorted(rows)
            accs = [rows[s]["test_accuracy"] for s in seeds]
            f1s = [rows[s]["macro_f1"] for s in seeds]
            mels = [rows[s]["melanoma_recall"] for s in seeds]
            am, asd = ms(accs); fm, fsd = ms(f1s); mm, msd = ms(mels)
            data[(cfg, proto)] = {
                "seeds": seeds, "accs": {s: rows[s]["test_accuracy"] for s in seeds},
                "test_size": rows[seeds[0]]["test_size"],
                "acc_mean": am, "acc_std": asd, "f1_mean": fm, "f1_std": fsd,
                "mel_mean": mm, "mel_std": msd}

    L = []
    L.append("# Task 5 — OLD vs NEW split-protocol comparison (numbers only)\n")
    L.append("Same 5 seeds (13/21/42/87/100), same model code, same epochs/"
             "optimizer. The ONLY difference per config is the split protocol.\n")
    L.append("- OLD = leaky augmented-pool split (`load_balanced_offline`, "
             "1050-image test).")
    L.append("- NEW = lesion-level split (`load_balanced_offline_v2`, "
             "517-image test).")
    L.append("NEW cells reused from Task 2 (baseline) and Task 4 Part A (I, J);"
             " same harness/seeds.\n")

    cfg_label = {
        "baseline": "Baseline (ResNet50 l3+4, VQC, CE)",
        "I": "Config I (l2+3+4, focal, TTA, VQC)",
        "J": "Config J (l2+3+4, focal, TTA, MLP-36)",
    }

    L.append("## Accuracy / Macro F1 / Melanoma recall\n")
    L.append("| Config | Protocol | Test n | Acc mean±std | Macro F1 | Mel recall |")
    L.append("|---|---|---:|---:|---:|---:|")
    for cfg in configs:
        for proto in protocols:
            d = data[(cfg, proto)]
            if d is None:
                L.append(f"| {cfg_label[cfg]} | {proto} | — | (pending) | | |")
            else:
                L.append(f"| {cfg_label[cfg]} | {proto} | {d['test_size']} | "
                         f"{d['acc_mean']*100:.2f} ± {d['acc_std']*100:.2f} | "
                         f"{d['f1_mean']:.4f} | {d['mel_mean']*100:.1f} |")
    L.append("")

    L.append("## Per-seed accuracy (all cells)\n")
    L.append("| Config | Protocol | s13 | s21 | s42 | s87 | s100 |")
    L.append("|---|---|---:|---:|---:|---:|---:|")
    for cfg in configs:
        for proto in protocols:
            d = data[(cfg, proto)]
            if d is None:
                L.append(f"| {cfg_label[cfg]} | {proto} | pending | | | | |")
            else:
                vals = " | ".join(f"{d['accs'].get(s, float('nan'))*100:.2f}"
                                  for s in (13, 21, 42, 87, 100))
                L.append(f"| {cfg_label[cfg]} | {proto} | {vals} |")
    L.append("")

    o = audit["OLD"]
    L.append("## Leakage audit (train↔test boundary)\n")
    L.append("| Protocol | Test images | image_ids crossing | lesion_ids crossing |")
    L.append("|---|---:|---:|---:|")
    L.append(f"| OLD (leaky) | {o['test_images']} | {o['image_ids_train_test']} | "
             f"{o['lesion_ids_train_test']} |")
    L.append("| NEW (lesion-level) | 517 | 0 | 0 |")
    L.append("\n(OLD any-split crossings: "
             f"{o['image_ids_any_cross']} image_ids, {o['lesion_ids_any_cross']} "
             "lesion_ids. NEW verified in Task 1b.)")

    md = "\n".join(L) + "\n"
    with open(os.path.join(OUT_DIR, "REPORT_task5.md"), "w", encoding="utf-8") as f:
        f.write(md)
    with open(os.path.join(OUT_DIR, "comparison.json"), "w", encoding="utf-8") as f:
        json.dump({"cells": {f"{c}|{p}": (None if data[(c, p)] is None else
                   {k: data[(c, p)][k] for k in ("acc_mean", "acc_std", "f1_mean",
                    "mel_mean", "test_size", "accs")})
                   for c in configs for p in protocols},
                   "leakage_audit": audit}, f, indent=2, default=str)
    try:
        print(md)
    except Exception:
        print("REPORT_task5.md written")


if __name__ == "__main__":
    main()
