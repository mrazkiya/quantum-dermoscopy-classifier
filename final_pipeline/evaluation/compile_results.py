"""
Phase 10: Compile all results into publication-ready figures and tables.
Run after all phases are complete.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from configs.base_config import RESULTS_DIR, CLASS_NAMES

PAPER_FIG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper", "figures")
PAPER_TBL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "paper", "tables")
os.makedirs(PAPER_FIG_DIR, exist_ok=True)
os.makedirs(PAPER_TBL_DIR, exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})


def load_json(path, label=""):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    print(f"[Missing] {label}: {path}")
    return None


def run():
    print("=== Phase 10: Results Compilation ===\n")

    p3 = load_json(os.path.join(RESULTS_DIR, "phase3_fusion",            "phase3_results.json"),      "Phase 3")
    p1 = load_json(os.path.join(RESULTS_DIR, "phase1_classical_baseline", "phase1_results.json"),      "Phase 1")
    p2 = load_json(os.path.join(RESULTS_DIR, "phase2_ablation",           "phase2_results.json"),      "Phase 2")
    p4 = load_json(os.path.join(RESULTS_DIR, "phase4_clahe",              "phase4_results.json"),      "Phase 4")
    p5 = load_json(os.path.join(RESULTS_DIR, "phase5_augmentation",       "phase5_results.json"),      "Phase 5")
    p6 = load_json(os.path.join(RESULTS_DIR, "phase6_sweep",              "phase6_results.json"),      "Phase 6")

    # ── Fig 3: Fusion study ───────────────────────────────────────────────
    if p3:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        names     = [r["name"].replace("_", "\n") for r in p3]
        test_accs = [r["test_acc"] for r in p3]
        val_accs  = [r["val_acc"]  for r in p3]
        x = np.arange(len(names)); w = 0.35
        axes[0].bar(x-w/2, val_accs,  w, label="Val",  color="steelblue")
        axes[0].bar(x+w/2, test_accs, w, label="Test", color="tomato")
        axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=8)
        axes[0].set_ylabel("Accuracy"); axes[0].set_title("(a) Fusion Variant Comparison")
        axes[0].set_ylim(0.5, 1.0); axes[0].legend()
        for i, (v, t) in enumerate(zip(val_accs, test_accs)):
            axes[0].text(i-w/2, v+0.003, f"{v:.3f}", ha="center", fontsize=7)
            axes[0].text(i+w/2, t+0.003, f"{t:.3f}", ha="center", fontsize=7)

        # Alpha evolution
        p3_hist = load_json(os.path.join(RESULTS_DIR, "phase3_fusion", "F1_weighted_fusion_summary.json"))
        if p3_hist and "fusion_weight" in p3_hist.get("history", {}):
            alphas = p3_hist["history"]["fusion_weight"]
            axes[1].plot(range(1, len(alphas)+1), alphas, marker="o", markersize=3)
            axes[1].axhline(0.5, color="gray", linestyle="--", label="Equal (0.5)")
            axes[1].set_ylim(0, 1); axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("alpha (sigmoid)"); axes[1].legend()
            axes[1].set_title("(b) Fusion Weight alpha over Training")
        else:
            axes[1].text(0.5, 0.5, "alpha history\nnot available",
                         ha="center", va="center", transform=axes[1].transAxes)

        plt.tight_layout()
        plt.savefig(os.path.join(PAPER_FIG_DIR, "fig3_fusion_study.png"), dpi=300, bbox_inches="tight")
        plt.close()
        print("Saved fig3_fusion_study.png")

    # ── Fig 4: Classical vs quantum baselines ────────────────────────────
    if p1:
        results_with_val = [r for r in p1 if "val_acc" in r and r.get("val_acc", 0) > 0]
        if results_with_val:
            names = [r["name"].replace("_", "\n") for r in results_with_val]
            test_accs = [r["test_acc"] for r in results_with_val]
            colors = ["steelblue" if not r.get("quantum", False) else
                      ("tomato" if not r.get("fusion", False) else "green")
                      for r in results_with_val]
            fig, ax = plt.subplots(figsize=(12, 5))
            bars = ax.bar(range(len(names)), test_accs, color=colors)
            ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8)
            ax.set_ylabel("Test Accuracy")
            ax.set_title("Classical vs Quantum Baselines")
            ax.set_ylim(0.5, 1.0)
            for bar, acc in zip(bars, test_accs):
                ax.text(bar.get_x() + bar.get_width()/2, acc+0.005, f"{acc:.3f}",
                        ha="center", fontsize=8)
            from matplotlib.patches import Patch
            ax.legend(handles=[
                Patch(facecolor="steelblue", label="Classical"),
                Patch(facecolor="tomato",    label="Quantum, no fusion"),
                Patch(facecolor="green",     label="Quantum + fusion"),
            ])
            plt.tight_layout()
            plt.savefig(os.path.join(PAPER_FIG_DIR, "fig4_baselines.png"), dpi=300, bbox_inches="tight")
            plt.close()
            print("Saved fig4_baselines.png")

    # ── Fig 5: Ablation waterfall ─────────────────────────────────────────
    if p2:
        names     = [r["name"].replace("_", "\n") for r in p2]
        test_accs = [r["test_acc"] for r in p2]
        fig, ax = plt.subplots(figsize=(13, 5))
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(names)))
        bars = ax.bar(range(len(names)), test_accs, color=colors)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8)
        ax.set_ylabel("Test Accuracy")
        ax.set_title("Ablation Study — Component-wise Accuracy Gain")
        for i in range(1, len(test_accs)):
            d = test_accs[i] - test_accs[i-1]
            ax.annotate(f"{'+' if d>=0 else ''}{d*100:.1f}pp",
                        xy=(i, test_accs[i]),
                        xytext=(i-0.4, max(test_accs[i], test_accs[i-1]) + 0.02),
                        fontsize=7, color="green" if d>=0 else "red")
        for bar, acc in zip(bars, test_accs):
            ax.text(bar.get_x()+bar.get_width()/2, acc+0.005, f"{acc:.3f}",
                    ha="center", fontsize=7, rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(PAPER_FIG_DIR, "fig5_ablation.png"), dpi=300, bbox_inches="tight")
        plt.close()
        print("Saved fig5_ablation.png")

    # ── Fig 6: CLAHE + Augmentation ──────────────────────────────────────
    if p4 or p5:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        if p4:
            names = [r["name"].replace("_", "\n") for r in p4]
            accs  = [r["test_acc"] for r in p4]
            axes[0].bar(range(len(names)), accs, color=["steelblue"]+["tomato"]*(len(names)-1))
            axes[0].set_xticks(range(len(names))); axes[0].set_xticklabels(names, fontsize=8)
            axes[0].set_ylabel("Test Accuracy"); axes[0].set_title("(a) CLAHE Preprocessing")
            for i, acc in enumerate(accs):
                axes[0].text(i, acc+0.001, f"{acc:.4f}", ha="center", fontsize=8)
        if p5:
            names = [r["name"].replace("_", "\n") for r in p5]
            accs  = [r["test_acc"] for r in p5]
            axes[1].bar(range(len(names)), accs, color=["steelblue"]+["tomato"]*(len(names)-1))
            axes[1].set_xticks(range(len(names))); axes[1].set_xticklabels(names, fontsize=8)
            axes[1].set_ylabel("Test Accuracy"); axes[1].set_title("(b) Augmentation Strategy")
            for i, acc in enumerate(accs):
                axes[1].text(i, acc+0.001, f"{acc:.4f}", ha="center", fontsize=8)
        plt.tight_layout()
        plt.savefig(os.path.join(PAPER_FIG_DIR, "fig6_preprocessing_aug.png"), dpi=300, bbox_inches="tight")
        plt.close()
        print("Saved fig6_preprocessing_aug.png")

    # ── Fig 7: Architecture sweep ─────────────────────────────────────────
    if p6:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        qs = p6.get("qubit_sweep", [])
        if qs:
            axes[0].plot([r["n_qubits"] for r in qs], [r["test_acc"] for r in qs],
                         marker="o", color="steelblue")
            axes[0].set_xlabel("Number of Qubits"); axes[0].set_ylabel("Test Accuracy")
            axes[0].set_title("(a) Qubit Count Sweep")
            axes[0].set_xticks([r["n_qubits"] for r in qs])

        ds = p6.get("depth_sweep", [])
        if ds:
            axes[1].plot([r["depth"] for r in ds], [r["test_acc"] for r in ds],
                         marker="o", color="tomato")
            axes[1].set_xlabel("Circuit Depth"); axes[1].set_ylabel("Test Accuracy")
            axes[1].set_title("(b) Circuit Depth Sweep")
            axes[1].set_xticks([r["depth"] for r in ds])

        ans = p6.get("ansatz_sweep", [])
        if ans:
            names = [r["ansatz"] for r in ans]
            accs  = [r["test_acc"] for r in ans]
            axes[2].bar(range(len(names)), accs, color="mediumseagreen")
            axes[2].set_xticks(range(len(names))); axes[2].set_xticklabels(names, rotation=15, fontsize=8)
            axes[2].set_ylabel("Test Accuracy"); axes[2].set_title("(c) Ansatz Comparison")

        plt.tight_layout()
        plt.savefig(os.path.join(PAPER_FIG_DIR, "fig7_sweep.png"), dpi=300, bbox_inches="tight")
        plt.close()
        print("Saved fig7_sweep.png")

    # ── SOTA table (LaTeX) ────────────────────────────────────────────────
    sota = [
        ("Sofana Reka et al. 2024", "Quanvolutional NN", "HAM10000", "82.86"),
        ("QAttn-CNN (2025)", "Quantum Attention CNN", "HAM10000", "91.00"),
        ("QDBNN (2025)", "Dual-Branch Fusion QNN", "HAM10000", "93.60"),
    ]
    if p3:
        f0 = next((r for r in p3 if r["name"] == "F0_no_fusion"), None)
        f2 = next((r for r in p3 if r["name"] == "F2_concat_fusion"), None)
        if f0:
            sota.append(("Ours v1 (ResNet50+QNN)", "ResNet50 + 4q QNN, no fusion", "HAM10000",
                          f"{f0['test_acc']*100:.2f}"))
        if f2:
            sota.append(("Ours v2 (ResNet50+QNN+Concat)", "ResNet50 + 4q QNN + Concat Fusion", "HAM10000",
                          f"{f2['test_acc']*100:.2f}"))
    if p4:
        c0 = next((r for r in p4 if r["name"] == "C0_no_clahe"), None)
        if c0:
            sota.append(("Ours v2+preproc [THIS WORK]", "ResNet50 + 4q QNN + Concat + Offline Aug", "HAM10000",
                          f"{c0['test_acc']*100:.2f}"))

    with open(os.path.join(PAPER_TBL_DIR, "table10_sota.tex"), "w") as f:
        f.write("\\begin{table}[h]\n\\caption{Comparison with state-of-the-art on HAM10000}\n")
        f.write("\\begin{tabular}{llcc}\n\\hline\n")
        f.write("Paper & Method & Dataset & Accuracy (\\\%) \\\\\\\\\n\\hline\n")
        for row in sorted(sota, key=lambda r: float(r[3]), reverse=True):
            f.write(f"{row[0]} & {row[1]} & {row[2]} & {row[3]} \\\\\\\\\n")
        f.write("\\hline\n\\end{tabular}\n\\end{table}\n")
    print("Saved table10_sota.tex")

    print(f"\nAll compilation artefacts saved to:\n  Figures: {PAPER_FIG_DIR}\n  Tables:  {PAPER_TBL_DIR}")


if __name__ == "__main__":
    run()
