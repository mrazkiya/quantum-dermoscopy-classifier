"""
Phase 3: Feature Fusion Study (HIGHEST PRIORITY — run first).

Experiments:
  F0 — No fusion (v1 baseline)
  F1 — Weighted fusion (QDBNN-style, learnable α)
  F2 — Concatenation fusion
  F3 — Gated fusion

Results saved to results/phase3_fusion/
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from configs.base_config import RESULTS_DIR, CLASS_NAMES
from data.dataset import load_balanced_offline
from models.hybrid_model_v2_fusion import get_model_v2
from training.trainer import train_and_evaluate

OUT_DIR = os.path.join(RESULTS_DIR, "phase3_fusion")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_INDICES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices.json"
)

EXPERIMENTS = [
    ("F0_no_fusion",       "none"),
    ("F1_weighted_fusion", "weighted"),
    ("F2_concat_fusion",   "concat"),
    ("F3_gated_fusion",    "gated"),
]


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, _ = load_balanced_offline(
        test_indices_path=TEST_INDICES_PATH
    )

    results = []
    alpha_histories = {}

    for exp_name, fusion_type in EXPERIMENTS:
        print(f"\n{'#'*60}")
        print(f"# Running: {exp_name} (fusion_type='{fusion_type}')")
        print(f"{'#'*60}")

        model = get_model_v2(fusion_type=fusion_type)
        summary, _ = train_and_evaluate(
            model, train_loader, val_loader, test_loader,
            experiment_name=exp_name,
            output_dir=OUT_DIR,
            device=device,
        )
        row = {
            "name":        exp_name,
            "fusion_type": fusion_type,
            "val_acc":     summary["best_val_acc"],
            "test_acc":    summary["test_acc"],
            "macro_f1":    summary["test_macro_f1"],
            "best_epoch":  summary["best_epoch"],
            "final_alpha": (summary["history"]["fusion_weight"][-1]
                            if "fusion_weight" in summary["history"] else None),
        }
        results.append(row)

        if "fusion_weight" in summary["history"]:
            alpha_histories[exp_name] = summary["history"]["fusion_weight"]

    # ── Comparison table ─────────────────────────────────────────────────
    print("\n\n=== Phase 3 Comparison ===")
    print(f"{'Name':<25} {'Val Acc':>8} {'Test Acc':>9} {'Macro F1':>9} {'Final a':>8} {'Best Ep':>7}")
    print("-" * 70)
    md_rows = []
    for r in results:
        alpha_str = f"{r['final_alpha']:.4f}" if r["final_alpha"] is not None else "N/A"
        print(f"{r['name']:<25} {r['val_acc']:>8.4f} {r['test_acc']:>9.4f} {r['macro_f1']:>9.4f} "
              f"{alpha_str:>8} {r['best_epoch']:>7}")
        md_rows.append(
            f"| {r['name']} | {r['fusion_type']} | {r['val_acc']:.4f} | "
            f"{r['test_acc']:.4f} | {r['macro_f1']:.4f} | {alpha_str} | {r['best_epoch']} |"
        )

    with open(os.path.join(OUT_DIR, "comparison_table.md"), "w") as f:
        f.write("# Phase 3: Feature Fusion Comparison\n\n")
        f.write("| Name | Fusion Type | Val Acc | Test Acc | Macro F1 | Final alpha | Best Epoch |\n")
        f.write("|------|------------|---------|----------|----------|---------|------------|\n")
        f.write("\n".join(md_rows) + "\n")

    # ── Save full results JSON ────────────────────────────────────────────
    with open(os.path.join(OUT_DIR, "phase3_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    # ── Fusion weight evolution plot ──────────────────────────────────────
    if alpha_histories:
        fig, ax = plt.subplots(figsize=(8, 4))
        for name, alphas in alpha_histories.items():
            ax.plot(range(1, len(alphas) + 1), alphas, label=name, marker="o", markersize=3)
        ax.axhline(0.5, color="gray", linestyle="--", label="alpha=0.5 (equal)")
        ax.set_ylim(0, 1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Fusion weight alpha (sigmoid)")
        ax.set_title("Fusion weight evolution over training")
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "fusion_weight_evolution.png"), dpi=150)
        plt.close()
        print(f"\nFusion weight plot saved.")

    # ── Accuracy bar chart ────────────────────────────────────────────────
    names = [r["name"].replace("_", "\n") for r in results]
    test_accs = [r["test_acc"] for r in results]
    val_accs  = [r["val_acc"]  for r in results]

    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(x - width/2, val_accs,  width, label="Val Acc",  color="steelblue")
    ax.bar(x + width/2, test_accs, width, label="Test Acc", color="tomato")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("Accuracy")
    ax.set_title("Phase 3: Fusion Variant Comparison")
    ax.set_ylim(0.5, 1.0)
    ax.legend()
    for i, (v, t) in enumerate(zip(val_accs, test_accs)):
        ax.text(i - width/2, v + 0.005, f"{v:.3f}", ha="center", fontsize=8)
        ax.text(i + width/2, t + 0.005, f"{t:.3f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "accuracy_comparison.png"), dpi=150)
    plt.close()

    print(f"\nAll Phase 3 results saved to: {OUT_DIR}")
    return results


if __name__ == "__main__":
    run()
