"""
Phase 1: Classical Baselines — proves quantum adds value.

Experiments:
  1a — ClassicalLinear  (no quantum, no fusion)
  1b — ClassicalMLP     (no quantum, deeper head)
  1c — ClassicalFusion  (no quantum, but weighted fusion)
  1d — Quantum v1       (quantum, no fusion) — loaded from Phase 3 F0 results
  1e — Quantum v2       (quantum + best fusion) — loaded from Phase 3 best results

Note: 1d and 1e re-use Phase 3 results; only 1a/1b/1c are trained here.

Results saved to results/phase1_classical_baseline/
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from configs.base_config import RESULTS_DIR
from data.dataset import load_balanced_offline
from models.classical_baseline import get_classical_linear, get_classical_mlp, get_classical_fusion
from training.trainer import train_and_evaluate

OUT_DIR = os.path.join(RESULTS_DIR, "phase1_classical_baseline")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_INDICES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices.json"
)

EXPERIMENTS = [
    ("1a_classical_linear",  get_classical_linear),
    ("1b_classical_mlp",     get_classical_mlp),
    ("1c_classical_fusion",  get_classical_fusion),
]


def load_phase3_results():
    """Read Phase 3 summaries to include v1 and v2 in comparison."""
    p3_dir = os.path.join(RESULTS_DIR, "phase3_fusion")
    p3_json = os.path.join(p3_dir, "phase3_results.json")
    if not os.path.exists(p3_json):
        return []
    with open(p3_json) as f:
        return json.load(f)


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, test_loader, _ = load_balanced_offline(
        test_indices_path=TEST_INDICES_PATH
    )

    results = []
    for exp_name, model_fn in EXPERIMENTS:
        print(f"\n{'#'*60}")
        print(f"# Running: {exp_name}")
        print(f"{'#'*60}")

        model = model_fn()
        summary, _ = train_and_evaluate(
            model, train_loader, val_loader, test_loader,
            experiment_name=exp_name,
            output_dir=OUT_DIR,
            device=device,
        )
        results.append({
            "name":       exp_name,
            "quantum":    False,
            "fusion":     "classical_fusion" in exp_name,
            "val_acc":    summary["best_val_acc"],
            "test_acc":   summary["test_acc"],
            "macro_f1":   summary["test_macro_f1"],
            "best_epoch": summary["best_epoch"],
        })

    # ── Add Phase 3 quantum results ───────────────────────────────────────
    p3 = load_phase3_results()
    for r in p3:
        label = ""
        is_quantum = True
        if r["fusion_type"] == "none":
            label = "1d_quantum_v1_no_fusion"
        elif r["fusion_type"] == "concat":
            label = "1e_quantum_v2_concat_fusion_BEST"
        else:
            label = f"1e_quantum_v2_{r['fusion_type']}_fusion"
        results.append({
            "name":       label,
            "quantum":    is_quantum,
            "fusion":     r["fusion_type"] != "none",
            "val_acc":    r["val_acc"],
            "test_acc":   r["test_acc"],
            "macro_f1":   r["macro_f1"],
            "best_epoch": r["best_epoch"],
        })

    # ── Table ─────────────────────────────────────────────────────────────
    print("\n\n=== Phase 1 Comparison ===")
    print(f"{'Name':<35} {'Quantum':>8} {'Fusion':>7} {'Val Acc':>8} {'Test Acc':>9} {'Macro F1':>9}")
    print("-" * 82)
    md_rows = []
    classical_linear_acc = None
    for r in results:
        if r["name"] == "1a_classical_linear":
            classical_linear_acc = r["test_acc"]
        delta = (f"+{(r['test_acc'] - classical_linear_acc)*100:.2f}pp"
                 if classical_linear_acc and r["name"] != "1a_classical_linear"
                 else "baseline")
        print(f"{r['name']:<35} {str(r['quantum']):>8} {str(r['fusion']):>7} "
              f"{r['val_acc']:>8.4f} {r['test_acc']:>9.4f} {r['macro_f1']:>9.4f}  ({delta})")
        md_rows.append(
            f"| {r['name']} | {r['quantum']} | {r['fusion']} | "
            f"{r['val_acc']:.4f} | {r['test_acc']:.4f} | {r['macro_f1']:.4f} | {delta} |"
        )

    with open(os.path.join(OUT_DIR, "comparison_table.md"), "w") as f:
        f.write("# Phase 1: Classical vs Quantum Baselines\n\n")
        f.write("| Name | Quantum? | Fusion? | Val Acc | Test Acc | Macro F1 | Δ vs Classical Linear |\n")
        f.write("|------|----------|---------|---------|----------|----------|-----------------------|\n")
        f.write("\n".join(md_rows) + "\n")

    # ── Bar chart ─────────────────────────────────────────────────────────
    names = [r["name"].replace("_", "\n") for r in results]
    test_accs = [r["test_acc"] for r in results]
    colors = ["steelblue" if not r["quantum"] else ("tomato" if not r["fusion"] else "green")
              for r in results]
    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(names)), test_accs, color=colors)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=8)
    ax.set_ylabel("Test Accuracy")
    ax.set_title("Phase 1: Classical vs Quantum Baseline Comparison")
    ax.set_ylim(0.5, 1.0)
    for i, (bar, acc) in enumerate(zip(bars, test_accs)):
        ax.text(bar.get_x() + bar.get_width()/2, acc + 0.003, f"{acc:.3f}",
                ha="center", fontsize=8)
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="steelblue", label="Classical (no quantum)"),
        Patch(facecolor="tomato", label="Quantum, no fusion"),
        Patch(facecolor="green", label="Quantum + fusion"),
    ]
    ax.legend(handles=legend_elements)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "accuracy_comparison.png"), dpi=150)
    plt.close()

    with open(os.path.join(OUT_DIR, "phase1_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nAll Phase 1 results saved to: {OUT_DIR}")
    return results


if __name__ == "__main__":
    run()
