"""Compile Phase 1 results into JSON and plots."""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUT_DIR = "results/phase1_classical_baseline"
os.makedirs(OUT_DIR, exist_ok=True)

with open("results/phase3_fusion/phase3_results.json") as f:
    p3 = json.load(f)

results = []
for exp, is_quantum, is_fusion in [
    ("1a_classical_linear", False, False),
    ("1b_classical_mlp",    False, False),
    ("1c_classical_fusion", False, True),
]:
    p = os.path.join(OUT_DIR, f"{exp}_summary.json")
    with open(p) as f:
        s = json.load(f)
    results.append({"name": exp, "quantum": is_quantum, "fusion": is_fusion,
                    "val_acc": s["best_val_acc"], "test_acc": s["test_acc"],
                    "macro_f1": s["test_macro_f1"], "best_epoch": s["best_epoch"]})

label_map = {
    "none":     "1d_quantum_v1_no_fusion",
    "weighted": "1e_quantum_v2_weighted",
    "concat":   "1e_quantum_v2_concat_BEST",
    "gated":    "1e_quantum_v2_gated",
}
for r in p3:
    label = label_map.get(r["fusion_type"], r["name"])
    fusion_flag = (r["fusion_type"] != "none")
    results.append({"name": label, "quantum": True, "fusion": fusion_flag,
                    "val_acc": r["val_acc"], "test_acc": r["test_acc"],
                    "macro_f1": r["macro_f1"], "best_epoch": r["best_epoch"]})

with open(os.path.join(OUT_DIR, "phase1_results.json"), "w") as f:
    json.dump(results, f, indent=2)

base = next(r["test_acc"] for r in results if r["name"] == "1a_classical_linear")
with open(os.path.join(OUT_DIR, "comparison_table.md"), "w", encoding="utf-8") as f:
    f.write("# Phase 1: Classical vs Quantum Baselines\n\n")
    f.write("| Name | Quantum? | Fusion? | Val Acc | Test Acc | Macro F1 | Delta vs 1a |\n")
    f.write("|------|----------|---------|---------|----------|----------|--------------|\n")
    for r in results:
        d = (r["test_acc"] - base) * 100
        sign = "+" if d >= 0 else ""
        f.write(f"| {r['name']} | {r['quantum']} | {r['fusion']} | {r['val_acc']:.4f} | "
                f"{r['test_acc']:.4f} | {r['macro_f1']:.4f} | {sign}{d:.2f}pp |\n")

names = [r["name"].replace("_", "\n") for r in results]
test_accs = [r["test_acc"] for r in results]
colors = ["steelblue" if not r["quantum"] else ("tomato" if not r["fusion"] else "green")
          for r in results]
fig, ax = plt.subplots(figsize=(13, 5))
bars = ax.bar(range(len(names)), test_accs, color=colors)
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=7)
ax.set_ylabel("Test Accuracy"); ax.set_title("Phase 1: Classical vs Quantum Baselines")
ax.set_ylim(0.5, 1.0)
for bar, acc in zip(bars, test_accs):
    ax.text(bar.get_x()+bar.get_width()/2, acc+0.005, f"{acc:.3f}", ha="center", fontsize=8)
ax.legend(handles=[
    Patch(facecolor="steelblue", label="Classical (no quantum)"),
    Patch(facecolor="tomato",    label="Quantum, no fusion"),
    Patch(facecolor="green",     label="Quantum + fusion"),
])
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "accuracy_comparison.png"), dpi=150); plt.close()
print("Phase 1 files written.")
print()
print("=== PHASE 1 FINAL RESULTS ===")
for r in sorted(results, key=lambda x: x["test_acc"], reverse=True):
    print(f"  {r['name']:<40} test={r['test_acc']:.4f}  q={r['quantum']}  f={r['fusion']}")
