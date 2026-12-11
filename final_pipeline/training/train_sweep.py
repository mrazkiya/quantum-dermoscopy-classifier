"""
Phase 6: Quantum Architecture Sweep.

Part A — Qubit count sweep:  [2, 4, 6, 8]  (depth=3, StronglyEntanglingLayers)
Part B — Circuit depth sweep: [1, 2, 3, 5, 7] (qubits=4)
Part C — Ansatz comparison:  StronglyEntanglingLayers | BasicEntanglerLayers |
                              RandomLayers | SimplifiedTwoDesign  (qubits=4, depth=3)

Results saved to results/phase6_sweep/
"""
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import pennylane as qml
from torchvision import models
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from configs.base_config import (
    RESULTS_DIR, NUM_CLASSES, DROPOUT_RATE, N_QUBITS, Q_DEPTH,
)
from data.dataset import load_balanced_offline
from training.trainer import train_and_evaluate

OUT_DIR = os.path.join(RESULTS_DIR, "phase6_sweep")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_INDICES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices.json"
)


# ── Sweep model factory ────────────────────────────────────────────────────

def make_sweep_model(n_qubits, q_depth, ansatz="strongly_entangling"):
    """Build v2 fusion model with custom qubit/depth/ansatz."""

    dev = qml.device("default.qubit", wires=n_qubits)

    if ansatz == "strongly_entangling":
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        ws = {"weights": (q_depth, n_qubits, 3)}

    elif ansatz == "basic_entangler":
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            qml.BasicEntanglerLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        ws = {"weights": (q_depth, n_qubits)}

    elif ansatz == "random_layers":
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            qml.RandomLayers(weights, wires=range(n_qubits), seed=42)
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        ws = {"weights": (q_depth, n_qubits)}

    elif ansatz == "simplified_two_design":
        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            qml.SimplifiedTwoDesign(
                initial_layer_weights=weights[0],
                weights=weights[1:],
                wires=range(n_qubits),
            )
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]
        ws = {"weights": (q_depth + 1, n_qubits)}

    else:
        raise ValueError(f"Unknown ansatz: {ansatz}")

    qlayer = qml.qnn.TorchLayer(circuit, ws)

    class SweepModel(nn.Module):
        def __init__(self):
            super().__init__()
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
            for name, p in resnet.named_parameters():
                if "layer1" in name or "layer2" in name:
                    p.requires_grad = False
            resnet.fc = nn.Identity()
            self.backbone = resnet
            self.bridge = nn.Sequential(
                nn.Linear(2048, 512), nn.ReLU(),
                nn.Dropout(DROPOUT_RATE),
                nn.Linear(512, n_qubits),
            )
            self.qlayer = qlayer
            self.classifier = nn.Linear(n_qubits * 2, NUM_CLASSES)

        def forward(self, x):
            features  = self.backbone(x)
            classical = self.bridge(features)
            q_input   = torch.tanh(classical) * torch.pi
            quantum   = self.qlayer(q_input)
            fused = torch.cat([classical, quantum], dim=1)
            return self.classifier(fused)

    return SweepModel()


# ── Part definitions ──────────────────────────────────────────────────────

QUBIT_SWEEP  = [2, 4, 6, 8]
DEPTH_SWEEP  = [1, 2, 3, 5, 7]
ANSATZ_SWEEP = [
    ("strongly_entangling",   "StronglyEntangling"),
    ("basic_entangler",       "BasicEntangler"),
    ("random_layers",         "RandomLayers"),
    ("simplified_two_design", "SimplifiedTwoDesign"),
]


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_l, val_l, test_l, _ = load_balanced_offline(
        test_indices_path=TEST_INDICES_PATH
    )

    all_results = {"qubit_sweep": [], "depth_sweep": [], "ansatz_sweep": []}

    # ── Part A: Qubit sweep ───────────────────────────────────────────────
    print("\n\n=== PART A: Qubit Sweep ===")
    for nq in QUBIT_SWEEP:
        exp_name = f"sweep_qubits_{nq}"
        print(f"\n# {exp_name}")
        t0 = time.time()
        model = make_sweep_model(n_qubits=nq, q_depth=Q_DEPTH, ansatz="strongly_entangling")
        summary, _ = train_and_evaluate(
            model, train_l, val_l, test_l,
            experiment_name=exp_name, output_dir=OUT_DIR, device=device,
        )
        elapsed = time.time() - t0
        all_results["qubit_sweep"].append({
            "n_qubits": nq, "test_acc": summary["test_acc"],
            "val_acc": summary["best_val_acc"],
            "macro_f1": summary["test_macro_f1"],
            "best_epoch": summary["best_epoch"],
            "time_s": elapsed,
        })

    # ── Part B: Depth sweep ───────────────────────────────────────────────
    print("\n\n=== PART B: Depth Sweep ===")
    for qd in DEPTH_SWEEP:
        exp_name = f"sweep_depth_{qd}"
        print(f"\n# {exp_name}")
        t0 = time.time()
        model = make_sweep_model(n_qubits=N_QUBITS, q_depth=qd, ansatz="strongly_entangling")
        summary, _ = train_and_evaluate(
            model, train_l, val_l, test_l,
            experiment_name=exp_name, output_dir=OUT_DIR, device=device,
        )
        elapsed = time.time() - t0
        q_params = qd * N_QUBITS * 3
        all_results["depth_sweep"].append({
            "depth": qd, "q_params": q_params,
            "test_acc": summary["test_acc"],
            "val_acc": summary["best_val_acc"],
            "macro_f1": summary["test_macro_f1"],
            "best_epoch": summary["best_epoch"],
            "time_s": elapsed,
        })

    # ── Part C: Ansatz sweep ──────────────────────────────────────────────
    print("\n\n=== PART C: Ansatz Sweep ===")
    for ansatz_key, ansatz_label in ANSATZ_SWEEP:
        exp_name = f"sweep_ansatz_{ansatz_key}"
        print(f"\n# {exp_name}")
        t0 = time.time()
        try:
            model = make_sweep_model(n_qubits=N_QUBITS, q_depth=Q_DEPTH, ansatz=ansatz_key)
            summary, _ = train_and_evaluate(
                model, train_l, val_l, test_l,
                experiment_name=exp_name, output_dir=OUT_DIR, device=device,
            )
            elapsed = time.time() - t0
            all_results["ansatz_sweep"].append({
                "ansatz": ansatz_label,
                "test_acc": summary["test_acc"],
                "val_acc": summary["best_val_acc"],
                "macro_f1": summary["test_macro_f1"],
                "best_epoch": summary["best_epoch"],
                "time_s": elapsed,
            })
        except Exception as e:
            print(f"  [SKIP {exp_name}]: {e}")

    # ── Plots ─────────────────────────────────────────────────────────────

    # Qubit sweep plot
    qs = all_results["qubit_sweep"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["n_qubits"] for r in qs], [r["test_acc"] for r in qs],
            marker="o", color="steelblue")
    ax.set_xlabel("Number of Qubits"); ax.set_ylabel("Test Accuracy")
    ax.set_title("Qubit Count Sweep (depth=3, StronglyEntangling)")
    ax.set_xticks([r["n_qubits"] for r in qs])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "qubit_sweep.png"), dpi=150); plt.close()

    # Depth sweep plot
    ds = all_results["depth_sweep"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["depth"] for r in ds], [r["test_acc"] for r in ds],
            marker="o", color="tomato")
    ax.set_xlabel("Circuit Depth"); ax.set_ylabel("Test Accuracy")
    ax.set_title("Circuit Depth Sweep (4 qubits, StronglyEntangling)")
    ax.set_xticks([r["depth"] for r in ds])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "depth_sweep.png"), dpi=150); plt.close()

    # Ansatz comparison bar chart
    ans = all_results["ansatz_sweep"]
    if ans:
        fig, ax = plt.subplots(figsize=(8, 4))
        names = [r["ansatz"] for r in ans]
        accs  = [r["test_acc"] for r in ans]
        bars = ax.bar(range(len(names)), accs, color="mediumseagreen")
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=15, fontsize=9)
        ax.set_ylabel("Test Accuracy")
        ax.set_title("Ansatz Comparison (4 qubits, depth=3)")
        ax.set_ylim(min(accs) - 0.02, max(accs) + 0.02)
        for bar, acc in zip(bars, accs):
            ax.text(bar.get_x() + bar.get_width()/2, acc + 0.001, f"{acc:.4f}",
                    ha="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "ansatz_comparison.png"), dpi=150); plt.close()

    # ── Summary markdown ──────────────────────────────────────────────────
    with open(os.path.join(OUT_DIR, "sweep_summary.md"), "w") as f:
        f.write("# Phase 6: Quantum Architecture Sweep\n\n")
        f.write("## Part A: Qubit Sweep\n| Qubits | Val Acc | Test Acc | Macro F1 |\n")
        f.write("|--------|---------|----------|----------|\n")
        for r in all_results["qubit_sweep"]:
            f.write(f"| {r['n_qubits']} | {r['val_acc']:.4f} | {r['test_acc']:.4f} | {r['macro_f1']:.4f} |\n")
        f.write("\n## Part B: Depth Sweep\n| Depth | Q Params | Val Acc | Test Acc | Macro F1 |\n")
        f.write("|-------|----------|---------|----------|----------|\n")
        for r in all_results["depth_sweep"]:
            f.write(f"| {r['depth']} | {r['q_params']} | {r['val_acc']:.4f} | {r['test_acc']:.4f} | {r['macro_f1']:.4f} |\n")
        f.write("\n## Part C: Ansatz Comparison\n| Ansatz | Val Acc | Test Acc | Macro F1 |\n")
        f.write("|--------|---------|----------|----------|\n")
        for r in all_results["ansatz_sweep"]:
            f.write(f"| {r['ansatz']} | {r['val_acc']:.4f} | {r['test_acc']:.4f} | {r['macro_f1']:.4f} |\n")

    with open(os.path.join(OUT_DIR, "phase6_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nAll Phase 6 results saved to: {OUT_DIR}")
    return all_results


if __name__ == "__main__":
    run()
