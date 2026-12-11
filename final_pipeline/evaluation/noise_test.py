"""
Phase 9: Noise Sensitivity Analysis.
Compare v1 (quantum-only) vs v2 (fusion) robustness under quantum noise.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import numpy as np
import pennylane as qml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, f1_score
from torchvision import models

from configs.base_config import (
    RESULTS_DIR, N_QUBITS, Q_DEPTH, NUM_CLASSES, DROPOUT_RATE, SAVED_MODELS_DIR, CLASS_NAMES,
)
from data.dataset import load_balanced_offline
from models.hybrid_model_v1 import HybridModelV1
from models.hybrid_model_v2_fusion import HybridModelV2Fusion

OUT_DIR = os.path.join(RESULTS_DIR, "phase9_noise")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_INDICES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices.json"
)

NOISE_LEVELS = [0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2]


# ── Noisy quantum circuit factories ───────────────────────────────────────

def make_noisy_circuit(noise_type, noise_prob, n_qubits=N_QUBITS, q_depth=Q_DEPTH):
    """Build a noisy qnode with the specified noise channel."""
    dev = qml.device("default.mixed", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        if noise_prob > 0:
            for w in range(n_qubits):
                if noise_type == "depolarizing":
                    qml.DepolarizingChannel(noise_prob, wires=w)
                elif noise_type == "bit_flip":
                    qml.BitFlip(noise_prob, wires=w)
                elif noise_type == "phase_flip":
                    qml.PhaseFlip(noise_prob, wires=w)
                elif noise_type == "amplitude_damping":
                    qml.AmplitudeDamping(noise_prob, wires=w)
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return qml.qnn.TorchLayer(circuit, {"weights": (q_depth, n_qubits, 3)})


# ── Noisy model wrappers ──────────────────────────────────────────────────

class NoisyV1(nn.Module):
    def __init__(self, clean_model: HybridModelV1, noise_type, noise_prob):
        super().__init__()
        self.backbone   = clean_model.backbone
        self.bridge     = clean_model.bridge
        self.classifier = clean_model.classifier
        self.noisy_qlayer = make_noisy_circuit(noise_type, noise_prob)
        # Copy quantum weights
        clean_weights = {k: v.clone() for k, v in clean_model.qlayer.state_dict().items()}
        self.noisy_qlayer.load_state_dict(clean_weights)

    def forward(self, x):
        feat = self.backbone(x)
        cls  = self.bridge(feat)
        q_in = torch.tanh(cls) * torch.pi
        q_out = self.noisy_qlayer(q_in)
        return self.classifier(q_out)


class NoisyV2(nn.Module):
    def __init__(self, clean_model: HybridModelV2Fusion, noise_type, noise_prob):
        super().__init__()
        self.backbone       = clean_model.backbone
        self.bridge         = clean_model.bridge
        self.fusion_weight  = clean_model.fusion_weight
        self.classifier     = clean_model.classifier
        self.noisy_qlayer   = make_noisy_circuit(noise_type, noise_prob)
        clean_weights = {k: v.clone() for k, v in clean_model.qlayer.state_dict().items()}
        self.noisy_qlayer.load_state_dict(clean_weights)

    def forward(self, x):
        feat      = self.backbone(x)
        classical = self.bridge(feat)
        q_in      = torch.tanh(classical) * torch.pi
        quantum   = self.noisy_qlayer(q_in)
        alpha     = torch.sigmoid(self.fusion_weight)
        fused     = alpha * classical + (1.0 - alpha) * quantum
        return self.classifier(fused)


def evaluate_noisy(noisy_model, test_loader, device):
    noisy_model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            preds = noisy_model(images).argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return acc, f1


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    _, _, test_loader, _ = load_balanced_offline(test_indices_path=TEST_INDICES_PATH)

    # Load clean models
    v1_clean = HybridModelV1()
    v1_path  = os.path.join(SAVED_MODELS_DIR, "F0_no_fusion_best.pth")
    if os.path.exists(v1_path):
        v1_clean.load_state_dict(torch.load(v1_path, map_location="cpu"))
    v1_clean = v1_clean.to(device).eval()

    v2_clean = HybridModelV2Fusion(fusion_type="weighted")
    v2_path  = os.path.join(SAVED_MODELS_DIR, "F1_weighted_fusion_best.pth")
    if os.path.exists(v2_path):
        v2_clean.load_state_dict(torch.load(v2_path, map_location="cpu"))
    v2_clean = v2_clean.to(device).eval()

    noise_types = ["depolarizing", "bit_flip", "phase_flip", "amplitude_damping"]

    results_v1 = {nt: [] for nt in noise_types}
    results_v2 = {nt: [] for nt in noise_types}

    for noise_type in noise_types:
        print(f"\n=== Noise type: {noise_type} ===")
        for p in NOISE_LEVELS:
            print(f"  p={p}")
            noisy_v1 = NoisyV1(v1_clean, noise_type, p).to(device)
            noisy_v2 = NoisyV2(v2_clean, noise_type, p).to(device)
            acc_v1, f1_v1 = evaluate_noisy(noisy_v1, test_loader, device)
            acc_v2, f1_v2 = evaluate_noisy(noisy_v2, test_loader, device)
            results_v1[noise_type].append({"p": p, "acc": acc_v1, "f1": f1_v1})
            results_v2[noise_type].append({"p": p, "acc": acc_v2, "f1": f1_v2})
            print(f"    v1: {acc_v1:.4f}   v2: {acc_v2:.4f}")

    # ── Plot: v1 vs v2 per noise type ────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, noise_type in zip(axes.flat, noise_types):
        v1_accs = [r["acc"] for r in results_v1[noise_type]]
        v2_accs = [r["acc"] for r in results_v2[noise_type]]
        ax.semilogx(NOISE_LEVELS, v1_accs, marker="o", label="v1 (no fusion)", color="tomato")
        ax.semilogx(NOISE_LEVELS, v2_accs, marker="s", label="v2 (fusion)",    color="steelblue")
        ax.set_title(noise_type.replace("_", " ").title())
        ax.set_xlabel("Noise probability p")
        ax.set_ylabel("Test Accuracy")
        ax.legend(); ax.set_ylim(0, 1)
    fig.suptitle("Noise Robustness: v1 vs v2", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "noise_v1_vs_v2.png"), dpi=150); plt.close()

    # ── Heatmap: accuracy drop ────────────────────────────────────────────
    clean_v1 = results_v1["depolarizing"][0]["acc"]
    clean_v2 = results_v2["depolarizing"][0]["acc"]

    for model_name, model_results, clean_acc in [
        ("v1", results_v1, clean_v1),
        ("v2", results_v2, clean_v2),
    ]:
        drop_matrix = []
        for nt in noise_types:
            row = [clean_acc - r["acc"] for r in model_results[nt]]
            drop_matrix.append(row)
        drop_arr = np.array(drop_matrix)

        fig, ax = plt.subplots(figsize=(10, 5))
        sns.heatmap(drop_arr, ax=ax, annot=True, fmt=".3f", cmap="Reds",
                    xticklabels=[str(p) for p in NOISE_LEVELS],
                    yticklabels=noise_types)
        ax.set_title(f"Accuracy Drop under Noise — {model_name}")
        ax.set_xlabel("Noise level p"); ax.set_ylabel("Noise type")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, f"noise_robustness_heatmap_{model_name}.png"), dpi=150)
        plt.close()

    # ── Summary ──────────────────────────────────────────────────────────
    thresholds = [0.85, 0.80, 0.75]
    with open(os.path.join(OUT_DIR, "noise_summary.md"), "w") as f:
        f.write("# Phase 9: Noise Robustness Summary\n\n")
        f.write("## Depolarizing Noise Tolerance\n")
        f.write("| Accuracy Threshold | v1 Max p | v2 Max p |\n")
        f.write("|-------------------|----------|----------|\n")
        for thresh in thresholds:
            v1_tol = max([r["p"] for r in results_v1["depolarizing"] if r["acc"] >= thresh], default=0)
            v2_tol = max([r["p"] for r in results_v2["depolarizing"] if r["acc"] >= thresh], default=0)
            f.write(f"| >{thresh:.0%} | p < {v1_tol} | p < {v2_tol} |\n")

    with open(os.path.join(OUT_DIR, "phase9_results.json"), "w") as f:
        json.dump({"v1": results_v1, "v2": results_v2}, f, indent=2)

    print(f"\nPhase 9 done. Results: {OUT_DIR}")


if __name__ == "__main__":
    run()
