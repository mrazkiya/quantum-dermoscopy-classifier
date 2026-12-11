"""
Phase 8: Quantum Circuit Analysis + Fusion Weight Analysis.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import pennylane as qml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

from configs.base_config import (
    RESULTS_DIR, CLASS_NAMES, SAVED_MODELS_DIR, N_QUBITS, Q_DEPTH,
)
from data.dataset import load_balanced_offline
from models.hybrid_model_v2_fusion import HybridModelV2Fusion
from data.transforms import val_transforms

OUT_DIR = os.path.join(RESULTS_DIR, "phase8_quantum_analysis")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_INDICES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices.json"
)


def load_model(path, fusion_type="concat"):
    model = HybridModelV2Fusion(fusion_type=fusion_type)
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location="cpu"))
        print(f"Loaded: {path}")
    else:
        print(f"[Warning] Not found: {path} — using random init")
    return model


def extract_quantum_weights(model):
    """Return the StronglyEntanglingLayers weights tensor."""
    for name, param in model.qlayer.named_parameters():
        if "weights" in name:
            return param.detach().cpu().numpy()
    return None


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, _ = load_balanced_offline(test_indices_path=TEST_INDICES_PATH)

    v2_path = os.path.join(SAVED_MODELS_DIR, "F2_concat_fusion_best.pth")
    model   = load_model(v2_path)
    model   = model.to(device).eval()

    # ── 1. Rotation angle distribution ───────────────────────────────────
    weights = extract_quantum_weights(model)
    if weights is not None:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        axes[0].hist(weights.flatten(), bins=30, color="steelblue", edgecolor="white")
        axes[0].set_title("Learned Rotation Angles Distribution")
        axes[0].set_xlabel("Angle (radians)"); axes[0].set_ylabel("Count")
        # Random init reference
        rand_weights = np.random.uniform(-np.pi, np.pi, weights.flatten().shape)
        axes[0].hist(rand_weights, bins=30, alpha=0.4, color="orange", label="Uniform init")
        axes[0].legend()

        # Layerwise heatmap (depth × qubits × 3 gates)
        axes[1].set_visible(False)
        fig2, ax2 = plt.subplots(1, Q_DEPTH, figsize=(5 * Q_DEPTH, 4))
        if Q_DEPTH == 1:
            ax2 = [ax2]
        gate_labels = ["RX", "RY", "RZ"]
        for layer_idx in range(min(Q_DEPTH, weights.shape[0])):
            layer_w = weights[layer_idx]  # (n_qubits, 3)
            sns.heatmap(layer_w, ax=ax2[layer_idx], annot=True, fmt=".2f", cmap="coolwarm",
                        xticklabels=gate_labels,
                        yticklabels=[f"q{i}" for i in range(layer_w.shape[0])])
            ax2[layer_idx].set_title(f"Layer {layer_idx+1}")
        plt.suptitle("Quantum Gate Weights per Layer")
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "layerwise_heatmap.png"), dpi=150); plt.close()

        plt.figure(figsize=(8, 4))
        plt.hist(weights.flatten(), bins=30, color="steelblue", edgecolor="white")
        plt.hist(np.random.uniform(-np.pi, np.pi, weights.size), bins=30, alpha=0.4,
                 color="orange", label="Random init reference")
        plt.title("Learned Rotation Angles Distribution")
        plt.xlabel("Angle (radians)"); plt.ylabel("Count"); plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, "rotation_angles.png"), dpi=150); plt.close()
        print("Saved rotation angle plots.")

    # ── 2. Input-output scatter (100 test samples) ────────────────────────
    model.eval()
    q_inputs_all, q_outputs_all, labels_all = [], [], []

    # Hook to capture quantum inputs (after tanh×π)
    _q_in = []
    def hook_fn(module, inp, out):
        _q_in.append(inp[0].detach().cpu())

    handle = model.qlayer.register_forward_hook(hook_fn)

    count = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            _ = model(images)
            batch_q_in = _q_in[-1]  # captured by hook
            # Forward quantum layer separately to get output
            q_out = model.qlayer(torch.tanh(model.bridge(model.backbone(images))) * torch.pi)
            q_inputs_all.append(batch_q_in.numpy())
            q_outputs_all.append(q_out.detach().cpu().numpy())
            labels_all.extend(labels.numpy())
            count += len(images)
            if count >= 100:
                break

    handle.remove()
    q_inputs_all  = np.vstack(q_inputs_all)[:100]
    q_outputs_all = np.vstack(q_outputs_all)[:100]
    labels_all    = np.array(labels_all)[:100]

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, ax in enumerate(axes.flat):
        if i < N_QUBITS:
            ax.scatter(q_inputs_all[:, i], q_outputs_all[:, i], alpha=0.5,
                       c=labels_all, cmap="tab10", s=20)
            ax.set_xlabel(f"Input qubit {i}"); ax.set_ylabel(f"Output qubit {i}")
            ax.set_title(f"Q{i}: Input vs Output")
    plt.suptitle("Quantum Circuit I/O Scatter (100 test samples)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "io_scatter.png"), dpi=150); plt.close()
    print("Saved I/O scatter.")

    # ── 3. t-SNE of classical feature states (proxy for quantum states) ───
    # Collect bridge outputs (-> quantum inputs) for 500 test samples
    bridge_outs, tsne_labels = [], []
    count = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            feat = model.backbone(images)
            cls  = model.bridge(feat)
            bridge_outs.append(cls.cpu().numpy())
            tsne_labels.extend(labels.numpy())
            count += len(images)
            if count >= 500:
                break
    bridge_outs = np.vstack(bridge_outs)[:500]
    tsne_labels = np.array(tsne_labels)[:500]

    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    emb  = tsne.fit_transform(bridge_outs)

    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(emb[:, 0], emb[:, 1], c=tsne_labels, cmap="tab10", alpha=0.7, s=20)
    plt.colorbar(scatter, ax=ax, ticks=range(len(CLASS_NAMES)),
                 label="Class").set_ticklabels(CLASS_NAMES)
    ax.set_title("t-SNE of Quantum Branch Input Features (500 test samples)")
    ax.set_xlabel("t-SNE 1"); ax.set_ylabel("t-SNE 2")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "quantum_state_tsne.png"), dpi=150); plt.close()
    print("Saved t-SNE plot.")

    # ── 4. Fusion weight analysis ─────────────────────────────────────────
    alpha = model.get_alpha()
    print(f"\nFinal fusion weight alpha = {alpha:.4f}")
    if alpha < 0.4:
        interpretation = "Model relies heavily on QUANTUM features (alpha close to 0)"
    elif alpha > 0.6:
        interpretation = "Model relies heavily on CLASSICAL features (alpha close to 1)"
    else:
        interpretation = "BALANCED contribution from both branches (alpha ~ 0.5)"

    # Load training history to plot α over epochs
    p3_dir = os.path.join(RESULTS_DIR, "phase3_fusion")
    hist_json = os.path.join(p3_dir, "F2_concat_fusion_summary.json")
    if os.path.exists(hist_json):
        with open(hist_json) as f:
            hist = json.load(f)
        if "fusion_weight" in hist.get("history", {}):
            alphas = hist["history"]["fusion_weight"]
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.plot(range(1, len(alphas) + 1), alphas, marker="o", markersize=4)
            ax.axhline(0.5, color="gray", linestyle="--", label="Equal (0.5)")
            ax.set_ylim(0, 1); ax.set_xlabel("Epoch"); ax.set_ylabel("alpha (sigmoid)")
            ax.set_title(f"Fusion Weight alpha over Training\nFinal: {alpha:.4f} - {interpretation}")
            ax.legend()
            plt.tight_layout()
            plt.savefig(os.path.join(OUT_DIR, "fusion_analysis.png"), dpi=150); plt.close()
            print("Saved fusion analysis plot.")

    with open(os.path.join(OUT_DIR, "analysis_summary.md"), "w") as f:
        f.write("# Phase 8: Quantum Circuit Analysis Summary\n\n")
        f.write(f"## Fusion Weight Analysis\n")
        f.write(f"- Final alpha = **{alpha:.4f}**\n")
        f.write(f"- Interpretation: {interpretation}\n\n")
        if weights is not None:
            f.write(f"## Rotation Angle Statistics\n")
            f.write(f"- Mean: {weights.mean():.4f}\n")
            f.write(f"- Std:  {weights.std():.4f}\n")
            f.write(f"- Min:  {weights.min():.4f}\n")
            f.write(f"- Max:  {weights.max():.4f}\n")

    print(f"\nPhase 8 done. Results: {OUT_DIR}")


if __name__ == "__main__":
    run()
