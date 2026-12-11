"""
Hybrid Quantum-Classical Model v2 with Weighted Feature Fusion.

Architecture:
  ResNet50 (layer1+2 frozen, layer3+4 trainable)
    → Classical bridge: FC(2048 → 512 → ReLU → Dropout → N_QUBITS)
    → Classical features  (N_QUBITS-dim)         ──────────────────┐
    → tanh × π → QNN → Quantum features (N_QUBITS-dim)            │
                                                                    ▼
                     Fusion (one of: weighted / concat / gated / none)
                                                                    ▼
                              Classifier → NUM_CLASSES

fusion_type options:
  'weighted' — learnable α: fused = α×classical + (1-α)×quantum   [QDBNN-style]
  'concat'   — cat(classical, quantum) → Linear(2*N → NUM_CLASSES)
  'gated'    — input-dependent gate network
  'none'     — quantum-only (equivalent to v1)
"""
import torch
import torch.nn as nn
import pennylane as qml
from torchvision import models

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import N_QUBITS, Q_DEPTH, NUM_CLASSES, DROPOUT_RATE


# ── Quantum circuit factory ────────────────────────────────────────────────

def make_quantum_circuit(n_qubits, q_depth):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (q_depth, n_qubits, 3)}
    return qml.qnn.TorchLayer(circuit, weight_shapes)


# ── Model ──────────────────────────────────────────────────────────────────

class HybridModelV2Fusion(nn.Module):
    """ResNet50 + QNN with configurable feature fusion."""

    def __init__(
        self,
        fusion_type: str = "weighted",   # 'weighted' | 'concat' | 'gated' | 'none'
        n_qubits: int = N_QUBITS,
        q_depth: int = Q_DEPTH,
        num_classes: int = NUM_CLASSES,
        dropout: float = DROPOUT_RATE,
    ):
        super().__init__()
        assert fusion_type in ("weighted", "concat", "gated", "none"), \
            f"Unknown fusion_type: {fusion_type}"

        self.fusion_type = fusion_type
        self.n_qubits = n_qubits

        # ── ResNet50 backbone ──
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        for name, param in resnet.named_parameters():
            if "layer1" in name or "layer2" in name:
                param.requires_grad = False
        resnet.fc = nn.Identity()
        self.backbone = resnet

        num_ftrs = 2048

        # ── Classical bridge ──
        self.bridge = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_qubits),
        )

        # ── Quantum layer ──
        self.qlayer = make_quantum_circuit(n_qubits, q_depth)

        # ── Fusion parameters ──
        if fusion_type == "weighted":
            # Learnable scalar; sigmoid keeps it in [0, 1]
            self.fusion_weight = nn.Parameter(torch.zeros(1))  # sigmoid(0) = 0.5
        elif fusion_type == "gated":
            self.gate = nn.Linear(n_qubits * 2, n_qubits)
        # concat needs no extra params (absorbed into classifier)

        # ── Classifier ──
        in_dim = n_qubits * 2 if fusion_type == "concat" else n_qubits
        self.classifier = nn.Linear(in_dim, num_classes)

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, x):
        features  = self.backbone(x)           # (B, 2048)
        classical = self.bridge(features)      # (B, N)
        q_input   = torch.tanh(classical) * torch.pi
        quantum   = self.qlayer(q_input)       # (B, N)  ∈ [-1, 1]

        if self.fusion_type == "weighted":
            alpha = torch.sigmoid(self.fusion_weight)   # scalar in (0, 1)
            fused = alpha * classical + (1.0 - alpha) * quantum

        elif self.fusion_type == "concat":
            fused = torch.cat([classical, quantum], dim=1)   # (B, 2N)

        elif self.fusion_type == "gated":
            combined = torch.cat([classical, quantum], dim=1)
            gate = torch.sigmoid(self.gate(combined))        # (B, N) ∈ (0, 1)
            fused = gate * classical + (1.0 - gate) * quantum

        elif self.fusion_type == "none":
            fused = quantum   # identical to v1

        return self.classifier(fused)

    # ── Utility ───────────────────────────────────────────────────────────

    def get_alpha(self) -> float:
        """Return the current learned fusion weight α (only for fusion_type='weighted')."""
        if self.fusion_type == "weighted":
            return torch.sigmoid(self.fusion_weight).item()
        return float("nan")

    def get_gate_values(self, x) -> torch.Tensor:
        """Return per-sample gate values (only for fusion_type='gated')."""
        if self.fusion_type != "gated":
            raise ValueError("gate values only available for fusion_type='gated'")
        with torch.no_grad():
            features  = self.backbone(x)
            classical = self.bridge(features)
            q_input   = torch.tanh(classical) * torch.pi
            quantum   = self.qlayer(q_input)
            combined  = torch.cat([classical, quantum], dim=1)
            gate      = torch.sigmoid(self.gate(combined))
        return gate


def get_model_v2(fusion_type="weighted"):
    return HybridModelV2Fusion(fusion_type=fusion_type)
