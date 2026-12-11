"""
Hybrid Quantum-Classical Model v1 (original, no feature fusion).

Architecture:
  ResNet50 (layer1+2 frozen, layer3+4 trainable)
    → FC(2048 → 512 → ReLU → Dropout → N_QUBITS)
    → tanh × π  [angle encoding]
    → QNN (N_QUBITS qubits, depth Q_DEPTH, StronglyEntanglingLayers)
    → Linear(N_QUBITS → NUM_CLASSES)
"""
import torch
import torch.nn as nn
import pennylane as qml
from torchvision import models

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import N_QUBITS, Q_DEPTH, NUM_CLASSES, DROPOUT_RATE


# ── Quantum device & circuit ───────────────────────────────────────────────

dev = qml.device("default.qubit", wires=N_QUBITS)

@qml.qnode(dev, interface="torch", diff_method="backprop")
def quantum_circuit(inputs, weights):
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]


weight_shapes = {"weights": (Q_DEPTH, N_QUBITS, 3)}


# ── Model ──────────────────────────────────────────────────────────────────

class HybridModelV1(nn.Module):
    """ResNet50 + QNN (quantum output only → classifier)."""

    def __init__(self, n_qubits=N_QUBITS, q_depth=Q_DEPTH,
                 num_classes=NUM_CLASSES, dropout=DROPOUT_RATE):
        super().__init__()

        # ── ResNet50 backbone ──
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # Freeze layer1 + layer2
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
        ws = {"weights": (q_depth, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(quantum_circuit, ws)

        # ── Classifier ──
        self.classifier = nn.Linear(n_qubits, num_classes)

    def forward(self, x):
        features = self.backbone(x)            # (B, 2048)
        classical = self.bridge(features)      # (B, N_QUBITS)
        q_input = torch.tanh(classical) * torch.pi
        q_out = self.qlayer(q_input)           # (B, N_QUBITS)  expval ∈ [-1, 1]
        return self.classifier(q_out)          # (B, NUM_CLASSES)


def get_model_v1():
    return HybridModelV1()
