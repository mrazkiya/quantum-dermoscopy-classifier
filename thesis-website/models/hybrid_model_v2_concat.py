"""
Hybrid Quantum-Classical Model V2 — Concat Fusion variant.
This is the exact architecture used for the best model (C0_no_clahe_best.pth).
Copied from final_pipeline/models/hybrid_model_v2_fusion.py.
"""
import torch
import torch.nn as nn
import pennylane as qml
from torchvision import models


def make_quantum_circuit(n_qubits: int, q_depth: int):
    """Create PennyLane quantum circuit as a TorchLayer."""
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (q_depth, n_qubits, 3)}
    return qml.qnn.TorchLayer(circuit, weight_shapes)


class HybridModelV2Fusion(nn.Module):
    """
    ResNet50 + QNN with configurable feature fusion.
    Default fusion_type='concat' for best model compatibility.
    """

    def __init__(
        self,
        fusion_type: str = "concat",
        n_qubits: int = 4,
        q_depth: int = 3,
        num_classes: int = 7,
        dropout: float = 0.3,
    ):
        super().__init__()
        assert fusion_type in ("weighted", "concat", "gated", "none")
        self.fusion_type = fusion_type
        self.n_qubits = n_qubits

        # ResNet50 backbone (layer1+2 frozen, layer3+4 trainable)
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        for name, param in resnet.named_parameters():
            if "layer1" in name or "layer2" in name:
                param.requires_grad = False
        resnet.fc = nn.Identity()
        self.backbone = resnet

        # Classical bridge: 2048 → 512 → n_qubits
        self.bridge = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_qubits),
        )

        # Quantum layer
        self.qlayer = make_quantum_circuit(n_qubits, q_depth)

        # Fusion parameters
        if fusion_type == "weighted":
            self.fusion_weight = nn.Parameter(torch.zeros(1))
        elif fusion_type == "gated":
            self.gate = nn.Linear(n_qubits * 2, n_qubits)

        # Classifier
        in_dim = n_qubits * 2 if fusion_type == "concat" else n_qubits
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)             # (B, 2048)
        classical = self.bridge(features)       # (B, n_qubits)
        q_input = torch.tanh(classical) * torch.pi
        quantum = self.qlayer(q_input)          # (B, n_qubits)

        if self.fusion_type == "weighted":
            alpha = torch.sigmoid(self.fusion_weight)
            fused = alpha * classical + (1.0 - alpha) * quantum
        elif self.fusion_type == "concat":
            fused = torch.cat([classical, quantum], dim=1)  # (B, 2*n_qubits)
        elif self.fusion_type == "gated":
            combined = torch.cat([classical, quantum], dim=1)
            gate = torch.sigmoid(self.gate(combined))
            fused = gate * classical + (1.0 - gate) * quantum
        elif self.fusion_type == "none":
            fused = quantum

        return self.classifier(fused)           # (B, num_classes)
