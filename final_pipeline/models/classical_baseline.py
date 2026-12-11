"""
Classical baseline models (no quantum layer).

ClassicalLinear:  ResNet50 → FC(2048→512→N) → tanh → Linear(N→classes)
ClassicalMLP:     ResNet50 → FC(2048→512→N) → tanh → FC(N→16→ReLU→classes)
ClassicalFusion:  ResNet50 → FC(2048→512→N) as classical;
                  identity branch as "quantum substitute";
                  weighted fusion → Linear(N→classes)
"""
import torch
import torch.nn as nn
from torchvision import models

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import N_QUBITS, NUM_CLASSES, DROPOUT_RATE


def _make_backbone(freeze_early=True):
    resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
    if freeze_early:
        for name, param in resnet.named_parameters():
            if "layer1" in name or "layer2" in name:
                param.requires_grad = False
    resnet.fc = nn.Identity()
    return resnet


# ── ClassicalLinear ────────────────────────────────────────────────────────

class ClassicalLinear(nn.Module):
    """ResNet50 → FC(2048→512→N) → tanh → Linear(N→classes)."""

    def __init__(self, n_features=N_QUBITS, num_classes=NUM_CLASSES,
                 dropout=DROPOUT_RATE):
        super().__init__()
        self.backbone = _make_backbone()
        self.bridge = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_features),
            nn.Tanh(),
        )
        self.classifier = nn.Linear(n_features, num_classes)

    def forward(self, x):
        f = self.backbone(x)
        return self.classifier(self.bridge(f))


# ── ClassicalMLP ──────────────────────────────────────────────────────────

class ClassicalMLP(nn.Module):
    """ResNet50 → FC(2048→512→N) → tanh → FC(N→16→ReLU→classes)."""

    def __init__(self, n_features=N_QUBITS, num_classes=NUM_CLASSES,
                 dropout=DROPOUT_RATE, hidden=16):
        super().__init__()
        self.backbone = _make_backbone()
        self.bridge = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_features),
            nn.Tanh(),
        )
        self.mlp = nn.Sequential(
            nn.Linear(n_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        f = self.backbone(x)
        return self.mlp(self.bridge(f))


# ── ClassicalFusion ────────────────────────────────────────────────────────

class ClassicalFusion(nn.Module):
    """
    Like v2 weighted fusion but the 'quantum' branch is the identity (no QNN).
    Tests whether fusion alone (without actual quantum computation) helps.
    """

    def __init__(self, n_features=N_QUBITS, num_classes=NUM_CLASSES,
                 dropout=DROPOUT_RATE):
        super().__init__()
        self.backbone = _make_backbone()
        self.bridge = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, n_features),
        )
        # Learnable fusion weight (same as v2)
        self.fusion_weight = nn.Parameter(torch.zeros(1))  # sigmoid(0) = 0.5
        self.classifier = nn.Linear(n_features, num_classes)

    def forward(self, x):
        features  = self.backbone(x)
        classical = self.bridge(features)       # (B, N)
        identity  = torch.tanh(classical) * torch.pi   # mimic angle encoding, no quantum
        alpha = torch.sigmoid(self.fusion_weight)
        fused = alpha * classical + (1.0 - alpha) * identity
        return self.classifier(fused)

    def get_alpha(self):
        return torch.sigmoid(self.fusion_weight).item()


# ── Factory functions ─────────────────────────────────────────────────────

def get_classical_linear():
    return ClassicalLinear()

def get_classical_mlp():
    return ClassicalMLP()

def get_classical_fusion():
    return ClassicalFusion()
