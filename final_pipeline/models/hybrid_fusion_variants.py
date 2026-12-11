"""
Fusion-strategy variants for the clean Phase 3 comparison.

Mirrors models/hybrid_configurable.py exactly EXCEPT the fusion head:

  weighted : f = a * c + (1 - a) * q     with a = sigmoid(alpha_raw),
             alpha_raw is a scalar nn.Parameter init 0 (so a=0.5 at init).
  gated    : f = g * c + (1 - g) * q     with g = sigmoid(g_raw),
             g_raw is an R^4 nn.Parameter init 0 (elementwise gate, init 0.5).
  none     : f = q                        (quantum-only; classifier sees q in R^4).

All variants use shape (B, n_qubits) for the fused vector, so the classifier
is Linear(n_qubits, num_classes). The concat variant (Linear(2*n_qubits, num_classes))
is in HybridConfigurable and is reused via Config I — we do NOT duplicate it here.

Everything else (backbone, unfreezing, bridge 2048->512->n_qubits, dropout,
4-qubit / depth-3 StronglyEntanglingLayers VQC, the classical-MLP controls)
is identical to HybridConfigurable; helpers are imported, not re-written.
"""
import torch
import torch.nn as nn

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import N_QUBITS, Q_DEPTH, NUM_CLASSES, DROPOUT_RATE
from models.hybrid_configurable import (
    _build_backbone, _set_backbone_trainable, _build_second_branch,
)


class HybridFusion(nn.Module):
    """Same skeleton as HybridConfigurable but with a configurable fusion head."""

    SUPPORTED = ("weighted", "gated", "none")

    def __init__(self, backbone="resnet50", unfreeze="l234",
                 fusion_type="weighted",
                 n_qubits=N_QUBITS, q_depth=Q_DEPTH,
                 num_classes=NUM_CLASSES, dropout=DROPOUT_RATE,
                 second_branch="vqc"):
        super().__init__()
        if fusion_type not in self.SUPPORTED:
            raise ValueError(
                f"fusion_type {fusion_type!r} not in {self.SUPPORTED}; "
                "use HybridConfigurable for concat.")
        self.fusion_type = fusion_type
        self.backbone_name = backbone
        self.unfreeze = unfreeze
        self.n_qubits = n_qubits
        self.second_branch_kind = second_branch

        self.backbone, feat_dim = _build_backbone(backbone)
        _set_backbone_trainable(self.backbone, backbone, unfreeze)

        self.bridge = nn.Sequential(
            nn.Linear(feat_dim, 512), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(512, n_qubits),
        )

        # Identical naming to HybridConfigurable so the rest of the harness
        # (and the trainable-param counter) is unchanged.
        branch = _build_second_branch(second_branch, n_qubits)
        if second_branch == "vqc":
            self.qlayer = branch
        else:
            self.second_branch = branch

        if fusion_type == "weighted":
            # scalar alpha_raw -> sigmoid -> a in [0,1], init a=0.5
            self.alpha_raw = nn.Parameter(torch.zeros(1))
        elif fusion_type == "gated":
            # elementwise g_raw in R^n_qubits -> sigmoid -> gate, init 0.5
            self.gate_raw = nn.Parameter(torch.zeros(n_qubits))
        # 'none' has no extra params.

        # Fused vector is (B, n_qubits) for all three variants.
        self.classifier = nn.Linear(n_qubits, num_classes)

    def _branch(self, q_in):
        if self.second_branch_kind == "vqc":
            return self.qlayer(q_in)
        return self.second_branch(q_in)

    def second_branch_param_count(self):
        if self.second_branch_kind == "vqc":
            return sum(p.numel() for p in self.qlayer.parameters())
        return sum(p.numel() for p in self.second_branch.parameters())

    def fusion_param_count(self):
        if self.fusion_type == "weighted":
            return self.alpha_raw.numel()
        if self.fusion_type == "gated":
            return self.gate_raw.numel()
        return 0  # 'none'

    def fusion_state(self):
        """For logging: the current effective fusion params."""
        if self.fusion_type == "weighted":
            with torch.no_grad():
                a = torch.sigmoid(self.alpha_raw).item()
            return {"alpha": a}
        if self.fusion_type == "gated":
            with torch.no_grad():
                g = torch.sigmoid(self.gate_raw).detach().cpu().tolist()
            return {"gate": g}
        return {}

    def forward(self, x):
        feats = self.backbone(x)
        classical = self.bridge(feats)
        q_in = torch.tanh(classical) * torch.pi
        branch = self._branch(q_in)

        if self.fusion_type == "weighted":
            a = torch.sigmoid(self.alpha_raw)
            fused = a * classical + (1.0 - a) * branch
        elif self.fusion_type == "gated":
            g = torch.sigmoid(self.gate_raw)        # (n_qubits,)
            fused = g * classical + (1.0 - g) * branch
        else:  # 'none'
            fused = branch

        return self.classifier(fused)

    def param_groups(self, backbone_lr, head_lr):
        bb_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for n, p in self.named_parameters()
                       if p.requires_grad and not n.startswith("backbone.")]
        groups = []
        if bb_params:
            groups.append({"params": bb_params, "lr": backbone_lr})
        groups.append({"params": head_params, "lr": head_lr})
        return groups
