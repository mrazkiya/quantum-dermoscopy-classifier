"""
Configurable hybrid quantum-classical model for the Task 3 improvement sweep.

Same fusion + VQC as hybrid_model_v2_fusion (concat fusion, 4-qubit /
depth-3 StronglyEntanglingLayers, 36 params) but with a swappable backbone
and configurable unfreezing. Kept separate so the committed v2 model
(needed to reproduce the Task 2 baseline) is untouched.

Backbones: resnet50 (2048), efficientnet_b4 (1792), vit_b16 (768).
Unfreeze : 'l34'  -> ResNet layer3+4 only (Task 2 baseline)
           'l234' -> ResNet layer2+3+4
           'all'  -> entire backbone trainable
For EfficientNet/ViT, 'l34'/'l234'/'all' map to "last block(s)" / "more
blocks" / "everything" (see _set_backbone_trainable).
"""
import torch
import torch.nn as nn
import pennylane as qml
from torchvision import models

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import N_QUBITS, Q_DEPTH, NUM_CLASSES, DROPOUT_RATE


def make_quantum_circuit(n_qubits, q_depth):
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (q_depth, n_qubits, 3)}
    return qml.qnn.TorchLayer(circuit, weight_shapes)


def _build_backbone(name):
    """Return (feature_extractor, feat_dim). The extractor maps an image
    batch -> (B, feat_dim) pooled features."""
    name = name.lower()
    if name == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        net.fc = nn.Identity()
        return net, 2048
    if name == "efficientnet_b4":
        net = models.efficientnet_b4(weights=models.EfficientNet_B4_Weights.IMAGENET1K_V1)
        net.classifier = nn.Identity()      # keep .features + .avgpool -> 1792
        return net, 1792
    if name == "vit_b16":
        net = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
        net.heads = nn.Identity()           # -> 768 CLS embedding
        return net, 768
    raise ValueError(f"Unknown backbone: {name}")


def _set_backbone_trainable(net, name, unfreeze):
    """Freeze/unfreeze backbone params according to `unfreeze` level."""
    name = name.lower()
    # default: freeze everything, then selectively enable
    for p in net.parameters():
        p.requires_grad = False

    if unfreeze == "all":
        for p in net.parameters():
            p.requires_grad = True
        return

    if name == "resnet50":
        # children: conv1 bn1 relu maxpool layer1 layer2 layer3 layer4 (avgpool fc=Identity)
        train_layers = {"layer3", "layer4"} if unfreeze == "l34" else \
                       {"layer2", "layer3", "layer4"}
        for cname, child in net.named_children():
            if cname in train_layers:
                for p in child.parameters():
                    p.requires_grad = True
    elif name == "efficientnet_b4":
        # net.features is a Sequential of 9 stages (0..8). Treat the last 2
        # stages as "l34" and the last 4 as "l234".
        n_stages = len(net.features)
        k = 2 if unfreeze == "l34" else 4
        for idx in range(n_stages - k, n_stages):
            for p in net.features[idx].parameters():
                p.requires_grad = True
    elif name == "vit_b16":
        # unfreeze the last k transformer encoder blocks
        blocks = net.encoder.layers
        k = 2 if unfreeze == "l34" else 4
        for blk in list(blocks)[-k:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in net.encoder.ln.parameters():
            p.requires_grad = True
    return


def _build_second_branch(kind, n_qubits):
    """Second fusion branch. 'vqc' is the quantum circuit; the MLP variants
    are classical controls that take the SAME input the VQC takes
    (tanh(classical)*pi, n_qubits-dim) and emit n_qubits-dim, so concat
    fusion is byte-identical except for the box in the middle.

      'vqc'           -> TorchLayer (36 params for 4q/depth-3)
      'mlp_matched'   -> Linear(4,4)+Tanh+Linear(4,4,bias=False) = 36 params
                         (parameter-matched to the VQC)
      'mlp_classical' -> Linear(4,32)+ReLU+Linear(32,4) = 292 params
                         (a normal-capacity classical sub-network)
    """
    if kind == "vqc":
        return make_quantum_circuit(n_qubits, Q_DEPTH)
    if kind == "mlp_matched":
        # 4*4+4 (=20) + 4*4 (=16, no bias) = 36 params, exactly the VQC count
        return nn.Sequential(
            nn.Linear(n_qubits, n_qubits),
            nn.Tanh(),
            nn.Linear(n_qubits, n_qubits, bias=False),
        )
    if kind == "mlp_classical":
        return nn.Sequential(
            nn.Linear(n_qubits, 32), nn.ReLU(), nn.Linear(32, n_qubits),
        )
    raise ValueError(f"Unknown second_branch: {kind}")


class HybridConfigurable(nn.Module):
    def __init__(self, backbone="resnet50", unfreeze="l34",
                 fusion_type="concat", n_qubits=N_QUBITS, q_depth=Q_DEPTH,
                 num_classes=NUM_CLASSES, dropout=DROPOUT_RATE,
                 second_branch="vqc"):
        super().__init__()
        assert fusion_type == "concat", "Task 3 sweep uses concat fusion only"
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
        # The second branch (quantum VQC or a classical control). Named
        # `qlayer` only when it is the VQC, so existing checkpoints load.
        branch = _build_second_branch(second_branch, n_qubits)
        if second_branch == "vqc":
            self.qlayer = branch
        else:
            self.second_branch = branch
        self.classifier = nn.Linear(n_qubits * 2, num_classes)  # concat

    def _branch(self, q_in):
        if self.second_branch_kind == "vqc":
            return self.qlayer(q_in)
        return self.second_branch(q_in)

    def second_branch_param_count(self):
        if self.second_branch_kind == "vqc":
            return sum(p.numel() for p in self.qlayer.parameters())
        return sum(p.numel() for p in self.second_branch.parameters())

    def forward(self, x):
        feats = self.backbone(x)
        classical = self.bridge(feats)
        q_in = torch.tanh(classical) * torch.pi
        branch = self._branch(q_in)
        fused = torch.cat([classical, branch], dim=1)
        return self.classifier(fused)

    def param_groups(self, backbone_lr, head_lr):
        """Two groups for discriminative LR: backbone vs (bridge+qlayer+classifier)."""
        bb_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for n, p in self.named_parameters()
                       if p.requires_grad and not n.startswith("backbone.")]
        groups = []
        if bb_params:
            groups.append({"params": bb_params, "lr": backbone_lr})
        groups.append({"params": head_params, "lr": head_lr})
        return groups
