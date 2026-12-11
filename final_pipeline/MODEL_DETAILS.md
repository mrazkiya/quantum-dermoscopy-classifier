> ⚠️ **Superseded.** This document describes the original pipeline. Its 94.57% accuracy was inflated by data leakage
> (augmented copies of test lesions in training). On the leakage-free lesion-level split, the corrected best model
> (Config I) reaches **78.41% ± 0.74**. See [`revision_results/REVISION_FULL_REPORT.md`](revision_results/REVISION_FULL_REPORT.md).

# Final Model — Architecture & Hyperparameters

> **Best run:** `saved_models/C0_no_clahe_best.pth` (Phase 4 winner)
> **Test accuracy:** 94.57 % | **Macro F1:** 94.65 % | **Val accuracy:** 93.29 % (epoch 29)

---

## 1. High-level pipeline

```
  Input (3×224×224)
        │
        ▼
  ResNet50 backbone   (ImageNet-pretrained; layer1+layer2 frozen)
        │  feature vector ∈ ℝ²⁰⁴⁸
        ▼
  Classical bridge    Linear(2048→512) → ReLU → Dropout(0.3) → Linear(512→4)
        │  classical features ∈ ℝ⁴
        ├──────────────────────────────────────┐
        │                                      │
        ▼                                      │
  q_input = tanh(classical) · π                │
        │                                      │
        ▼                                      │
  Quantum circuit (PennyLane TorchLayer)       │
   • AngleEmbedding — RY(qᵢ)                   │
   • StronglyEntanglingLayers(depth=3)         │
   • Measure ⟨PauliZ⟩ on each qubit            │
        │  quantum features ∈ ℝ⁴               │
        ▼                                      │
  ┌──────────────────────────────────┐         │
  │  Fusion: CONCAT  (no params)     │ ◀───────┘
  │  cat([classical, quantum]) ∈ ℝ⁸  │
  └──────────────────────────────────┘
        │
        ▼
  Classifier:  Linear(8 → 7)
        │
        ▼
  Logits over 7 classes
  {akiec, bcc, bkl, df, mel, nv, vasc}
```

Implementation: `models/hybrid_model_v2_fusion.py` — class `HybridModelV2Fusion(fusion_type="concat")`.

---

## 2. Component-level architecture

### 2.1 Classical backbone — ResNet50

| Stage    | Module(s)                          | Trainable | Params      |
|----------|------------------------------------|-----------|-------------|
| stem     | conv1 (7×7, 3→64) + bn1            | ✅        | 9,536       |
| layer1   | 3× Bottleneck                      | ❌ frozen | 215,808     |
| layer2   | 4× Bottleneck                      | ❌ frozen | 1,219,584   |
| layer3   | 6× Bottleneck                      | ✅        | 7,098,368   |
| layer4   | 3× Bottleneck                      | ✅        | 14,964,736  |
| fc       | replaced with `nn.Identity()`      | —         | 0           |
| **Total ResNet50** |                          |           | **23,508,032** (22,072,640 trainable) |

Initialization: `models.ResNet50_Weights.IMAGENET1K_V1`.

### 2.2 Classical bridge (2048 → 4)

| Layer | Shape         | Params      |
|-------|---------------|-------------|
| Linear| 2048 → 512    | 1,049,088   |
| ReLU  | —             | 0           |
| Dropout(p=0.3) | —    | 0           |
| Linear| 512 → 4       | 2,052       |
| **Total** |           | **1,051,140** |

### 2.3 Quantum neural network (QNN)

Implemented with PennyLane `default.qubit` device + `qml.qnn.TorchLayer`, autodiff via `diff_method="backprop"`.

| Hyperparameter     | Value                                |
|--------------------|--------------------------------------|
| Number of qubits   | **4**                                |
| Circuit depth      | **3** (StronglyEntanglingLayers)     |
| Embedding          | `AngleEmbedding`, rotation = `Y` (RY)|
| Variational ansatz | `StronglyEntanglingLayers`           |
| Measurement        | ⟨PauliZ⟩ on each qubit (4 outputs)   |
| Input scaling      | `tanh(x) · π` → angles in [−π, π]    |
| Weight tensor      | shape `(depth, n_qubits, 3)` = `(3, 4, 3)` |
| **Quantum params** | **36**                               |

**Per-layer decomposition of `StronglyEntanglingLayers`** (each of the 3 layers):
- Per qubit: `Rot(φ, θ, ω)` = `RZ · RY · RZ` → 3 trainable rotation parameters
- Entanglement: ring of CNOTs (range pattern: 1)
- 4 qubits × 3 rotations = 12 params per layer
- 3 layers × 12 = 36 quantum params total

### 2.4 Fusion — concat (no parameters)

```python
fused = torch.cat([classical, quantum], dim=1)   # shape (B, 8)
```

Concat won Phase 3 (90.48 %) over weighted (89.05 %) and gated fusion. Selected for all subsequent phases.

### 2.5 Classifier head

| Layer  | Shape    | Params |
|--------|----------|--------|
| Linear | 8 → 7    | **63** |

---

## 3. Parameter summary

| Component        | Total params | Trainable params |
|------------------|--------------|------------------|
| ResNet50 backbone| 23,508,032   | 22,072,640       |
| Classical bridge | 1,051,140    | 1,051,140        |
| Quantum layer    | 36           | 36               |
| Classifier       | 63           | 63               |
| **Model total**  | **24,559,271** | **23,123,879** |
| Frozen           | 1,435,392    | —                |

---

## 4. Training configuration (C0_no_clahe)

Source: `training/train_clahe_study.py` + `configs/base_config.py`.

| Hyperparameter           | Value                                                   |
|--------------------------|---------------------------------------------------------|
| Image size               | 224 × 224                                               |
| Batch size               | 32                                                      |
| Optimizer                | Adam (only `requires_grad=True` params)                 |
| Initial learning rate    | 1 × 10⁻⁴                                                |
| LR scheduler             | `ReduceLROnPlateau(mode="max", factor=0.5, patience=2)` (val_acc) |
| Max epochs               | 30                                                      |
| Early-stopping patience  | 5                                                       |
| Loss                     | Cross-entropy (no class weighting — dataset is balanced)|
| Dropout (bridge)         | 0.3                                                     |
| Random seed              | 42                                                      |
| Device                   | CUDA                                                    |

**Observed LR schedule (C0 run):**
- Epochs 1–14: `1.00e-4`
- Epochs 15–21: `5.00e-5`
- Epochs 22–26: `2.50e-5`
- Epochs 27–30: `1.25e-5`

Best val acc (0.9329) reached at **epoch 29** of 30; no early-stopping triggered.

---

## 5. Data pipeline (C0 = no CLAHE)

Source: `data/dataset.py::load_balanced_offline` + `data/transforms.py`.

- **Source:** HAM10000, pre-augmented offline copy at `MNIST10000/dataset_augmented/`
- **Class balancing:** `nv` downsampled from 6705 → 1500; all other classes augmented offline to 1500 each → **10,500 total samples**
- **Split:** 70 / 20 / 10 — train (7350) / val (2100) / test (1050) — fixed test indices in `data/test_indices.json`
- **Normalization:** ImageNet mean/std (`[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]`)
- **Train transforms (C0):**
  ```
  Resize(224×224) → RandomHorizontalFlip(0.5) → RandomVerticalFlip(0.5)
    → RandomRotation(30°) → ToTensor() → Normalize()
  ```
  **No CLAHE** — Phase 4 confirmed contrast enhancement degrades dermoscopy features.
- **Val/test transforms:** `Resize(224) → ToTensor() → Normalize()`

---

## 6. Per-class test results

| Class | Precision | Recall | F1   | Support |
|-------|-----------|--------|------|---------|
| akiec | 0.96      | 0.98   | 0.97 | 160     |
| bcc   | 0.97      | 0.99   | 0.98 | 158     |
| bkl   | 0.92      | 0.89   | 0.90 | 154     |
| df    | 1.00      | 1.00   | 1.00 | 131     |
| mel   | 0.85      | 0.90   | 0.88 | 143     |
| nv    | 0.93      | 0.87   | 0.90 | 160     |
| vasc  | 0.99      | 1.00   | 1.00 | 144     |
| **macro avg** | **0.95** | **0.95** | **0.95** | **1050** |
| **accuracy**  |          |          | **0.9457** | **1050** |

Hardest pair: `mel` ↔ `nv` (clinically expected — pigmented lesion overlap).

---

## 7. How to load the weights

```python
import torch
from models.hybrid_model_v2_fusion import get_model_v2

model = get_model_v2(fusion_type="concat")
state = torch.load("saved_models/C0_no_clahe_best.pth", map_location="cpu")
model.load_state_dict(state)
model.eval()
```

---

## 8. Why these settings (Phase-by-phase justification)

| Choice                              | Phase decided | Evidence                              |
|-------------------------------------|---------------|---------------------------------------|
| ResNet50 + bridge to N_QUBITS       | P1            | Beat plain classical (89.05 %)        |
| layer3 + layer4 unfrozen            | P2            | A4 (only layer3 unfrozen) collapsed; full unfreeze with balanced data wins |
| Concat fusion                       | P3            | F2 = 90.48 % > F1 weighted (89.05 %)  |
| **No CLAHE**                        | **P4**        | C0 = 94.57 % > C1–C4 (worst: HEQ)     |
| Offline augmentation                | P5            | 94.57 % vs ~67 % online               |
| 4 qubits                            | P6            | Sweep peaked at 4 (90.29 %)           |
| Depth = 3                           | P6            | Sweep peaked at 3 (90.48 %)           |
| StronglyEntanglingLayers + RY embed | P6            | Beat BasicEntangler (89.14 %)         |
