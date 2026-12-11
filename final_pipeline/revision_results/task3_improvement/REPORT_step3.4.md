# Task 3 — Step 3.4: Training refinements

Branch: `revision/task3-honest-improvement`
Base: **Config D** (ResNet50, unfreeze layer2+3+4, focal γ=2), lesion-level
loader, 5 seeds. Each refinement tested separately. Test set (517) and
eval procedure unchanged; TTA is inference-only (no leakage).

Reference: Task 2 baseline **76.17% ± 1.91**; Config D **77.14% ± 1.72**,
mel recall 67.2.

## Results (Δ vs the 76.17% baseline)

| Config | Change | Acc mean±std | Δ vs base | paired t-p | Wilcoxon p | sig? | Macro F1 | mel rec |
|---|---|---:|---:|---:|---:|:--:|---:|---:|
| baseline (T2) | — | 76.17 ± 1.91 | — | — | — | — | 0.7739 | 63.0 |
| D (3.2) | focal | 77.14 ± 1.72 | +0.97 | 0.565 | 0.813 | no | 0.7728 | 67.2 |
| G | patience 10, 50 ep | 76.71 ± 1.29 | +0.54 | 0.675 | 0.813 | no | 0.7634 | 66.7 |
| H | cosine schedule | 74.74 ± 2.47 | −1.43 | 0.385 | 0.625 | no | 0.7381 | 67.4 |
| **I** | **TTA (flip-avg)** | **78.41 ± 0.74** | **+2.24** | 0.130 | 0.063 | borderline | **0.8041** | 67.0 |

## Per-seed accuracy

| Seed | G (patience10/50) | H (cosine) | I (TTA) |
|---|---:|---:|---:|
| 13 | 75.82% | 73.50% | 78.14% |
| 21 | 77.37% | 73.69% | 78.14% |
| 42 | 75.05% | 78.34% | 77.76% |
| 87 | 78.34% | 71.18% | 78.34% |
| 100 | 76.98% | 76.98% | 79.69% |

## Reading

- **G (longer patience / 50 epochs)** — no gain (+0.54 pp, NS). The
  models already converge under patience 5; extra budget just costs time.
- **H (cosine annealing)** — *worse* (−1.43 pp) and higher variance
  (±2.47). Without restarts, cosine decays the LR too aggressively for
  this short, early-stopping regime; ReduceLROnPlateau is the better
  schedule here.
- **I (test-time augmentation)** — the **only refinement that helps**, and
  it is the best configuration of the whole sweep: **78.41% ± 0.74**,
  macro F1 **0.804**, and the **lowest variance** of any config. Isolated
  TTA effect (I vs its own training run D): **+1.27 pp and roughly half
  the seed std**, for free at inference. Wilcoxon p = 0.0625 means *all
  five* seeds improved over the baseline (the minimum attainable p at
  n=5); the paired t-test (0.13) is held back only by per-seed delta
  spread, not direction.

## Best configuration of the sweep

**Config I** = ResNet50 (layer2+3+4 unfrozen) + concat fusion + VQC
(4q/d3) + focal loss γ=2 + test-time augmentation (horizontal/vertical
flip averaging at inference).

- **Accuracy 78.41% ± 0.74**  (vs corrected baseline 76.17% ± 1.91)
- **Macro F1 0.804**
- **Melanoma recall 67.0% ± 6.6**  (vs baseline 63.0)
- akiec 57.8, df 84.4, vasc 87.1

Honest framing: the leakage-free honest ceiling reached by this sweep is
**~78.4%**, ~16 pp below the retracted 94.57%. The gains over the
corrected baseline are modest and only TTA is individually robust across
all seeds; deeper fine-tuning, class weighting, alternate backbones,
longer training, and cosine scheduling did not help.

STOP — awaiting go-ahead before Step 3.5 (master summary + significance
table + commit).
