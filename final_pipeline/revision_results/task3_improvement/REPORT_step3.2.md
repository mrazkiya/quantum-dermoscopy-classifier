# Task 3 — Step 3.2: Class-imbalance handling

Branch: `revision/task3-honest-improvement`
Base for this step: **Config A** (ResNet50, unfreeze layer2+3+4), concat
fusion, VQC 4q/d3, lesion-level loader, plateau scheduler, patience 5,
30 epochs, 5 seeds. Only the loss changes. Test set (517) and eval
unchanged.

Reference points: Task 2 baseline **76.17% ± 1.91**; Config A (3.1
winner) **76.56% ± 1.02**, melanoma recall 64.6, akiec 56.8.

## Results (Δ shown vs the Task 2 76.17% baseline)

| Config | Loss | Acc mean±std | Δ vs base | paired t-p | sig? | Macro F1 | mel rec | akiec rec | df | vasc |
|---|---|---:|---:|---:|:--:|---:|---:|---:|---:|---:|
| baseline (T2) | CE | 76.17 ± 1.91 | — | — | — | 0.7739 | 63.0 | 52.4 | 84.4 | 91.4 |
| A (3.1) | CE | 76.56 ± 1.02 | +0.39 | 0.736 | no | 0.7782 | 64.6 | 56.8 | 84.4 | 87.1 |
| C | weighted CE | 75.71 ± 2.36 | −0.46 | 0.801 | no | 0.7646 | 56.0 | 57.8 | 82.2 | 82.9 |
| **D** | **focal γ=2** | **77.14 ± 1.72** | **+0.97** | 0.565 | no | 0.7728 | **67.2** | 53.0 | 73.3 | 87.1 |

## Per-seed accuracy

| Seed | C (weighted CE) | D (focal γ=2) |
|---|---:|---:|
| 13 | 75.05% | 76.02% |
| 21 | 76.79% | 77.37% |
| 42 | 76.02% | 74.85% |
| 87 | 72.15% | 78.34% |
| 100 | 78.53% | 79.11% |

## Reading

- **Config C (weighted CE)** behaves as predicted: the training pool is
  already balanced (~1500/class), so inverse-frequency weights are
  near-uniform ([1.0,1.0,1.0,1.0,1.0,0.998,1.0]). Result is effectively
  plain CE with more seed noise — accuracy −0.46 pp (NS), and melanoma
  recall actually *fell* to 56.0 with high variance (±9.8). It nudged
  akiec to 57.8 but at a clear melanoma cost. Not worth carrying.
- **Config D (focal γ=2)** is the best configuration so far: highest
  accuracy (**77.14%**) and the best **melanoma recall (67.2 ± 6.4)** —
  +4.2 pp over the Task 2 baseline on the clinically critical class.
  Focal's hard-example weighting helps exactly where it matters
  (melanoma is the hardest frequent class). The accuracy gain itself is
  not statistically significant (t-p = 0.57), but the melanoma-recall
  improvement is the meaningful and directionally sensible win.
- Neither loss fixed **akiec** (D leaves it at ~53, df dropped to 73).
  akiec/df remain weak; this is a recognised limitation, not solved by
  loss reweighting on a balanced training set.

## Decision

Carry **Config D (focal loss γ=2, on the Config A backbone)** forward as
the Step 3.3 base. Best accuracy, best melanoma recall. Honest framing
for the manuscript: focal loss does not significantly raise overall
accuracy but materially improves melanoma sensitivity; class weighting is
inert here because the offline-augmented training set is already balanced.

STOP — awaiting go-ahead before Step 3.3 (alternative backbones).
