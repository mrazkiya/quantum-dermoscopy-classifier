# Task 3 — Step 3.1: Deeper fine-tuning

Branch: `revision/task3-honest-improvement`
Baseline (Task 2, ResNet50 layer3+4): **76.17% ± 1.91** (seeds 13/21/42/87/100).
All configs: lesion-level `load_balanced_offline_v2`, concat fusion, VQC
4q/d3, offline aug, CE loss, ReduceLROnPlateau, early stop patience 5,
30 epochs, same 5 seeds. Test set (517) and eval procedure unchanged.

## Results

| Config | Trainable | Acc mean±std | Δ vs base | 95% CI of Δ | paired t-p | Wilcoxon p | sig? | Macro F1 | mel rec | akiec rec |
|---|---:|---:|---:|---:|---:|---:|:--:|---:|---:|---:|
| baseline (T2, l34) | 23.1M | 76.17 ± 1.91 | — | — | — | — | — | 0.7739 | 63.0 | 52.4 |
| **A** — unfreeze l2+3+4 | 24.3M | **76.56 ± 1.02** | +0.39 | [−1.71, +2.48] | 0.736 | 0.875 | no | 0.7782 | 64.6 | 56.8 |
| B — full + discriminative LR | 24.6M | 72.84 ± 2.20 | −3.33 | [−4.04, −2.61] | **0.0008** | 0.063 | worse | 0.6967 | 60.5 | 49.7 |

(B: backbone LR 1e-5, head LR 1e-4, entire ResNet50 unfrozen.)

## Per-seed

| Seed | A acc | B acc |
|---|---:|---:|
| 13 | 76.98% | 73.69% |
| 21 | 74.85% | 72.34% |
| 42 | 76.40% | 74.27% |
| 87 | 77.18% | 74.66% |
| 100 | 77.37% | 69.25% |

## Reading

- **Config A (unfreeze layer2)** is statistically indistinguishable from
  baseline: +0.39 pp with a CI straddling zero (t-p = 0.74). It nudges
  akiec recall up (52.4 → 56.8) and slightly tightens variance
  (±1.02 vs ±1.91), but it is not a real accuracy gain.
- **Config B (full fine-tune)** is **significantly worse** (−3.33 pp,
  t-p = 0.0008). Unfreezing the whole backbone overfits this small
  lesion-level training set — every seed dropped, and macro F1 fell hard
  (0.774 → 0.697). Discriminative LR did not rescue it.

## Decision

Carry **Config A (unfreeze layer2+3+4)** forward as the Step 3.2 base —
it is the nominal best (76.56%), does no harm, modestly helps akiec, and
reduces seed variance. The honest caveat for the manuscript: deeper
fine-tuning provides **no statistically significant accuracy gain** over
the layer3+4 baseline; the value of A is variance reduction + a small
akiec-recall bump, not headline accuracy.

STOP — awaiting go-ahead before Step 3.2.
