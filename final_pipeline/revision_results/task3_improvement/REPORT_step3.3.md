# Task 3 — Step 3.3: Alternative backbones (Reviewer 2)

Branch: `revision/task3-honest-improvement`
Loss carried from Step 3.2: **focal γ=2**. Fusion branch + VQC (4q/d3,
36 params) unchanged. Unfreeze level mirrors Config A (last 4 stages /
blocks of the new backbones). Lesion-level loader, 5 seeds, 30 epochs,
224×224 input. Test set (517) and eval unchanged.

Reference: Task 2 baseline **76.17% ± 1.91**; Config D (ResNet50 + focal,
3.2 winner) **77.14% ± 1.72**, melanoma recall 67.2.

## Results (Δ vs the 76.17% baseline)

| Config | Backbone | Trainable | Acc mean±std | Δ vs base | paired t-p | sig? | Macro F1 | mel rec | akiec | df |
|---|---|---:|---:|---:|---:|:--:|---:|---:|---:|---:|
| baseline (T2) | ResNet50 | 23.1M | 76.17 ± 1.91 | — | — | — | 0.7739 | 63.0 | 52.4 | 84.4 |
| **D** (best) | ResNet50 + focal | 24.3M | **77.14 ± 1.72** | +0.97 | 0.565 | no | 0.7728 | **67.2** | 53.0 | 73.3 |
| E | EfficientNet-B4 + focal | 17.1M | 69.13 ± 2.07 | **−7.04** | **0.0008** | **worse** | 0.6618 | 57.2 | 48.1 | 53.3 |
| F | ViT-B/16 + focal | 28.7M | 74.27 ± 2.65 | −1.90 | 0.247 | no | 0.7241 | 64.4 | 49.7 | 66.7 |

## Per-seed accuracy

| Seed | E (EfficientNet-B4) | F (ViT-B/16) |
|---|---:|---:|
| 13 | 70.21% | 74.08% |
| 21 | 71.37% | 73.50% |
| 42 | 70.21% | 78.14% |
| 87 | 67.12% | 70.79% |
| 100 | 66.73% | 74.85% |

## Reading

- **EfficientNet-B4 (E)** is the clear loser: **−7.04 pp** vs baseline
  (t-p = 0.0008), macro F1 collapses to 0.66, and df recall falls to 53.
  Caveat for fairness: EfficientNet-B4's native training resolution is
  380×380, but this pipeline feeds 224×224 to keep the comparison
  apples-to-apples with ResNet50; B4 is known to lose accuracy at lower
  resolution, which likely contributes. Even so, under identical
  conditions it does **not** match ResNet50 here.
- **ViT-B/16 (F)** is closer (74.27%, −1.90 pp, not significant) and
  matches ResNet50 on melanoma recall (64.4), but it is the slowest to
  train (~30–50 min/seed) and still trails Config D on every metric.
- **ResNet50 + focal (Config D) remains the best backbone** for this
  hybrid pipeline on the corrected split.

## Note for the manuscript (Reviewer 2 / Comment 6)

This step produces the EfficientNet comparison the reviewers requested.
The honest result is that, run through the *same* hybrid pipeline and the
corrected lesion-level split, EfficientNet-B4 (69.1%) and ViT-B/16
(74.3%) both underperform the ResNet50 hybrid (77.1%). The literature
EFFNet figure (94.96%) was obtained on a different, non-lesion-grouped
protocol and is not directly comparable — this will be flagged in the
extended SOTA table (Task 6).

## Decision

Carry **Config D (ResNet50 + focal γ=2)** forward as the Step 3.4 base.
Backbone swaps did not help.

STOP — awaiting go-ahead before Step 3.4 (training refinements: longer
patience, cosine schedule, TTA).
