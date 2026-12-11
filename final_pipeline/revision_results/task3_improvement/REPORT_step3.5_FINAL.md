# Task 3 — Honest Improvement Sweep: FINAL summary

Branch: `revision/task3-honest-improvement`
Baseline (Task 2, lesion-level, ResNet50 l3+4 + CE): **76.17% ± 1.91**
(seeds 13, 21, 42, 87, 100). Every config below uses the lesion-level
`load_balanced_offline_v2`, concat fusion, the 4-qubit / depth-3 VQC
(36 params), offline augmentation, 5 seeds. Significance = paired t-test
across the 5 shared seeds vs the baseline (Wilcoxon as non-parametric
check).

## Master table

| Step | Config | Change from baseline | Acc mean±std | Δ vs base (pp) | 95% CI of Δ | t-p | Wilcoxon p | verdict | Macro F1 | mel rec | akiec |
|---|---|---|---:|---:|---:|---:|---:|:--:|---:|---:|---:|
| — | baseline (T2) | — | 76.17 ± 1.91 | — | — | — | — | — | 0.7739 | 63.0 | 52.4 |
| 3.1 | A | unfreeze layer2+3+4 | 76.56 ± 1.02 | +0.39 | [−1.71,+2.48] | 0.736 | 0.875 | NS | 0.7782 | 64.6 | 56.8 |
| 3.1 | B | full backbone + disc. LR | 72.84 ± 2.20 | −3.33 | [−4.04,−2.61] | 0.0008 | 0.063 | **sig. worse** | 0.6967 | 60.5 | 49.7 |
| 3.2 | C | + weighted CE | 75.71 ± 2.36 | −0.46 | [−3.84,+2.91] | 0.801 | 0.813 | NS | 0.7646 | 56.0 | 57.8 |
| 3.2 | D | + focal γ=2 | 77.14 ± 1.72 | +0.97 | [−2.06,+4.00] | 0.565 | 0.813 | NS | 0.7728 | 67.2 | 53.0 |
| 3.3 | E | EfficientNet-B4 (focal) | 69.13 ± 2.07 | −7.04 | [−8.54,−5.54] | 0.0008 | 0.063 | **sig. worse** | 0.6618 | 57.2 | 48.1 |
| 3.3 | F | ViT-B/16 (focal) | 74.27 ± 2.65 | −1.90 | [−4.64,+0.85] | 0.247 | 0.313 | NS | 0.7241 | 64.4 | 49.7 |
| 3.4 | G | patience 10 / 50 ep | 76.71 ± 1.29 | +0.54 | [−1.81,+2.89] | 0.675 | 0.813 | NS | 0.7634 | 66.7 | 55.7 |
| 3.4 | H | cosine schedule | 74.74 ± 2.47 | −1.43 | [−4.31,+1.45] | 0.385 | 0.625 | NS | 0.7381 | 67.4 | 52.4 |
| 3.4 | **I** | **+ TTA (flip-avg, infer-only)** | **78.41 ± 0.74** | **+2.24** | [−0.07,+4.55] | 0.130 | 0.063 | **best; all 5 seeds ↑** | **0.8041** | 67.0 | 57.8 |

Note on the "sig" column: B and E reach p<0.05 in the *negative*
direction — they are significantly **worse**, not better. No config is
significantly *better* than baseline by the paired t-test; Config I is the
strongest (every seed improved, Wilcoxon p at its n=5 floor, t-p held
back only by per-seed delta spread).

## Construction path of the best model

baseline 76.17  →  (unfreeze l2) A 76.56  →  (focal γ=2) D 77.14  →  (TTA) **I 78.41**

Each accepted step is a single-factor change carried forward from the
previous winner. Rejected branches: full fine-tune (B, overfits),
weighted CE (C, inert on a balanced train set), EfficientNet-B4 (E,
−7 pp), ViT-B/16 (F), longer training (G), cosine (H).

## Best configuration

**Config I** = ResNet50 (layer2+3+4 unfrozen) + classical bridge →
concat fusion with a 4-qubit / depth-3 VQC + focal loss (γ=2) +
test-time augmentation (horizontal/vertical-flip averaging at inference).

| Metric | Config I | Corrected baseline | Retracted (leaked) |
|---|---:|---:|---:|
| Test accuracy | **78.41% ± 0.74** | 76.17% ± 1.91 | 94.57% |
| Macro F1 | **0.804** | 0.774 | 0.946 |
| Melanoma recall | 67.0% ± 6.6 | 63.0% | — |
| akiec / df / vasc recall | 57.8 / 84.4 / 87.1 | 52.4 / 84.4 / 91.4 | — |

**Highest honest accuracy reached: 78.41% ± 0.74.** This is ~2.2 pp above
the corrected baseline and ~16 pp below the retracted, leakage-inflated
94.57%.

## Honest conclusions for the manuscript

1. The achievable leakage-free accuracy with the full optimisation effort
   is **~78.4%**, not 94.57%.
2. Of every lever tried, only **TTA** (a free inference-time trick)
   robustly improves all five seeds. Focal loss helps melanoma recall
   (+4 pp) but not overall accuracy significantly. Deeper fine-tuning,
   class weighting, alternate backbones (EfficientNet-B4, ViT-B/16),
   longer training, and cosine scheduling did **not** help; two of them
   significantly hurt.
3. EfficientNet-B4, run through the identical hybrid pipeline on the
   corrected split, scores **69.1%** — well below the ResNet50 hybrid.
   The literature EFFNet 94.96% used a different, non-lesion-grouped
   protocol and is not directly comparable.
4. The rare classes akiec/df remain the weak points and are not fixed by
   any lever here; report their per-class metrics with Wilson CIs.

## Integrity confirmation (STRICT RULES)

- The **test set was never changed**: identical 517 lesion-level original
  images (`splits_v2/test_originals.json`) in every config, A through I.
- The **evaluation procedure was never changed**: argmax over the same 7
  classes; TTA (Config I) averages softmax over input flips at inference
  only — it does not touch training, the split, or the labels.
- **Augmentation stayed training-only**, from `dataset_augmented2/`
  (training originals + their augmented copies). Val/test are
  un-augmented originals from `dataset_raw/`.
- **No seed was cherry-picked**: every number is mean ± std over the same
  five seeds (13/21/42/87/100); per-seed values are in each
  `<config>/seed_<s>/metrics.json`.
- All gains are **architecture / training / inference only**.

## Artefacts

- Per-config: `<config>/seed_<s>/{config.json, metrics.json, cm_seed<s>.png,
  report_seed<s>.txt}`, `<config>/aggregate.json`.
- Step reports: `REPORT_step3.1.md` … `REPORT_step3.4.md`, this file,
  master table `summary.md`.
- Code: `models/hybrid_configurable.py`, `run_config.py`,
  `aggregate_task3.py`, `tta_eval.py`.

STOP — Task 3 complete. Awaiting instructions.
