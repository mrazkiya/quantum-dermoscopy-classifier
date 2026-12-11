# Phase 3 fusion-strategy comparison (lesion-level)

All variants are trained on the lesion-level v2 split (4152 train / 522 val / 517 test, 0 image_id / lesion_id overlap), with focal loss gamma=2, plateau scheduler patience 5 / 30 epochs, lr 1e-4, ResNet50 unfreeze=l234, VQC 4 qubits / depth 3, and TTA flip-averaging applied at inference (= Config I pattern).
Concat = Config I (5 seeds, reused as-is, NOT retrained).

## Per-variant summary
| Variant | n | Acc mean±std (%) | Macro F1 | Mel recall |
|---|---:|---:|---:|---:|
| concat | 5 | 78.41 ± 0.74 | 0.8041 ± 0.0112 | 67.02 ± 6.58 |
| weighted | 5 | 78.18 ± 2.48 | 0.7985 ± 0.0163 | 72.81 ± 3.92 |
| gated | 5 | 76.56 ± 1.56 | 0.7679 ± 0.0242 | 73.68 ± 8.97 |
| none | 5 | 57.99 ± 13.07 | 0.5057 ± 0.2220 | 39.65 ± 36.78 |

## Significance vs concat (paired, same 5 seeds)
| Variant | Δ acc (pp) | 95% CI of Δ | paired t-p | Wilcoxon p |
|---|---:|---:|---:|---:|
| weighted | -0.23 | [-2.59, +2.12] | 0.8563 | 0.8125 |
| gated | -1.86 | [-3.40, -0.31] | 0.0783 | 0.1875 |
| none | -20.43 | [-31.95, -8.90] | 0.0255 | 0.0625 |

n=5 Wilcoxon two-sided floor = 0.0625 (can't be less even if every seed moves the same way).

## Best variant: **concat** — per-class Wilson 95% CI (pooled 517-set, 5 seeds)

| Class | Per-seed support | Pooled TP / support | Recall | 95% Wilson CI |
|---|---:|---:|---:|---:|
| akiec | 37 | 107/185 | 57.84% | [50.63, 64.72] |
| bcc | 52 | 227/260 | 87.31% | [82.71, 90.82] |
| bkl | 108 | 434/540 | 80.37% | [76.81, 83.50] |
| df | 9 | 38/45 | 84.44% | [71.22, 92.25] |
| mel | 114 | 382/570 | 67.02% | [63.06, 70.75] |
| nv | 183 | 778/915 | 85.03% | [82.57, 87.19] |
| vasc | 14 | 61/70 | 87.14% | [77.34, 93.09] |
