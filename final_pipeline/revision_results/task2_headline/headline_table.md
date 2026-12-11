# Task 2 — Corrected Headline (lesion-level, multi-seed)

Seeds: [13, 21, 42, 87, 100]  |  Test set: 517 images (originals, lesion-level)

## Per-seed

| Seed | Test acc | Macro F1 | Mel recall | Epochs (best) |
|---|---:|---:|---:|---:|
| 13 | 77.56% | 0.7882 | 62.28% | 13 (8) |
| 21 | 76.21% | 0.7692 | 67.54% | 13 (8) |
| 42 | 77.56% | 0.7856 | 61.40% | 19 (14) |
| 87 | 76.60% | 0.7821 | 68.42% | 15 (10) |
| 100 | 72.92% | 0.7442 | 55.26% | 11 (6) |

## Headline (corrected) vs submitted

| Metric | Corrected (mean ± std, n=5) | Pre-correction (submitted) |
|---|---:|---:|
| Test accuracy | **76.17% ± 1.91** | 94.57% *(leaked, image-pool split)* |
| Macro F1 | 0.7739 ± 0.0181 | 0.9465 *(leaked)* |
| Melanoma recall | 62.98% ± 5.31 | — |

Pooled melanoma recall across all seeds: 62.98% (95% Wilson CI 58.9–66.8).

## Per-class recall — pooled across seeds with Wilson 95% CI

| Class | Test n/seed | Recall (mean±std) | Recall pooled [95% CI] | Precision pooled [95% CI] |
|---|---:|---:|---:|---:|
| akiec ⚠ | 37 | 52.4±7.0 | 52.4 [45.3–59.5] | 82.2 [74.3–88.1] |
| bcc | 52 | 87.3±5.5 | 87.3 [82.7–90.8] | 73.2 [68.0–77.8] |
| bkl | 108 | 78.1±4.7 | 78.1 [74.5–81.4] | 69.2 [65.4–72.7] |
| df ⚠ | 9 | 84.4±6.1 | 84.4 [71.2–92.3] | 80.9 [67.5–89.6] |
| mel | 114 | 63.0±5.3 | 63.0 [58.9–66.8] | 69.3 [65.2–73.1] |
| nv | 183 | 83.3±1.4 | 83.3 [80.7–85.6] | 83.4 [80.8–85.6] |
| vasc ⚠ | 14 | 91.4±3.2 | 91.4 [82.5–96.0] | 94.1 [85.8–97.7] |

⚠ = test support < 40/seed; cite CI, not point estimate.
