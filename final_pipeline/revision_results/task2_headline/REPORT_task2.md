# Task 2 — Corrected Headline Result (lesion-level, 5 seeds)

Branch: `revision/task2-headline-regen`
Config: paper's final model unchanged except the loader —
`load_balanced_offline_v2` (lesion-level), concat fusion, no CLAHE,
offline augmentation, ResNet50 layer3+4 unfrozen, VQC 4 qubits / depth 3
(36 params), Adam 1e-4, ReduceLROnPlateau, early stop patience 5, 30
epochs max, batch 32. Seeds: **13, 21, 42, 87, 100**. Test set: **517**
original images (lesion-level, no augmentation, no leakage).

---

## The corrected headline

| Metric | Corrected (mean ± std, n=5) | Pre-correction (submitted) |
|---|---:|---:|
| **Test accuracy** | **76.17% ± 1.91** | **94.57%** *(leaked, image-pool split)* |
| Macro F1 | 0.7739 ± 0.0181 | 0.9465 *(leaked)* |
| Melanoma recall | 62.98% ± 5.31 | — |

**Plain statement:** once the data leakage is removed, the final model's
accuracy is **76.2% ± 1.9%**, not 94.57%. The submitted 94.57% was
inflated by **≈18.4 percentage points** because augmented copies of test
lesions appeared in training. The corrected number is the honest
performance of the *same* architecture and training protocol on a
leakage-free lesion-level split.

**Melanoma recall: 62.98% ± 5.31%** (pooled across seeds, 95% Wilson CI
**58.9–66.8%**). On 5 × 114 = 570 melanoma test instances this is a tight
interval — the ~63% melanoma recall is robust, and clinically this is the
most important and most sobering number: the corrected model misses about
1 in 3 melanomas.

---

## Per-seed

| Seed | Test acc | Macro F1 | Mel recall | Epochs (best) |
|---|---:|---:|---:|---:|
| 13 | 77.56% | 0.7882 | 62.28% | 13 (8) |
| 21 | 76.21% | 0.7692 | 67.54% | 13 (8) |
| 42 | 77.56% | 0.7856 | 61.40% | 19 (14) |
| 87 | 76.60% | 0.7821 | 68.42% | 15 (10) |
| 100 | 72.92% | 0.7442 | 55.26% | 11 (6) |

Seed variance is real but modest (acc range 72.9–77.6%); seed 100 is the
low outlier on both accuracy and melanoma recall. All runs early-stopped
(best epoch 6–14), unlike the leaked pipeline which improved to epoch 29
— consistent with the leaked pipeline having an easier (memorisable)
target.

---

## Per-class recall — pooled across seeds, Wilson 95% CI

| Class | Test n/seed | Recall mean±std | Recall pooled [95% CI] | Precision pooled [95% CI] |
|---|---:|---:|---:|---:|
| akiec ⚠ | 37 | 52.4 ± 7.0 | 52.4 [45.3–59.5] | 82.2 [74.3–88.1] |
| bcc | 52 | 87.3 ± 5.5 | 87.3 [82.7–90.8] | 73.2 [68.0–77.8] |
| bkl | 108 | 78.1 ± 4.7 | 78.1 [74.5–81.4] | 69.2 [65.4–72.7] |
| df ⚠ | 9 | 84.4 ± 6.1 | 84.4 [71.2–92.3] | 80.9 [67.5–89.6] |
| mel | 114 | 63.0 ± 5.3 | 63.0 [58.9–66.8] | 69.3 [65.2–73.1] |
| nv | 183 | 83.3 ± 1.4 | 83.3 [80.7–85.6] | 83.4 [80.8–85.6] |
| vasc ⚠ | 14 | 91.4 ± 3.2 | 91.4 [82.5–96.0] | 94.1 [85.8–97.7] |

Pooled CIs sum TP/support over all 5 seeds (5 × per-seed support).

### Stability of the rare classes

- **df (n=9/seed)** — recall **84.4%** but 95% CI spans **71–92%**
  (≈21 pp). Across seeds the value moves in 11 pp steps. **Cite the CI,
  not the point estimate.**
- **vasc (n=14/seed)** — recall **91.4%**, CI **82.5–96.0%** (≈14 pp).
  Looks strong but the interval is wide. **Cite the CI.**
- **akiec (n=37/seed)** — recall **52.4%**, CI **45.3–59.5%**. Borderline
  n; report with CI. This is a genuinely weak point of the corrected
  model (low akiec recall), not just small-sample noise.

The seed-to-seed std for df/vasc is small, but the small-sample Wilson
width is the binding constraint — point estimates for df, vasc, and akiec
should not be quoted without their intervals in the manuscript.

---

## What this means for the paper's central claim

1. The headline accuracy must change from 94.57% to **76.2% ± 1.9%**.
   Every comparison built on 94.57% (SOTA table, the "beats QDBNN
   93.6%" claim) no longer holds and must be revisited.
2. Differences of 0.28–1.43 pp previously treated as meaningful are
   inside this pipeline's seed std (±1.9 pp) — the multi-seed harness
   (Comment 3) is now clearly necessary for every comparison.
3. Melanoma recall ≈63% (CI 59–67%) is the headline clinical limitation
   and should be stated honestly.
4. All other offline-pipeline numbers (Phases 1–7) were produced on the
   leaked split and must be regenerated before any of them are cited.

---

## Acceptance check

- [x] 5 completed runs, each with `config.json` + seeded checkpoint
      (`seed_<s>/headline_seed<s>_best.pth`) + `metrics.json` +
      confusion matrix.
- [x] Aggregate table with mean ± std and pre/post-correction comparison
      (`headline_table.md`, `aggregate.json`).
- [x] Per-class Wilson CIs present for df, vasc, akiec (and all classes).

STOP — awaiting the full regeneration plan for Phases 1–7.
