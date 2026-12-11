# Revision Experiments — Consolidated Report

Hybrid Quantum–Classical Neural Network for Skin-Lesion Classification (HAM10000)

This document merges every revision sub-report into one record, in the order the
work was done: the data-leakage audit and corrected split (Task 1 / 1b), the
corrected headline result (Task 2), the honest improvement sweep (Task 3), the
fusion-strategy comparison on the corrected split (Phase 3), the reviewer-requested
experiments (Task 4), and the OLD-vs-NEW split-protocol comparison (Task 5).

Common protocol unless stated otherwise: lesion-level loader
`load_balanced_offline_v2`, concat fusion, VQC 4 qubits / depth 3 (36 params),
offline augmentation, ResNet50 backbone, 5 seeds **{13, 21, 42, 87, 100}**, test
set **517** original lesion-level images (no augmentation, no leakage).

---

## Executive summary

1. **Leakage found and fixed.** The submitted pipeline split an *augmented pool*,
   so augmented copies of test lesions appeared in training: 1 095 originals
   crossed split boundaries (511 train↔test). The corrected split groups on
   `lesion_id` (strictest HAM10000 protocol) → **0** cross-split leakage.
2. **Headline corrected.** On the leakage-free split the same model scores
   **76.17% ± 1.91**, not the submitted **94.57%** — an inflation of ≈18.4 pp.
   Melanoma recall is **63.0%** (the model misses ~1 in 3 melanomas).
3. **Honest ceiling ~78.4%.** A full single-factor optimisation sweep reached
   **Config I = 78.41% ± 0.74** (ResNet50 l2+3+4 + focal γ=2 + concat-VQC + TTA).
   Only TTA robustly helped all seeds; focal loss helped melanoma recall (+4 pp).
   Deeper fine-tuning, class weighting, EfficientNet-B4, ViT-B/16, longer
   training, and cosine scheduling did not help (two significantly hurt).
4. **Quantum branch is not the driver.** A parameter-matched 36-param MLP is
   statistically indistinguishable from the VQC (+0.27 pp, p=0.81). Concat fusion
   ties weighted fusion and beats no-fusion by ~20 pp.
5. **Trainability is sound.** The barren-plateau diagnostic (corrected metric)
   shows depth does not drive a plateau; qubit count does (exponential decay);
   depolarizing noise p=0.01 does not shift the operating point.

---

## Table of contents

- [Task 1 — Data-leakage audit & corrected split (image_id)](#task-1--data-leakage-audit--corrected-split-manifest)
- [Task 1b — Lesion-level split (supersedes Task 1)](#task-1b--lesion-level-split-supersedes-task-1s-image_id-split)
- [Task 2 — Corrected headline result](#task-2--corrected-headline-result-lesion-level-5-seeds)
- [Task 3 — Honest improvement sweep (Steps 3.1–3.5)](#task-3--honest-improvement-sweep)
- [Phase 3 — Fusion-strategy comparison (lesion-level)](#phase-3--fusion-strategy-comparison-lesion-level)
- [Task 4 — Reviewer-requested experiments](#task-4--reviewer-requested-experiments)
- [Task 5 — OLD vs NEW split-protocol comparison](#task-5--old-vs-new-split-protocol-comparison)

---

# Task 1 — Data Leakage Audit & Corrected Split Manifest

Branch: `revision/task1-leakage-fix`
Reference commit (untouched code): `1041f6a — Pre-revision reference state`
Backup of pre-revision tree: `D:\thesis\final_pipeline_backup_pre_revision\`

## Step 1 — Leak in the existing pipeline (`load_balanced_offline()`)

Audited the live split (`data/test_indices.json` honoured, `SEED=42`, nv
downsampled to 1500 augmented files before shuffle).

| Quantity | Value |
|---|---:|
| Total augmented samples | 10 500 |
| Split sizes (train / val / test) | 7 350 / 2 100 / 1 050 |
| Distinct original HAM10000 image_ids | 4 810 |
| **Originals appearing in > 1 split (LEAK)** | **1 095** |
| ↳ straddle train ↔ test | 511 |
| ↳ straddle train ↔ val | 825 |
| ↳ straddle val ↔ test | 335 |
| ↳ in all three splits | 288 |
| Augmented files implicated by leakage | 5 858 |

**Verdict: FAIL.** ~22.8 % of original images cross at least one split boundary;
511 originals (10.6 %) have copies in both train and test.

Artefacts: `leakage_report_before.json`, `leakage_examples_before.json`,
`leakage_report_before.log`.

## Step 2 — Corrected split manifest (`splits_v2/`)

Stratified per-class 80 / 10 / 10 split decided on **HAM10000 image_ids** *before*
any augmentation. nv capped to 1500 originals at the image_id level. Seed 42
recorded in each manifest's `_meta` block.

| Class | Originals | Train | Val | Test |
|------:|---------:|------:|----:|----:|
| akiec | 327 | 261 | 32 | 34 |
| bcc   | 514 | 411 | 51 | 52 |
| bkl   | 1 099 | 879 | 109 | 111 |
| df    | 115 | 92 | 11 | **12** |
| mel   | 1 113 | 890 | 111 | 112 |
| nv    | 1 500 *(capped)* | 1 200 | 150 | 150 |
| vasc  | 142 | 113 | 14 | **15** |
| **TOTAL** | **4 810** | **3 846** | **478** | **486** |

Files: `splits_v2/{train,val,test}_originals.json`, `splits_v2/counts.json`.

## Step 3 — `dataset_augmented2/` (training originals only)

Generation pipeline reproduces `MNIST10000/data.ipynb` exactly:

```
RandomHorizontalFlip(p=0.5)
RandomVerticalFlip(p=0.5)
RandomRotation(degrees=45)
ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)
```

For each class, training originals are copied as `{image_id}.jpg` and augmented
copies are added as `aug_<N>_<ORIGINAL_ID>.jpg` (random source drawn only from the
same class's training originals) until the class reaches **1 500** files.

| Class | Train originals copied | Aug copies generated | Total in `dataset_augmented2/<class>/` |
|------:|----------------------:|--------------------:|-------------------------------------:|
| akiec | 261 | 1 239 | 1 500 |
| bcc   | 411 | 1 089 | 1 500 |
| bkl   | 879 | 621 | 1 500 |
| df    | 92  | 1 408 | 1 500 |
| mel   | 890 | 610 | 1 500 |
| nv    | 1 200 | 300 | 1 500 |
| vasc  | 113 | 1 387 | 1 500 |

Manifest: `dataset_augmented2/_generation_manifest.json` (seed = 42, 78 s).
`dataset_raw/` and `dataset_augmented/` are byte-for-byte unchanged.

## Step 4 — New loader: `load_balanced_offline_v2()`

Added to `data/dataset.py`, alongside (not replacing) the existing
`load_balanced_offline()`. Train pulls from `dataset_augmented2/`; val and test
pull originals directly from `dataset_raw/` using the `splits_v2/*.json`
manifests. Val and test are **stratified, not balanced** — sizes follow each
class's original count.

## Step 5 — Verification on the corrected pipeline

```
[Dataset v2] Offline (leakage-free) — train: 10500  val: 478  test: 486
======================================================================
DATA LEAKAGE AUDIT — load_balanced_offline_v2() (corrected pipeline)
======================================================================
distinct originals (train)   : 3846
distinct originals (val)     : 478
distinct originals (test)    : 486
originals in >1 split (LEAK) : 0
VERDICT: PASS
```

Artefact: `leakage_report_after.json`, `leakage_report_after.log`.

## Step 6 — Summary and flags

**Leakage fix delivered.** 1 095 → **0** cross-split originals. Original HAM10000
image_ids are the split unit; augmentation is generated only from the training
partition.

**Per-class test sizes** (originals, no augmentation):

| Class | Test n | Note |
|---|---:|---|
| akiec | 34 | ok |
| bcc   | 52 | ok |
| bkl   | 111 | ok |
| **df** | **12** | ⚠ tiny — every per-class metric needs a CI |
| mel   | 112 | ok — melanoma recall is well-posed |
| nv    | 150 | ok |
| **vasc** | **15** | ⚠ tiny — every per-class metric needs a CI |

Per-class recall on **df** (n=12) and **vasc** (n=15) will be unstable — single
misclassifications move the recall by 6–8 pp. Recommendation: in the revised
manuscript, report Wilson 95 % CIs on per-class precision / recall (or at least on
df and vasc), and resist headline claims based on their point estimates.

**Caveat outside this task's scope.** The HAM10000 metadata also exposes
`lesion_id`: 10 015 image_ids span 7 470 distinct lesions, so some lesions still
appear under multiple image_ids across splits even after this fix. The task
specified an image_id-level split; a stricter lesion-id-level split would shrink
the dataset further. → addressed in Task 1b.

**Downstream impact.** With a corrected split, every offline-pipeline number in
the paper (Phases 1–7, including the 94.57 % headline) must be regenerated against
`load_balanced_offline_v2()`. Online-pipeline numbers are unaffected.

### Acceptance check status

- [x] Step 0 — backup, git init, "Pre-revision reference state" commit, working on `revision/task1-leakage-fix`.
- [x] Step 1 — concrete leak count printed: **1 095 originals (FAIL)**.
- [x] Step 5 — `load_balanced_offline_v2()` printed **PASS**.
- [x] `splits_v2/` and `dataset_augmented2/` exist; `dataset_raw/` and `dataset_augmented/` untouched.

---

# Task 1b — Lesion-level Split (supersedes Task 1's image_id split)

Branch: `revision/task1-leakage-fix`
Tracks `data/splits_v2.py`, `data/generate_augmented_v2.py`, `data/dataset.py`,
`revision_results/task1_leakage_audit/verify_v2.py`.

## Why lesion_id, not image_id

HAM10000 holds **10 015 image_ids** across only **7 470 lesion_ids** — several
thousand image_ids are second / third photos of the *same* skin lesion. Task 1's
image_id-level split blocks augmentation leakage but still allows two photos of
one lesion to land in different splits, which leaks at the lesion level. Task 1b
moves the grouping unit to `lesion_id` — the strictest leakage-safe protocol for
HAM10000.

Verified property before splitting: every lesion's images share the same class
label (0 cross-class lesions). Code defends against the cross-class case (majority
vote, log to `cross_class_lesions.json`) even though it does not arise today.

## Preserved Task 1 artefacts (renamed in place — no overwrites)

| Was | Now |
|---|---|
| `splits_v2/` | `splits_v2_imageid/` |
| `dataset_augmented2/` | `dataset_augmented2_imageid/` |
| `dataset_raw/`, `dataset_augmented/` | unchanged |

The new `splits_v2/` and `dataset_augmented2/` are the **lesion-level** versions
and are the only ones the loader uses.

## Per-class breakdown — lesion-level split

| Class | Lesions | Images | Lesions train/val/test | **Images train/val/test** |
|---|---:|---:|---:|---:|
| akiec | 228 | 327 | 182 / 22 / 24 | 259 / 31 / **37** |
| bcc   | 327 | 514 | 261 / 32 / 34 | 407 / 55 / 52 |
| bkl   | 727 | 1 099 | 581 / 72 / 74 | 886 / 105 / 108 |
| **df** | 73 | 115 | 58 / 7 / 8 | 96 / 10 / **9** ⚠ |
| mel   | 614 | 1 113 | 491 / 61 / 62 | 887 / 112 / 114 |
| nv    | 1 500 *(capped)* | 1 881 | 1 200 / 150 / 150 | 1 503 / 195 / 183 |
| **vasc** | 98 | 142 | 78 / 9 / 11 | 114 / 14 / **14** ⚠ |
| **TOTAL** | **3 567** | **5 191** | **2 851 / 353 / 363** | **4 152 / 522 / 517** |

- nv cap is **at the lesion level** (1 500 lesions); those 1 500 lesions carry
  1 881 images, so the nv image count is slightly above 1 500.
- After augmentation the training pool reaches **10 503 files / 1 500 per class**
  (nv is at 1 503 — no augmentation needed).

### Classes that need a Wilson 95 % CI in the paper

| Class | Test n | Note |
|---|---:|---|
| df | **9** | single misclassification = −11 pp recall |
| vasc | **14** | single misclassification ≈ −7 pp recall |
| akiec | 37 | borderline — CIs still advisable |

## Comparison with Task 1 (image_id-level)

| | Task 1 (image_id) | Task 1b (lesion_id) | Δ |
|---|---:|---:|---:|
| Split unit | image_id | **lesion_id** | strictest |
| Training originals (unique images) | 3 846 | 4 152 | +306 |
| Augmented training files (~target) | 10 500 | 10 503 | +3 |
| Val images (originals) | 478 | 522 | +44 |
| Test images (originals) | 486 | 517 | +31 |
| Test image count: df | 12 | **9** | −3 ⚠ |
| Test image count: vasc | 15 | 14 | −1 |
| Test image count: nv | 150 | 183 | +33 |

A lesion-level split *grew* the val/test image counts overall but *shrank* df's
test set to 9. Lesion-level numbers are slightly more sensitive for rare classes,
with no loss of statistical validity at the dataset level.

## Verification (Step 1b-3)

```
[Dataset v2] Offline (leakage-free) — train: 10503  val: 522  test: 517

-- image_id level --
distinct image_ids (train/val/test): 4152 / 522 / 517
image_ids in >1 split (LEAK)       : 0   →  PASS

-- lesion_id level --
distinct lesion_ids (train/val/test): 2851 / 353 / 363
lesion_ids in >1 split (LEAK)       : 0   →  PASS

OVERALL VERDICT: PASS
```

Artefact: `leakage_report_after_lesion.json`, `leakage_report_after_lesion.log`.

### Acceptance check status

- [x] `splits_v2/` and `dataset_augmented2/` are now lesion_id-based; image_id versions preserved.
- [x] Step 1b-3 prints **PASS at both image_id and lesion_id levels**.
- [x] `load_balanced_offline_v2()` reads the new lesion-level manifest (no code change required).
- [x] `dataset_raw/` and `dataset_augmented/` untouched.

---

# Task 2 — Corrected Headline Result (lesion-level, 5 seeds)

Branch: `revision/task2-headline-regen`
Config: the paper's final model unchanged except the loader —
`load_balanced_offline_v2` (lesion-level), concat fusion, no CLAHE, offline
augmentation, ResNet50 layer3+4 unfrozen, VQC 4 qubits / depth 3 (36 params),
Adam 1e-4, ReduceLROnPlateau, early stop patience 5, 30 epochs max, batch 32.
Seeds **13, 21, 42, 87, 100**. Test set **517** original lesion-level images.

## The corrected headline

| Metric | Corrected (mean ± std, n=5) | Pre-correction (submitted) |
|---|---:|---:|
| **Test accuracy** | **76.17% ± 1.91** | **94.57%** *(leaked, image-pool split)* |
| Macro F1 | 0.7739 ± 0.0181 | 0.9465 *(leaked)* |
| Melanoma recall | 62.98% ± 5.31 | — |

**Plain statement:** once the data leakage is removed, the final model's accuracy
is **76.2% ± 1.9%**, not 94.57%. The submitted 94.57% was inflated by **≈18.4
percentage points** because augmented copies of test lesions appeared in training.

**Melanoma recall: 62.98% ± 5.31%** (pooled across seeds, 95% Wilson CI
**58.9–66.8%**). On 5 × 114 = 570 melanoma test instances this is a tight interval
— the ~63% melanoma recall is robust, and clinically this is the most important
and most sobering number: the corrected model misses about 1 in 3 melanomas.

## Per-seed

| Seed | Test acc | Macro F1 | Mel recall | Epochs (best) |
|---|---:|---:|---:|---:|
| 13 | 77.56% | 0.7882 | 62.28% | 13 (8) |
| 21 | 76.21% | 0.7692 | 67.54% | 13 (8) |
| 42 | 77.56% | 0.7856 | 61.40% | 19 (14) |
| 87 | 76.60% | 0.7821 | 68.42% | 15 (10) |
| 100 | 72.92% | 0.7442 | 55.26% | 11 (6) |

Seed variance is real but modest (acc range 72.9–77.6%); seed 100 is the low
outlier on both accuracy and melanoma recall. All runs early-stopped (best epoch
6–14), unlike the leaked pipeline which improved to epoch 29 — consistent with the
leaked pipeline having an easier (memorisable) target.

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

Pooled CIs sum TP/support over all 5 seeds. ⚠ = test support < 40/seed; cite CI,
not point estimate.

### Stability of the rare classes

- **df (n=9/seed)** — recall **84.4%** but 95% CI spans **71–92%** (≈21 pp). Across
  seeds the value moves in 11 pp steps. **Cite the CI, not the point estimate.**
- **vasc (n=14/seed)** — recall **91.4%**, CI **82.5–96.0%** (≈14 pp). Looks strong
  but the interval is wide. **Cite the CI.**
- **akiec (n=37/seed)** — recall **52.4%**, CI **45.3–59.5%**. Borderline n; a
  genuinely weak point of the corrected model, not just small-sample noise.

## What this means for the paper's central claim

1. The headline accuracy must change from 94.57% to **76.2% ± 1.9%**. Every
   comparison built on 94.57% (SOTA table, the "beats QDBNN 93.6%" claim) no
   longer holds and must be revisited.
2. Differences of 0.28–1.43 pp previously treated as meaningful are inside this
   pipeline's seed std (±1.9 pp) — the multi-seed harness is now clearly necessary
   for every comparison.
3. Melanoma recall ≈63% (CI 59–67%) is the headline clinical limitation and should
   be stated honestly.
4. All other offline-pipeline numbers (Phases 1–7) were produced on the leaked
   split and must be regenerated before any are cited.

### Acceptance check

- [x] 5 completed runs, each with `config.json` + seeded checkpoint + `metrics.json` + confusion matrix.
- [x] Aggregate table with mean ± std and pre/post-correction comparison (`headline_table.md`, `aggregate.json`).
- [x] Per-class Wilson CIs present for df, vasc, akiec (and all classes).

*(The standalone `headline_table.md` is a condensed duplicate of the per-seed and
per-class tables above and is fully represented here.)*

---

# Task 3 — Honest Improvement Sweep

Branch: `revision/task3-honest-improvement`
Baseline (Task 2, lesion-level, ResNet50 l3+4 + CE): **76.17% ± 1.91** (seeds
13/21/42/87/100). Every config uses the lesion-level loader, concat fusion, the
4-qubit/depth-3 VQC, offline augmentation, 5 seeds, 30 epochs. Significance =
paired t-test across the 5 shared seeds vs baseline (Wilcoxon as non-parametric
check). Test set (517) and eval procedure unchanged throughout.

## Step 3.1 — Deeper fine-tuning

| Config | Trainable | Acc mean±std | Δ vs base | 95% CI of Δ | paired t-p | Wilcoxon p | sig? | Macro F1 | mel rec | akiec rec |
|---|---:|---:|---:|---:|---:|---:|:--:|---:|---:|---:|
| baseline (T2, l34) | 23.1M | 76.17 ± 1.91 | — | — | — | — | — | 0.7739 | 63.0 | 52.4 |
| **A** — unfreeze l2+3+4 | 24.3M | **76.56 ± 1.02** | +0.39 | [−1.71, +2.48] | 0.736 | 0.875 | no | 0.7782 | 64.6 | 56.8 |
| B — full + discriminative LR | 24.6M | 72.84 ± 2.20 | −3.33 | [−4.04, −2.61] | **0.0008** | 0.063 | worse | 0.6967 | 60.5 | 49.7 |

(B: backbone LR 1e-5, head LR 1e-4, entire ResNet50 unfrozen.) Per-seed acc — A:
{76.98, 74.85, 76.40, 77.18, 77.37}; B: {73.69, 72.34, 74.27, 74.66, 69.25}.

- **A (unfreeze layer2)** is statistically indistinguishable from baseline (+0.39
  pp, CI straddles zero, t-p=0.74). Nudges akiec recall up (52.4 → 56.8) and
  tightens variance (±1.02 vs ±1.91), but is not a real accuracy gain.
- **B (full fine-tune)** is **significantly worse** (−3.33 pp, t-p=0.0008).
  Unfreezing the whole backbone overfits this small training set; discriminative
  LR did not rescue it.
- **Decision:** carry **Config A** forward.

## Step 3.2 — Class-imbalance handling (base = Config A; only loss changes)

| Config | Loss | Acc mean±std | Δ vs base | paired t-p | sig? | Macro F1 | mel rec | akiec rec | df | vasc |
|---|---|---:|---:|---:|:--:|---:|---:|---:|---:|---:|
| baseline (T2) | CE | 76.17 ± 1.91 | — | — | — | 0.7739 | 63.0 | 52.4 | 84.4 | 91.4 |
| A (3.1) | CE | 76.56 ± 1.02 | +0.39 | 0.736 | no | 0.7782 | 64.6 | 56.8 | 84.4 | 87.1 |
| C | weighted CE | 75.71 ± 2.36 | −0.46 | 0.801 | no | 0.7646 | 56.0 | 57.8 | 82.2 | 82.9 |
| **D** | **focal γ=2** | **77.14 ± 1.72** | **+0.97** | 0.565 | no | 0.7728 | **67.2** | 53.0 | 73.3 | 87.1 |

- **C (weighted CE)** is inert: the training pool is already balanced
  (~1500/class), so inverse-frequency weights are near-uniform. Melanoma recall
  *fell* to 56.0 (±9.8). Not worth carrying.
- **D (focal γ=2)** is best so far: highest accuracy (**77.14%**) and best
  **melanoma recall 67.2 ± 6.4** (+4.2 pp over baseline on the critical class). The
  accuracy gain is not significant (t-p=0.57); the melanoma-recall improvement is
  the meaningful, directionally sensible win. akiec/df not fixed by loss reweighting.
- **Decision:** carry **Config D** forward.

## Step 3.3 — Alternative backbones (Reviewer 2)

Loss = focal γ=2; fusion + VQC unchanged; new backbones unfrozen at last 4
stages/blocks; 224×224 input.

| Config | Backbone | Trainable | Acc mean±std | Δ vs base | paired t-p | sig? | Macro F1 | mel rec | akiec | df |
|---|---|---:|---:|---:|---:|:--:|---:|---:|---:|---:|
| baseline (T2) | ResNet50 | 23.1M | 76.17 ± 1.91 | — | — | — | 0.7739 | 63.0 | 52.4 | 84.4 |
| **D** (best) | ResNet50 + focal | 24.3M | **77.14 ± 1.72** | +0.97 | 0.565 | no | 0.7728 | **67.2** | 53.0 | 73.3 |
| E | EfficientNet-B4 + focal | 17.1M | 69.13 ± 2.07 | **−7.04** | **0.0008** | **worse** | 0.6618 | 57.2 | 48.1 | 53.3 |
| F | ViT-B/16 + focal | 28.7M | 74.27 ± 2.65 | −1.90 | 0.247 | no | 0.7241 | 64.4 | 49.7 | 66.7 |

- **EfficientNet-B4 (E)** is the clear loser: **−7.04 pp** (t-p=0.0008), macro F1
  collapses to 0.66. Caveat: B4's native resolution is 380×380 but this pipeline
  feeds 224×224 for an apples-to-apples comparison; even so it does not match
  ResNet50 here.
- **ViT-B/16 (F)** is closer (74.27%, NS) and matches ResNet50 on melanoma recall
  (64.4) but trails Config D on every metric and is slowest to train.
- **Note (Reviewer 2 / Comment 6):** run through the *same* hybrid pipeline on the
  corrected split, EfficientNet-B4 (69.1%) and ViT-B/16 (74.3%) both underperform
  the ResNet50 hybrid (77.1%). The literature EFFNet figure (94.96%) used a
  different, non-lesion-grouped protocol and is not directly comparable.
- **Decision:** carry **Config D (ResNet50 + focal)** forward.

## Step 3.4 — Training refinements (TTA is inference-only — no leakage)

| Config | Change | Acc mean±std | Δ vs base | paired t-p | Wilcoxon p | sig? | Macro F1 | mel rec |
|---|---|---:|---:|---:|---:|:--:|---:|---:|
| baseline (T2) | — | 76.17 ± 1.91 | — | — | — | — | 0.7739 | 63.0 |
| D (3.2) | focal | 77.14 ± 1.72 | +0.97 | 0.565 | 0.813 | no | 0.7728 | 67.2 |
| G | patience 10, 50 ep | 76.71 ± 1.29 | +0.54 | 0.675 | 0.813 | no | 0.7634 | 66.7 |
| H | cosine schedule | 74.74 ± 2.47 | −1.43 | 0.385 | 0.625 | no | 0.7381 | 67.4 |
| **I** | **TTA (flip-avg)** | **78.41 ± 0.74** | **+2.24** | 0.130 | 0.063 | borderline | **0.8041** | 67.0 |

- **G (longer patience / 50 epochs)** — no gain (NS); models already converge under
  patience 5.
- **H (cosine annealing)** — *worse* (−1.43 pp, ±2.47); without restarts cosine
  decays LR too aggressively for this short early-stopping regime.
- **I (TTA)** — the **only refinement that helps** and the best config of the whole
  sweep: **78.41% ± 0.74**, macro F1 **0.804**, lowest variance. Isolated TTA
  effect (I vs its own training run D): **+1.27 pp and ~half the seed std**, free at
  inference. Wilcoxon p=0.0625 means all five seeds improved (the n=5 floor).

## Step 3.5 — Master table & final summary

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

B and E reach p<0.05 in the *negative* direction (significantly **worse**). No
config is significantly *better* than baseline by the paired t-test; Config I is
the strongest (every seed improved).

### Construction path of the best model

```
baseline 76.17  →  (unfreeze l2) A 76.56  →  (focal γ=2) D 77.14  →  (TTA) I 78.41
```

Each accepted step is a single-factor change carried forward from the previous
winner. Rejected: full fine-tune (B), weighted CE (C), EfficientNet-B4 (E),
ViT-B/16 (F), longer training (G), cosine (H).

### Best configuration

**Config I** = ResNet50 (layer2+3+4 unfrozen) + classical bridge → concat fusion
with a 4-qubit/depth-3 VQC + focal loss (γ=2) + test-time augmentation
(horizontal/vertical-flip averaging at inference).

| Metric | Config I | Corrected baseline | Retracted (leaked) |
|---|---:|---:|---:|
| Test accuracy | **78.41% ± 0.74** | 76.17% ± 1.91 | 94.57% |
| Macro F1 | **0.804** | 0.774 | 0.946 |
| Melanoma recall | 67.0% ± 6.6 | 63.0% | — |
| akiec / df / vasc recall | 57.8 / 84.4 / 87.1 | 52.4 / 84.4 / 91.4 | — |

**Highest honest accuracy reached: 78.41% ± 0.74** — ~2.2 pp above the corrected
baseline and ~16 pp below the retracted, leakage-inflated 94.57%.

### Honest conclusions for the manuscript

1. The achievable leakage-free accuracy with full optimisation is **~78.4%**, not 94.57%.
2. Of every lever tried, only **TTA** robustly improves all five seeds. Focal loss
   helps melanoma recall (+4 pp) but not overall accuracy significantly. Deeper
   fine-tuning, class weighting, alternate backbones, longer training, and cosine
   scheduling did **not** help; two significantly hurt.
3. EfficientNet-B4 through the identical hybrid pipeline scores **69.1%** — the
   literature 94.96% used a different, non-lesion-grouped protocol.
4. Rare classes akiec/df remain weak and are not fixed by any lever here; report
   per-class metrics with Wilson CIs.

### Integrity confirmation (STRICT RULES)

- The **test set was never changed**: identical 517 lesion-level originals in every config A–I.
- The **evaluation procedure was never changed**: argmax over the same 7 classes; TTA averages softmax over input flips at inference only.
- **Augmentation stayed training-only**, from `dataset_augmented2/`; val/test are un-augmented originals.
- **No seed was cherry-picked**: every number is mean ± std over the same five seeds.
- All gains are **architecture / training / inference only**.

*(The standalone `summary.md` master table is identical to the Step 3.5 master
table above and is fully represented here.)*

---

# Phase 3 — Fusion-strategy comparison (lesion-level)

All variants trained on the lesion-level v2 split (4152 train / 522 val / 517
test, 0 image_id/lesion_id overlap), focal loss γ=2, plateau scheduler patience 5
/ 30 epochs, lr 1e-4, ResNet50 unfreeze=l234, VQC 4 qubits / depth 3, TTA
flip-averaging at inference (= Config I pattern). Concat = Config I (5 seeds,
reused as-is, **not** retrained).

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

n=5 Wilcoxon two-sided floor = 0.0625 (cannot be lower even if every seed moves
the same way).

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

**Reading:** concat and weighted fusion are statistically tied (−0.23 pp,
p=0.86); gated is slightly lower; removing fusion ("none") collapses by ~20 pp
with huge variance — fusion of the two branches is what matters, and concat is
the simplest top performer.

---

# Task 4 — Reviewer-requested experiments

Branch: `revision/task4-reviewer-experiments`
All training through the 5-seed harness, lesion-level loader, 517-image test set.

## Part A — Classical control for the quantum branch (Reviewer 1 / Comment 1)

Config I pipeline held fixed (ResNet50 layer2+3+4, focal γ=2, TTA, concat fusion);
only the second fusion branch changes. The classical branches receive the SAME
input the VQC receives (tanh(classical)·π) and emit the same 4-dim vector, so
concat fusion is byte-identical apart from the branch.

| Config | Second branch | Branch params | Acc mean±std | Macro F1 | Mel recall |
|---|---|---:|---:|---:|---:|
| Hybrid (VQC) | 4q / depth-3 StronglyEntangling | 36 | 78.41 ± 0.74 | 0.804 | 67.0 |
| J | MLP, parameter-matched | **36** | 78.14 ± 1.70 | 0.786 | 75.1 |
| K | MLP, classical | 292 | 77.33 ± 1.48 | 0.783 | 71.6 |

J's parameter count is exactly 36 (Linear(4,4)+Tanh+Linear(4,4,bias=False) = 20 +
16), matching the VQC.

Pairwise paired tests (seed-aligned, n=5):

| Comparison | Δacc (hybrid − classical) | 95% CI | paired t-p | Wilcoxon p |
|---|---:|---:|---:|---:|
| Hybrid vs J (36-param MLP) | +0.27 pp | [−1.84, +2.38] | 0.813 | 0.875 |
| Hybrid vs K (292-param MLP) | +1.08 pp | [−0.29, +2.45] | 0.196 | 0.313 |

Pooled per-class recall (Wilson 95% CI):

| Class | n/seed | Hybrid (VQC) [CI] | J (MLP-36) [CI] | K (MLP-292) [CI] |
|---|---:|---:|---:|---:|
| mel | 114 | 67.0 [63.1–70.8] | 75.1 [71.4–78.5] | 71.6 [67.7–75.1] |
| akiec | 37 | 57.8 [50.6–64.7] | 53.5 [46.3–60.6] | 59.5 [52.3–66.3] |
| df | 9 | 84.4 [71.2–92.3] | 77.8 [63.7–87.5] | 75.6 [61.3–85.8] |
| vasc | 14 | 87.1 [77.3–93.1] | 85.7 [75.7–92.1] | 88.6 [79.0–94.1] |

Per-seed accuracy — Hybrid: {78.14, 78.14, 77.76, 78.34, 79.69}; J: {78.72,
79.69, 78.72, 78.34, 75.24}; K: {76.40, 78.92, 77.95, 75.24, 78.14}.

**Reading:** the VQC is statistically indistinguishable from a parameter-matched
36-param MLP (+0.27 pp, p=0.81) and from the larger 292-param MLP (+1.08 pp,
p=0.20). The quantum branch is not the source of the model's performance. (Full
per-class precision+recall CIs in `partA_comparison.json`.)

## Part B — VQC gradient variance: offline vs online augmentation (Comment 5)

Config I hybrid trained under two conditions differing ONLY in augmentation mode
(offline = `dataset_augmented2/`; online = same training-split lesion originals
with the same flip/rot45/jitter pipeline applied fresh each step). 3 seeds each,
400 optimizer steps logged. On the exact `default.qubit` simulator the backprop
gradient equals the parameter-shift gradient.

| Metric | Offline | Online | Online / Offline |
|---|---:|---:|---:|
| Mean VQC grad L2 norm | 0.0435 | 0.0540 | 1.24× |
| Std of grad norm (over steps) | 0.0200 | 0.0248 | 1.24× |
| Mean within-step variance (across 36 params) | 6.21e-05 | 9.57e-05 | 1.54× |
| Mean across-seed variance of grad norm | 1.53e-04 | 3.75e-04 | 2.44× |

Final-step grad norm per seed: offline {0.032, 0.054, 0.068}; online {0.038,
0.029, 0.030}.

**Plain statement:** the data **supports** the direction of the "online
augmentation destabilises the VQC gradients" claim — online augmentation yields
higher per-step gradient variance (1.54×) and notably higher across-seed variance
of the gradient norm (2.44×). The magnitude is moderate, not extreme. Artifacts:
`gradvar_steps.csv`, `gradvar_summary.json`, `gradvar.png`.

## Part C — Noisy-simulator trainability sweep (Comment 2)

Barren-plateau diagnostic over 60 random inits × 3 seeds. Noisy = `default.mixed`
+ depolarizing channel (p=0.01) after every gate; cost = ⟨Z₀⟩; AngleEmbedding(Y) +
StronglyEntanglingLayers, parameter-shift gradients (float64).

**Metric correction.** The first version of this sweep estimated the gradient
variance from a *single* fixed weight component, `g[0,0,0]` — the first `Rz(φ)` on
the measured qubit 0. That component is a *structural zero at depth 1*: all three
rotations on the measured qubit and the trailing `Rz(ω)` on every wire commute
through to the ⟨Z₀⟩ measurement and have exactly zero gradient when there is only
one layer (verified numerically: the depth-1 4-qubit gradient vector has these six
components at ~1e-17, while non-degenerate components are ~1e-2). The resulting
~1e-33 depth-1 point was therefore a metric artifact, **not** a barren plateau.
The metric is now:

> **mean over ALL parameters** of each parameter's gradient variance across the
> random initialisations.

This averages out per-parameter degeneracies and is the standard barren-plateau
estimator. Diagnostic in `diagnose_gradmetric.py`; regenerated data/figure written
to NEW files (originals retained).

Depth sweep (4 qubits), all-parameter metric:

| Depth | Noiseless Var | Noisy Var | Noisy / Noiseless |
|---|---:|---:|---:|
| 1 | 1.642e-02 ± 1.1e-03 | 1.598e-02 ± 1.1e-03 | 0.973 |
| 2 | 1.252e-02 ± 1.5e-03 | 1.219e-02 ± 1.4e-03 | 0.974 |
| **3** | **2.318e-02 ± 1.1e-03** | **2.257e-02 ± 1.1e-03** | 0.974 |
| 5 | 2.189e-02 ± 1.2e-03 | 2.131e-02 ± 1.2e-03 | 0.974 |
| 7 | 2.606e-02 ± 2.8e-04 | 2.537e-02 ± 2.7e-04 | 0.974 |

Qubit sweep (depth 3), all-parameter metric:

| Qubits | Noiseless Var | Noisy Var | Noisy / Noiseless |
|---|---:|---:|---:|
| 2 | 7.569e-02 ± 8.7e-03 | 7.368e-02 ± 8.5e-03 | 0.974 |
| **4** | **2.318e-02 ± 1.1e-03** | **2.257e-02 ± 1.1e-03** | 0.974 |
| 6 | 4.395e-03 ± 1.7e-04 | 4.279e-03 ± 1.7e-04 | 0.974 |

For cross-reference, the three depth-sweep metrics side by side (noiseless):
single degenerate param `g[0,0,0]` = {6.3e-33, 7.24e-03, 1.15e-02, 1.72e-02,
1.44e-02}; single non-degenerate param `[0,2,1]` = {4.46e-02, 5.00e-02, 2.24e-02,
2.64e-02, 2.48e-02}; all-param mean (used above) = {1.64e-02, 1.25e-02, 2.32e-02,
2.19e-02, 2.61e-02}. Both the non-degenerate-param and all-param metrics remove the
depth-1 collapse.

**Plain statement:** with a non-degenerate metric, **depth does not drive a
plateau** — gradient variance is flat (~1.2e-2–2.6e-2) across depths 1–7. The
plateau is driven by **qubit count**: variance falls ~exponentially (7.57e-02 →
2.32e-02 → 4.40e-03 over 2 → 4 → 6 qubits, ≈ 3–5× per +2 qubits). The **4-qubit /
depth-3 operating point does not shift under noise** — noisy gradient variance
tracks the noiseless value within ~3% at *every* swept point (constant
noisy/noiseless ≈ 0.974). Depolarizing noise at p=0.01 leaves the trainability
landscape unchanged at this scale.

Artifacts (regenerated): `noise_sweep_fixed.csv`, `noise_sweep_fixed.json`,
`noise_sweep_fixed.png`, generated by `run_noise_sweep_fixed.py`. The original
single-component artifacts (`noise_sweep.*`) are retained for provenance.

---

# Task 5 — OLD vs NEW split-protocol comparison

Same 5 seeds (13/21/42/87/100), same model code, same epochs/optimizer. The ONLY
difference per config is the split protocol.

- **OLD** = leaky augmented-pool split (`load_balanced_offline`, 1050-image test).
- **NEW** = lesion-level split (`load_balanced_offline_v2`, 517-image test).

NEW cells reused from Task 2 (baseline) and Task 4 Part A (I, J); same
harness/seeds.

## Accuracy / Macro F1 / Melanoma recall

| Config | Protocol | Test n | Acc mean±std | Macro F1 | Mel recall |
|---|---|---:|---:|---:|---:|
| Baseline (ResNet50 l3+4, VQC, CE) | OLD | 1050 | 87.45 ± 1.87 | 0.8753 | 75.5 |
| Baseline (ResNet50 l3+4, VQC, CE) | NEW | 517 | 76.17 ± 1.91 | 0.7739 | 63.0 |
| Config I (l2+3+4, focal, TTA, VQC) | OLD | 1050 | 89.20 ± 2.45 | 0.8925 | 76.6 |
| Config I (l2+3+4, focal, TTA, VQC) | NEW | 517 | 78.41 ± 0.74 | 0.8041 | 67.0 |
| Config J (l2+3+4, focal, TTA, MLP-36) | OLD | 1050 | 89.52 ± 2.00 | 0.8968 | 80.6 |
| Config J (l2+3+4, focal, TTA, MLP-36) | NEW | 517 | 78.14 ± 1.70 | 0.7855 | 75.1 |

## Per-seed accuracy (all cells)

| Config | Protocol | s13 | s21 | s42 | s87 | s100 |
|---|---|---:|---:|---:|---:|---:|
| Baseline (ResNet50 l3+4, VQC, CE) | OLD | 86.76 | 89.81 | 86.38 | 88.95 | 85.33 |
| Baseline (ResNet50 l3+4, VQC, CE) | NEW | 77.56 | 76.21 | 77.56 | 76.60 | 72.92 |
| Config I (l2+3+4, focal, TTA, VQC) | OLD | 91.62 | 89.33 | 90.95 | 85.33 | 88.76 |
| Config I (l2+3+4, focal, TTA, VQC) | NEW | 78.14 | 78.14 | 77.76 | 78.34 | 79.69 |
| Config J (l2+3+4, focal, TTA, MLP-36) | OLD | 90.00 | 91.52 | 88.10 | 91.14 | 86.86 |
| Config J (l2+3+4, focal, TTA, MLP-36) | NEW | 78.72 | 79.69 | 78.72 | 78.34 | 75.24 |

## Leakage audit (train↔test boundary)

| Protocol | Test images | image_ids crossing | lesion_ids crossing |
|---|---:|---:|---:|
| OLD (leaky) | 1050 | 511 | 570 |
| NEW (lesion-level) | 517 | 0 | 0 |

(OLD any-split crossings: 1095 image_ids, 1114 lesion_ids. NEW verified in Task
1b.)

**Reading:** the OLD→NEW drop is ~11 pp on every config (baseline 87.45 → 76.17;
Config I 89.20 → 78.41), confirming the leakage inflation is systematic and not
specific to one architecture. The relative ranking of configs is preserved across
protocols, but only the NEW (lesion-level) numbers are publishable.

---

*End of consolidated revision report. Source sub-reports: `task1_leakage_audit/REPORT.md`,
`task1_leakage_audit/REPORT_1b.md`, `task2_headline/REPORT_task2.md` (+ `headline_table.md`),
`task3_improvement/REPORT_step3.1–3.5_FINAL.md` (+ `summary.md`),
`phase3_fusion_lesionlevel/summary.md`, `task4_reviewer/REPORT_task4.md`,
`task5_protocol/REPORT_task5.md`.*
