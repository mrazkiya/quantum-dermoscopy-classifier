# Task 1b — Lesion-level Split (supersedes Task 1's image_id split)

Branch: `revision/task1-leakage-fix`
Code commit (anticipated): tracks `data/splits_v2.py`,
`data/generate_augmented_v2.py`, `data/dataset.py`,
`revision_results/task1_leakage_audit/verify_v2.py`, this report.

---

## Why lesion_id, not image_id

HAM10000 holds **10 015 image_ids** across only **7 470 lesion_ids** —
several thousand image_ids are second / third photos of the *same* skin
lesion. Task 1's image_id-level split blocks augmentation leakage but
still allows two photos of one lesion to land in different splits, which
leaks at the lesion level. Task 1b moves the grouping unit to
`lesion_id` — the strictest leakage-safe protocol for HAM10000.

Verified property of the dataset before splitting: every lesion's images
share the same class label (0 cross-class lesions). Code defends against
the cross-class case (majority vote, log to `cross_class_lesions.json`)
even though it does not arise today.

---

## Preserved Task 1 artefacts

Renamed in place — no overwrites:

| Was | Now |
|---|---|
| `splits_v2/` | `splits_v2_imageid/` |
| `dataset_augmented2/` | `dataset_augmented2_imageid/` |
| `dataset_raw/`, `dataset_augmented/` | unchanged |

The new `splits_v2/` and `dataset_augmented2/` are the **lesion-level**
versions and are the only ones the loader uses.

---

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

- nv cap is **at the lesion level** (1 500 lesions); those 1 500 lesions
  carry 1 881 images, so the nv image count is slightly above 1 500.
- After the augmentation step (Task 1b-2) the training pool reaches
  **10 503 files / 1 500 per class** (nv is at 1 503 — no augmentation
  needed because the 1 200 training lesions already yield 1 503 images).

### Classes that need a Wilson 95 % CI in the paper

| Class | Test n | Note |
|---|---:|---|
| df | **9** | single misclassification = −11 pp recall |
| vasc | **14** | single misclassification ≈ −7 pp recall |
| akiec | 37 | borderline — CIs still advisable |

---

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

A lesion-level split *grew* the val/test image counts overall (because
each lesion partitions atomically — the floor on lesions tends to keep
more lesions in train+val and pushes whole-lesion image groups into
test), but it *shrunk* df's test set to 9. Lesion-level numbers will be
slightly more sensitive at the per-class level for rare classes, with no
loss of statistical validity at the dataset level.

---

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

Artefact: `leakage_report_after_lesion.json`,
`leakage_report_after_lesion.log`.

---

## Acceptance check status

- [x] `splits_v2/` and `dataset_augmented2/` are now lesion_id-based;
      image_id versions preserved under `splits_v2_imageid/` and
      `dataset_augmented2_imageid/`.
- [x] Step 1b-3 prints **PASS at both image_id and lesion_id levels**.
- [x] `load_balanced_offline_v2()` reads the new (lesion-level)
      manifest — no code change required (manifest file structure is
      identical).
- [x] `dataset_raw/` and `dataset_augmented/` untouched.

STOP — awaiting your regeneration plan for the downstream offline
experiments.
