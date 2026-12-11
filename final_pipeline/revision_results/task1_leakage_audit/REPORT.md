# Task 1 — Data Leakage Audit & Corrected Split Manifest

Branch: `revision/task1-leakage-fix`
Reference commit (untouched code): `1041f6a — Pre-revision reference state`
Backup of pre-revision tree: `D:\thesis\final_pipeline_backup_pre_revision\`

---

## Step 1 — Leak in the existing pipeline (`load_balanced_offline()`)

Audited the live split (`data/test_indices.json` honoured, `SEED=42`,
nv downsampled to 1500 augmented files before shuffle).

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

**Verdict: FAIL.** ~22.8 % of original images cross at least one split
boundary; 511 originals (10.6 %) have copies in both train and test.

Artefacts: `leakage_report_before.json`, `leakage_examples_before.json`,
`leakage_report_before.log`.

---

## Step 2 — Corrected split manifest (`splits_v2/`)

Stratified per-class 80 / 10 / 10 split decided on **HAM10000 image_ids**
*before* any augmentation. nv capped to 1500 originals at the image_id
level. Seed 42 recorded in each manifest's `_meta` block.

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

---

## Step 3 — `dataset_augmented2/` (training originals only)

Generation pipeline reproduces `MNIST10000/data.ipynb` exactly:

```
RandomHorizontalFlip(p=0.5)
RandomVerticalFlip(p=0.5)
RandomRotation(degrees=45)
ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1)
```

For each class, training originals are copied as `{image_id}.jpg` and
augmented copies are added as `aug_<N>_<ORIGINAL_ID>.jpg` (random source
drawn only from the same class's training originals) until the class
reaches **1 500** files.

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

---

## Step 4 — New loader: `load_balanced_offline_v2()`

Added to `data/dataset.py`, alongside (not replacing) the existing
`load_balanced_offline()`. Train pulls from `dataset_augmented2/`;
val and test pull originals directly from `dataset_raw/` using the
`splits_v2/*.json` manifests. Val and test are **stratified, not
balanced** — sizes follow each class's original count.

---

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

---

## Step 6 — Summary and flags

**Leakage fix delivered.** 1 095 → **0** cross-split originals. Original
HAM10000 image_ids are the split unit; augmentation is generated only
from the training partition.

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

Per-class recall on **df** (n=12) and **vasc** (n=15) will be unstable —
single misclassifications move the recall by 6–8 pp. Recommendation: in
the revised manuscript, report Wilson 95 % CIs on per-class precision /
recall (or at least on df and vasc), and resist headline claims based on
their point estimates.

**Caveat outside this task's scope.** The HAM10000 metadata also exposes
`lesion_id`: 10 015 image_ids span 7 470 distinct lesions, so some
lesions still appear under multiple image_ids across splits even after
this fix. The task specified an image_id-level split; a stricter
lesion-id-level split would shrink the dataset further (some lesions
have several images). Flagging for a possible follow-up only — not
implemented here.

**Downstream impact.** With a corrected split, every offline-pipeline
number in the paper (Phases 1–7, including the 94.57 % headline) must be
regenerated against `load_balanced_offline_v2()`. Online-pipeline
numbers are unaffected (that loader already splits on image_ids).

---

## Acceptance check status

- [x] Step 0 — backup, git init, "Pre-revision reference state" commit,
      working on `revision/task1-leakage-fix`.
- [x] Step 1 — concrete leak count printed: **1 095 originals (FAIL)**.
- [x] Step 5 — `load_balanced_offline_v2()` printed **PASS**.
- [x] `splits_v2/` and `dataset_augmented2/` exist; `dataset_raw/` and
      `dataset_augmented/` untouched.

STOP. Awaiting your instruction before any rerun of Tasks 2–6.
