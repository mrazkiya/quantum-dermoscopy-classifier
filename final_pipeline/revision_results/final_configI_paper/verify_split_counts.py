"""
READ-ONLY verification of split/augmentation counts for Algorithm 1.
No training, no re-split, no writes to any original artifact. Pulls numbers
from: the actual loader (load_balanced_offline_v2), splits_v2/ manifests,
and the on-disk dataset_augmented2/ files. Re-runs the dual-level leakage
check on the FINAL split used for Config I.
"""
import os, sys, re, json
from collections import defaultdict, Counter
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO_ROOT)
from configs.base_config import (CLASS_NAMES, DATA_DIR_RAW, TARGET_SAMPLES_PER_CLASS)
from data.dataset import load_balanced_offline_v2

SPLITS = os.path.join(REPO_ROOT, "splits_v2")
AUG2 = os.path.join(REPO_ROOT, "dataset_augmented2")
AUG_RE = re.compile(r"^aug_\d+_(.+)$", re.IGNORECASE)


def fname_to_origid(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    m = AUG_RE.match(stem)
    return m.group(1) if m else stem


# ---- pre-aug train originals + val/test from manifests ----
counts = json.load(open(os.path.join(SPLITS, "counts.json")))
gen = json.load(open(os.path.join(AUG2, "_generation_manifest.json")))

# ---- on-disk post-aug file counts (ground truth) ----
disk_post = {}
disk_orig = {}     # files that are NOT aug_*  (the copied originals)
for c in CLASS_NAMES:
    files = [f for f in os.listdir(os.path.join(AUG2, c)) if not f.startswith("_")]
    disk_post[c] = len(files)
    disk_orig[c] = sum(1 for f in files if not AUG_RE.match(os.path.splitext(f)[0]))

print(f"TARGET_SAMPLES_PER_CLASS = {TARGET_SAMPLES_PER_CLASS}\n")
print("Per-class counts  (BEFORE aug = training originals; AFTER aug = train pool)")
hdr = (f"  {'class':<6} {'pre_train':>9} {'aug_gen':>8} {'post_train':>10} "
       f"{'disk_post':>9} {'val':>4} {'test':>5}")
print(hdr); print("  " + "-" * (len(hdr) - 2))
tot = Counter()
for c in CLASS_NAMES:
    pre = counts[c]["images_train"]
    gen_c = gen["per_class"][c]
    aug_gen = gen_c["aug_generated"]
    post = gen_c["total_files"]
    val = counts[c]["images_val"]
    test = counts[c]["images_test"]
    print(f"  {c:<6} {pre:>9} {aug_gen:>8} {post:>10} {disk_post[c]:>9} {val:>4} {test:>5}")
    tot["pre"] += pre; tot["aug"] += aug_gen; tot["post"] += post
    tot["disk"] += disk_post[c]; tot["val"] += val; tot["test"] += test
print("  " + "-" * (len(hdr) - 2))
print(f"  {'TOTAL':<6} {tot['pre']:>9} {tot['aug']:>8} {tot['post']:>10} "
      f"{tot['disk']:>9} {tot['val']:>4} {tot['test']:>5}")

# consistency: manifest total_files vs disk
mismatch = [c for c in CLASS_NAMES if gen['per_class'][c]['total_files'] != disk_post[c]]
print(f"\n  manifest-vs-disk post-aug mismatch: {mismatch if mismatch else 'none'}")
# consistency: copied originals on disk == pre-aug training originals
orig_mismatch = [c for c in CLASS_NAMES if disk_orig[c] != counts[c]['images_train']]
print(f"  on-disk copied-originals vs manifest pre-aug mismatch: "
      f"{orig_mismatch if orig_mismatch else 'none'}")

# ---- the ACTUAL loader (no training) ----
print("\n== actual loader load_balanced_offline_v2() ==")
train_l, val_l, test_l, _ = load_balanced_offline_v2()
train_s, val_s, test_s = train_l.dataset.samples, val_l.dataset.samples, test_l.dataset.samples
print(f"  |D_train*| (post-aug pool) = {len(train_s)}")
print(f"  |D_val|                    = {len(val_s)}")
print(f"  |D_test|                   = {len(test_s)}")

# pre-aug train from loader: distinct source image_ids among NON-aug train files
train_orig_iids = {fname_to_origid(p) for p, _ in train_s
                   if not AUG_RE.match(os.path.splitext(os.path.basename(p))[0])}
print(f"  |D_train| (pre-aug, distinct training originals) = {len(train_orig_iids)}")

# ---- dual-level leakage check on the FINAL split ----
meta = pd.read_csv(os.path.join(DATA_DIR_RAW, "HAM10000_metadata.csv"))
iid_to_lid = dict(zip(meta["image_id"], meta["lesion_id"]))
samples = {"train": train_s, "val": val_s, "test": test_s}
per_iids = {sp: {fname_to_origid(p) for p, _ in sl} for sp, sl in samples.items()}
img_to_splits = defaultdict(set)
for sp, iids in per_iids.items():
    for i in iids:
        img_to_splits[i].add(sp)
img_multi = {i: s for i, s in img_to_splits.items() if len(s) > 1}

per_lids = {sp: {iid_to_lid[i] for i in iids if i in iid_to_lid}
            for sp, iids in per_iids.items()}
les_to_splits = defaultdict(set)
for sp, lids in per_lids.items():
    for l in lids:
        les_to_splits[l].add(sp)
les_multi = {l: s for l, s in les_to_splits.items() if len(s) > 1}

print("\n== dual-level leakage on FINAL split ==")
print(f"  distinct image_ids  train/val/test = "
      f"{len(per_iids['train'])} / {len(per_iids['val'])} / {len(per_iids['test'])}")
print(f"  image_ids in >1 split (LEAK)       = {len(img_multi)}  "
      f"-> {'PASS' if not img_multi else 'FAIL'}")
print(f"  distinct lesion_ids train/val/test = "
      f"{len(per_lids['train'])} / {len(per_lids['val'])} / {len(per_lids['test'])}")
print(f"  lesion_ids in >1 split (LEAK)      = {len(les_multi)}  "
      f"-> {'PASS' if not les_multi else 'FAIL'}")
print(f"\n  split_unit (counts.json _meta) = {counts['_meta']['split_unit']}")
print(f"  nv_cap_lesions                 = {counts['_meta']['nv_cap_lesions']}")
