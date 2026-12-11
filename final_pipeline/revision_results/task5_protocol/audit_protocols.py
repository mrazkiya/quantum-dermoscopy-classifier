"""
Task 5 — train<->test leakage audit for the OLD protocol, at image_id AND
lesion_id level. NEW protocol is already verified leakage-free in Task 1b
(0 image_ids and 0 lesion_ids crossing); we restate it here for the table.

OLD split = load_balanced_offline(): dataset_augmented/ pool, nv capped to
1500, shuffle(seed=42), test = first 10%, val = next 22% of remainder,
train = rest, honouring the cached data/test_indices.json.
"""
import os, sys, re, json, random
from collections import defaultdict

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)
from configs.base_config import (
    DATA_DIR_AUG, DATA_DIR_RAW, CLASS_NAMES, NV_CLASS_INDEX,
    TARGET_SAMPLES_PER_CLASS, SEED,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_IDX = os.path.join(REPO_ROOT, "data", "test_indices.json")
AUG_RE = re.compile(r"^aug_\d+_(.+)\.(jpe?g|png)$", re.IGNORECASE)


def orig_id(fname):
    m = AUG_RE.match(fname)
    return m.group(1) if m else os.path.splitext(fname)[0]


def old_split():
    all_samples = []
    for ci, cls in enumerate(CLASS_NAMES):
        files = sorted(os.listdir(os.path.join(DATA_DIR_AUG, cls)))
        if ci == NV_CLASS_INDEX and len(files) > TARGET_SAMPLES_PER_CLASS:
            files = random.Random(SEED).sample(files, TARGET_SAMPLES_PER_CLASS)
        for fn in files:
            all_samples.append((fn, ci))
    n = len(all_samples)
    idx = list(range(n))
    random.Random(SEED).shuffle(idx)
    n_test = int(n * 0.10)
    with open(TEST_IDX) as f:
        test_idx = json.load(f)["test_indices"]
    test_set = set(test_idx)
    remaining = [i for i in idx if i not in test_set]
    n_val = int(len(remaining) * (0.20 / 0.90))
    val_idx = set(remaining[:n_val])
    train_idx = set(remaining[n_val:])
    return all_samples, train_idx, val_idx, test_set


def main():
    samples, tr, va, te = old_split()
    meta = pd.read_csv(os.path.join(DATA_DIR_RAW, "HAM10000_metadata.csv"))
    iid_to_lid = dict(zip(meta["image_id"], meta["lesion_id"]))

    img_split = defaultdict(set)
    les_split = defaultdict(set)
    for i, (fn, _) in enumerate(samples):
        sp = "train" if i in tr else ("test" if i in te else ("val" if i in va else None))
        if sp is None:
            continue
        oid = orig_id(fn)
        img_split[oid].add(sp)
        lid = iid_to_lid.get(oid)
        if lid is not None:
            les_split[lid].add(sp)

    img_tt = sum(1 for s in img_split.values() if {"train", "test"}.issubset(s))
    les_tt = sum(1 for s in les_split.values() if {"train", "test"}.issubset(s))
    img_any = sum(1 for s in img_split.values() if len(s) > 1)
    les_any = sum(1 for s in les_split.values() if len(s) > 1)

    report = {
        "OLD": {
            "test_images": len(te), "train_images": len(tr), "val_images": len(va),
            "distinct_image_ids": len(img_split), "distinct_lesion_ids": len(les_split),
            "image_ids_train_test": img_tt, "image_ids_any_cross": img_any,
            "lesion_ids_train_test": les_tt, "lesion_ids_any_cross": les_any,
        },
        "NEW": {
            "test_images": 517,
            "image_ids_train_test": 0, "lesion_ids_train_test": 0,
            "note": "verified in Task 1b (verify_v2.py): 0 image_ids and 0 lesion_ids cross any split",
        },
    }
    with open(os.path.join(OUT_DIR, "leakage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("OLD protocol (leaky augmented-pool split):")
    print(f"  test images               : {len(te)}")
    print(f"  image_ids train<->test    : {img_tt}  (any cross: {img_any})")
    print(f"  lesion_ids train<->test   : {les_tt}  (any cross: {les_any})")
    print("NEW protocol (lesion-level):")
    print(f"  test images               : 517")
    print(f"  image_ids train<->test    : 0  (verified Task 1b)")
    print(f"  lesion_ids train<->test   : 0  (verified Task 1b)")
    print(f"\nSaved -> {os.path.join(OUT_DIR, 'leakage_audit.json')}")


if __name__ == "__main__":
    main()
