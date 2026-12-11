"""
Step 1 verification: quantify how many ORIGINAL HAM10000 image IDs appear in
more than one of (train, val, test) under the EXISTING load_balanced_offline()
splitter.

Filenames in dataset_augmented/<class>/ follow the pattern
    aug_<N>_<ORIGINAL_ID>.jpg
where <ORIGINAL_ID> is the source HAM10000 image_id (e.g. ISIC_0025302).
"""
import os, sys, re, json, random
from collections import defaultdict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from configs.base_config import (
    DATA_DIR_AUG, CLASS_NAMES, NV_CLASS_INDEX,
    TARGET_SAMPLES_PER_CLASS, SEED,
)

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_INDICES_PATH = os.path.join(REPO_ROOT, "data", "test_indices.json")

AUG_PREFIX = re.compile(r"^aug_\d+_(.+)\.(jpe?g|png|bmp|tiff)$", re.IGNORECASE)


def extract_original_id(filename: str) -> str:
    """aug_123_ISIC_0025302.jpg  ->  ISIC_0025302
    If pattern does not match (e.g. an un-augmented original was placed in the
    augmented folder), fall back to the stem so the file is still tracked."""
    m = AUG_PREFIX.match(filename)
    if m:
        return m.group(1)
    return os.path.splitext(filename)[0]


def reproduce_offline_split():
    """Replicate load_balanced_offline()'s split logic EXACTLY so the audit
    reports the split this codebase actually uses, without invoking torch."""
    all_samples = []  # (path, label, filename)
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(DATA_DIR_AUG, cls_name)
        files = sorted(os.listdir(cls_dir))
        if cls_idx == NV_CLASS_INDEX and len(files) > TARGET_SAMPLES_PER_CLASS:
            rng = random.Random(SEED)
            files = rng.sample(files, TARGET_SAMPLES_PER_CLASS)
        for fname in files:
            all_samples.append((os.path.join(cls_dir, fname), cls_idx, fname))

    n = len(all_samples)
    indices = list(range(n))
    rng = random.Random(SEED)
    rng.shuffle(indices)

    n_test = int(n * 0.10)

    # Re-use any saved test_indices.json — that is what the live pipeline does
    if os.path.exists(TEST_INDICES_PATH):
        with open(TEST_INDICES_PATH) as f:
            saved = json.load(f)
        test_idx = saved["test_indices"]
        remaining = [i for i in indices if i not in set(test_idx)]
        used_saved = True
    else:
        test_idx = indices[:n_test]
        remaining = indices[n_test:]
        used_saved = False

    n_val = int(len(remaining) * (0.20 / 0.90))
    val_idx = remaining[:n_val]
    train_idx = remaining[n_val:]

    return all_samples, train_idx, val_idx, test_idx, used_saved


def main():
    all_samples, train_idx, val_idx, test_idx, used_saved = reproduce_offline_split()
    n = len(all_samples)

    train_set, val_set, test_set = set(train_idx), set(val_idx), set(test_idx)
    assert train_set.isdisjoint(val_set) and train_set.isdisjoint(test_set) \
           and val_set.isdisjoint(test_set), "Index sets overlap (sanity check failed)."

    # Map original_id -> set of splits it appears in
    orig_to_splits = defaultdict(set)
    orig_to_files  = defaultdict(list)

    for idx, (_path, _label, fname) in enumerate(all_samples):
        oid = extract_original_id(fname)
        if idx in train_set:
            sp = "train"
        elif idx in val_set:
            sp = "val"
        elif idx in test_set:
            sp = "test"
        else:
            continue  # nv samples dropped before split
        orig_to_splits[oid].add(sp)
        orig_to_files[oid].append((sp, fname))

    n_orig = len(orig_to_splits)
    multi  = {o: s for o, s in orig_to_splits.items() if len(s) > 1}
    pair_counts = defaultdict(int)
    for o, sp in multi.items():
        key = tuple(sorted(sp))
        pair_counts[key] += 1

    train_test = sum(1 for s in multi.values() if {"train", "test"}.issubset(s))
    train_val  = sum(1 for s in multi.values() if {"train", "val"}.issubset(s))
    val_test   = sum(1 for s in multi.values() if {"val",   "test"}.issubset(s))
    all_three  = sum(1 for s in multi.values() if s == {"train", "val", "test"})

    leaked_aug_files = sum(len(orig_to_files[o]) for o in multi)

    # ── Print report ────────────────────────────────────────────────────
    print("=" * 70)
    print("DATA LEAKAGE AUDIT — load_balanced_offline() (existing pipeline)")
    print("=" * 70)
    print(f"used_saved test_indices.json : {used_saved}")
    print(f"total augmented samples      : {n}")
    print(f"  train / val / test         : {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
    print(f"distinct original IDs        : {n_orig}")
    print(f"originals in >1 split (LEAK) : {len(multi)}")
    print(f"  straddle train<->test      : {train_test}")
    print(f"  straddle train<->val       : {train_val}")
    print(f"  straddle val<->test        : {val_test}")
    print(f"  in all three splits        : {all_three}")
    print(f"augmented files implicated   : {leaked_aug_files}")
    print()

    verdict = "FAIL — data leakage present" if multi else "PASS — no leakage"
    print(f"VERDICT: {verdict}")

    # ── Save JSON report ────────────────────────────────────────────────
    report = {
        "loader": "load_balanced_offline",
        "split_sizes": {
            "train": len(train_idx),
            "val":   len(val_idx),
            "test":  len(test_idx),
            "total": n,
        },
        "distinct_originals": n_orig,
        "originals_in_multiple_splits": len(multi),
        "straddle_train_test": train_test,
        "straddle_train_val":  train_val,
        "straddle_val_test":   val_test,
        "in_all_three_splits": all_three,
        "augmented_files_implicated": leaked_aug_files,
        "verdict": "FAIL" if multi else "PASS",
    }
    out_path = os.path.join(OUT_DIR, "leakage_report_before.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved -> {out_path}")

    # Sample of leaks for the response letter
    if multi:
        sample = []
        for oid in list(multi)[:10]:
            sample.append({"original_id": oid,
                           "splits": sorted(orig_to_splits[oid]),
                           "files": orig_to_files[oid][:5]})
        sample_path = os.path.join(OUT_DIR, "leakage_examples_before.json")
        with open(sample_path, "w") as f:
            json.dump(sample, f, indent=2)
        print(f"Examples saved -> {sample_path}")

    sys.exit(0 if not multi else 1)


if __name__ == "__main__":
    main()
