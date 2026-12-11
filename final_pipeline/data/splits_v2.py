"""
Build the leakage-free split manifest on HAM10000 **lesion_id**.

Why lesion_id and not image_id: HAM10000 has 10 015 image_ids but only
7 470 distinct lesions; a few thousand image_ids share a lesion_id (two
or more photos of the same skin lesion). An image_id-level split still
allows two photos of the same lesion to land in different splits, which
leaks at the lesion level. lesion_id-level splitting is the strictest
leakage-safe protocol for HAM10000.

Output: splits_v2/{train,val,test}_originals.json
  Each file: {class_name: [image_id, ...]} plus a "_meta" key with
  seed, lesion counts per split, and grouping info.

Procedure
  1. Map each lesion_id -> class. Lesions whose images span >1 class are
     assigned the majority class (and logged); HAM10000 has none today.
  2. nv lesions are capped to TARGET_SAMPLES_PER_CLASS at the LESION
     level (not image level), preserving the class-balancing intent.
  3. Per class, stratified 80 / 10 / 10 split of LESIONS (floor).
  4. Materialise the per-split lesion sets into image_id lists by
     looking up every image_id belonging to each lesion in the split.
"""
import os, sys, json, math, random
from collections import OrderedDict, Counter

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from configs.base_config import (
    DATA_DIR_RAW, CLASS_NAMES, NV_CLASS_INDEX,
    TARGET_SAMPLES_PER_CLASS, SEED,
)

SPLITS_DIR = os.path.join(REPO_ROOT, "splits_v2")


def _assign_lesion_class(df: pd.DataFrame):
    """Return dict lesion_id -> class. Lesions spanning multiple classes
    get the majority class; ties broken by lexicographic order. The list
    of conflicted lesions is returned alongside."""
    lesion_to_class = {}
    conflicts = []
    for lid, sub in df.groupby("lesion_id"):
        labels = sub["dx"].tolist()
        if len(set(labels)) == 1:
            lesion_to_class[lid] = labels[0]
        else:
            counts = Counter(labels).most_common()
            top = sorted([c for c, n in counts if n == counts[0][1]])
            chosen = top[0]
            lesion_to_class[lid] = chosen
            conflicts.append({"lesion_id": lid, "labels": labels, "chosen": chosen})
    return lesion_to_class, conflicts


def build_manifest(seed: int = SEED, cap_nv_lesions: int = TARGET_SAMPLES_PER_CLASS):
    meta_path = os.path.join(DATA_DIR_RAW, "HAM10000_metadata.csv")
    df = pd.read_csv(meta_path)

    lesion_to_class, conflicts = _assign_lesion_class(df)

    # lesion_id -> [image_id, ...]   (sorted for determinism)
    lesion_to_images = (df.groupby("lesion_id")["image_id"]
                          .apply(lambda s: sorted(s.tolist()))
                          .to_dict())

    # Group lesions by their assigned class
    lesions_by_class = {c: sorted(
        [lid for lid, cls in lesion_to_class.items() if cls == c]
    ) for c in CLASS_NAMES}

    # Cap nv at the LESION level
    nv_cls = CLASS_NAMES[NV_CLASS_INDEX]
    rng_cap = random.Random(seed)
    nv_lesions_full = lesions_by_class[nv_cls]
    if len(nv_lesions_full) > cap_nv_lesions:
        nv_lesions_capped = sorted(rng_cap.sample(nv_lesions_full, cap_nv_lesions))
    else:
        nv_lesions_capped = nv_lesions_full
    lesions_by_class[nv_cls] = nv_lesions_capped

    # ── Per-class 80 / 10 / 10 lesion split ──
    rng = random.Random(seed)
    splits_lesions = {"train": OrderedDict(), "val": OrderedDict(), "test": OrderedDict()}
    splits_images  = {"train": OrderedDict(), "val": OrderedDict(), "test": OrderedDict()}
    per_class_counts = OrderedDict()

    for cls in CLASS_NAMES:
        lids = list(lesions_by_class[cls])
        rng.shuffle(lids)
        n = len(lids)
        n_train = math.floor(0.8 * n)
        n_val   = math.floor(0.1 * n)
        train_lids = lids[:n_train]
        val_lids   = lids[n_train:n_train + n_val]
        test_lids  = lids[n_train + n_val:]

        def expand(lid_list):
            out = []
            for lid in lid_list:
                out.extend(lesion_to_images[lid])
            return sorted(out)

        train_iids = expand(train_lids)
        val_iids   = expand(val_lids)
        test_iids  = expand(test_lids)

        splits_lesions["train"][cls] = train_lids
        splits_lesions["val"][cls]   = val_lids
        splits_lesions["test"][cls]  = test_lids
        splits_images["train"][cls]  = train_iids
        splits_images["val"][cls]    = val_iids
        splits_images["test"][cls]   = test_iids

        per_class_counts[cls] = {
            "lesions_total":  n,
            "lesions_train":  len(train_lids),
            "lesions_val":    len(val_lids),
            "lesions_test":   len(test_lids),
            "images_train":   len(train_iids),
            "images_val":     len(val_iids),
            "images_test":    len(test_iids),
        }

    return splits_lesions, splits_images, per_class_counts, conflicts


def write_manifest(splits_lesions, splits_images, per_class_counts, conflicts,
                   out_dir=SPLITS_DIR, seed=SEED,
                   cap_nv_lesions=TARGET_SAMPLES_PER_CLASS):
    os.makedirs(out_dir, exist_ok=True)

    lesion_counts = {sp: {c: len(lids) for c, lids in splits_lesions[sp].items()}
                     for sp in ("train", "val", "test")}

    base_meta = {
        "seed": seed,
        "nv_cap_lesions": cap_nv_lesions,
        "split_ratio": "0.8 / 0.1 / 0.1 (floor on train and val)",
        "stratified_by": "class (dx)",
        "split_unit": "HAM10000 lesion_id",
        "source_metadata": "HAM10000_metadata.csv",
        "lesion_counts_per_split": lesion_counts,
        "cross_class_lesions": len(conflicts),
    }

    for split_name in ("train", "val", "test"):
        payload = {"_meta": base_meta, **splits_images[split_name]}
        path = os.path.join(out_dir, f"{split_name}_originals.json")
        with open(path, "w") as f:
            json.dump(payload, f, indent=2)

    totals = {
        "lesions_train": sum(c["lesions_train"] for c in per_class_counts.values()),
        "lesions_val":   sum(c["lesions_val"]   for c in per_class_counts.values()),
        "lesions_test":  sum(c["lesions_test"]  for c in per_class_counts.values()),
        "images_train":  sum(c["images_train"]  for c in per_class_counts.values()),
        "images_val":    sum(c["images_val"]    for c in per_class_counts.values()),
        "images_test":   sum(c["images_test"]   for c in per_class_counts.values()),
    }
    counts_payload = {"_meta": base_meta, **per_class_counts, "_totals": totals}
    with open(os.path.join(out_dir, "counts.json"), "w") as f:
        json.dump(counts_payload, f, indent=2)

    if conflicts:
        with open(os.path.join(out_dir, "cross_class_lesions.json"), "w") as f:
            json.dump(conflicts, f, indent=2)


def main():
    splits_lesions, splits_images, counts, conflicts = build_manifest()
    write_manifest(splits_lesions, splits_images, counts, conflicts)

    print("splits_v2 (lesion-level) manifest written ->", SPLITS_DIR)
    if conflicts:
        print(f"  ⚠ {len(conflicts)} lesion(s) span multiple classes — see cross_class_lesions.json")
    else:
        print("  no cross-class lesions detected")
    print()
    hdr = (f"{'class':<6}  {'les':>4}  {'l_tr':>4} {'l_v':>3} {'l_te':>4}   "
           f"{'img_tr':>6} {'img_v':>5} {'img_te':>6}")
    print(hdr); print("-" * len(hdr))
    for cls, c in counts.items():
        print(f"{cls:<6}  {c['lesions_total']:>4}  "
              f"{c['lesions_train']:>4} {c['lesions_val']:>3} {c['lesions_test']:>4}   "
              f"{c['images_train']:>6} {c['images_val']:>5} {c['images_test']:>6}")
    tot = {
        "les":    sum(c["lesions_total"] for c in counts.values()),
        "l_tr":   sum(c["lesions_train"] for c in counts.values()),
        "l_v":    sum(c["lesions_val"]   for c in counts.values()),
        "l_te":   sum(c["lesions_test"]  for c in counts.values()),
        "img_tr": sum(c["images_train"]  for c in counts.values()),
        "img_v":  sum(c["images_val"]    for c in counts.values()),
        "img_te": sum(c["images_test"]   for c in counts.values()),
    }
    print("-" * len(hdr))
    print(f"{'TOTAL':<6}  {tot['les']:>4}  "
          f"{tot['l_tr']:>4} {tot['l_v']:>3} {tot['l_te']:>4}   "
          f"{tot['img_tr']:>6} {tot['img_v']:>5} {tot['img_te']:>6}")


if __name__ == "__main__":
    main()
