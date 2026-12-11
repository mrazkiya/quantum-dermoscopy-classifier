"""
Step 1b verification: assert load_balanced_offline_v2() produces splits
with ZERO leakage at BOTH levels:
  - image_id level — no HAM10000 image_id is shared across splits.
  - lesion_id level — no HAM10000 lesion_id is shared across splits
    (i.e. no two photos of the same lesion straddle splits).

The image_id is recovered from each sample's filename:
  - 'aug_<N>_<ORIGINAL_ID>.jpg' -> <ORIGINAL_ID>   (training augs)
  - '<ORIGINAL_ID>.jpg'         -> <ORIGINAL_ID>   (training origs, val, test)

lesion_id comes from HAM10000_metadata.csv.
"""
import os, sys, re, json
from collections import defaultdict

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from configs.base_config import DATA_DIR_RAW
from data.dataset import load_balanced_offline_v2

OUT_DIR = os.path.dirname(os.path.abspath(__file__))

AUG_RE = re.compile(r"^aug_\d+_(.+)$", re.IGNORECASE)


def fname_to_origid(path: str) -> str:
    stem = os.path.splitext(os.path.basename(path))[0]
    m = AUG_RE.match(stem)
    return m.group(1) if m else stem


def main():
    train_l, val_l, test_l, _ = load_balanced_offline_v2()

    samples = {
        "train": train_l.dataset.samples,
        "val":   val_l.dataset.samples,
        "test":  test_l.dataset.samples,
    }

    # image_id -> set of splits
    img_to_splits = defaultdict(set)
    per_split_iids = {}
    for sp, slist in samples.items():
        iids = {fname_to_origid(p) for p, _ in slist}
        per_split_iids[sp] = iids
        for iid in iids:
            img_to_splits[iid].add(sp)
    img_multi = {i: s for i, s in img_to_splits.items() if len(s) > 1}

    # lesion_id -> set of splits (via image_id -> lesion_id map)
    meta = pd.read_csv(os.path.join(DATA_DIR_RAW, "HAM10000_metadata.csv"))
    iid_to_lid = dict(zip(meta["image_id"], meta["lesion_id"]))

    les_to_splits = defaultdict(set)
    per_split_lids = {}
    for sp, iids in per_split_iids.items():
        lids = {iid_to_lid[i] for i in iids if i in iid_to_lid}
        per_split_lids[sp] = lids
        for lid in lids:
            les_to_splits[lid].add(sp)
    les_multi = {l: s for l, s in les_to_splits.items() if len(s) > 1}

    def pair_breakdown(multi):
        out = {("train", "val"): 0, ("train", "test"): 0, ("val", "test"): 0,
               ("train", "val", "test"): 0}
        for s in multi.values():
            key = tuple(sorted(s))
            if key in out:
                out[key] += 1
        return out

    img_pairs = pair_breakdown(img_multi)
    les_pairs = pair_breakdown(les_multi)

    print("=" * 70)
    print("DATA LEAKAGE AUDIT — load_balanced_offline_v2() (lesion-level)")
    print("=" * 70)
    print(f"split sample sizes           : train={len(samples['train'])}  "
          f"val={len(samples['val'])}  test={len(samples['test'])}")
    print()
    print("-- image_id level --")
    print(f"distinct image_ids (train/val/test) : "
          f"{len(per_split_iids['train'])} / {len(per_split_iids['val'])} / "
          f"{len(per_split_iids['test'])}")
    print(f"image_ids in >1 split (LEAK)        : {len(img_multi)}")
    for k, v in img_pairs.items():
        print(f"  {'+'.join(k):<22}            : {v}")
    img_verdict = "PASS" if not img_multi else "FAIL"
    print(f"image_id verdict                    : {img_verdict}")
    print()
    print("-- lesion_id level --")
    print(f"distinct lesion_ids (train/val/test): "
          f"{len(per_split_lids['train'])} / {len(per_split_lids['val'])} / "
          f"{len(per_split_lids['test'])}")
    print(f"lesion_ids in >1 split (LEAK)       : {len(les_multi)}")
    for k, v in les_pairs.items():
        print(f"  {'+'.join(k):<22}            : {v}")
    les_verdict = "PASS" if not les_multi else "FAIL"
    print(f"lesion_id verdict                   : {les_verdict}")
    print()

    overall = "PASS" if (img_verdict == "PASS" and les_verdict == "PASS") else "FAIL"
    print(f"OVERALL VERDICT: {overall}")

    report = {
        "loader": "load_balanced_offline_v2",
        "split_unit": "HAM10000 lesion_id",
        "split_sample_sizes": {k: len(v) for k, v in samples.items()},
        "image_id_level": {
            "distinct_per_split": {k: len(v) for k, v in per_split_iids.items()},
            "image_ids_in_multiple_splits": len(img_multi),
            "pair_counts": {"+".join(k): v for k, v in img_pairs.items()},
            "verdict": img_verdict,
        },
        "lesion_id_level": {
            "distinct_per_split": {k: len(v) for k, v in per_split_lids.items()},
            "lesion_ids_in_multiple_splits": len(les_multi),
            "pair_counts": {"+".join(k): v for k, v in les_pairs.items()},
            "verdict": les_verdict,
        },
        "overall_verdict": overall,
    }
    out_path = os.path.join(OUT_DIR, "leakage_report_after_lesion.json")
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved -> {out_path}")

    sys.exit(0 if overall == "PASS" else 1)


if __name__ == "__main__":
    main()
