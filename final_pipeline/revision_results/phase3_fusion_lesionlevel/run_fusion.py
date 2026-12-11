"""
Clean Phase 3 fusion-strategy comparison (lesion-level pipeline).

Reuses the existing Task 3 training loop (revision_results/task3_improvement/
run_config.py:train_one_seed) without modification. We swap ONLY the model
class via a monkey-patch, so the data path, optimizer, scheduler, early-stop,
TTA inference and metrics writer are byte-identical to Config D + I.

Reference held constant across all variants (= Config D + Config I's TTA):
  backbone resnet50, unfreeze l234, focal loss gamma=2, plateau scheduler,
  patience 5 / 30 epochs, lr 1e-4, 4-qubit / depth-3 StronglyEntanglingLayers
  VQC, bridge 2048->512->4 with dropout 0.3, TTA flip-averaging at inference.

Variants (concat is reused from Config I, not retrained):
  weighted  f = a * c + (1 - a) * q   a = sigmoid(scalar), init 0.5
  gated     f = g * c + (1 - g) * q   g = sigmoid(R^4), init 0.5
  none      f = q                      (quantum-only)

Order: weighted, gated, none — none last so an overnight overrun
degrades gracefully (quantum-only is the least critical comparison).

Usage:
  python run_fusion.py                          # all 3 variants, 5 seeds
  python run_fusion.py --variants weighted gated
  python run_fusion.py --seeds 13 21            # smoke test
"""
import os, sys, json, argparse, importlib.util

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TASK3_DIR = os.path.join(os.path.dirname(HERE), "task3_improvement")
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO_ROOT)

# Import run_config.py from its absolute path (it lives under task3_improvement/).
_spec = importlib.util.spec_from_file_location(
    "task3_run_config", os.path.join(TASK3_DIR, "run_config.py"))
run_config = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_config)

from models.hybrid_fusion_variants import HybridFusion
from data.dataset import load_balanced_offline_v2
from configs.base_config import BATCH_SIZE

SEEDS_DEFAULT = [13, 21, 42, 87, 100]
VARIANT_ORDER = ["weighted", "gated", "none"]
CONFIG_I_DIR = os.path.join(TASK3_DIR, "I_tta")


# ── Pre-run sanity ────────────────────────────────────────────────────────

def verify_splits_and_overlap(splits_dir, meta_csv):
    """Assert 4152/522/517 with 0 image_id AND lesion_id overlap."""
    expected_sizes = {"train": 4152, "val": 522, "test": 517}
    splits = {}
    for s in ("train", "val", "test"):
        with open(os.path.join(splits_dir, f"{s}_originals.json")) as f:
            payload = json.load(f)
        ids = []
        for k, v in payload.items():
            if k.startswith("_"):
                continue
            ids.extend(v)
        splits[s] = ids
    for s, n in expected_sizes.items():
        assert len(splits[s]) == n, (
            f"Split size mismatch: {s} has {len(splits[s])}, expected {n}")
    A, B, C = set(splits["train"]), set(splits["val"]), set(splits["test"])
    img_overlap = {"train_val": len(A & B), "train_test": len(A & C),
                   "val_test": len(B & C)}
    for k, v in img_overlap.items():
        assert v == 0, f"image_id overlap on {k}: {v}"

    df = pd.read_csv(meta_csv)
    img2lesion = dict(zip(df["image_id"], df["lesion_id"]))

    def lesions(ids):
        return set(img2lesion[i] for i in ids if i in img2lesion)
    La, Lb, Lc = lesions(splits["train"]), lesions(splits["val"]), lesions(splits["test"])
    les_overlap = {"train_val": len(La & Lb), "train_test": len(La & Lc),
                   "val_test": len(Lb & Lc)}
    for k, v in les_overlap.items():
        assert v == 0, f"lesion_id overlap on {k}: {v}"
    return {"sizes": {s: len(v) for s, v in splits.items()},
            "image_overlap": img_overlap,
            "lesion_overlap": les_overlap,
            "lesion_counts": {"train": len(La), "val": len(Lb), "test": len(Lc)}}


def confirm_config_i_rows(seeds):
    rows = []
    for s in seeds:
        mp = os.path.join(CONFIG_I_DIR, f"seed_{s}", "metrics.json")
        if not os.path.exists(mp):
            raise FileNotFoundError(f"Config I metrics missing: {mp}")
        with open(mp) as f:
            m = json.load(f)
        rows.append({
            "variant": "concat", "seed": s,
            "test_acc": m["test_accuracy"],
            "macro_f1": m["macro_f1"],
            "mel_recall": m["melanoma_recall"],
            "best_epoch": None,                      # I is inference-only
            "source": "config_I_tta_reused",
        })
    return rows


def sanity_print(seeds, variants):
    splits_dir = os.path.join(REPO_ROOT, "splits_v2")
    meta_csv = os.path.join(os.path.dirname(REPO_ROOT), "MNIST10000",
                            "dataset_raw", "HAM10000_metadata.csv")
    if not os.path.exists(meta_csv):
        # try alternate location
        alt = os.path.join(REPO_ROOT, "..", "MNIST10000", "dataset_raw",
                           "HAM10000_metadata.csv")
        meta_csv = os.path.abspath(alt)
    assert os.path.exists(meta_csv), f"HAM10000_metadata.csv not found at {meta_csv}"

    print("=" * 74)
    print("  Phase 3 fusion-strategy comparison — PRE-RUN SANITY")
    print("=" * 74)
    print(f"  loader            : load_balanced_offline_v2 (lesion-level, v2)")
    info = verify_splits_and_overlap(splits_dir, meta_csv)
    print(f"  split sizes       : train={info['sizes']['train']} "
          f"val={info['sizes']['val']} test={info['sizes']['test']}  (expected 4152/522/517)")
    print(f"  image_id overlap  : train/val={info['image_overlap']['train_val']} "
          f"train/test={info['image_overlap']['train_test']} "
          f"val/test={info['image_overlap']['val_test']}")
    print(f"  lesion_id overlap : train/val={info['lesion_overlap']['train_val']} "
          f"train/test={info['lesion_overlap']['train_test']} "
          f"val/test={info['lesion_overlap']['val_test']}")
    print(f"  lesion counts     : train={info['lesion_counts']['train']} "
          f"val={info['lesion_counts']['val']} test={info['lesion_counts']['test']}")
    print(f"  seeds             : {seeds}")
    print(f"  variants          : {variants} (concat reused from Config I, not retrained)")
    for v in variants:
        print(f"  out dir           : {os.path.join(HERE, v)}/seed_{{{','.join(map(str, seeds))}}}/")
    ci = confirm_config_i_rows(seeds)
    print(f"  Config I rows     : found 5/5 — concat arm = "
          f"{np.mean([r['test_acc'] for r in ci])*100:.2f}% mean")
    print(f"  reference config  : ResNet50 unfreeze=l234 | focal gamma=2 | plateau pat=5 / 30ep | "
          f"lr=1e-4 | VQC 4q-depth3 | TTA at inference (flip avg)")
    print(f"  device            : "
          f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print("=" * 74)
    return ci


# ── Variant-level config templates (3 files, derived from Config D) ────────

def write_variant_templates():
    d_cfg_path = os.path.join(TASK3_DIR, "D_focal_g2", "seed_13", "config.json")
    with open(d_cfg_path) as f:
        base = json.load(f)
    for v in VARIANT_ORDER:
        out_dir = os.path.join(HERE, v)
        os.makedirs(out_dir, exist_ok=True)
        tmpl = dict(base)
        tmpl["name"] = v
        tmpl["fusion"] = v
        tmpl["tta"] = True
        tmpl.pop("seed", None)
        tmpl.pop("trainable_params", None)
        tmpl["_note"] = (
            "Variant-level template — copied from D_focal_g2/seed_13/config.json "
            "with ONLY the fusion field changed (and tta=True). Per-seed config.json "
            "files in seed_*/ are written by the runner with the same fusion field.")
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(tmpl, f, indent=2)


# ── Model factory for the monkey-patch ────────────────────────────────────

def make_model_class(fusion_type):
    """Return a class that has the same __init__ signature run_config expects
    (backbone, unfreeze, second_branch) and forces fusion_type."""
    class _Fused(HybridFusion):
        def __init__(self, backbone="resnet50", unfreeze="l234",
                     second_branch="vqc", **kw):
            super().__init__(backbone=backbone, unfreeze=unfreeze,
                             second_branch=second_branch,
                             fusion_type=fusion_type)
    _Fused.__name__ = f"HybridFusion_{fusion_type}"
    return _Fused


def patch_seed_config_json(variant_dir, seed, fusion_type):
    """Overwrite the fusion field on the seed-level config.json written by
    run_config.train_one_seed (which hardcoded fusion='concat')."""
    p = os.path.join(variant_dir, f"seed_{seed}", "config.json")
    with open(p) as f:
        cfg = json.load(f)
    cfg["fusion"] = fusion_type
    cfg["name"] = os.path.basename(variant_dir)
    # leave second_branch + everything else exactly as run_config wrote it
    with open(p, "w") as f:
        json.dump(cfg, f, indent=2)


def train_variant(fusion_type, seeds, device):
    """Train one fusion variant across the requested seeds."""
    variant_dir = os.path.join(HERE, fusion_type)
    os.makedirs(variant_dir, exist_ok=True)
    print(f"\n{'#'*74}\n#  Variant: {fusion_type}\n{'#'*74}")

    # Monkey-patch the model class used by run_config.train_one_seed.
    saved = run_config.HybridConfigurable
    run_config.HybridConfigurable = make_model_class(fusion_type)
    try:
        for seed in seeds:
            args = argparse.Namespace(
                name=fusion_type,
                backbone="resnet50",
                unfreeze="l234",
                second_branch="vqc",
                loss="focal",
                gamma=2.0,
                scheduler="plateau",
                patience=5,
                epochs=30,
                discriminative_lr=None,
                tta=True,                  # TTA at final test eval (= Config I pattern)
                out_root=HERE,
                protocol="new",
                seeds=[seed],
            )
            run_config.train_one_seed(seed, args, device)
            patch_seed_config_json(variant_dir, seed, fusion_type)
    finally:
        run_config.HybridConfigurable = saved


# ── Driver ────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=VARIANT_ORDER,
                    choices=VARIANT_ORDER)
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS_DEFAULT)
    ap.add_argument("--skip-sanity", action="store_true",
                    help="(testing only) skip pre-run sanity assertions")
    args = ap.parse_args()

    # Enforce: run in the user-specified order, even if the CLI shuffled them
    variants = [v for v in VARIANT_ORDER if v in args.variants]

    if not args.skip_sanity:
        sanity_print(args.seeds, variants)
    write_variant_templates()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for v in variants:
        train_variant(v, args.seeds, device)
    print("\nAll requested variants done.")


if __name__ == "__main__":
    main()
