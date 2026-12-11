"""
Dataset loading utilities.

Two loaders:
  load_balanced_offline() — loads pre-augmented data from data_augmented/
  load_balanced_online()  — loads raw images from data_raw/ with online augmentation

Both produce IDENTICAL test sets (same test_indices.json).
"""
import os, json, random
import numpy as np
import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler, Subset
import torchvision.transforms as T

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import (
    DATA_DIR_AUG, DATA_DIR_RAW, CLASS_NAMES, NUM_CLASSES,
    NV_CLASS_INDEX, TARGET_SAMPLES_PER_CLASS, BATCH_SIZE, SEED,
)
from data.transforms import val_transforms, offline_transforms


# ── Generic image-folder dataset ──────────────────────────────────────────

class SkinLesionDataset(Dataset):
    """Flat folder structure: root/<class_name>/<image.jpg>"""

    def __init__(self, samples, transform=None):
        """
        Args:
            samples: list of (path, label_int)
            transform: torchvision transform
        """
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


class SkinLesionRawDataset(Dataset):
    """Loads images from dataset_raw/ using the metadata CSV + two image folders."""

    def __init__(self, df, img_dirs, transform=None):
        """
        Args:
            df: DataFrame with columns ['image_id', 'dx']
            img_dirs: list of directories to search for images
            transform: torchvision transform
        """
        self.records = df.reset_index(drop=True)
        self.img_dirs = img_dirs
        self.transform = transform
        self.class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}

        # Build fast lookup: image_id → full path
        self._path_cache = {}
        for d in img_dirs:
            for fname in os.listdir(d):
                stem = os.path.splitext(fname)[0]
                self._path_cache[stem] = os.path.join(d, fname)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        row = self.records.iloc[idx]
        img_id = row["image_id"]
        label = self.class_to_idx[row["dx"]]
        path = self._path_cache.get(img_id)
        if path is None:
            raise FileNotFoundError(f"Image not found: {img_id}")
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


# ── Helper: set seeds ─────────────────────────────────────────────────────

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id):
    """Module-level (picklable on Windows spawn) DataLoader worker seeder.
    torch.initial_seed() returns the per-worker base seed derived from the
    DataLoader's generator, giving reproducible worker RNG."""
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ── Offline loader ─────────────────────────────────────────────────────────

def load_balanced_offline(
    data_dir=DATA_DIR_AUG,
    train_transform=None,
    val_transform=None,
    test_transform=None,
    batch_size=BATCH_SIZE,
    test_indices_path=None,
):
    """
    Load from pre-augmented folder (data_augmented/<class>/<img>).
    Downsamples 'nv' from 6705 → TARGET_SAMPLES_PER_CLASS.
    Splits 70 / 20 / 10 with SEED.
    Saves / loads test indices for reproducibility.

    Returns: train_loader, val_loader, test_loader, class_names
    """
    set_seed(SEED)

    if train_transform is None:
        train_transform = offline_transforms
    if val_transform is None:
        val_transform = val_transforms
    if test_transform is None:
        test_transform = val_transforms

    # Collect samples
    all_samples = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = os.path.join(data_dir, cls_name)
        files = sorted(os.listdir(cls_dir))
        if cls_idx == NV_CLASS_INDEX and len(files) > TARGET_SAMPLES_PER_CLASS:
            rng = random.Random(SEED)
            files = rng.sample(files, TARGET_SAMPLES_PER_CLASS)
        for fname in files:
            all_samples.append((os.path.join(cls_dir, fname), cls_idx))

    n = len(all_samples)
    indices = list(range(n))
    rng = random.Random(SEED)
    rng.shuffle(indices)

    # Test split (10 %)
    n_test = int(n * 0.10)

    # Determine test_indices_path
    if test_indices_path is None:
        test_indices_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "test_indices.json",
        )

    if os.path.exists(test_indices_path):
        with open(test_indices_path) as f:
            saved = json.load(f)
        test_idx = saved["test_indices"]
        remaining = [i for i in indices if i not in set(test_idx)]
    else:
        test_idx = indices[:n_test]
        remaining = indices[n_test:]
        os.makedirs(os.path.dirname(test_indices_path), exist_ok=True)
        with open(test_indices_path, "w") as f:
            json.dump({"test_indices": test_idx, "total_samples": n}, f, indent=2)

    # Val split (20 % of remaining → ~22 % of total, normalised later)
    n_val = int(len(remaining) * (0.20 / 0.90))
    val_idx = remaining[:n_val]
    train_idx = remaining[n_val:]

    # Build datasets
    train_samples = [all_samples[i] for i in train_idx]
    val_samples   = [all_samples[i] for i in val_idx]
    test_samples  = [all_samples[i] for i in test_idx]

    train_ds = SkinLesionDataset(train_samples, transform=train_transform)
    val_ds   = SkinLesionDataset(val_samples,   transform=val_transform)
    test_ds  = SkinLesionDataset(test_samples,  transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=4, pin_memory=True)

    print(f"[Dataset] Offline split — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")
    return train_loader, val_loader, test_loader, CLASS_NAMES


# ── Online loader ──────────────────────────────────────────────────────────

def load_balanced_online(
    data_dir_raw=DATA_DIR_RAW,
    train_transform=None,
    val_transform=None,
    test_transform=None,
    batch_size=BATCH_SIZE,
    test_indices_path=None,
    use_weighted_sampler=False,
):
    """
    Load from raw images (data_raw/) with online augmentation.
    Downsamples 'nv' to TARGET_SAMPLES_PER_CLASS.
    Uses IDENTICAL test indices as offline loader.

    Returns: train_loader, val_loader, test_loader, class_names
    """
    from data.transforms import online_train_transforms, online_val_transforms

    set_seed(SEED)

    if train_transform is None:
        train_transform = online_train_transforms
    if val_transform is None:
        val_transform = online_val_transforms
    if test_transform is None:
        test_transform = val_transforms

    # Load metadata
    meta_path = os.path.join(data_dir_raw, "HAM10000_metadata.csv")
    df = pd.read_csv(meta_path)

    img_dirs = [
        os.path.join(data_dir_raw, "HAM10000_images_part_1"),
        os.path.join(data_dir_raw, "HAM10000_images_part_2"),
    ]

    # Downsample nv
    nv_cls = CLASS_NAMES[NV_CLASS_INDEX]
    nv_df = df[df["dx"] == nv_cls].sample(
        n=TARGET_SAMPLES_PER_CLASS, random_state=SEED
    )
    other_df = df[df["dx"] != nv_cls]
    df_balanced = pd.concat([other_df, nv_df]).reset_index(drop=True)

    full_ds = SkinLesionRawDataset(df_balanced, img_dirs, transform=None)

    n = len(full_ds)
    indices = list(range(n))
    rng = random.Random(SEED)
    rng.shuffle(indices)
    n_test = int(n * 0.10)

    if test_indices_path is None:
        test_indices_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data",
            "test_indices_online.json",
        )

    if os.path.exists(test_indices_path):
        with open(test_indices_path) as f:
            saved = json.load(f)
        test_idx = saved["test_indices"]
        remaining = [i for i in indices if i not in set(test_idx)]
    else:
        test_idx = indices[:n_test]
        remaining = indices[n_test:]
        os.makedirs(os.path.dirname(test_indices_path), exist_ok=True)
        with open(test_indices_path, "w") as f:
            json.dump({"test_indices": test_idx, "total_samples": n}, f, indent=2)

    n_val = int(len(remaining) * (0.20 / 0.90))
    val_idx = remaining[:n_val]
    train_idx = remaining[n_val:]

    # Datasets with proper transforms
    train_samples = [(full_ds.records.iloc[i]["image_id"],
                      full_ds.records.iloc[i]["dx"]) for i in train_idx]
    val_samples   = [(full_ds.records.iloc[i]["image_id"],
                      full_ds.records.iloc[i]["dx"]) for i in val_idx]
    test_samples  = [(full_ds.records.iloc[i]["image_id"],
                      full_ds.records.iloc[i]["dx"]) for i in test_idx]

    class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}

    def _build_samples(pairs):
        path_cache = full_ds._path_cache
        return [(path_cache[img_id], class_to_idx[dx]) for img_id, dx in pairs]

    train_ds = SkinLesionDataset(_build_samples(train_samples), transform=train_transform)
    val_ds   = SkinLesionDataset(_build_samples(val_samples),   transform=val_transform)
    test_ds  = SkinLesionDataset(_build_samples(test_samples),  transform=test_transform)

    if use_weighted_sampler:
        labels = [s[1] for s in _build_samples(train_samples)]
        class_counts = np.bincount(labels, minlength=NUM_CLASSES).astype(float)
        class_weights = 1.0 / (class_counts + 1e-6)
        sample_weights = [class_weights[l] for l in labels]
        sampler = WeightedRandomSampler(sample_weights, num_samples=len(train_ds))
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                                  num_workers=4, pin_memory=True)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                                  num_workers=4, pin_memory=True)

    val_loader  = DataLoader(val_ds,  batch_size=batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=4, pin_memory=True)

    print(f"[Dataset] Online split — train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")
    return train_loader, val_loader, test_loader, CLASS_NAMES


# ── Offline loader v2 (LEAKAGE-FREE) ─────────────────────────────────────
#
# Splits are decided on ORIGINAL HAM10000 image_ids BEFORE any augmentation,
# via splits_v2/{train,val,test}_originals.json. The training pool is the
# pre-generated dataset_augmented2/ (training originals + their augmented
# copies), expanded to TARGET_SAMPLES_PER_CLASS per class. Val/test are
# served straight from dataset_raw/ with no augmentation; sizes are
# stratified (per-class proportional), NOT balanced.
#
# This loader is added alongside load_balanced_offline() — it does not
# replace or modify the original loader.

def load_balanced_offline_v2(
    aug2_dir=None,
    splits_dir=None,
    raw_dir=DATA_DIR_RAW,
    train_transform=None,
    val_transform=None,
    test_transform=None,
    batch_size=BATCH_SIZE,
    seed=SEED,
    num_workers=4,
):
    """
    Leakage-free offline loader.

    Train = dataset_augmented2/<class>/* (originals + augmented copies of
            TRAINING originals only).
    Val   = original images for IDs in splits_v2/val_originals.json,
            read from dataset_raw/.
    Test  = original images for IDs in splits_v2/test_originals.json,
            read from dataset_raw/.

    Returns: train_loader, val_loader, test_loader, class_names
    """
    import os as _os
    repo_root = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
    if aug2_dir is None:
        aug2_dir = _os.path.join(repo_root, "dataset_augmented2")
    if splits_dir is None:
        splits_dir = _os.path.join(repo_root, "splits_v2")

    set_seed(seed)

    if train_transform is None:
        train_transform = offline_transforms
    if val_transform is None:
        val_transform = val_transforms
    if test_transform is None:
        test_transform = val_transforms

    # Build a path index over raw images (used for val/test)
    raw_index = {}
    for sub in ("HAM10000_images_part_1", "HAM10000_images_part_2"):
        d = _os.path.join(raw_dir, sub)
        for fn in _os.listdir(d):
            if fn.lower().endswith(".jpg"):
                raw_index[_os.path.splitext(fn)[0]] = _os.path.join(d, fn)

    # ── Train: walk dataset_augmented2/ ──
    train_samples = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        cls_dir = _os.path.join(aug2_dir, cls_name)
        for fname in sorted(_os.listdir(cls_dir)):
            if fname.startswith("_"):     # skip _generation_manifest.json
                continue
            train_samples.append((_os.path.join(cls_dir, fname), cls_idx))

    # ── Val / Test: read manifest, materialise original paths ──
    def _load_split(manifest_name):
        with open(_os.path.join(splits_dir, manifest_name)) as f:
            payload = json.load(f)
        samples = []
        for cls_idx, cls_name in enumerate(CLASS_NAMES):
            for img_id in payload[cls_name]:
                path = raw_index.get(img_id)
                if path is None:
                    raise FileNotFoundError(f"Raw image missing: {img_id}")
                samples.append((path, cls_idx))
        return samples

    val_samples  = _load_split("val_originals.json")
    test_samples = _load_split("test_originals.json")

    train_ds = SkinLesionDataset(train_samples, transform=train_transform)
    val_ds   = SkinLesionDataset(val_samples,   transform=val_transform)
    test_ds  = SkinLesionDataset(test_samples,  transform=test_transform)

    # Reproducible shuffling: dedicated generator + per-worker seeding so a
    # given seed reproduces the same epoch order. The split itself is fixed
    # by the manifest and does not depend on this seed.
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              generator=g, worker_init_fn=_seed_worker)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True,
                              worker_init_fn=_seed_worker)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True,
                              worker_init_fn=_seed_worker)

    print(f"[Dataset v2] Offline (leakage-free) — train: {len(train_ds)}, "
          f"val: {len(val_ds)}, test: {len(test_ds)}")
    return train_loader, val_loader, test_loader, CLASS_NAMES
