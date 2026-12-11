"""
Transform definitions for all pipeline stages.

Three sets:
  a) val_transforms    — deterministic, used for val/test always
  b) offline_transforms — same as val_transforms (augmented data is pre-saved)
  c) online_transforms  — CLAHE + heavy random augmentation, applied each epoch
"""
import cv2
import numpy as np
from PIL import Image
import torchvision.transforms as T
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import (
    IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD,
    CLAHE_CLIP_LIMIT, CLAHE_TILE_GRID_SIZE,
)


# ── CLAHE transform ────────────────────────────────────────────────────────

class CLAHETransform:
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) in LAB space."""

    def __init__(self, clip_limit=CLAHE_CLIP_LIMIT, tile_grid_size=CLAHE_TILE_GRID_SIZE):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img.convert("RGB"))
        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit,
            tileGridSize=self.tile_grid_size,
        )
        l = clahe.apply(l)
        lab = cv2.merge([l, a, b])
        rgb = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        return Image.fromarray(rgb.astype("uint8"))

    def __repr__(self):
        return (f"CLAHETransform(clip_limit={self.clip_limit}, "
                f"tile_grid_size={self.tile_grid_size})")


class HistogramEqualization:
    """Apply histogram equalization to the V channel in HSV space."""

    def __call__(self, img: Image.Image) -> Image.Image:
        arr = np.array(img.convert("RGB"))
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        return Image.fromarray(rgb.astype("uint8"))


# ── Standard (val / test / offline-augmented) ─────────────────────────────

val_transforms = T.Compose([
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])

# Pre-augmented data needs no further augmentation at load time.
offline_transforms = val_transforms


# ── Online augmentation (train) ───────────────────────────────────────────

online_train_transforms = T.Compose([
    CLAHETransform(clip_limit=2.0, tile_grid_size=(8, 8)),
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.5),
    T.RandomRotation(degrees=30),
    T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.85, 1.15)),
    T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05),
    T.RandomPerspective(distortion_scale=0.1, p=0.3),
    T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
    T.ToTensor(),
    T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    T.RandomErasing(p=0.1),
])

online_val_transforms = T.Compose([
    CLAHETransform(clip_limit=2.0, tile_grid_size=(8, 8)),
    T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    T.ToTensor(),
    T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
])


# ── CLAHE variant helpers (Phase 4) ──────────────────────────────────────

def make_clahe_transforms(clip_limit, tile_grid_size):
    """Build a val-style transform set with the specified CLAHE parameters."""
    train = T.Compose([
        CLAHETransform(clip_limit=clip_limit, tile_grid_size=tile_grid_size),
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=30),
        T.ToTensor(),
        T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])
    val = T.Compose([
        CLAHETransform(clip_limit=clip_limit, tile_grid_size=tile_grid_size),
        T.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        T.ToTensor(),
        T.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])
    return train, val
