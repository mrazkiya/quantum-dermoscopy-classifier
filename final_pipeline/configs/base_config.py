"""
Base configuration for all experiments.
Shared hyperparameters and settings.
"""
import os

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Dataset: pointing directly to MNIST10000 source (no copy needed)
DATA_DIR_RAW = os.path.join(os.path.dirname(BASE_DIR), "MNIST10000", "dataset_raw")
DATA_DIR_AUG = os.path.join(os.path.dirname(BASE_DIR), "MNIST10000", "dataset_augmented")

# Results
RESULTS_DIR = os.path.join(BASE_DIR, "results")
SAVED_MODELS_DIR = os.path.join(BASE_DIR, "saved_models")

# ── Dataset ────────────────────────────────────────────────────────────────
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NUM_CLASSES = 7
NV_CLASS_INDEX = 5          # index of 'nv' in CLASS_NAMES
TARGET_SAMPLES_PER_CLASS = 1500

# ── Model ──────────────────────────────────────────────────────────────────
N_QUBITS = 4
Q_DEPTH = 3
IMAGE_SIZE = 224

# ── Training ───────────────────────────────────────────────────────────────
BATCH_SIZE = 32
EPOCHS = 30
LEARNING_RATE = 0.0001
PATIENCE = 5               # early-stopping patience

# Scheduler
LR_FACTOR = 0.5
LR_PATIENCE = 2

# Regularisation
DROPOUT_RATE = 0.3

# ── Reproducibility ────────────────────────────────────────────────────────
SEED = 42

# ── Normalisation (ImageNet) ───────────────────────────────────────────────
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD  = [0.229, 0.224, 0.225]

# ── CLAHE ──────────────────────────────────────────────────────────────────
CLAHE_CLIP_LIMIT   = 2.0
CLAHE_TILE_GRID_SIZE = (8, 8)
