import os
from pathlib import Path

# ── Base paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent.parent
ASSETS_DIR = BASE_DIR / "assets"

# ── Model ──────────────────────────────────────────────────────────────────
MODEL_PATH = ASSETS_DIR / "model_weights" / "C0_no_clahe_best.pth"
N_QUBITS = 4
Q_DEPTH = 3
NUM_CLASSES = 7
DROPOUT_RATE = 0.3

# ── Classes ─────────────────────────────────────────────────────────────────
CLASS_NAMES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

CLASS_FULLNAMES = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi (Mole)",
    "vasc": "Vascular Lesion",
}

CLASS_SEVERITY = {
    "akiec": "moderate",
    "bcc": "moderate",
    "bkl": "low",
    "df": "low",
    "mel": "high",
    "nv": "low",
    "vasc": "low",
}

SEVERITY_COLORS = {
    "high": "#dc3545",
    "moderate": "#fd7e14",
    "low": "#198754",
}

# ── Image ───────────────────────────────────────────────────────────────────
IMAGE_SIZE = (224, 224)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ── LLM ─────────────────────────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "template")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")

# ── Disclaimer ──────────────────────────────────────────────────────────────
DISCLAIMER = (
    "⚠️ This tool provides AI-assisted analysis only. "
    "It is NOT a substitute for professional medical diagnosis. "
    "Always consult a qualified dermatologist."
)

# ── Disease info ─────────────────────────────────────────────────────────────
DISEASE_INFO_PATH = ASSETS_DIR / "disease_info" / "class_descriptions.json"

# ── Paper figures ───────────────────────────────────────────────────────────
PAPER_FIGURES_DIR = ASSETS_DIR / "paper_figures"
SAMPLE_IMAGES_DIR = ASSETS_DIR / "sample_images"
