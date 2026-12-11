"""Load HybridModelV2Fusion weights — model is imported from models/."""
import sys
import torch
from pathlib import Path
from functools import lru_cache

# Ensure the website root is on sys.path so `models/` is importable
_ROOT = Path(__file__).parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from .config import MODEL_PATH, N_QUBITS, Q_DEPTH, NUM_CLASSES, DROPOUT_RATE


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@lru_cache(maxsize=1)
def load_model(model_path: str | None = None) -> tuple:
    """
    Load the model once and cache it.
    Returns (model, device).
    """
    from models.hybrid_model_v2_concat import HybridModelV2Fusion

    path = Path(model_path) if model_path else MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Model weights not found at {path}.\n"
            "Copy C0_no_clahe_best.pth to assets/model_weights/"
        )

    device = get_device()
    model = HybridModelV2Fusion(
        fusion_type="concat",
        n_qubits=N_QUBITS,
        q_depth=Q_DEPTH,
        num_classes=NUM_CLASSES,
        dropout=DROPOUT_RATE,
    )
    state_dict = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"[ModelLoader] Loaded from {path.name} on {device}")
    return model, device
