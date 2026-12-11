"""Image preprocessing — matches training pipeline (no CLAHE)."""
import io
import numpy as np
from PIL import Image
import torchvision.transforms as T
import torch

from .config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

_transform = T.Compose([
    T.Resize(IMAGE_SIZE),
    T.ToTensor(),
    T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def load_image(source) -> Image.Image:
    """Load a PIL Image from path, bytes, or PIL Image."""
    if isinstance(source, Image.Image):
        img = source
    elif isinstance(source, (bytes, bytearray)):
        img = Image.open(io.BytesIO(source))
    elif isinstance(source, (str, __import__("pathlib").Path)):
        img = Image.open(source)
    else:
        # File-like object (Streamlit UploadedFile)
        img = Image.open(source)
    return img.convert("RGB")


def preprocess_image(source) -> tuple[torch.Tensor, Image.Image]:
    """
    Load and preprocess image for model inference.
    Returns (tensor [1, 3, 224, 224], original PIL Image).
    """
    img_pil = load_image(source)
    tensor = _transform(img_pil).unsqueeze(0)  # add batch dim
    return tensor, img_pil
