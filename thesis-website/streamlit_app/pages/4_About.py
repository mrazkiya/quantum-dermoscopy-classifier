"""About this project page."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
from core.config import DISCLAIMER

st.set_page_config(page_title="About", page_icon=None, layout="wide")
st.title("About This Project")

st.markdown("""
## Project Overview

This is a **thesis demo website** for a hybrid quantum-classical neural network designed to classify
skin lesions from dermoscopy images. The model was trained and evaluated on the **HAM10000** dataset
as part of undergraduate thesis research.

## HAM10000 Dataset

| Property | Value |
|----------|-------|
| Full name | Human Against Machine with 10,000 training images |
| Total images | 10,015 |
| Classes | 7 skin lesion types |
| Image type | Dermoscopy (dermatoscope) images |
| Source | ISIC Archive |

**Classes:**
- `akiec` — Actinic Keratoses (pre-cancerous)
- `bcc` — Basal Cell Carcinoma
- `bkl` — Benign Keratosis
- `df` — Dermatofibroma
- `mel` — Melanoma (**malignant**)
- `nv` — Melanocytic Nevi (common moles)
- `vasc` — Vascular Lesions

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Classical backbone | ResNet50 (PyTorch + torchvision) |
| Quantum circuit | PennyLane `default.qubit` simulator |
| Quantum ansatz | StronglyEntanglingLayers |
| Training framework | PyTorch 2.0+ |
| Web framework | Streamlit |
| Explainability | Gradient-weighted Class Activation Mapping (Grad-CAM) |
| Inference hardware | NVIDIA RTX 5070 (training) / CPU (demo) |

## Paper

[Evaluation Integrity in Hybrid Quantum-Classical Skin Lesion Classification: A Data-Leakage Audit and Lesion-Level Correction on HAM10000](https://ieeexplore.ieee.org/document/11579778/) (IEEE Access)

## Related Work

- **QDBNN**: "Quantum Deep Learning for Skin Cancer Classification" (2025) — 93.60% accuracy
- **QAttn-CNN**: "Quantum Attention CNN" (2025) — 91.00% accuracy
- **Sofana Reka et al.** (2024) — 82.86% accuracy (primary reference)

## Grad-CAM Explainability

This tool uses **Gradient-weighted Class Activation Mapping (Grad-CAM)** to generate visual
explanations of model predictions. The heatmap shows which image regions most influenced the
classification decision — helping clinicians understand *why* the model made a prediction.

## Limitations

- This model is trained on a specific dataset and may not generalize to all dermoscopy cameras or image qualities
- It should **never** replace professional dermatological examination
- Performance may vary on images from different demographics or acquisition conditions
""")

st.warning(DISCLAIMER)
