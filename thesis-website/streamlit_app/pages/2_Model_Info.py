"""Model architecture and training results page."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
from pathlib import Path
from PIL import Image
from core.config import PAPER_FIGURES_DIR

st.set_page_config(page_title="Model Info", page_icon=None, layout="wide")
st.title("Model Architecture & Training Results")

st.markdown("""
## Architecture: Hybrid Quantum-Classical Neural Network

```
Input Image (224×224)
      │
   ResNet50 Backbone
   (layer1+2 frozen, layer3+4 trainable)
      │
   FC Bridge: Linear(2048→512→ReLU→Dropout→4)
      │
      ├─── Classical Features (4-dim) ──────────────────┐
      │                                                  │
      └─── tanh×π → QNN (4 qubits, depth=3) ──────────►│
               AngleEmbedding                           │
               StronglyEntanglingLayers                 │
               PauliZ measurements                      │
                         │                              │
                  Quantum Features (4-dim)              │
                         │                              │
                         └──── CONCAT ◄────────────────┘
                                  │
                           Fused (8-dim)
                                  │
                         Linear(8→7) → Softmax
                                  │
                         7-Class Prediction
```
""")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Test Accuracy", "78.41%", help="Config I, lesion-level split, mean of 5 seeds")
col2.metric("Macro F1", "0.804")
col3.metric("Melanoma Recall", "67.0%")
col4.metric("Macro AUC", "0.964")

st.markdown("---")

st.markdown("""
## Key Design Decisions

| Decision | Choice | Reason |
|----------|--------|--------|
| Fusion strategy | **Concat fusion** | Outperforms weighted (+1.43pp) |
| Preprocessing | **No CLAHE** | Contrast enhancement hurt dermoscopy features |
| Augmentation | **Offline augmentation** | Online augmentation caused 67% accuracy drop |
| Qubits | **4 qubits** | Best trade-off in sweep (2–8 range) |
| Circuit depth | **3 layers** | Optimal in depth sweep (1,2,3,5,7) |
| Ansatz | **StronglyEntanglingLayers** | Outperforms BasicEntangler and RandomLayers |

## Quantum Circuit

- **Device**: PennyLane `default.qubit` (4-wire simulator)
- **Encoding**: `AngleEmbedding` (Y-rotation) — classical features → quantum angles via tanh×π
- **Ansatz**: `StronglyEntanglingLayers` (depth=3) — 36 trainable quantum parameters
- **Measurement**: Pauli Z expectation values ∈ [-1, 1]
""")

st.markdown("---")

# Display available figures
figures_dir = PAPER_FIGURES_DIR
if figures_dir.exists():
    st.subheader("Training Figures")

    history_fig = figures_dir / "training_history.png"
    if history_fig.exists():
        st.image(str(history_fig), caption="Training & Validation History (Best Model: C0 No CLAHE)")
    else:
        st.info("Copy training_history.png to assets/paper_figures/ to display here.")

    cm_val = figures_dir / "confusion_matrix.png"
    cm_test = figures_dir / "confusion_matrix_test.png"

    if cm_val.exists() and cm_test.exists():
        cm_col1, cm_col2 = st.columns(2)
        with cm_col1:
            st.image(str(cm_val), caption="Validation Confusion Matrix")
        with cm_col2:
            st.image(str(cm_test), caption="Test Confusion Matrix")
    elif cm_val.exists():
        st.image(str(cm_val), caption="Confusion Matrix (C0 No CLAHE — Best Model)")
    else:
        st.info("confusion_matrix.png not found in assets/paper_figures/")
else:
    st.info("Copy paper figures to assets/paper_figures/ to display them here.")

