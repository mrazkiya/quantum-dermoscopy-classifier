"""Experiment results summary page."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import plotly.graph_objects as go
from core.config import PAPER_FIGURES_DIR

st.set_page_config(page_title="Experiment Results", page_icon=None, layout="wide")
st.title("Experiment Results — All Phases")

st.markdown("""
All 8 experimental phases were completed on HAM10000 dataset.
Each phase builds on the best configuration from the previous phase.
""")

# Phase summary table
st.warning("Phases 1-6 were run on the original split, which leaked augmented copies of test lesions into training. "
           "Their absolute accuracies are inflated. See the corrected results below.")
phases = [
    ("Phase 1", "Classical Baselines", "A1 Classical Linear", "89.05%", "Quantum fusion outperforms classical-only"),
    ("Phase 2", "Ablation Study", "A8 Weighted Fusion", "89.33%", "Dropout + balanced data crucial for stability"),
    ("Phase 3", "Fusion Strategy", "F2 Concat Fusion", "90.48%", "Concat beats weighted (+1.43pp)"),
    ("Phase 4", "CLAHE Preprocessing", "C0 No CLAHE", "94.57%", "No preprocessing = best (CLAHE hurts)"),
    ("Phase 5", "Augmentation", "Aug0 Offline", "90.19%", "Offline aug >> online (online caused 67% drop)"),
    ("Phase 6a", "Qubit Sweep", "4 Qubits", "90.29%", "4 qubits optimal (tested 2,4,6,8)"),
    ("Phase 6b", "Depth Sweep", "Depth=3", "90.48%", "Depth 3 optimal (tested 1,2,3,5,7)"),
    ("Phase 6c", "Ansatz Sweep", "StronglyEntangling", "89.14%", "StronglyEntanglingLayers wins"),
]

import pandas as pd
df = pd.DataFrame(phases, columns=["Phase", "Experiment", "Best Config", "Test Acc", "Key Finding"])
st.dataframe(df, use_container_width=True, hide_index=True)

st.markdown("---")

# Fusion comparison chart
st.subheader("Phase 3: Fusion Strategy Comparison")
fusion_names = ["No Fusion", "Weighted\n(QDBNN-style)", "Concat\n(Ours)", "Gated"]
fusion_accs = [87.05, 89.05, 90.48, 87.71]
colors = ["#e2e8f0", "#76c7c0", "#38b2ac", "#76c7c0"]

fig = go.Figure(go.Bar(
    x=fusion_names, y=fusion_accs,
    marker_color=colors,
    text=[f"{a}%" for a in fusion_accs],
    textposition="outside",
))
fig.update_layout(
    yaxis=dict(range=[84, 93], title="Test Accuracy (%)"),
    height=350,
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    showlegend=False,
)
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

# SOTA comparison
st.subheader("Corrected Results (leakage-free, lesion-level split, 5 seeds)")
sota_data = [
    ("Config I: ResNet50 l2-4 + 4-qubit VQC, concat, focal loss, TTA", "78.41% ± 0.74", "0.804"),
    ("Parameter-matched classical MLP (36 params) instead of VQC", "78.14% ± 1.70", "0.786"),
    ("Original architecture, re-evaluated", "76.17% ± 1.91", "0.774"),
]
sota_df = pd.DataFrame(sota_data, columns=["Model", "Test Accuracy", "Macro F1"])
st.dataframe(sota_df, use_container_width=True, hide_index=True)

# GradCAM examples
st.markdown("---")
st.subheader("Phase 7: Grad-CAM Visualizations")
gradcam_path = PAPER_FIGURES_DIR / "gradcam_examples.png"
all_classes_path = PAPER_FIGURES_DIR / "gradcam_all_classes.png"
if gradcam_path.exists():
    st.image(str(gradcam_path), caption="Grad-CAM attention examples across skin lesion classes")
elif all_classes_path.exists():
    st.image(str(all_classes_path), caption="Grad-CAM attention maps — all 7 classes")
else:
    st.info("Copy Grad-CAM figures to assets/paper_figures/ to display here.")
