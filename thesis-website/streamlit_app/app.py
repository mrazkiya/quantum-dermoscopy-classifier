"""Main Streamlit entry point."""
import streamlit as st

st.set_page_config(
    page_title="Skin Lesion Classifier",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* Sidebar */
    [data-testid="stSidebar"] { min-width: 280px; }

    /* Typography */
    .main-title {
        font-size: 2rem;
        font-weight: 600;
        color: #2d3748;
        letter-spacing: -0.3px;
        margin-bottom: 4px;
    }
    .sub-title {
        font-size: 0.95rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
        letter-spacing: 0.2px;
    }

    /* Cards */
    .info-card {
        background: #ffffff;
        border: 1px solid #e8edf2;
        border-radius: 8px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }
    .info-card h4 {
        margin: 0 0 0.5rem 0;
        color: #4a5568;
        font-size: 0.95rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Accent line under page header */
    .page-header {
        border-bottom: 2px solid #38b2ac;
        padding-bottom: 0.5rem;
        margin-bottom: 1.5rem;
    }

    /* Metrics */
    [data-testid="metric-container"] {
        background: #ffffff;
        border: 1px solid #e8edf2;
        border-radius: 8px;
        padding: 0.75rem 1rem;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">Hybrid Quantum-Classical Skin Lesion Classifier</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">ResNet50 + 4-Qubit QNN &nbsp;&middot;&nbsp; 78.4% Test Accuracy (lesion-level) &nbsp;&middot;&nbsp; HAM10000 Dataset</div>', unsafe_allow_html=True)

st.info("Navigate using the sidebar to classify skin lesions or explore experiment results.")

col_a, col_b = st.columns(2)

with col_a:
    st.markdown("""
**Quick Start**

1. Go to **Predict** in the sidebar
2. Upload a dermoscopy image or select a sample
3. Click **Analyze** to run inference
4. View prediction, Grad-CAM attention, and clinical summary
""")

with col_b:
    st.markdown("""
**About the Model**

A hybrid architecture combining:
- **ResNet50** backbone for visual feature extraction
- **4-qubit QNN** (PennyLane) for quantum feature processing
- **Concat fusion** of classical and quantum features
- **Grad-CAM** explainability

The best configuration reaches **78.41% ± 0.74** on a leakage-free, lesion-level HAM10000 split (5 seeds).
""")
