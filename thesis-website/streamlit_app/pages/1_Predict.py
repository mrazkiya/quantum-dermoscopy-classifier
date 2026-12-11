"""Main prediction page."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import streamlit as st
import plotly.graph_objects as go
from PIL import Image
from pathlib import Path

from core.config import CLASS_NAMES, CLASS_FULLNAMES, CLASS_SEVERITY, SEVERITY_COLORS, DISCLAIMER, SAMPLE_IMAGES_DIR

st.set_page_config(page_title="Predict — Skin Lesion Classifier", page_icon=None, layout="wide")

st.markdown("""
<style>
    [data-testid="metric-container"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 0.75rem 1rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Skin Lesion Classifier")
    st.markdown("---")
    use_llm = st.toggle("Use LLM Narrative", value=False,
                         help="Requires LLM_API_KEY in .env. Falls back to template if unavailable.")
    st.markdown("---")
    st.markdown("**Model:** ResNet50 + 4-Qubit QNN")
    st.markdown("**Fusion:** Concat")
    st.markdown("**Test Accuracy (paper):** 78.4%")
    st.markdown("**Dataset:** HAM10000")
    st.markdown("---")
    st.warning(DISCLAIMER)


@st.cache_resource
def get_predictor():
    from core.predictor import SkinLesionPredictor
    return SkinLesionPredictor()


def make_prob_chart(probabilities: dict, predicted_class: str) -> go.Figure:
    sorted_items = sorted(probabilities.items(), key=lambda x: x[1])
    classes = [CLASS_FULLNAMES.get(c, c) for c, _ in sorted_items]
    probs = [p * 100 for _, p in sorted_items]
    colors = ["#38b2ac" if c == predicted_class else "#e2e8f0" for c, _ in sorted_items]

    fig = go.Figure(go.Bar(
        x=probs, y=classes, orientation="h",
        marker_color=colors,
        text=[f"{p:.1f}%" for p in probs],
        textposition="outside",
    ))
    fig.update_layout(
        margin=dict(l=0, r=60, t=10, b=10),
        height=280,
        xaxis=dict(range=[0, 110], title="Probability (%)"),
        yaxis=dict(tickfont=dict(size=11)),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ── Main ─────────────────────────────────────────────────────────────────────
st.title("Skin Lesion Classification")
st.markdown("Upload a dermoscopy image for AI-assisted analysis using a hybrid quantum-classical model.")

# Image source
col_upload, col_sample = st.columns([2, 1])

with col_upload:
    uploaded_file = st.file_uploader("Upload a dermoscopy image", type=["jpg", "jpeg", "png"])

with col_sample:
    sample_options = ["(None)"] + [
        f"Sample: {CLASS_FULLNAMES[c]}" for c in CLASS_NAMES
        if (SAMPLE_IMAGES_DIR / f"sample_{c}_1.jpg").exists()
        or (SAMPLE_IMAGES_DIR / f"sample_{c}_1.png").exists()
    ]
    sample_choice = st.selectbox("Or try a sample image", sample_options)

# Determine image source
image_source = None
if uploaded_file is not None:
    image_source = uploaded_file
elif sample_choice != "(None)":
    cls_code = CLASS_NAMES[[CLASS_FULLNAMES[c] for c in CLASS_NAMES].index(sample_choice.replace("Sample: ", ""))]
    for ext in ["jpg", "png", "jpeg"]:
        p = SAMPLE_IMAGES_DIR / f"sample_{cls_code}_1.{ext}"
        if p.exists():
            image_source = p
            break

# Preview
if image_source is not None:
    preview_img = Image.open(image_source) if not hasattr(image_source, "read") else Image.open(image_source)
    st.image(preview_img, caption="Selected image", width=300)

# Analyze button
analyze_btn = st.button("Analyze", type="primary", disabled=(image_source is None))

if analyze_btn and image_source is not None:
    with st.spinner("Running quantum-classical inference..."):
        predictor = get_predictor()
        if hasattr(image_source, "seek"):
            image_source.seek(0)
        results = predictor.predict_with_narrative(image_source, use_llm=use_llm)

    st.markdown("---")
    st.subheader("Results")

    col_img, col_results = st.columns([1, 1])

    with col_img:
        st.markdown("**Original Image**")
        st.image(results["original_image"], use_container_width=True)
        st.markdown("**Grad-CAM Attention Map**")
        st.image(results["gradcam_overlay"], use_container_width=True,
                 caption="Brighter areas = higher model attention")

    with col_results:
        # Prediction banner — severity label replaces emoji
        cls = results["predicted_class"]
        severity = results["severity"]
        color = SEVERITY_COLORS.get(severity, "#666")
        severity_label = severity.upper()
        st.markdown(
            f'<div style="background:{color};color:white;padding:12px 18px;border-radius:6px;'
            f'font-size:1.3rem;font-weight:700;">'
            f'{results["predicted_class_fullname"]} &nbsp;·&nbsp; {results["confidence"]*100:.1f}%'
            f'<span style="float:right;font-size:0.85rem;opacity:0.85;font-weight:500;">{severity_label}</span>'
            f'</div>',
            unsafe_allow_html=True
        )
        st.markdown("")

        # Probability chart
        fig = make_prob_chart(results["probabilities"], cls)
        st.plotly_chart(fig, use_container_width=True)

        # Narrative
        st.markdown("**Analysis**")
        st.info(results.get("narrative", ""))

        # Grad-CAM region
        st.markdown(f"**Model attention:** {results['gradcam_region']}")

        # Metadata
        st.caption(
            f"Inference time: {results['inference_time_ms']:.0f} ms  |  "
            f"Device: {results['device'].upper()}"
        )

        with st.expander("Detailed Probabilities"):
            for c, p in sorted(results["probabilities"].items(), key=lambda x: -x[1]):
                st.write(f"{CLASS_FULLNAMES.get(c, c)}: **{p*100:.2f}%**")

    st.warning(DISCLAIMER)
