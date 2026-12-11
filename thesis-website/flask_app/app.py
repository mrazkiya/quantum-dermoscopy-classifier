"""Flask application — polished version for thesis screenshots."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import io
import base64
from flask import Flask, render_template, request, jsonify
from PIL import Image

from core.predictor import SkinLesionPredictor
from core.config import CLASS_NAMES, CLASS_FULLNAMES, DISCLAIMER, SEVERITY_COLORS

app = Flask(__name__)
predictor = None


def get_predictor():
    global predictor
    if predictor is None:
        predictor = SkinLesionPredictor()
    return predictor


def pil_to_b64(img: Image.Image, fmt: str = "JPEG") -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


@app.route("/")
def index():
    return render_template("index.html", disclaimer=DISCLAIMER)


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files or request.files["image"].filename == "":
        return render_template("index.html", error="Please upload an image.", disclaimer=DISCLAIMER)

    file = request.files["image"]
    use_llm = request.form.get("use_llm", "false") == "true"

    try:
        image_bytes = file.read()
        p = get_predictor()
        results = p.predict_with_narrative(image_bytes, use_llm=use_llm)

        # Encode images as base64
        orig_b64 = pil_to_b64(results["original_image"])
        cam_b64 = pil_to_b64(results["gradcam_overlay"])

        # Format probabilities for Chart.js
        prob_labels = [CLASS_FULLNAMES.get(c, c) for c in CLASS_NAMES]
        prob_values = [round(results["probabilities"][c] * 100, 2) for c in CLASS_NAMES]
        severity_color = SEVERITY_COLORS.get(results["severity"], "#666")

        return render_template(
            "results.html",
            results=results,
            orig_b64=orig_b64,
            cam_b64=cam_b64,
            prob_labels=prob_labels,
            prob_values=prob_values,
            severity_color=severity_color,
            disclaimer=DISCLAIMER,
            class_fullnames=CLASS_FULLNAMES,
        )
    except Exception as e:
        return render_template("index.html", error=str(e), disclaimer=DISCLAIMER)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400
    try:
        image_bytes = request.files["image"].read()
        p = get_predictor()
        results = p.predict(image_bytes)
        # Remove non-serializable items
        results.pop("gradcam_overlay", None)
        results.pop("gradcam_heatmap", None)
        results.pop("original_image", None)
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/about")
def about():
    return render_template("about.html", disclaimer=DISCLAIMER)


if __name__ == "__main__":
    print("Loading model...")
    get_predictor()
    print("Starting Flask app at http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000)
