"""Main inference pipeline — SkinLesionPredictor class."""
import time
import json
import torch
import numpy as np
from PIL import Image
from pathlib import Path

from .config import (
    CLASS_NAMES, CLASS_FULLNAMES, CLASS_SEVERITY, DISEASE_INFO_PATH
)
from .model_loader import load_model, get_device
from .preprocessing import preprocess_image
from .gradcam import GradCAM
from .template_narrative import generate_template_narrative
from .llm_narrative import LLMNarrativeGenerator


class SkinLesionPredictor:
    def __init__(self, model_path: str | None = None):
        self.model, self.device = load_model(model_path)
        self.gradcam = GradCAM(self.model, self.model.backbone.layer4)
        self.llm_gen = LLMNarrativeGenerator()

        # Load disease info
        self.disease_info = {}
        if DISEASE_INFO_PATH.exists():
            with open(DISEASE_INFO_PATH) as f:
                data = json.load(f)
                self.disease_info = {item["code"]: item for item in data}

    @torch.no_grad()
    def _forward(self, tensor: torch.Tensor):
        tensor = tensor.to(self.device)
        with torch.no_grad():
            logits = self.model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
        return probs

    def predict(self, image) -> dict:
        """Run full inference pipeline. image can be PIL, bytes, path, or file-like."""
        t0 = time.time()

        tensor, original_pil = preprocess_image(image)
        tensor_device = tensor.to(self.device)

        # Forward pass (probabilities)
        with torch.no_grad():
            logits = self.model(tensor_device)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        pred_idx = int(probs.argmax())
        pred_cls = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        # Probabilities dict
        prob_dict = {cls: float(p) for cls, p in zip(CLASS_NAMES, probs)}

        # Top-3
        top3_idx = probs.argsort()[::-1][:3]
        top3 = [(CLASS_NAMES[i], float(probs[i])) for i in top3_idx]

        # GradCAM (needs gradient, use a fresh tensor)
        cam_tensor = tensor.clone().to(self.device)
        cam_tensor.requires_grad_(True)
        cam_map, _, _ = self.gradcam.generate(cam_tensor, class_idx=pred_idx)
        gradcam_overlay = self.gradcam.overlay(original_pil, cam_map)
        gradcam_region = self.gradcam.describe_region(cam_map)

        severity = CLASS_SEVERITY.get(pred_cls, "low")
        disease = self.disease_info.get(pred_cls, {})
        recommendation = disease.get(
            "recommendation",
            "consult a qualified dermatologist for professional evaluation"
        )

        elapsed_ms = (time.time() - t0) * 1000

        return {
            "predicted_class": pred_cls,
            "predicted_class_fullname": CLASS_FULLNAMES.get(pred_cls, pred_cls),
            "confidence": confidence,
            "probabilities": prob_dict,
            "top_3": top3,
            "severity": severity,
            "recommendation": recommendation,
            "gradcam_overlay": gradcam_overlay,
            "gradcam_heatmap": cam_map,
            "gradcam_region": gradcam_region,
            "original_image": original_pil,
            "inference_time_ms": round(elapsed_ms, 1),
            "device": str(self.device),
        }

    def predict_with_narrative(self, image, use_llm: bool = False) -> dict:
        results = self.predict(image)
        if use_llm:
            narrative = self.llm_gen.generate(results)
        else:
            narrative = generate_template_narrative(results)
        results["narrative"] = narrative
        return results
