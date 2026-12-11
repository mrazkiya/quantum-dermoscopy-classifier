"""GradCAM — adapted from Phase 7 evaluation code."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import cv2


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def save_activation(module, inp, output):
            self.activations = output.detach()

        def save_gradient(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(save_activation)
        self.target_layer.register_full_backward_hook(save_gradient)

    def generate(self, x: torch.Tensor, class_idx: int | None = None) -> tuple:
        """
        Generate GradCAM heatmap.
        Returns (cam numpy H×W [0-1], class_idx, confidence).
        """
        self.model.eval()
        x = x.clone().requires_grad_(True)
        output = self.model(x)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        confidence = output.detach().softmax(dim=1)[0, class_idx].item()
        return cam, class_idx, confidence

    def overlay(self, original_pil: Image.Image, heatmap: np.ndarray,
                alpha: float = 0.5) -> Image.Image:
        """Overlay jet colormap heatmap on original image."""
        img_np = np.array(original_pil.resize((224, 224)))
        cam_resized = cv2.resize(heatmap, (224, 224))
        cam_uint8 = (cam_resized * 255).astype(np.uint8)
        colormap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
        colormap_rgb = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)
        overlay = (alpha * colormap_rgb + (1 - alpha) * img_np).astype(np.uint8)
        return Image.fromarray(overlay)

    def describe_region(self, heatmap: np.ndarray, threshold: float = 0.5) -> str:
        """Generate a text description of where the model is focusing."""
        binary = (heatmap > threshold).astype(np.float32)
        if binary.sum() == 0:
            return "distributed across the entire lesion area"

        h, w = heatmap.shape
        ys, xs = np.where(binary > 0)
        cy = ys.mean() / h
        cx = xs.mean() / w

        # Vertical position
        if cy < 0.35:
            v_pos = "upper"
        elif cy > 0.65:
            v_pos = "lower"
        else:
            v_pos = "central"

        # Horizontal position
        if cx < 0.35:
            h_pos = "left"
        elif cx > 0.65:
            h_pos = "right"
        else:
            h_pos = "center"

        spread = binary.sum() / binary.size
        if spread > 0.4:
            spread_desc = "broadly distributed across"
        elif spread > 0.15:
            spread_desc = "focused on"
        else:
            spread_desc = "concentrated in a small area in"

        if v_pos == "central" and h_pos == "center":
            return f"{spread_desc} the central lesion region"
        return f"{spread_desc} the {v_pos}-{h_pos} region"
