"""
Phase 7: Grad-CAM Explainability.

Generates heatmaps from ResNet50 layer4 using manual PyTorch hooks.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image
from torchvision import transforms as T

from configs.base_config import (
    RESULTS_DIR, CLASS_NAMES, IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD,
    SAVED_MODELS_DIR,
)
from data.dataset import load_balanced_offline
from data.transforms import val_transforms
from models.hybrid_model_v1 import HybridModelV1
from models.hybrid_model_v2_fusion import HybridModelV2Fusion

OUT_DIR = os.path.join(RESULTS_DIR, "phase7_gradcam")
os.makedirs(OUT_DIR, exist_ok=True)

TEST_INDICES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data", "test_indices.json"
)


# ── GradCAM implementation ────────────────────────────────────────────────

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

    def generate(self, x, class_idx=None):
        self.model.eval()
        x.requires_grad = True
        output = self.model(x)

        if class_idx is None:
            class_idx = output.argmax(dim=1).item()

        self.model.zero_grad()
        score = output[0, class_idx]
        score.backward()

        # Pool gradients across spatial dims
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # Normalise
        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, output.softmax(dim=1)[0, class_idx].item()


def overlay_heatmap(img_pil, cam, alpha=0.4):
    img_arr = np.array(img_pil.resize((IMAGE_SIZE, IMAGE_SIZE)))
    cam_resized = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize(
        (IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR
    )) / 255.0
    heatmap = cm.jet(cam_resized)[:, :, :3]
    overlay = (1 - alpha) * img_arr / 255.0 + alpha * heatmap
    return (overlay.clip(0, 1) * 255).astype(np.uint8)


# ── Data collection helpers ────────────────────────────────────────────────

def collect_test_samples(test_loader, model, device, n_correct=3, n_wrong=3):
    """Collect correct and misclassified samples per class."""
    correct_by_class = {i: [] for i in range(len(CLASS_NAMES))}
    wrong_by_class   = {i: [] for i in range(len(CLASS_NAMES))}
    model.eval()

    with torch.no_grad():
        for images, labels in test_loader:
            images_dev = images.to(device)
            preds = model(images_dev).argmax(dim=1).cpu()
            for img, label, pred in zip(images, labels, preds):
                lbl, prd = label.item(), pred.item()
                if prd == lbl and len(correct_by_class[lbl]) < n_correct:
                    correct_by_class[lbl].append((img, lbl, prd))
                elif prd != lbl and len(wrong_by_class[lbl]) < n_wrong:
                    wrong_by_class[lbl].append((img, lbl, prd))

    return correct_by_class, wrong_by_class


def tensor_to_pil(t):
    """Denormalise tensor and convert to PIL."""
    mean = torch.tensor(NORMALIZE_MEAN).view(3, 1, 1)
    std  = torch.tensor(NORMALIZE_STD).view(3, 1, 1)
    img = (t * std + mean).clamp(0, 1)
    return Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype(np.uint8))


# ── Main run ──────────────────────────────────────────────────────────────

def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    _, _, test_loader, _ = load_balanced_offline(
        test_indices_path=TEST_INDICES_PATH
    )

    # Load v2 best model (F1 weighted fusion)
    model_v2 = HybridModelV2Fusion(fusion_type="concat")
    v2_path  = os.path.join(SAVED_MODELS_DIR, "F2_concat_fusion_best.pth")
    if os.path.exists(v2_path):
        model_v2.load_state_dict(torch.load(v2_path, map_location=device))
        print(f"Loaded v2 weights from {v2_path}")
    else:
        print("[Warning] v2 weights not found — using random init for illustration")
    model_v2 = model_v2.to(device)

    # Load v1 model
    model_v1 = HybridModelV1()
    v1_path  = os.path.join(SAVED_MODELS_DIR, "F0_no_fusion_best.pth")
    if os.path.exists(v1_path):
        model_v1.load_state_dict(torch.load(v1_path, map_location=device))
        print(f"Loaded v1 weights from {v1_path}")
    model_v1 = model_v1.to(device)

    gradcam_v2 = GradCAM(model_v2, model_v2.backbone.layer4)
    gradcam_v1 = GradCAM(model_v1, model_v1.backbone.layer4)

    correct_by_class, wrong_by_class = collect_test_samples(test_loader, model_v2, device)

    # ── Fig 1: All classes overview ───────────────────────────────────────
    n_cls = len(CLASS_NAMES)
    fig, axes = plt.subplots(n_cls, 6, figsize=(18, 3 * n_cls))
    fig.suptitle("Grad-CAM — All Classes (left: correct, right: misclassified)", fontsize=12)

    for row, cls_name in enumerate(CLASS_NAMES):
        samples = (correct_by_class[row][:3] +
                   wrong_by_class[row][:3])
        for col in range(6):
            ax = axes[row, col]
            if col < len(samples):
                img_t, true_lbl, pred_lbl = samples[col]
                img_pil = tensor_to_pil(img_t)
                inp = img_t.unsqueeze(0).to(device)
                cam, _, conf = gradcam_v2.generate(inp, class_idx=pred_lbl)
                overlay = overlay_heatmap(img_pil, cam)
                ax.imshow(overlay)
                status = "OK" if true_lbl == pred_lbl else "X"
                ax.set_title(f"{status} T:{CLASS_NAMES[true_lbl]} P:{CLASS_NAMES[pred_lbl]}\n{conf:.1%}",
                             fontsize=7)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center")
            ax.axis("off")
        axes[row, 0].set_ylabel(cls_name, rotation=0, labelpad=40, fontsize=9, va="center")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "gradcam_all_classes.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: gradcam_all_classes.png")

    # ── Fig 2: Confusing pairs analysis ──────────────────────────────────
    confusing = [
        ("bkl", "mel"),
        ("mel", "nv"),
        ("bkl", "nv"),
    ]
    fig, axes = plt.subplots(len(confusing), 4, figsize=(16, 3 * len(confusing)))
    fig.suptitle("Grad-CAM — Confusing Pairs", fontsize=12)

    for row, (true_cls, confused_cls) in enumerate(confusing):
        true_idx     = CLASS_NAMES.index(true_cls)
        confused_idx = CLASS_NAMES.index(confused_cls)

        # Correct predictions of true_cls
        correct_samples = correct_by_class[true_idx]
        # Misclassified as confused_cls
        wrong_samples = [(img, t, p) for img, t, p in wrong_by_class[true_idx]
                         if p == confused_idx]

        col_titles = [
            f"Correct {true_cls}", f"Correct {true_cls}",
            f"{true_cls}->{confused_cls}", f"{true_cls}->{confused_cls}",
        ]
        sample_groups = correct_samples[:2] + wrong_samples[:2]

        for col, (ax, title) in enumerate(zip(axes[row], col_titles)):
            if col < len(sample_groups):
                img_t, tl, pl = sample_groups[col]
                img_pil = tensor_to_pil(img_t)
                inp = img_t.unsqueeze(0).to(device)
                cam, _, conf = gradcam_v2.generate(inp, class_idx=pl)
                ax.imshow(overlay_heatmap(img_pil, cam))
                ax.set_title(f"{title}\n({conf:.1%})", fontsize=8)
            else:
                ax.text(0.5, 0.5, "N/A", ha="center", va="center")
            ax.axis("off")

    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "gradcam_confusing_pairs.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: gradcam_confusing_pairs.png")

    # ── Fig 3: v1 vs v2 comparison ────────────────────────────────────────
    all_correct = []
    for cls_idx in range(n_cls):
        all_correct.extend(correct_by_class[cls_idx][:2])
    samples_10 = all_correct[:10]

    fig, axes = plt.subplots(2, 10, figsize=(25, 6))
    fig.suptitle("Grad-CAM: v1 (top) vs v2 (bottom) — same test images", fontsize=12)

    for col, (img_t, tl, pl) in enumerate(samples_10):
        img_pil = tensor_to_pil(img_t)
        inp = img_t.unsqueeze(0).to(device)

        cam_v1, _, _ = gradcam_v1.generate(inp.clone(), class_idx=tl)
        cam_v2, _, _ = gradcam_v2.generate(inp.clone(), class_idx=tl)

        axes[0, col].imshow(overlay_heatmap(img_pil, cam_v1))
        axes[0, col].set_title(CLASS_NAMES[tl], fontsize=7)
        axes[0, col].axis("off")

        axes[1, col].imshow(overlay_heatmap(img_pil, cam_v2))
        axes[1, col].axis("off")

    axes[0, 0].set_ylabel("v1 (no fusion)", rotation=0, labelpad=70, va="center")
    axes[1, 0].set_ylabel("v2 (fusion)", rotation=0, labelpad=70, va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "gradcam_v1_vs_v2.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved: gradcam_v1_vs_v2.png")
    print(f"\nPhase 7 done. Results: {OUT_DIR}")


if __name__ == "__main__":
    run()
