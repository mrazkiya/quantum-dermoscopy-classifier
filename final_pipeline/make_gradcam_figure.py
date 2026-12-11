"""
Generate representative Grad-CAM figure for Section VI of the paper.

Layout: 7 rows (one per class) × 3 columns:
  Col 0: Original image
  Col 1: Grad-CAM heatmap (activation map only)
  Col 2: Grad-CAM overlay (heatmap blended onto original)

Uses the best model: C0_no_clahe_best.pth (concat fusion, 94.57% test acc).
"""

import os, sys, json, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image

from configs.base_config import (
    CLASS_NAMES, IMAGE_SIZE, NORMALIZE_MEAN, NORMALIZE_STD, SAVED_MODELS_DIR,
    RESULTS_DIR,
)
from data.dataset import load_balanced_offline
from data.transforms import val_transforms
from models.hybrid_model_v2_fusion import HybridModelV2Fusion

OUTPUT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "paper", "figures", "fig_gradcam_overview.png"
)
os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)

TEST_INDICES_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "data", "test_indices.json"
)

# ── Full class names for labels ────────────────────────────────────────────
CLASS_FULL = {
    "akiec": "Actinic\nKeratosis",
    "bcc":   "Basal Cell\nCarcinoma",
    "bkl":   "Benign\nKeratosis",
    "df":    "Dermatofibroma",
    "mel":   "Melanoma",
    "nv":    "Melanocytic\nNevi",
    "vasc":  "Vascular\nLesion",
}

# ── GradCAM ────────────────────────────────────────────────────────────────

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients   = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def generate(self, x, class_idx=None):
        self.model.eval()
        x = x.requires_grad_(True)
        logits = self.model(x)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()

        if cam.max() > 0:
            cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

        probs = logits.softmax(dim=1)
        return cam, class_idx, probs[0, class_idx].item(), probs[0].detach().cpu().numpy()


def tensor_to_pil(t):
    mean = torch.tensor(NORMALIZE_MEAN).view(3, 1, 1)
    std  = torch.tensor(NORMALIZE_STD).view(3, 1, 1)
    img  = (t * std + mean).clamp(0, 1)
    return Image.fromarray((img.permute(1, 2, 0).numpy() * 255).astype(np.uint8))


def make_overlay(img_pil, cam, alpha=0.45):
    img_arr   = np.array(img_pil.resize((IMAGE_SIZE, IMAGE_SIZE))) / 255.0
    cam_up    = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    ) / 255.0
    heatmap   = cm.jet(cam_up)[:, :, :3]
    overlay   = (1 - alpha) * img_arr + alpha * heatmap
    return (overlay.clip(0, 1) * 255).astype(np.uint8)


def make_heatmap_rgb(cam):
    cam_up = np.array(
        Image.fromarray((cam * 255).astype(np.uint8)).resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    ) / 255.0
    return (cm.jet(cam_up)[:, :, :3] * 255).astype(np.uint8)


# ── Load model ─────────────────────────────────────────────────────────────

def load_model(device):
    model = HybridModelV2Fusion(fusion_type="concat")
    path  = os.path.join(SAVED_MODELS_DIR, "C0_no_clahe_best.pth")
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device))
        print(f"Loaded: {path}")
    else:
        print(f"[WARN] Model not found at {path}, using random weights for illustration.")
    return model.to(device)


# ── Collect one correctly-classified sample per class ─────────────────────

def collect_one_per_class(test_loader, model, gradcam, device):
    results = {}   # class_idx -> (img_pil, cam, pred_idx, conf, true_idx)
    model.eval()

    with torch.no_grad():
        for images, labels in test_loader:
            for img_t, lbl in zip(images, labels):
                lbl = lbl.item()
                if lbl in results:
                    continue
                inp = img_t.unsqueeze(0).to(device)
                pred = model(inp).argmax(dim=1).item()
                if pred == lbl:
                    results[lbl] = img_t   # store tensor, run gradcam later
                if len(results) == len(CLASS_NAMES):
                    break
            if len(results) == len(CLASS_NAMES):
                break

    print(f"Found examples for classes: {[CLASS_NAMES[k] for k in sorted(results)]}")
    return results


# ── Build the figure ───────────────────────────────────────────────────────

def build_figure(samples, model, gradcam, device):
    n_cls   = len(CLASS_NAMES)
    n_cols  = 3     # original | heatmap | overlay
    col_labels = ["Raw", "Heatmap", "Overlay"]

    LABEL_COL_W = 2.8   # inches for row label column
    IMG_COL_W   = 2.8   # inches per image column
    ROW_H       = 2.8   # inches per row

    fig_w = LABEL_COL_W + n_cols * IMG_COL_W + 0.5   # +0.5 for colorbar
    fig_h = 0.4 + n_cls * ROW_H                       # no title, small top margin

    fig = plt.figure(figsize=(fig_w, fig_h))

    # Grid: n_cls rows, n_cols image columns
    import matplotlib.gridspec as gridspec
    gs = gridspec.GridSpec(
        n_cls, n_cols,
        figure=fig,
        left=LABEL_COL_W / fig_w,
        right=(fig_w - 0.6) / fig_w,
        top=(fig_h - 0.35) / fig_h,
        bottom=0.02,
        hspace=0.06,
        wspace=0.04,
    )

    axes = [[fig.add_subplot(gs[r, c]) for c in range(n_cols)] for r in range(n_cls)]

    # Column headers on first row
    for col, title in enumerate(col_labels):
        axes[0][col].set_title(title, fontsize=12, fontweight="bold", pad=8)

    for row, cls_idx in enumerate(range(n_cls)):
        cls_name = CLASS_NAMES[cls_idx]
        img_t    = samples[cls_idx]
        inp      = img_t.unsqueeze(0).to(device)

        cam, pred_idx, conf, probs = gradcam.generate(inp.clone(), class_idx=cls_idx)
        img_pil = tensor_to_pil(img_t)

        # Row label in figure coordinates (to the left of the grid)
        row_center_y = (gs.get_grid_positions(fig)[0][row] +
                        gs.get_grid_positions(fig)[1][row]) / 2
        fig.text(
            (LABEL_COL_W - 0.15) / fig_w, row_center_y,
            CLASS_FULL[cls_name],
            fontsize=12, ha="right", va="center", fontweight="bold",
            linespacing=1.4,
        )

        # Col 0: Original
        axes[row][0].imshow(img_pil.resize((IMAGE_SIZE, IMAGE_SIZE)))
        axes[row][0].axis("off")

        # Col 1: Pure heatmap
        axes[row][1].imshow(make_heatmap_rgb(cam))
        axes[row][1].axis("off")

        # Col 2: Overlay
        axes[row][2].imshow(make_overlay(img_pil, cam))
        axes[row][2].axis("off")

        # Confidence badge
        axes[row][2].text(
            0.97, 0.03, f"conf: {conf:.1%}",
            transform=axes[row][2].transAxes,
            fontsize=7.5, color="white", fontweight="bold",
            ha="right", va="bottom",
            bbox=dict(facecolor="black", alpha=0.55, boxstyle="round,pad=0.25"),
        )

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap="jet", norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar_ax = fig.add_axes([(fig_w - 0.45) / fig_w, 0.1, 0.015, 0.8])
    cb = fig.colorbar(sm, cax=cbar_ax)
    cb.set_label("Activation intensity", fontsize=8)
    cb.set_ticks([0, 0.5, 1])
    cb.set_ticklabels(["Low", "Mid", "High"])

    plt.savefig(OUTPUT, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {OUTPUT}")


# ── Entry point ────────────────────────────────────────────────────────────

def main():
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    _, _, test_loader, _ = load_balanced_offline(test_indices_path=TEST_INDICES_PATH)

    model   = load_model(device)
    gradcam = GradCAM(model, model.backbone.layer4)

    samples = collect_one_per_class(test_loader, model, gradcam, device)

    # Ensure all classes found
    missing = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES)) if i not in samples]
    if missing:
        print(f"[WARN] Missing correct examples for: {missing}. Using first available image.")
        for cls_idx, (img_t, lbl) in enumerate(
            zip(*[iter(s) for s in [test_loader.dataset]])
        ):
            if CLASS_NAMES[cls_idx] in missing and cls_idx not in samples:
                samples[cls_idx] = img_t

    build_figure(samples, model, gradcam, device)


if __name__ == "__main__":
    main()
