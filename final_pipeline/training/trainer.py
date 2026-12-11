"""
Reusable training loop for all phases.

Returns a dict with:
  history: {train_loss, val_loss, train_acc, val_acc, lr, fusion_weight (if applicable)}
  best_val_acc, best_epoch
  test metrics (accuracy, macro_f1, classification_report, confusion_matrix)
"""
import os, time, json
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score, accuracy_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from configs.base_config import (
    LEARNING_RATE, EPOCHS, PATIENCE, LR_FACTOR, LR_PATIENCE,
    CLASS_NAMES, SAVED_MODELS_DIR,
)


# ── Helpers ────────────────────────────────────────────────────────────────

def _run_epoch(model, loader, criterion, optimizer, device, train=True):
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += images.size(0)
    return total_loss / total, correct / total


def _evaluate(model, loader, device, class_names=CLASS_NAMES):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1  = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    report = classification_report(
        all_labels, all_preds,
        labels=list(range(len(class_names))),
        target_names=class_names, zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))
    return acc, f1, report, cm, all_preds, all_labels


# ── Main training function ─────────────────────────────────────────────────

def train_and_evaluate(
    model,
    train_loader,
    val_loader,
    test_loader,
    experiment_name: str,
    output_dir: str,
    device=None,
    epochs: int = EPOCHS,
    lr: float = LEARNING_RATE,
    patience: int = PATIENCE,
    class_names=CLASS_NAMES,
    save_model: bool = True,
):
    """
    Full train → validate → test pipeline with early stopping.

    Returns a dict with all metrics and history.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(SAVED_MODELS_DIR, exist_ok=True)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=LR_FACTOR,
                                  patience=LR_PATIENCE)

    # Check if model has fusion weight
    has_fusion_weight = hasattr(model, "get_alpha") and callable(model.get_alpha)

    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [],  "val_acc": [],
        "lr": [],
    }
    if has_fusion_weight:
        history["fusion_weight"] = []

    best_val_acc = 0.0
    best_epoch   = 0
    patience_ctr = 0
    best_model_path = os.path.join(SAVED_MODELS_DIR, f"{experiment_name}_best.pth")

    print(f"\n{'='*60}")
    print(f"  Training: {experiment_name}")
    print(f"  Device: {device}  |  Epochs: {epochs}  |  LR: {lr}")
    print(f"{'='*60}")

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_acc = _run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss,   val_acc   = _run_epoch(model, val_loader,   criterion, optimizer, device, train=False)

        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        alpha_str = ""
        if has_fusion_weight:
            alpha = model.get_alpha()
            history["fusion_weight"].append(alpha)
            alpha_str = f"  alpha={alpha:.4f}"

        elapsed = time.time() - t0
        print(f"  Epoch {epoch:02d}/{epochs}  "
              f"train_loss={train_loss:.4f}  train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"
              f"{alpha_str}  lr={current_lr:.2e}  [{elapsed:.1f}s]")

        # Early stopping / best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            patience_ctr = 0
            if save_model:
                torch.save(model.state_dict(), best_model_path)
        else:
            patience_ctr += 1
            if patience_ctr >= patience:
                print(f"  [Early stopping at epoch {epoch}]")
                break

    print(f"\n  Best val acc: {best_val_acc:.4f} @ epoch {best_epoch}")

    # Load best weights for test evaluation
    if save_model and os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device))

    # Test evaluation
    test_acc, test_f1, report, cm, preds, labels = _evaluate(
        model, test_loader, device, class_names
    )
    print(f"\n  Test accuracy: {test_acc:.4f}  |  Macro F1: {test_f1:.4f}")
    print(f"\n{report}")

    # ── Save artefacts ────────────────────────────────────────────────────

    # Training curves
    _plot_history(history, experiment_name, output_dir)

    # Confusion matrix
    _plot_confusion(cm, class_names, experiment_name, output_dir)

    # Classification report
    with open(os.path.join(output_dir, f"{experiment_name}_report.txt"), "w") as f:
        f.write(f"Experiment: {experiment_name}\n")
        f.write(f"Best val acc: {best_val_acc:.4f} @ epoch {best_epoch}\n")
        f.write(f"Test accuracy: {test_acc:.4f}\n")
        f.write(f"Macro F1: {test_f1:.4f}\n\n")
        f.write(report)

    # Numeric summary
    summary = {
        "experiment": experiment_name,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "test_acc": test_acc,
        "test_macro_f1": test_f1,
        "history": {k: [float(v) for v in vs] for k, vs in history.items()},
    }
    with open(os.path.join(output_dir, f"{experiment_name}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary, model


# ── Plotting helpers ───────────────────────────────────────────────────────

def _plot_history(history, name, out_dir):
    n_plots = 3 if "fusion_weight" in history else 2
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4))

    ax = axes[0]
    ax.plot(history["train_loss"], label="Train")
    ax.plot(history["val_loss"],   label="Val")
    ax.set_title("Loss"); ax.set_xlabel("Epoch"); ax.legend()

    ax = axes[1]
    ax.plot(history["train_acc"], label="Train")
    ax.plot(history["val_acc"],   label="Val")
    ax.set_title("Accuracy"); ax.set_xlabel("Epoch"); ax.legend()

    if "fusion_weight" in history:
        ax = axes[2]
        ax.plot(history["fusion_weight"])
        ax.set_ylim(0, 1)
        ax.set_title("Fusion weight alpha (sigmoid)"); ax.set_xlabel("Epoch")
        ax.axhline(0.5, color="gray", linestyle="--", label="alpha=0.5")
        ax.legend()

    fig.suptitle(name, fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{name}_training_history.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion(cm, class_names, name, out_dir):
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{name}_confusion_matrix.png"),
                dpi=150, bbox_inches="tight")
    plt.close(fig)
