"""Matplotlib figures: confusion matrix, training curves, per-class bars, model comparison."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml.config import display_name_for  # noqa: E402


def plot_confusion_matrix(cm, class_names: List[str], path: Path, title: str = "Confusion matrix", normalize: bool = False) -> None:
    cm = np.asarray(cm, dtype=float)
    shown = cm / cm.sum(axis=1, keepdims=True).clip(min=1) if normalize else cm
    labels = [display_name_for(c) for c in class_names]
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(shown, cmap="Greens")
    ax.set_xticks(range(len(labels)), labels=labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = shown.max() / 2.0 if shown.size else 0
    for i in range(shown.shape[0]):
        for j in range(shown.shape[1]):
            txt = f"{shown[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", color="white" if shown[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: Dict[str, List[float]], path: Path, phase_boundary: Optional[int] = None, title: str = "") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, key, label in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
        if key in history:
            ax.plot(history[key], label=f"train {key}")
        if f"val_{key}" in history:
            ax.plot(history[f"val_{key}"], label=f"validation {key}")
        if phase_boundary:
            ax.axvline(phase_boundary - 0.5, color="gray", linestyle="--", label="fine-tuning starts")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"{title} {label}".strip())
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_per_class(per_class: Dict[str, Dict], path: Path, title: str = "Per-class performance") -> None:
    names = list(per_class)
    x = np.arange(len(names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, (metric, label) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"))):
        ax.bar(x + (k - 1) * width, [per_class[n][metric] for n in names], width, label=label)
    ax.set_xticks(x, labels=[display_name_for(n) for n in names], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_model_comparison(rows: List[Dict], path: Path) -> None:
    names = [r["model_name"] for r in rows]
    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, (metric, label) in enumerate((("accuracy", "Accuracy"), ("precision_macro", "Precision"),
                                         ("recall_macro", "Recall"), ("f1_macro", "F1-score"))):
        ax.bar(x + (k - 1.5) * width, [r[metric] for r in rows], width, label=label)
    ax.set_xticks(x, labels=names)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison (test set, macro averages)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
