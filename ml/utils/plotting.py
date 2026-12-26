"""Matplotlib figures written to disk (headless 'Agg' backend)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ml.utils.common import pretty_class_name  # noqa: E402


def _finish(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def plot_confusion_matrix(cm, class_names, path: Path, title="Confusion matrix (test set)") -> None:
    cm = np.asarray(cm)
    names = [pretty_class_name(c) for c in class_names]
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6))
    for ax, data, sub, fmt in ((axes[0], cm, "Counts", "d"), (axes[1], norm, "Row-normalised (recall)", ".2f")):
        im = ax.imshow(data, cmap="Greens")
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(sub)
        thresh = data.max() / 2 if data.max() else 0.5
        for i in range(data.shape[0]):
            for j in range(data.shape[1]):
                val = data[i, j]
                ax.text(j, i, format(val, fmt), ha="center", va="center",
                        color="white" if val > thresh else "black", fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle(title)
    _finish(fig, path)


def plot_training_curves(history: dict[str, list[float]], path: Path, boundaries: list[int] | None = None,
                         title="Training curves") -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    for ax, key, label in ((axes[0], "accuracy", "Accuracy"), (axes[1], "loss", "Loss")):
        if key in history:
            ax.plot(history[key], label=f"Training {label.lower()}")
        if f"val_{key}" in history:
            ax.plot(history[f"val_{key}"], label=f"Validation {label.lower()}")
        for b in boundaries or []:
            ax.axvline(b - 0.5, color="grey", linestyle="--", linewidth=1)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"Training vs validation {label.lower()}")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle(title + ("  (dashed line = start of fine-tuning)" if boundaries else ""))
    _finish(fig, path)


def plot_per_class(per_class: dict[str, dict[str, float]], path: Path) -> None:
    names = list(per_class)
    x = np.arange(len(names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (metric, label) in enumerate((("precision", "Precision"), ("recall", "Recall"), ("f1", "F1-score"))):
        vals = [per_class[n][metric] for n in names]
        ax.bar(x + (i - 1) * width, vals, width, label=label)
    ax.set_xticks(x, [pretty_class_name(n) for n in names], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class performance (test set)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _finish(fig, path)


def plot_class_distribution(dist: dict[str, dict[str, int]], path: Path) -> None:
    """dist: split -> class -> count."""
    classes = sorted({c for s in dist.values() for c in s})
    x = np.arange(len(classes))
    splits = list(dist)
    width = 0.8 / max(len(splits), 1)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, s in enumerate(splits):
        ax.bar(x + i * width, [dist[s].get(c, 0) for c in classes], width, label=s)
    ax.set_xticks(x + width * (len(splits) - 1) / 2, [pretty_class_name(c) for c in classes], rotation=20, ha="right")
    ax.set_ylabel("Images")
    ax.set_title("Class distribution per split")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    _finish(fig, path)


def plot_model_comparison(rows: list[dict], path: Path) -> None:
    metrics = [("test_accuracy", "Accuracy"), ("test_precision_macro", "Precision (macro)"),
               ("test_recall_macro", "Recall (macro)"), ("test_f1_macro", "F1 (macro)")]
    names = [r["model_name"] for r in rows]
    x = np.arange(len(names))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for i, (key, label) in enumerate(metrics):
        ax.bar(x + (i - 1.5) * width, [r.get(key) or 0 for r in rows], width, label=label)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison (test set, this implementation)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right")
    _finish(fig, path)
