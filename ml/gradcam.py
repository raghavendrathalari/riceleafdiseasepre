"""Grad-CAM for the flat functional models produced by ml/models/*.

Algorithm (Selvaraju et al., 2017):
    1. forward pass -> last convolutional feature map A (h x w x K) and class score y_c (pre-softmax logit),
    2. gradients dy_c/dA, global-average-pooled over h,w -> channel weights a_k,
    3. heatmap = ReLU( sum_k a_k * A_k ), normalised to [0, 1], resized to the image and overlaid.

CLI:  python -m ml.gradcam --model litecnn --image leaf.jpg --out outputs/gradcam.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def jet_colormap(v: np.ndarray) -> np.ndarray:
    """Matplotlib-style 'jet' for values in [0, 1] -> uint8 RGB (numpy only)."""
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a [0,1] heatmap (any size) over the original RGB image."""
    image = image.convert("RGB")
    hm = Image.fromarray((heatmap * 255).astype(np.uint8)).resize(image.size, Image.Resampling.BICUBIC)
    colored = Image.fromarray(jet_colormap(np.asarray(hm, dtype=np.float32) / 255.0))
    return Image.blend(image, colored, alpha)


class GradCam:
    """Reusable Grad-CAM explainer bound to one model (builds the gradient model once)."""

    def __init__(self, model, layer_name: str | None = None):
        import keras
        from ml.models.common import find_last_conv_layer

        self.layer_name = layer_name or find_last_conv_layer(model)
        try:
            score_tensor = model.get_layer("head_logits").output   # pre-softmax: avoids saturated gradients
        except ValueError:
            score_tensor = model.output
        self.model = model
        self.grad_model = keras.Model(model.inputs, [model.get_layer(self.layer_name).output, score_tensor, model.output])

    def heatmap(self, x: np.ndarray, class_index: int | None = None) -> tuple[np.ndarray, int, np.ndarray]:
        """x: (1, H, W, 3) float pixels 0-255. Returns (heatmap[0..1], class_index, probabilities)."""
        import tensorflow as tf

        with tf.GradientTape() as tape:
            conv, scores, probs = self.grad_model(tf.convert_to_tensor(x), training=False)
            if class_index is None:
                class_index = int(tf.argmax(probs[0]))
            target = scores[:, class_index]
        grads = tape.gradient(target, conv)
        weights = tf.reduce_mean(grads, axis=(1, 2))                      # (1, K)
        cam = tf.reduce_sum(conv * weights[:, None, None, :], axis=-1)[0]  # (h, w)
        cam = tf.nn.relu(cam).numpy()
        cam = cam / cam.max() if cam.max() > 1e-8 else np.zeros_like(cam)
        return cam.astype(np.float32), int(class_index), probs.numpy()[0]


def main() -> None:
    from ml.config import SAVED_MODELS_DIR
    from ml.predict import load_image_array, load_saved_model

    parser = argparse.ArgumentParser(description="Generate a Grad-CAM overlay for one image")
    parser.add_argument("--model", default="litecnn")
    parser.add_argument("--image", required=True)
    parser.add_argument("--out", default="gradcam.png")
    parser.add_argument("--saved-models-dir", default=str(SAVED_MODELS_DIR))
    args = parser.parse_args()
    model, meta = load_saved_model(args.model, Path(args.saved_models_dir))
    x, original = load_image_array(args.image, meta["img_size"])
    cam, idx, probs = GradCam(model, meta.get("gradcam_layer")).heatmap(x)
    overlay_heatmap(original, cam).save(args.out)
    print(f"Predicted: {meta['class_names'][idx]} ({probs[idx] * 100:.2f}%) -> saved {args.out}")


if __name__ == "__main__":
    main()
