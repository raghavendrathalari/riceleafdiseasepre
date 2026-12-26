"""Command-line prediction with a trained model.

    python -m ml.predict --model litecnn --image path/to/leaf.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import MODEL_NAMES, SAVED_MODELS_DIR
from ml.utils.common import load_json, pretty_class_name


def load_saved_model(model_key: str, saved_dir: Path | str = SAVED_MODELS_DIR):
    import keras

    folder = Path(saved_dir) / model_key
    model_path, meta_path = folder / "model.keras", folder / "metadata.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Model '{model_key}' not trained yet. Please train the model first "
                                f"(expected {model_path}).")
    return keras.models.load_model(model_path, compile=False), load_json(meta_path)


def load_image_array(path: str | Path, img_size: int) -> tuple[np.ndarray, Image.Image]:
    """Same contract as training: RGB, bilinear (anti-aliased) resize, float32 pixels in [0, 255]."""
    original = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    resized = original.resize((img_size, img_size), Image.Resampling.BILINEAR)
    return np.asarray(resized, dtype=np.float32)[None, ...], original


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict the disease of one rice leaf image")
    parser.add_argument("--model", default="litecnn", choices=list(MODEL_NAMES))
    parser.add_argument("--image", required=True)
    parser.add_argument("--saved-models-dir", default=str(SAVED_MODELS_DIR))
    args = parser.parse_args()
    model, meta = load_saved_model(args.model, Path(args.saved_models_dir))
    x, _ = load_image_array(args.image, meta["img_size"])
    probs = model(x, training=False).numpy()[0]
    print(f"Model: {meta['model_name']}")
    for i in np.argsort(probs)[::-1][:3]:
        print(f"  {pretty_class_name(meta['class_names'][i]):<24}{probs[i] * 100:6.2f}%")


if __name__ == "__main__":
    main()
