"""Evaluate trained models on the validation and test splits and save every artefact.

    python -m ml.evaluate --model litecnn          # or mobilenetv3 | efficientnetb0 | all

Writes to backend/outputs/<model_key>/:
    metrics.json, classification_report.txt, confusion_matrix.png, per_class_metrics.png
"""
from __future__ import annotations

import argparse
import dataclasses
import logging
import platform
import sys
import time
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import MODEL_NAMES, OUTPUTS_DIR, SAVED_MODELS_DIR, TrainConfig, make_parser, build_config
from ml.dataset import build_tf_dataset, load_splits
from ml.predict import load_saved_model
from ml.utils.common import load_json, now_iso, save_json, setup_logging
from ml.utils.metrics import compute_metrics
from ml.utils.plotting import plot_confusion_matrix, plot_per_class

log = logging.getLogger(__name__)


def measure_inference_time(model, img_size: int, runs: int = 30, warmup: int = 5) -> dict:
    """Latency of a single-image forward pass on THIS machine (ms)."""
    x = np.random.default_rng(0).uniform(0, 255, (1, img_size, img_size, 3)).astype("float32")
    for _ in range(warmup):
        model(x, training=False)
    times = []
    for _ in range(runs):
        t = time.perf_counter()
        model(x, training=False).numpy()
        times.append((time.perf_counter() - t) * 1000)
    try:
        import tensorflow as tf
        device = "GPU" if tf.config.list_physical_devices("GPU") else "CPU"
    except Exception:
        device = "CPU"
    return {"inference_ms_mean": round(float(np.mean(times)), 2), "inference_ms_p95": round(float(np.percentile(times, 95)), 2),
            "runs": runs, "device": device, "hardware": f"{platform.system()} {platform.machine()} ({platform.processor() or 'cpu'})"}


def _eval_split(model, paths, labels, cfg, n_classes, class_names):
    ds = build_tf_dataset(paths, labels, dataclasses.replace(cfg, label_mode="int"), n_classes, training=False)
    probs = model.predict(ds, verbose=0)
    pred = probs.argmax(axis=1)
    m = compute_metrics(labels, pred, class_names)
    eps = 1e-9
    m["loss"] = float(-np.mean(np.log(probs[np.arange(len(labels)), labels] + eps)))
    return m


def evaluate_model(model_key: str, cfg: TrainConfig | None = None, saved_dir: Path = SAVED_MODELS_DIR,
                   outputs_dir: Path = OUTPUTS_DIR) -> dict:
    cfg = cfg or TrainConfig()
    model, meta = load_saved_model(model_key, saved_dir)
    cfg = dataclasses.replace(cfg, img_size=meta["img_size"])
    data = load_splits(cfg.data_dir, auto_prepare=False)
    if data.class_names != meta["class_names"]:
        raise RuntimeError(f"Dataset classes {data.class_names} differ from the trained model's {meta['class_names']}")
    n = len(data.class_names)
    out_dir = Path(outputs_dir) / model_key
    result: dict = {"model_key": model_key, "model_name": MODEL_NAMES[model_key], "evaluated_at": now_iso(),
                    "class_names": data.class_names, "split_sizes": {s: len(p) for s, p in data.paths.items()},
                    "data_leakage_pairs_detected": len(data.leakage)}

    log.info("[%s] evaluating on validation (%d images)", model_key, len(data.paths["validation"]))
    result["validation"] = _eval_split(model, data.paths["validation"], data.labels["validation"], cfg, n, data.class_names)
    if data.paths["test"]:
        log.info("[%s] evaluating on test (%d images)", model_key, len(data.paths["test"]))
        test = _eval_split(model, data.paths["test"], data.labels["test"], cfg, n, data.class_names)
        result["test"] = test
        plot_confusion_matrix(test["confusion_matrix"], data.class_names, out_dir / "confusion_matrix.png",
                              title=f"{MODEL_NAMES[model_key]} - confusion matrix (test set)")
        plot_per_class(test["per_class"], out_dir / "per_class_metrics.png")
        (out_dir / "classification_report.txt").write_text(test["report_text"], encoding="utf-8")
    else:
        result["test"] = None

    model_file = Path(saved_dir) / model_key / "model.keras"
    inf = measure_inference_time(model, meta["img_size"])
    result["efficiency"] = {"parameters": meta["parameters"]["total"], "trainable_parameters": meta["parameters"]["trainable"],
                            "size_mb": round(model_file.stat().st_size / 1e6, 3), **inf}
    hist_path = out_dir / "history.json"
    result["training"] = {"epochs_run": meta.get("epochs_run"), "pretrained_weights": meta.get("pretrained"),
                          "best_val_accuracy": max(load_json(hist_path)["history"].get("val_accuracy", [float("nan")]))
                          if hist_path.exists() else None}
    for sec in ("validation", "test"):  # keep the text report only in the .txt file
        if result.get(sec):
            result[sec].pop("report_text", None)
    save_json(result, out_dir / "metrics.json")
    log.info("[%s] test accuracy=%.4f  macro-F1=%.4f", model_key,
             (result["test"] or result["validation"])["accuracy"], (result["test"] or result["validation"])["f1_macro"])
    return result


def main() -> None:
    setup_logging()
    parser = make_parser("Evaluate trained rice-leaf models")
    parser.add_argument("--model", default="all", choices=[*MODEL_NAMES, "all"])
    args = parser.parse_args()
    cfg = build_config(args)
    keys = list(MODEL_NAMES) if args.model == "all" else [args.model]
    done = 0
    for key in keys:
        try:
            evaluate_model(key, cfg)
            done += 1
        except FileNotFoundError as exc:
            log.warning("Skipping %s: %s", key, exc)
    if not done:
        sys.exit("No trained models found. Train first: python -m ml.train")


if __name__ == "__main__":
    main()
