"""Train and evaluate the separate rice-leaf image verifier.

    python -m ml.train_image_gate --manifest data/non_rice_gate/manifest.json
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np

from ml.config import DATA_DIR, OUTPUTS_DIR, SAVED_MODELS_DIR, TrainConfig
from ml.dataset import build_tf_dataset, compute_class_weights
from ml.models.common import freeze_base, unfreeze_last_layers
from ml.models.mobilenet import build_mobilenetv3
from ml.utils.common import now_iso, save_json, set_seed

log = logging.getLogger(__name__)
RICE_INDEX = 1


def _rows(manifest: dict, split: str) -> tuple[list[str], np.ndarray]:
    paths, labels = [], []
    for label, index in (("not_rice_leaf", 0), ("rice_leaf", RICE_INDEX)):
        current = manifest["splits"][split][label]
        paths.extend(current)
        labels.extend([index] * len(current))
    if not paths:
        raise ValueError(f"Manifest has no images for the {split} split.")
    return paths, np.asarray(labels, dtype=np.int32)


def _rates(scores: np.ndarray, labels: np.ndarray, threshold: float) -> dict[str, float | int]:
    accepted = scores >= threshold
    rice = labels == RICE_INDEX
    other = ~rice
    return {
        "samples": int(len(labels)),
        "rice_leaf_accept_rate": float(accepted[rice].mean()),
        "not_rice_leaf_rejection_rate": float((~accepted[other]).mean()),
        "false_rice_accepts": int(accepted[other].sum()),
        "false_rice_rejections": int((~accepted[rice]).sum()),
    }


def train_gate(
    manifest_path: Path,
    *,
    saved_dir: Path = SAVED_MODELS_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    frozen_epochs: int = 5,
    finetune_epochs: int = 6,
    batch_size: int = 32,
    seed: int = 42,
    target_validation_rice_accept_rate: float = 0.99,
    minimum_test_rice_accept_rate: float = 0.95,
    minimum_test_nonrice_rejection_rate: float = 0.80,
) -> dict:
    import keras

    if frozen_epochs < 1 or finetune_epochs < 0 or batch_size < 1:
        raise ValueError("Frozen epochs must be positive; fine-tune epochs may be zero; batch size must be positive.")
    if not 0.5 <= target_validation_rice_accept_rate < 1.0:
        raise ValueError("The target validation rice acceptance rate must be in [0.5, 1).")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("class_names") != ["not_rice_leaf", "rice_leaf"]:
        raise ValueError("Manifest class order must be ['not_rice_leaf', 'rice_leaf'].")
    cfg = TrainConfig(
        img_size=224,
        batch_size=batch_size,
        seed=seed,
        pretrained=True,
        require_pretrained=True,
        class_weights=True,
        frozen_epochs=frozen_epochs,
        finetune_epochs=finetune_epochs,
        patience=3,
        lr_patience=2,
    )
    set_seed(seed)
    train_paths, train_labels = _rows(manifest, "train")
    val_paths, val_labels = _rows(manifest, "validation")
    test_paths, test_labels = _rows(manifest, "test")
    for split, paths, labels in (
        ("train", train_paths, train_labels),
        ("validation", val_paths, val_labels),
        ("test", test_paths, test_labels),
    ):
        if set(labels.tolist()) != {0, 1}:
            raise ValueError(f"Both image classes must be present in the {split} split.")
        missing = [path for path in paths if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images referenced by the {split} manifest are missing.")

    train_ds = build_tf_dataset(train_paths, train_labels, cfg, 2, training=True)
    val_ds = build_tf_dataset(val_paths, val_labels, cfg, 2, training=False)
    class_weights = compute_class_weights(train_labels, 2)
    model, used_pretrained = build_mobilenetv3(
        input_shape=(224, 224, 3),
        num_classes=2,
        dropout=cfg.dropout,
        pretrained=True,
        require_pretrained=True,
        variant="small",
    )

    out_dir = Path(outputs_dir) / "rice_gate"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = out_dir / "_checkpoint"
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint = checkpoint_dir / "best.keras"
    history: dict[str, dict[str, list[float]]] = {}

    def run_phase(name: str, epochs: int, learning_rate: float) -> None:
        if epochs <= 0:
            return
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        callbacks = [
            keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", mode="min", save_best_only=True),
            keras.callbacks.EarlyStopping(
                monitor="val_loss", mode="min", patience=cfg.patience, restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", mode="min", factor=cfg.lr_factor,
                patience=cfg.lr_patience, min_lr=cfg.min_lr, verbose=1,
            ),
        ]
        log.info("Image gate %s phase: %d epochs", name, epochs)
        values = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs,
            callbacks=callbacks,
            class_weight=class_weights,
            shuffle=False,
            verbose=2,
        ).history
        history[name] = {key: [float(value) for value in items] for key, items in values.items()}

    freeze_base(model)
    run_phase("frozen_base", frozen_epochs, cfg.learning_rate)
    if finetune_epochs > 0:
        model.load_weights(str(checkpoint))
        unfreeze_last_layers(model, 24)
        run_phase("fine_tuning", finetune_epochs, cfg.finetune_learning_rate)

    best_model = keras.models.load_model(checkpoint, compile=False)
    val_probs = best_model.predict(val_ds, verbose=0)[:, RICE_INDEX]
    val_rice_scores = val_probs[val_labels == RICE_INDEX]
    threshold = float(np.quantile(
        val_rice_scores, 1.0 - target_validation_rice_accept_rate, method="lower",
    ))
    test_ds = build_tf_dataset(test_paths, test_labels, cfg, 2, training=False)
    test_probs = best_model.predict(test_ds, verbose=0)[:, RICE_INDEX]
    test_metrics = _rates(test_probs, test_labels, threshold)
    validation_metrics = _rates(val_probs, val_labels, threshold)
    metrics = {
        "model_name": "Rice leaf image verifier (MobileNetV3Small)",
        "threshold_rice_leaf": threshold,
        "validation": validation_metrics,
        "test": test_metrics,
        "minimum_test_rice_accept_rate": minimum_test_rice_accept_rate,
        "minimum_test_nonrice_rejection_rate": minimum_test_nonrice_rejection_rate,
        "test_passed_activation_checks": (
            test_metrics["rice_leaf_accept_rate"] >= minimum_test_rice_accept_rate
            and test_metrics["not_rice_leaf_rejection_rate"] >= minimum_test_nonrice_rejection_rate
        ),
        "classes": ["not_rice_leaf", "rice_leaf"],
        "dataset_counts": manifest["counts"],
        "evaluated_at": now_iso(),
        "pretrained_weights": used_pretrained,
    }
    save_json(metrics, out_dir / "metrics.json")
    save_json({"history": history}, out_dir / "training_history.json")
    log.info("Image-gate validation: %s", validation_metrics)
    log.info("Image-gate test: %s", test_metrics)

    candidate_path = out_dir / "candidate.keras"
    best_model.save(candidate_path)
    shutil.rmtree(checkpoint_dir, ignore_errors=True)
    if not metrics["test_passed_activation_checks"]:
        raise RuntimeError(
            "Image gate did not meet the required held-out acceptance/rejection rates; "
            "it was not activated. See backend/outputs/rice_gate/metrics.json."
        )

    metadata = {
        "model_name": metrics["model_name"],
        "class_names": metrics["classes"],
        "rice_class_index": RICE_INDEX,
        "rice_acceptance_threshold": threshold,
        "img_size": cfg.img_size,
        "trained_at": now_iso(),
        "pretrained": used_pretrained,
        "dataset_counts": manifest["counts"],
        "metrics_file": str((out_dir / "metrics.json").resolve()),
    }
    active_dir = Path(saved_dir) / "rice_leaf_gate"
    active_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(candidate_path, active_dir / "model.keras")
    save_json(metadata, active_dir / "metadata.json")
    log.info("Activated rice-leaf image verifier -> %s", active_dir / "model.keras")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DATA_DIR / "non_rice_gate" / "manifest.json")
    parser.add_argument("--frozen-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train_gate(
        args.manifest,
        frozen_epochs=args.frozen_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
