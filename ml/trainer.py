"""Shared training engine used by ml/train.py (LiteCNN) and ml/train_transfer_learning.py.

Pipeline: load dataset -> tf.data (resize + augmentation) -> build model -> train (Adam, early stopping,
ReduceLROnPlateau, checkpointing; two phases for transfer learning) -> save deploy model + metadata ->
evaluate on validation/test -> write curves, confusion matrix and metrics.
"""
from __future__ import annotations

import logging
import shutil
from pathlib import Path

from ml.config import MODEL_NAMES, OUTPUTS_DIR, SAVED_MODELS_DIR, TRANSFER_MODELS, TrainConfig
from ml.dataset import build_tf_dataset, compute_class_weights, load_splits
from ml.utils.common import now_iso, save_json, set_seed
from ml.utils.plotting import plot_class_distribution, plot_training_curves

log = logging.getLogger(__name__)


def _mode(monitor: str) -> str:
    return "max" if "acc" in monitor else "min"


def train_model(model_key: str, cfg: TrainConfig, saved_dir: Path = SAVED_MODELS_DIR,
                outputs_dir: Path = OUTPUTS_DIR, evaluate: bool = True) -> dict:
    import keras
    import tensorflow as tf

    from ml.models import build_model
    from ml.models.common import count_params, find_last_conv_layer, freeze_base, unfreeze_last_layers

    if model_key not in MODEL_NAMES:
        raise ValueError(f"Unknown model {model_key}")
    set_seed(cfg.seed)
    data = load_splits(cfg.data_dir, cfg.auto_prepare, cfg.val_split, cfg.test_split, cfg.seed, cfg.near_duplicate_distance)
    n_classes = len(data.class_names)
    counts = data.counts()
    log.info("Classes: %s", data.class_names)
    log.info("Split sizes: %s", {s: len(p) for s, p in data.paths.items()})
    plot_class_distribution(counts, Path(outputs_dir) / "dataset" / "class_distribution.png")

    train_ds = build_tf_dataset(data.paths["train"], data.labels["train"], cfg, n_classes, training=True)
    val_ds = build_tf_dataset(data.paths["validation"], data.labels["validation"], cfg, n_classes, training=False)
    class_weight = (
        compute_class_weights(data.labels["train"], n_classes, power=cfg.class_weight_power)
        if cfg.class_weights else None
    )
    if class_weight:
        log.info("Class weights (power=%.2f): %s", cfg.class_weight_power,
                 {data.class_names[i]: round(w, 3) for i, w in class_weight.items()})

    out_dir = Path(saved_dir) / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "_checkpoint"
    ckpt_dir.mkdir(exist_ok=True)
    ckpt = ckpt_dir / "best.keras"
    metrics_dir = Path(outputs_dir) / model_key
    metrics_dir.mkdir(parents=True, exist_ok=True)

    resuming = bool(cfg.resume and ckpt.exists())
    if resuming:
        model = keras.models.load_model(ckpt, compile=False)
        used_pretrained = model_key in TRANSFER_MODELS
        log.info("Resumed %s from checkpoint %s (%s parameters)",
                 MODEL_NAMES[model_key], ckpt, f"{model.count_params():,}")
    else:
        model, used_pretrained = build_model(model_key, n_classes, cfg)
        log.info("Built %s: %s parameters", MODEL_NAMES[model_key], f"{model.count_params():,}")

    if cfg.label_mode == "categorical":
        loss = keras.losses.CategoricalCrossentropy(label_smoothing=cfg.label_smoothing)
    else:
        loss = "sparse_categorical_crossentropy"
    mode = _mode(cfg.monitor)
    history: dict[str, list[float]] = {}
    boundaries: list[int] = []
    phases: list[dict] = []
    best = {"value": None}

    def run_phase(name: str, epochs: int, lr: float) -> None:
        model.compile(optimizer=keras.optimizers.Adam(lr, clipnorm=1.0), loss=loss, metrics=["accuracy"])
        trainable = sum(int(keras.ops.prod(w.shape)) for w in model.trainable_weights)
        log.info("=== Phase '%s': %d epochs, lr=%g, trainable params=%s ===", name, epochs, lr, f"{trainable:,}")
        callbacks = [
            keras.callbacks.ModelCheckpoint(str(ckpt), monitor=cfg.monitor, mode=mode, save_best_only=True,
                                            initial_value_threshold=best["value"]),
            keras.callbacks.EarlyStopping(monitor=cfg.monitor, mode=mode, patience=cfg.patience, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(monitor=cfg.monitor, mode=mode, factor=cfg.lr_factor,
                                              patience=cfg.lr_patience, min_lr=cfg.min_lr, verbose=1),
        ]
        h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, callbacks=callbacks,
                      class_weight=class_weight, shuffle=False, verbose=2).history
        if history:
            boundaries.append(len(history["loss"]))
        for k, v in h.items():
            history.setdefault(k, []).extend(float(x) for x in v)
        vals = h[cfg.monitor]
        phase_best = min(vals) if mode == "min" else max(vals)
        if best["value"] is None or (phase_best < best["value"] if mode == "min" else phase_best > best["value"]):
            best["value"] = phase_best
        phases.append({"name": name, "epochs_run": len(vals), "learning_rate": lr, "best_" + cfg.monitor: phase_best})

    if model_key in TRANSFER_MODELS:
        if resuming:
            if cfg.finetune_epochs > 0:
                n_unfrozen = unfreeze_last_layers(model, cfg.unfreeze_layers)
                model.compile(optimizer=keras.optimizers.Adam(cfg.finetune_learning_rate, clipnorm=1.0),
                              loss=loss, metrics=["accuracy"])
                val_loss, val_acc = model.evaluate(val_ds, verbose=0)
                best["value"] = float(val_acc if mode == "max" else val_loss)
                log.info("Resuming fine-tuning (%s=%.4f): %d base layers unfrozen (BatchNorm kept frozen)",
                         cfg.monitor, best["value"], n_unfrozen)
                run_phase("fine-tuning", cfg.finetune_epochs, cfg.finetune_learning_rate)
        else:
            freeze_base(model)
            run_phase("frozen-base", cfg.frozen_epochs, cfg.learning_rate)
            if cfg.finetune_epochs > 0:
                if ckpt.exists():  # continue fine-tuning from the best frozen-phase weights
                    model.load_weights(str(ckpt))
                n_unfrozen = unfreeze_last_layers(model, cfg.unfreeze_layers)
                log.info("Fine-tuning: unfroze %d layers (BatchNorm kept frozen)", n_unfrozen)
                run_phase("fine-tuning", cfg.finetune_epochs, cfg.finetune_learning_rate)
    else:
        run_phase("full-training", cfg.epochs, cfg.learning_rate)

    # ---- Save the *deployable* model (best checkpoint, without optimizer state)
    best_model = keras.models.load_model(ckpt, compile=False)
    final_path = out_dir / "model.keras"
    best_model.save(final_path)
    shutil.rmtree(ckpt_dir, ignore_errors=True)

    meta = {
        "model_key": model_key, "model_name": MODEL_NAMES[model_key], "class_names": data.class_names,
        "img_size": cfg.img_size, "input_range": "float32 pixels 0-255 (rescaling/normalisation is inside the model)",
        "gradcam_layer": find_last_conv_layer(best_model), "parameters": count_params(best_model),
        "trained_at": now_iso(), "pretrained": used_pretrained, "seed": cfg.seed,
        "tensorflow_version": tf.__version__, "keras_version": keras.__version__,
        "epochs_run": len(history.get("loss", [])), "phases": phases, "label_mode": cfg.label_mode,
        "dataset_counts": counts, "data_leakage_pairs_detected": len(data.leakage), "config": cfg.to_dict(),
    }
    save_json(meta, out_dir / "metadata.json")
    save_json({"history": history, "phase_boundaries": boundaries}, metrics_dir / "history.json")
    plot_training_curves(history, metrics_dir / "training_curves.png", boundaries,
                         title=f"{MODEL_NAMES[model_key]} - training curves")
    log.info("Saved model -> %s", final_path)

    if evaluate:
        from ml.evaluate import evaluate_model
        meta["evaluation"] = evaluate_model(model_key, cfg, saved_dir, outputs_dir)
    return meta
