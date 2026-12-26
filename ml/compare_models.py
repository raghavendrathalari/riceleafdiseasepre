"""Compare every trained model using ONLY real evaluation results and pick the best one.

    python -m ml.compare_models                         # best by test macro-F1
    python -m ml.compare_models --metric test_accuracy
    python -m ml.compare_models --reevaluate            # re-run evaluation first

Outputs (backend/outputs/): model_comparison.json / .csv / .md / .png and best_model.json
"""
from __future__ import annotations

import argparse
import csv
import logging
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import MODEL_NAMES, OUTPUTS_DIR, PROJECT_ROOT, SAVED_MODELS_DIR, SELECTABLE_METRICS, TrainConfig
from ml.utils.common import load_json, now_iso, save_json, setup_logging
from ml.utils.plotting import plot_model_comparison

log = logging.getLogger(__name__)


def flatten(metrics: dict) -> dict:
    t, v, e = metrics.get("test") or {}, metrics.get("validation") or {}, metrics.get("efficiency") or {}
    return {
        "model_key": metrics["model_key"], "model_name": metrics["model_name"],
        "test_accuracy": t.get("accuracy"), "test_precision_macro": t.get("precision_macro"),
        "test_recall_macro": t.get("recall_macro"), "test_f1_macro": t.get("f1_macro"),
        "test_precision_weighted": t.get("precision_weighted"), "test_recall_weighted": t.get("recall_weighted"),
        "test_f1_weighted": t.get("f1_weighted"), "val_accuracy": v.get("accuracy"),
        "best_val_accuracy": (metrics.get("training") or {}).get("best_val_accuracy"),
        "parameters": e.get("parameters"), "size_mb": e.get("size_mb"), "inference_ms": e.get("inference_ms_mean"),
        "inference_device": e.get("device"), "pretrained_weights": (metrics.get("training") or {}).get("pretrained_weights"),
        "epochs_run": (metrics.get("training") or {}).get("epochs_run"), "evaluated_at": metrics.get("evaluated_at"),
    }


def _fmt(x, pct=False, nd=4):
    if x is None:
        return "n/a"
    return f"{x * 100:.2f}%" if pct else (f"{x:,}" if isinstance(x, int) else f"{x:.{nd}g}")


def to_markdown(rows: list[dict], metric: str, best_key: str) -> str:
    lines = [
        "# Model comparison (this implementation)", "",
        "> All numbers below were produced by evaluating the trained models on this project's own test split.",
        "> They are **not** the results reported in the reference IEEE paper.", "",
        "| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Val. accuracy | Parameters | Size (MB) | Inference (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        star = " **(best)**" if r["model_key"] == best_key else ""
        lines.append(f"| {r['model_name']}{star} | {_fmt(r['test_accuracy'], True)} | {_fmt(r['test_precision_macro'], True)} | "
                     f"{_fmt(r['test_recall_macro'], True)} | {_fmt(r['test_f1_macro'], True)} | {_fmt(r['val_accuracy'], True)} | "
                     f"{_fmt(r['parameters'])} | {_fmt(r['size_mb'])} | {_fmt(r['inference_ms'])} |")
    lines += ["", f"Best model selected by `{metric}`. Inference time = mean single-image latency on the machine that ran the evaluation."]
    return "\n".join(lines) + "\n"


def compare(metric: str = "test_f1_macro", reevaluate: bool = False, cfg: TrainConfig | None = None,
            outputs_dir: Path = OUTPUTS_DIR, saved_dir: Path = SAVED_MODELS_DIR, write_docs: bool = False) -> dict:
    if metric not in SELECTABLE_METRICS:
        raise ValueError(f"metric must be one of {SELECTABLE_METRICS}")
    rows = []
    for key in MODEL_NAMES:
        if not (Path(saved_dir) / key / "model.keras").exists():
            log.info("%s: not trained - skipped", key)
            continue
        mpath = Path(outputs_dir) / key / "metrics.json"
        if reevaluate or not mpath.exists():
            from ml.evaluate import evaluate_model
            evaluate_model(key, cfg or TrainConfig(), saved_dir, outputs_dir)
        rows.append(flatten(load_json(mpath)))
    if not rows:
        raise FileNotFoundError("No trained models found. Train at least one model first.")
    scored = [r for r in rows if r.get(metric) is not None] or rows
    best = max(scored, key=lambda r: r.get(metric) or -1)
    result = {"generated_at": now_iso(), "metric": metric, "best_model_key": best["model_key"],
              "best_model_name": best["model_name"], "models": rows,
              "note": "Values come from this implementation's own evaluation, not from the reference paper."}
    outputs_dir = Path(outputs_dir)
    save_json(result, outputs_dir / "model_comparison.json")
    save_json({"best_model_key": best["model_key"], "metric": metric, "value": best.get(metric)}, outputs_dir / "best_model.json")
    with (outputs_dir / "model_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    md = to_markdown(rows, metric, best["model_key"])
    (outputs_dir / "model_comparison.md").write_text(md, encoding="utf-8")
    plot_model_comparison(rows, outputs_dir / "model_comparison.png")
    if write_docs:
        (PROJECT_ROOT / "docs" / "RESULTS_GENERATED.md").write_text(md, encoding="utf-8")
    print(md)
    return result


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Compare trained models")
    parser.add_argument("--metric", default="test_f1_macro", choices=SELECTABLE_METRICS)
    parser.add_argument("--reevaluate", action="store_true")
    parser.add_argument("--write-docs", action="store_true", help="Also write docs/RESULTS_GENERATED.md")
    parser.add_argument("--data-dir", default=None)
    args = parser.parse_args()
    cfg = TrainConfig()
    if args.data_dir:
        cfg.data_dir = args.data_dir
    try:
        compare(args.metric, args.reevaluate, cfg, write_docs=args.write_docs)
    except FileNotFoundError as exc:
        sys.exit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
