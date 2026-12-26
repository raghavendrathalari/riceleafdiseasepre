"""Small shared helpers (seeding, JSON I/O, logging, class-name handling)."""
from __future__ import annotations

import json
import logging
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
                        datefmt="%H:%M:%S", stream=sys.stdout, force=True)


def set_seed(seed: int) -> None:
    """Fix every random source we use so runs are reproducible."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import keras
        keras.utils.set_random_seed(seed)  # seeds python, numpy and the backend
    except Exception:  # TensorFlow not installed (dataset-only usage)
        pass


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json_default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Not JSON serialisable: {type(o)}")


def save_json(obj: Any, path: Path | str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def load_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def normalize_class_name(name: str) -> str:
    """'Bacterial Leaf Blight' / 'bacterial-leaf-blight' -> 'bacterial_leaf_blight'."""
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


_PRETTY = {"tungro": "Tungro", "blast": "Blast"}


def pretty_class_name(key: str) -> str:
    key = normalize_class_name(key)
    return _PRETTY.get(key, key.replace("_", " ").title())
