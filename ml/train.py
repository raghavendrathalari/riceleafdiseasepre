"""Train RiceLeaf-LiteCNN (our lightweight CNN) from scratch.

    python -m ml.train                       # uses data/ (auto-splits data/raw if needed)
    python -m ml.train --epochs 60 --batch-size 16 --learning-rate 0.0005
    python -m ml.train --help                # every parameter is configurable
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import build_config, make_parser
from ml.utils.common import setup_logging


def main() -> None:
    setup_logging()
    args = make_parser("Train RiceLeaf-LiteCNN").parse_args()
    cfg = build_config(args)
    from ml.trainer import train_model
    try:
        train_model("litecnn", cfg)
    except FileNotFoundError as exc:
        sys.exit(f"\nERROR: {exc}")


if __name__ == "__main__":
    main()
