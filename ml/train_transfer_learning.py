"""Train the transfer-learning models (ImageNet weights): phase 1 frozen base, phase 2 fine-tuning.

    python -m ml.train_transfer_learning --model mobilenetv3
    python -m ml.train_transfer_learning --model efficientnetb0
    python -m ml.train_transfer_learning --model all --frozen-epochs 8 --finetune-epochs 20
"""
from __future__ import annotations

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import TRANSFER_MODELS, build_config, make_parser
from ml.utils.common import setup_logging


def main() -> None:
    setup_logging()
    parser = make_parser("Train MobileNetV3 / EfficientNetB0 with transfer learning")
    parser.add_argument("--model", default="all", choices=[*TRANSFER_MODELS, "all"])
    args = parser.parse_args()
    cfg = build_config(args)
    from ml.trainer import train_model
    keys = list(TRANSFER_MODELS) if args.model == "all" else [args.model]
    try:
        for key in keys:
            train_model(key, cfg)
    except FileNotFoundError as exc:
        sys.exit(f"\nERROR: {exc}")


if __name__ == "__main__":
    main()
