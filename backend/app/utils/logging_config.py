"""Console + rotating-file logging."""
from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logging(level: str = "INFO", log_dir: Path | None = None) -> None:
    root = logging.getLogger()
    root.setLevel(level.upper())
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    if not any(getattr(h, "_rice_console", False) for h in root.handlers):
        console = logging.StreamHandler()
        console.setFormatter(fmt)
        console._rice_console = True  # type: ignore[attr-defined]
        root.addHandler(console)
    if log_dir is not None and not any(getattr(h, "_rice_file", False) for h in root.handlers):
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            fh = RotatingFileHandler(log_dir / "app.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
            fh.setFormatter(fmt)
            fh._rice_file = True  # type: ignore[attr-defined]
            root.addHandler(fh)
        except OSError:  # read-only file system etc. -> console logging only
            logging.getLogger(__name__).warning("File logging disabled (cannot write to %s)", log_dir)
    logging.getLogger("tensorflow").setLevel(logging.ERROR)
