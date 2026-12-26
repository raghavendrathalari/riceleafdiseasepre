"""Import the CC BY field and India datasets, then create leakage-safe image splits.

Example:
    python -m ml.prepare_field_dataset --field-zip <archive.zip> --india-parquet <images.parquet>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

from ml.config import DATA_DIR
from ml.dataset import IMAGE_EXTS, prepare_dataset

log = logging.getLogger(__name__)

FIELD_CLASS_DIRS = {
    "healthy": "healthy",
    "blast": "blast",
    "brown spot": "brown_spot",
    "leaf smut": "leaf_smut",
    "rice tungro": "tungro",
    "sheath blight": "sheath_blight",
}
INDIA_LABELS = {
    0: "bacterial_leaf_blight",
    1: "blast",
    2: "brown_spot",
    3: "tungro",
}
CLASSES = {
    "bacterial_leaf_blight", "blast", "brown_spot", "healthy", "leaf_smut", "sheath_blight", "tungro",
}


def _has_images(directory: Path) -> bool:
    return directory.is_dir() and any(
        path.is_file() and path.suffix.lower() in IMAGE_EXTS for path in directory.rglob("*")
    )


def _target_path(raw_dir: Path, source: str, label: str, source_path: str) -> Path:
    digest = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:12]
    original_name = PurePosixPath(source_path.replace("\\", "/")).name
    original_name = "".join(char if char.isalnum() or char in "._-" else "_" for char in original_name)
    return raw_dir / label / f"{source}_{digest}_{original_name}"


def _import_field_archive(archive_path: Path, raw_dir: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            source_path = PurePosixPath(info.filename)
            if source_path.suffix.lower() not in IMAGE_EXTS:
                continue
            parts = source_path.parts
            original_index = next(
                (i for i, part in enumerate(parts) if part.casefold() == "original images"), None
            )
            if original_index is None or len(parts) != original_index + 3:
                continue
            source_class = parts[original_index + 1].casefold().replace("_", " ")
            label = FIELD_CLASS_DIRS.get(source_class)
            if label is None:
                raise ValueError(f"Unrecognized class folder in original images: {parts[original_index + 1]!r}")
            dest = _target_path(raw_dir, "field", label, info.filename)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(archive.read(info))
            counts[label] += 1

    expected = set(FIELD_CLASS_DIRS.values())
    missing = expected - counts.keys()
    if missing:
        raise ValueError(f"Field archive is missing original-image classes: {sorted(missing)}")
    return dict(sorted(counts.items()))


def _import_india_parquet(parquet_path: Path, raw_dir: Path) -> dict[str, int]:
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(parquet_path)
    if not {"image", "label"}.issubset(parquet.schema_arrow.names):
        raise ValueError("India Parquet must contain 'image' and 'label' columns.")

    counts: Counter[str] = Counter()
    row_index = 0
    for batch in parquet.iter_batches(columns=["image", "label"], batch_size=64):
        for row in batch.to_pylist():
            label = INDIA_LABELS.get(row["label"])
            if label is None:
                raise ValueError(f"Unrecognized India dataset label ID: {row['label']!r}")
            image = row["image"]
            data = image.get("bytes") if image else None
            if not data:
                raise ValueError(f"India Parquet row {row_index} has no embedded image bytes.")
            source_path = image.get("path") or f"image_{row_index:06d}.jpg"
            dest = _target_path(raw_dir, "india", label, f"{row_index:06d}_{source_path}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            counts[label] += 1
            row_index += 1

    if not counts:
        raise ValueError("India Parquet did not contain any labeled images.")
    return dict(sorted(counts.items()))


def prepare_field_dataset(
    field_zip: Path,
    india_parquet: Path,
    output_dir: Path,
    val_split: float = 0.15,
    test_split: float = 0.15,
    seed: int = 42,
    near_duplicate_distance: int = 2,
    force: bool = False,
) -> dict:
    """Stage original photos from both sources and create prepared train/validation/test splits."""
    field_zip, india_parquet, output_dir = map(Path, (field_zip, india_parquet, output_dir))
    for source in (field_zip, india_parquet):
        if not source.is_file():
            raise FileNotFoundError(f"Dataset source file does not exist: {source}")

    split_dirs = [output_dir / name for name in ("train", "validation", "test")]
    if not force and any(_has_images(directory) for directory in [output_dir / "raw", *split_dirs]):
        raise FileExistsError(f"{output_dir} already contains dataset images. Use --force to rebuild it.")
    if force:
        for directory in [output_dir / "raw", *split_dirs]:
            shutil.rmtree(directory, ignore_errors=True)
        for name in ("dataset_report.json", "split_manifest.json", "import_report.json"):
            (output_dir / name).unlink(missing_ok=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = output_dir / "raw"
    field_counts = _import_field_archive(field_zip, raw_dir)
    india_counts = _import_india_parquet(india_parquet, raw_dir)
    imported_counts = Counter(field_counts)
    imported_counts.update(india_counts)
    if set(imported_counts) != CLASSES:
        raise ValueError(f"Combined sources must cover all seven classes; found {sorted(imported_counts)}.")

    prepared = prepare_dataset(
        raw_dir, output_dir, val_split=val_split, test_split=test_split, seed=seed,
        near_distance=near_duplicate_distance, force=force, report_dir=output_dir,
    )
    report = {
        "field_source": {
            "name": "RiceLeafDiseaseBD, Mendeley Data v2 / Kaggle version 1",
            "license": "CC BY 4.0",
            "original_images_by_class": field_counts,
        },
        "india_source": {
            "name": "Rice Leaf Disease Classification India, Project-AgML",
            "license": "CC BY 4.0",
            "images_by_class": india_counts,
        },
        "imported_images_by_class": dict(sorted(imported_counts.items())),
        "prepared_dataset": prepared,
    }
    (output_dir / "import_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Import the field and India rice datasets and prepare splits.")
    parser.add_argument("--field-zip", required=True, type=Path, help="Downloaded RiceLeafDiseaseBD ZIP archive")
    parser.add_argument("--india-parquet", required=True, type=Path, help="Downloaded India image Parquet file")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "field_study")
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near-duplicate-distance", type=int, default=2)
    parser.add_argument("--force", action="store_true", help="Replace existing staged images and dataset splits")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    report = prepare_field_dataset(
        args.field_zip, args.india_parquet, args.output_dir, args.val_split, args.test_split,
        args.seed, args.near_duplicate_distance, args.force,
    )
    print("Imported image counts:", report["imported_images_by_class"])
    print("Split image counts:", report["prepared_dataset"]["split_distribution"])


if __name__ == "__main__":
    main()
