"""Build splits for the rice-leaf vs. other-image verification model.

COCO images are used as non-rice examples; existing field-study splits supply
the rice-leaf examples so validation/test images remain independent of training.
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import zipfile
from pathlib import Path

from ml.config import DATA_DIR

log = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "validation", "test")


def _coco_filenames(annotations_zip: Path) -> list[str]:
    member = "annotations/instances_val2017.json"
    try:
        with zipfile.ZipFile(annotations_zip) as archive:
            with archive.open(member) as stream:
                payload = json.load(stream)
    except (OSError, KeyError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        raise ValueError(f"Could not read {member} from {annotations_zip}: {exc}") from exc
    names = sorted({image["file_name"] for image in payload.get("images", [])})
    if not names or any(Path(name).name != name or Path(name).suffix.lower() not in IMAGE_EXTENSIONS for name in names):
        raise ValueError("COCO annotation archive contains no valid validation image filenames.")
    return names


def prepare_gate_manifest(
    field_data_dir: Path,
    coco_images_dir: Path,
    annotations_zip: Path,
    output_dir: Path,
    *,
    seed: int = 42,
) -> dict:
    """Write a path manifest while preserving the field dataset's original split boundaries."""
    coco_names = _coco_filenames(annotations_zip)
    missing = [name for name in coco_names if not (coco_images_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} COCO validation images are missing from {coco_images_dir}; "
            "extract the complete val2017.zip first."
        )

    rice_paths: dict[str, list[str]] = {}
    for split in SPLITS:
        folder = field_data_dir / split
        if not folder.is_dir():
            raise FileNotFoundError(f"Rice field-study split is missing: {folder}")
        files = sorted(
            str(path.resolve())
            for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise ValueError(f"Rice field-study split is empty: {folder}")
        rice_paths[split] = files

    rng = random.Random(seed)
    negatives = [str((coco_images_dir / name).resolve()) for name in coco_names]
    rng.shuffle(negatives)
    n_train = int(len(negatives) * 0.70)
    n_validation = int(len(negatives) * 0.15)
    negative_paths = {
        "train": negatives[:n_train],
        "validation": negatives[n_train:n_train + n_validation],
        "test": negatives[n_train + n_validation:],
    }
    counts = {
        split: {
            "rice_leaf": len(rice_paths[split]),
            "not_rice_leaf": len(negative_paths[split]),
        }
        for split in SPLITS
    }
    manifest = {
        "dataset": "Rice-leaf image gate",
        "seed": seed,
        "class_names": ["not_rice_leaf", "rice_leaf"],
        "sources": {
            "rice_leaf": "Local RiceLeafDiseaseBD + Project-AgML field-study splits",
            "not_rice_leaf": "COCO 2017 validation images; COCO terms of use / CC BY 4.0 image attribution",
        },
        "splits": {
            split: {
                "rice_leaf": rice_paths[split],
                "not_rice_leaf": negative_paths[split],
            }
            for split in SPLITS
        },
        "counts": counts,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    log.info("Wrote %s", manifest_path)
    log.info("Image-gate split counts: %s", manifest["counts"])
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--field-data-dir", type=Path, default=DATA_DIR / "field_study")
    parser.add_argument("--coco-images-dir", type=Path, required=True,
                        help="Directory containing the extracted COCO val2017 images")
    parser.add_argument("--annotations-zip", type=Path, required=True,
                        help="Official COCO annotations_trainval2017.zip")
    parser.add_argument("--output-dir", type=Path, default=DATA_DIR / "non_rice_gate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    prepare_gate_manifest(args.field_data_dir, args.coco_images_dir, args.annotations_zip,
                          args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
