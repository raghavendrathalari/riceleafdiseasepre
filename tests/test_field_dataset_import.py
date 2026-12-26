"""Tests for importing and splitting the field-focused rice image sources."""
import io
import zipfile

import numpy as np
import pytest
from PIL import Image

from ml import dataset
from ml.prepare_field_dataset import prepare_field_dataset


def _image_bytes(seed):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_field_import_uses_originals_and_prepares_seven_classes(tmp_path):
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    field_zip = tmp_path / "field.zip"
    field_classes = {
        "Healthy": "healthy",
        "Blast": "blast",
        "Brown spot": "brown_spot",
        "Leaf smut": "leaf_smut",
        "Rice Tungro": "tungro",
        "Sheath blight": "sheath_blight",
    }
    with zipfile.ZipFile(field_zip, "w") as archive:
        for class_index, folder in enumerate(field_classes):
            for image_index in range(12):
                name = f"source/Original images/{folder}/{folder}_{image_index}.jpg"
                archive.writestr(name, _image_bytes(class_index * 100 + image_index))
            archive.writestr(
                f"source/Annotated images/{folder}/visuals/{folder}_0.jpg",
                _image_bytes(class_index * 100),
            )

    parquet_path = tmp_path / "india.parquet"
    records = []
    for label in range(4):
        for image_index in range(12):
            records.append({
                "image": {
                    "bytes": _image_bytes(1000 + label * 100 + image_index),
                    "path": f"class_{label}_{image_index}.jpg",
                },
                "label": label,
            })
    parquet.write_table(pyarrow.Table.from_pylist(records), parquet_path)

    output = tmp_path / "field_study"
    report = prepare_field_dataset(field_zip, parquet_path, output)

    assert report["imported_images_by_class"] == {
        "bacterial_leaf_blight": 12,
        "blast": 24,
        "brown_spot": 24,
        "healthy": 12,
        "leaf_smut": 12,
        "sheath_blight": 12,
        "tungro": 24,
    }
    assert report["prepared_dataset"]["usable_images"] == 120
    assert dataset.detect_structure(output)["kind"] == "split"
    assert dataset.check_split_leakage(output) == []
    assert len(list((output / "raw").rglob("*.jpg"))) == 120
    assert not any("visuals" in path.parts for path in (output / "raw").rglob("*"))

    with pytest.raises(FileExistsError, match="Use --force"):
        prepare_field_dataset(field_zip, parquet_path, output)
