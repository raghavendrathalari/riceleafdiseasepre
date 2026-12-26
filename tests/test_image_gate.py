import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ml.prepare_image_gate import prepare_gate_manifest
from app.services.rice_gate_service import RiceGateService
from app.utils.errors import AppError
from tests.conftest import image_bytes, make_settings


class FixedGateModel:
    def __init__(self, rice_probability):
        self.rice_probability = rice_probability

    def __call__(self, batch, training=False):
        return np.asarray([[1.0 - self.rice_probability, self.rice_probability]], dtype=np.float32)


def test_gate_rejects_image_below_saved_threshold(settings, monkeypatch):
    settings.rice_gate_enabled = True
    gate = RiceGateService(settings)
    monkeypatch.setattr(gate, "_load", lambda: (FixedGateModel(0.20), 0.75, 1, 64))
    with pytest.raises(AppError) as err:
        gate.require_rice_leaf(Image.open(io.BytesIO(image_bytes())))
    assert err.value.status_code == 422
    assert err.value.code == "NOT_RICE_LEAF"


def test_gate_accepts_image_at_or_above_threshold(settings, monkeypatch):
    settings.rice_gate_enabled = True
    gate = RiceGateService(settings)
    monkeypatch.setattr(gate, "_load", lambda: (FixedGateModel(0.75), 0.75, 1, 64))
    image = Image.open(io.BytesIO(image_bytes()))
    assert gate.require_rice_leaf(image) == pytest.approx(0.75)


def test_gate_missing_model_fails_closed(settings):
    settings.rice_gate_enabled = True
    gate = RiceGateService(settings)
    image = Image.open(io.BytesIO(image_bytes()))
    with pytest.raises(AppError) as err:
        gate.require_rice_leaf(image)
    assert err.value.status_code == 503
    assert err.value.code == "IMAGE_GATE_NOT_READY"


def test_predict_returns_clear_error_for_non_rice(model_client, monkeypatch):
    from app.services.rice_gate_service import RiceGateService

    def reject(self, image):
        raise AppError(422, "NOT_RICE_LEAF", "This photo does not appear to show a rice leaf.")

    monkeypatch.setattr(RiceGateService, "require_rice_leaf", reject)
    response = model_client.post(
        "/predict",
        files={"file": ("cat.png", image_bytes(), "image/png")},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "NOT_RICE_LEAF"
    assert "does not appear to show a rice leaf" in response.json()["error"]["message"]


def test_prepare_manifest_preserves_rice_splits_and_separates_coco(tmp_path):
    field_data = tmp_path / "field_study"
    for split in ("train", "validation", "test"):
        folder = field_data / split / "blast"
        folder.mkdir(parents=True)
        (folder / f"{split}.jpg").write_bytes(b"rice")

    coco_images = tmp_path / "val2017"
    coco_images.mkdir()
    names = [f"{index:012}.jpg" for index in range(10)]
    for name in names:
        (coco_images / name).write_bytes(b"coco")
    annotations = tmp_path / "annotations.zip"
    with zipfile.ZipFile(annotations, "w") as archive:
        archive.writestr(
            "annotations/instances_val2017.json",
            json.dumps({"images": [{"file_name": name} for name in names]}),
        )

    result = prepare_gate_manifest(field_data, coco_images, annotations, tmp_path / "manifest", seed=1)
    assert result["counts"] == {
        "train": {"rice_leaf": 1, "not_rice_leaf": 7},
        "validation": {"rice_leaf": 1, "not_rice_leaf": 1},
        "test": {"rice_leaf": 1, "not_rice_leaf": 2},
    }
    rice_paths = [result["splits"][split]["rice_leaf"][0] for split in ("train", "validation", "test")]
    assert all(f"field_study\\{split}" in path for split, path in zip(("train", "validation", "test"), rice_paths))
    negatives = [
        image
        for split in ("train", "validation", "test")
        for image in result["splits"][split]["not_rice_leaf"]
    ]
    assert len(negatives) == len(set(negatives)) == 10
    assert Path(tmp_path / "manifest" / "manifest.json").is_file()
