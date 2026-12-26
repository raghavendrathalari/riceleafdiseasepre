"""Shared fixtures.

NOTE: tests that need a Keras model use a *randomly initialised, untrained* LiteCNN that is created in a temp
folder. They verify plumbing (loading, API, Grad-CAM, history) - NOT accuracy. No metrics are produced or claimed.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "backend", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fastapi.testclient import TestClient  # noqa: E402

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


def make_settings(tmp_path: Path, **overrides) -> Settings:
    base = dict(saved_models_dir=tmp_path / "saved_models", outputs_dir=tmp_path / "outputs",
                uploads_dir=tmp_path / "uploads", database_path=tmp_path / "test.db",
                state_file=tmp_path / "state.json", log_dir=tmp_path / "logs",
                rice_gate_enabled=False)
    base.update(overrides)
    return Settings(_env_file=None, **base)


def image_bytes(size=(256, 256), fmt="PNG", seed=0) -> bytes:
    """A textured synthetic picture (green-ish with noise) - only used to exercise the code paths."""
    rng = np.random.default_rng(seed)
    arr = np.zeros((*size[::-1], 3), dtype=np.float32)
    arr[..., 1] = 120
    arr += rng.normal(0, 25, arr.shape)
    buf = io.BytesIO()
    Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).save(buf, format=fmt)
    return buf.getvalue()


@pytest.fixture
def png_bytes() -> bytes:
    return image_bytes()


@pytest.fixture
def settings(tmp_path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def client(settings) -> TestClient:
    return TestClient(create_app(settings))


@pytest.fixture(scope="session")
def untrained_model_dir(tmp_path_factory) -> Path:
    """saved_models/litecnn with a random-weight model (structure test only)."""
    pytest.importorskip("tensorflow")
    from ml.models.common import count_params, find_last_conv_layer
    from ml.models.riceleaf_litecnn import build_litecnn

    root = tmp_path_factory.mktemp("models") / "saved_models"
    folder = root / "litecnn"
    folder.mkdir(parents=True)
    model = build_litecnn((96, 96, 3), 7)
    model.save(folder / "model.keras")
    meta = {"model_key": "litecnn", "model_name": "RiceLeaf-LiteCNN", "img_size": 96,
            "class_names": ["bacterial_leaf_blight", "blast", "brown_spot", "healthy", "leaf_smut",
                            "sheath_blight", "tungro"],
            "gradcam_layer": find_last_conv_layer(model), "parameters": count_params(model),
            "trained_at": "test", "pretrained": False}
    (folder / "metadata.json").write_text(json.dumps(meta))
    return root


@pytest.fixture
def model_client(tmp_path, untrained_model_dir) -> TestClient:
    return TestClient(create_app(make_settings(tmp_path, saved_models_dir=untrained_model_dir)))
