"""Tests for the ML pipeline code (dataset handling, model builders, Grad-CAM, config)."""
import json

import numpy as np
import pytest
from PIL import Image

from ml import dataset as ds
from ml.config import TrainConfig, build_config, make_parser
from ml.utils.common import normalize_class_name, pretty_class_name


def _smooth_image(seed, size=(128, 128)):
    rng = np.random.default_rng(seed)
    small = rng.uniform(0, 255, (8, 8, 3)).astype("uint8")
    return Image.fromarray(small).resize(size, Image.Resampling.BICUBIC)


def _make_raw(root, classes=("blast", "tungro"), n=24, near_dups=False):
    for ci, c in enumerate(classes):
        d = root / c
        d.mkdir(parents=True)
        for i in range(n):
            img = _smooth_image(ci * 1000 + i)
            img.save(d / f"img{i}_a.png")
            if near_dups:  # slightly modified copy of the very same photo
                img.resize((120, 120)).save(d / f"img{i}_b.jpg", quality=70)


def test_name_helpers():
    assert normalize_class_name("Bacterial Leaf Blight") == "bacterial_leaf_blight"
    assert pretty_class_name("brown_spot") == "Brown Spot"


def test_structure_detection(tmp_path):
    assert ds.detect_structure(tmp_path)["kind"] == "missing"
    _make_raw(tmp_path / "raw")
    assert ds.detect_structure(tmp_path)["kind"] == "raw"
    ds.prepare_dataset(tmp_path / "raw", tmp_path, seed=1, report_dir=tmp_path / "out")
    assert ds.detect_structure(tmp_path)["kind"] == "split"


def test_missing_dataset_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="No dataset found"):
        ds.load_splits(tmp_path)


def test_corrupt_and_duplicates_detected(tmp_path):
    _make_raw(tmp_path / "raw")
    (tmp_path / "raw" / "blast" / "bad.jpg").write_bytes(b"corrupt")
    (tmp_path / "raw" / "blast" / "copy.png").write_bytes((tmp_path / "raw" / "blast" / "img0_a.png").read_bytes())
    rep = ds.prepare_dataset(tmp_path / "raw", tmp_path, seed=3, report_dir=tmp_path / "out")
    assert len(rep["corrupt_files"]) == 1 and len(rep["exact_duplicates_removed"]) == 1
    assert rep["usable_images"] == 48


def test_split_is_stratified_reproducible_and_leak_free(tmp_path):
    _make_raw(tmp_path / "raw", near_dups=True)
    rep1 = ds.prepare_dataset(tmp_path / "raw", tmp_path, 0.2, 0.2, seed=7, report_dir=tmp_path / "out")
    split = {s: {p.name.split("_")[0] + p.parent.name for p in (tmp_path / s).rglob("*.*")} for s in ds.SPLIT_NAMES}
    # every photo (and its near-duplicate copy) lives in exactly one split
    assert not (split["train"] & split["validation"]) and not (split["train"] & split["test"]) \
        and not (split["validation"] & split["test"])
    assert all(rep1["split_distribution"][s].get("blast", 0) > 0 for s in ds.SPLIT_NAMES)
    assert ds.check_split_leakage(tmp_path) == []
    rep2 = ds.prepare_dataset(tmp_path / "raw", tmp_path, 0.2, 0.2, seed=7, force=True, report_dir=tmp_path / "out")
    assert rep1["split_distribution"] == rep2["split_distribution"]


def test_refuses_to_overwrite_without_force(tmp_path):
    _make_raw(tmp_path / "raw")
    ds.prepare_dataset(tmp_path / "raw", tmp_path, report_dir=tmp_path / "out")
    with pytest.raises(FileExistsError):
        ds.prepare_dataset(tmp_path / "raw", tmp_path, report_dir=tmp_path / "out")


def test_leakage_check_on_user_provided_split(tmp_path):
    for s in ("train", "validation", "test"):
        (tmp_path / s / "blast").mkdir(parents=True)
        _smooth_image(1).save(tmp_path / s / "blast" / "same.png")  # identical file in every split
    assert len(ds.check_split_leakage(tmp_path)) == 2


def test_class_weights_balance():
    w = ds.compute_class_weights(np.array([0] * 90 + [1] * 10), 2)
    assert w[1] > w[0] and abs(w[0] * 90 - w[1] * 10) < 1e-6
    w_smooth = ds.compute_class_weights(np.array([0] * 90 + [1] * 10), 2, power=0.5)
    assert 1.0 < w_smooth[1] / w_smooth[0] < w[1] / w[0]


def test_build_tf_dataset_shuffles_across_large_grouped_lists(tmp_path):
    pytest.importorskip("tensorflow")
    paths, labels = [], []
    for cls_idx in range(3):
        p = tmp_path / f"img_{cls_idx}.png"
        _smooth_image(cls_idx, size=(32, 32)).save(p)
        paths.extend([str(p)] * 900)  # 2700 > old 2048 buffer
        labels.extend([cls_idx] * 900)
    cfg = TrainConfig(img_size=32, batch_size=32, label_mode="int",
                      augmentation=ds.AugmentationConfig(enabled=False))
    tf_ds = ds.build_tf_dataset(paths, np.asarray(labels), cfg, 3, training=True)
    _, first_y = next(iter(tf_ds))
    assert len(set(first_y.numpy().tolist())) == 3


def test_config_cli_and_json(tmp_path):
    cfgfile = tmp_path / "c.json"
    cfgfile.write_text(json.dumps({"epochs": 5, "augmentation": {"zoom": 0.05}}))
    args = make_parser("t").parse_args(["--config", str(cfgfile), "--batch-size", "8", "--no-aug-vertical-flip"])
    cfg = build_config(args)
    assert (cfg.epochs, cfg.batch_size, cfg.augmentation.zoom, cfg.augmentation.vertical_flip) == (5, 8, 0.05, False)
    assert TrainConfig().seed == 42


def test_litecnn_is_lightweight_and_flat():
    pytest.importorskip("tensorflow")
    from ml.models.common import count_params, find_last_conv_layer
    from ml.models.riceleaf_litecnn import build_litecnn
    m = build_litecnn((96, 96, 3), 5)
    assert count_params(m)["total"] < 500_000
    assert m.output_shape == (None, 5) and m.get_layer("head_logits") and m.get_layer("head_softmax")
    assert find_last_conv_layer(m) == "final_relu"
    p = m(np.random.uniform(0, 255, (2, 96, 96, 3)).astype("float32"), training=False).numpy()
    assert np.allclose(p.sum(axis=1), 1.0, atol=1e-4)


@pytest.mark.parametrize("builder", ["litecnn", "mobilenetv3", "efficientnetb0"])
def test_gradcam_for_every_architecture(builder):
    pytest.importorskip("tensorflow")
    from ml.gradcam import GradCam, overlay_heatmap
    from ml.models import build_model
    cfg = TrainConfig(img_size=96, pretrained=False)
    model, used = build_model(builder, 5, cfg)
    assert used is False
    x = np.random.default_rng(0).uniform(0, 255, (1, 96, 96, 3)).astype("float32")
    cam, idx, probs = GradCam(model).heatmap(x)
    assert cam.ndim == 2 and cam.min() >= 0 and cam.max() <= 1.0 and 0 <= idx < 5 and abs(probs.sum() - 1) < 1e-4
    out = overlay_heatmap(Image.new("RGB", (200, 150)), cam)
    assert out.size == (200, 150)


def test_augmentation_pipeline_runs_and_keeps_range():
    pytest.importorskip("tensorflow")
    from ml.config import AugmentationConfig
    aug = ds.build_augmentation(AugmentationConfig())
    x = np.random.default_rng(0).uniform(0, 255, (4, 64, 64, 3)).astype("float32")
    y = np.asarray(aug(x, training=True))
    assert y.shape == x.shape and not np.allclose(x, y)
    assert ds.build_augmentation(AugmentationConfig(enabled=False)) is None
