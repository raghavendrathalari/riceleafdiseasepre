"""Dataset pipeline: structure detection, validation, de-duplication, leakage-safe splitting,
class-distribution analysis, and the tf.data input pipeline (resize, normalisation, augmentation).

CLI:
    python -m ml.dataset inspect              # detect structure, scan images, print the report
    python -m ml.dataset prepare --force      # data/raw/<class>/* -> data/{train,validation,test}/<class>/*

Pixel normalisation: the pipeline yields float32 pixels in [0, 255]; each model rescales/normalises
internally (see ml/models/*), so training and API inference share exactly one preprocessing contract.
"""
from __future__ import annotations

import hashlib
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

if __package__ in (None, ""):  # allow `python ml/dataset.py`
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml.config import DATA_DIR, OUTPUTS_DIR, AugmentationConfig, TrainConfig
from ml.utils.common import normalize_class_name, now_iso, save_json, set_seed, setup_logging

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
TF_NATIVE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
SPLIT_NAMES = ("train", "validation", "test")
SPLIT_ALIASES = {"val": "validation", "valid": "validation"}


# --------------------------------------------------------------------------- structure detection
def _image_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _class_dirs(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(d for d in folder.iterdir() if d.is_dir() and any(_image_files(d)))


def _find_split_dir(data_dir: Path, split: str) -> Path | None:
    for name in (split, *[a for a, s in SPLIT_ALIASES.items() if s == split]):
        if _class_dirs(data_dir / name):
            return data_dir / name
    return None


def detect_structure(data_dir: Path | str) -> dict:
    """Return {'kind': 'split'|'raw'|'missing', ...}. Supports both layouts automatically."""
    data_dir = Path(data_dir)
    train, val = _find_split_dir(data_dir, "train"), _find_split_dir(data_dir, "validation")
    test = _find_split_dir(data_dir, "test")
    if train and (val or test):
        return {"kind": "split", "train": train, "validation": val, "test": test}
    for candidate in (data_dir / "raw", data_dir):
        dirs = [d for d in _class_dirs(candidate) if d.name.lower() not in
                {"train", "validation", "val", "valid", "test", "raw"}]
        if dirs:
            return {"kind": "raw", "source": candidate, "classes": [d.name for d in dirs]}
    return {"kind": "missing"}


# --------------------------------------------------------------------------- scanning
@dataclass
class Record:
    path: Path
    label: str
    md5: str = ""
    dhash: int = 0
    ok: bool = True
    error: str = ""


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dhash(img: Image.Image, size: int = 8) -> int:
    g = np.asarray(img.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def scan_image(path: Path, label: str) -> Record:
    """Open, fully decode and fingerprint one image. Corrupt files are flagged, never raised."""
    rec = Record(path=path, label=label)
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:   # verify() invalidates the handle -> reopen and decode
            im.load()
            if min(im.size) < 8:
                raise ValueError(f"image too small {im.size}")
            rec.dhash = _dhash(im)
        rec.md5 = _md5(path)
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        rec.ok, rec.error = False, str(exc)
    return rec


def scan_directory(root: Path, classes: list[Path] | None = None) -> list[Record]:
    records: list[Record] = []
    for cdir in classes or _class_dirs(root):
        label = normalize_class_name(cdir.name)
        files = _image_files(cdir)
        log.info("Scanning %-28s %5d files", cdir.name, len(files))
        records.extend(scan_image(p, label) for p in files)
    return records


# --------------------------------------------------------------------------- analysis
def class_distribution(records: list[Record]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in records:
        out[r.label] = out.get(r.label, 0) + 1
    return dict(sorted(out.items()))


def imbalance_ratio(dist: dict[str, int]) -> float:
    vals = [v for v in dist.values() if v]
    return round(max(vals) / min(vals), 2) if vals else 0.0


def remove_exact_duplicates(records: list[Record]) -> tuple[list[Record], list[Record]]:
    """Drop byte-identical files (global, across classes). Returns (kept, dropped)."""
    seen: dict[str, Record] = {}
    kept, dropped = [], []
    for r in records:
        if r.md5 in seen:
            dropped.append(r)
        else:
            seen[r.md5] = r
            kept.append(r)
    return kept, dropped


def group_near_duplicates(records: list[Record], max_distance: int = 2, max_n: int = 20000) -> list[int]:
    """Union-find over dHash Hamming distance; returns a group id per record.

    Near-duplicates (resized / re-compressed / lightly edited copies of one photo) are placed in the
    same group so the splitter keeps them in the *same* split -> prevents train/test leakage.
    """
    n = len(records)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    hashes = np.array([[(r.dhash >> (8 * k)) & 0xFF for k in range(8)] for r in records], dtype=np.uint8)
    if n and (max_distance <= 0 or n > max_n):
        # exact-hash grouping only (O(n)) - used for very large datasets
        first: dict[int, int] = {}
        for i, r in enumerate(records):
            j = first.setdefault(r.dhash, i)
            parent[find(i)] = find(j)
    elif n:
        table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
        for i in range(n - 1):
            dist = table[np.bitwise_xor(hashes[i + 1:], hashes[i])].sum(axis=1)
            for j in np.nonzero(dist <= max_distance)[0]:
                parent[find(i)] = find(i + 1 + int(j))
    return [find(i) for i in range(n)]


def group_split(records: list[Record], groups: list[int], val: float, test: float, seed: int) -> dict[str, list[Record]]:
    """Stratified (per class) split where whole groups move together."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[Record]] = {s: [] for s in SPLIT_NAMES}
    by_class: dict[str, dict[int, list[Record]]] = {}
    for r, g in zip(records, groups):
        by_class.setdefault(r.label, {}).setdefault(g, []).append(r)
    for label, gmap in sorted(by_class.items()):
        gids = sorted(gmap)
        rng.shuffle(gids)
        total = sum(len(gmap[g]) for g in gids)
        targets = {"test": test * total, "validation": val * total}
        counts = {"test": 0, "validation": 0}
        for g in gids:
            members = gmap[g]
            if counts["test"] < targets["test"]:
                dest = "test"
            elif counts["validation"] < targets["validation"]:
                dest = "validation"
            else:
                dest = "train"
            if dest != "train":
                counts[dest] += len(members)
            out[dest].extend(members)
    return out


# --------------------------------------------------------------------------- prepare (raw -> splits)
def _copy_or_convert(rec: Record, dest_dir: Path) -> Path:
    """Copy file; re-encode to RGB PNG when TensorFlow could not read it natively or EXIF-rotation applies."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    ext = rec.path.suffix.lower()
    with Image.open(rec.path) as im:
        needs_convert = (ext not in TF_NATIVE_EXTS or im.mode not in ("RGB", "L")
                         or im.getexif().get(0x0112, 1) != 1)
        if needs_convert:
            im = ImageOps.exif_transpose(im).convert("RGB")
            dest = dest_dir / f"{rec.path.stem}_{rec.md5[:8]}.png"
            im.save(dest)
            return dest
    dest = dest_dir / f"{rec.path.stem}_{rec.md5[:8]}{ext}"
    shutil.copy2(rec.path, dest)
    return dest


def prepare_dataset(source: Path, out_dir: Path, val_split: float = 0.15, test_split: float = 0.15,
                    seed: int = 42, near_distance: int = 2, force: bool = False,
                    report_dir: Path | None = None) -> dict:
    """Validate, de-duplicate, leakage-safe split and copy ``source/<class>/*`` into ``out_dir/<split>/<class>/*``."""
    set_seed(seed)
    out_dir = Path(out_dir)
    existing = [out_dir / s for s in SPLIT_NAMES if _class_dirs(out_dir / s)]
    if existing and not force:
        raise FileExistsError(f"{[str(p) for p in existing]} already contain images. "
                              "Use --force to rebuild the split (existing split folders are deleted).")
    if not 0 < val_split + test_split < 0.8:
        raise ValueError("val_split + test_split must be between 0 and 0.8")

    records = scan_directory(source)
    if not records:
        raise FileNotFoundError(f"No class folders with images found in {source}")
    corrupt = [r for r in records if not r.ok]
    good = [r for r in records if r.ok]
    good, dup = remove_exact_duplicates(good)
    dist_raw = class_distribution(good)
    too_small = [c for c, n in dist_raw.items() if n < 10]
    if too_small:
        raise ValueError(f"Classes with fewer than 10 usable images: {too_small}. Add more images before training.")

    groups = group_near_duplicates(good, near_distance)
    n_groups = len(set(groups))
    splits = group_split(good, groups, val_split, test_split, seed)

    for s in SPLIT_NAMES:
        shutil.rmtree(out_dir / s, ignore_errors=True)
    manifest: dict[str, dict[str, list[str]]] = {s: {} for s in SPLIT_NAMES}
    for s, recs in splits.items():
        for r in recs:
            dest = _copy_or_convert(r, out_dir / s / r.label)
            manifest[s].setdefault(r.label, []).append(dest.name)

    dist = {s: class_distribution(recs) for s, recs in splits.items()}
    report = {
        "generated_at": now_iso(), "seed": seed, "source": str(source), "output": str(out_dir),
        "total_files_found": len(records), "corrupt_files": [{"path": str(r.path), "error": r.error} for r in corrupt],
        "exact_duplicates_removed": [str(r.path) for r in dup],
        "near_duplicate_groups": n_groups, "near_duplicate_distance": near_distance,
        "usable_images": len(good), "class_distribution_raw": dist_raw,
        "imbalance_ratio": imbalance_ratio(dist_raw), "split_distribution": dist,
        "ratios": {"train": round(1 - val_split - test_split, 3), "validation": val_split, "test": test_split},
        "leakage_note": "Exact duplicates removed globally; near-duplicate groups (dHash) never span splits.",
    }
    save_json(report, out_dir / "dataset_report.json")
    save_json(manifest, out_dir / "split_manifest.json")
    try:
        from ml.utils.plotting import plot_class_distribution
        plot_class_distribution(dist, (report_dir or OUTPUTS_DIR) / "dataset" / "class_distribution.png")
    except Exception as exc:  # plotting is optional
        log.warning("Could not draw class distribution plot: %s", exc)
    log.info("Prepared dataset: %s", {s: sum(d.values()) for s, d in dist.items()})
    return report


def check_split_leakage(data_dir: Path | str) -> list[tuple[str, str]]:
    """Find byte-identical files that appear in more than one split of an *existing* split dataset."""
    from concurrent.futures import ThreadPoolExecutor

    info = detect_structure(data_dir)
    if info["kind"] != "split":
        return []
    items = [
        (split, p)
        for split in SPLIT_NAMES
        if (folder := info.get(split))
        for p in _image_files(Path(folder))
    ]
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = list(pool.map(_md5, [p for _, p in items]))
    seen: dict[str, tuple[str, Path]] = {}
    leaks: list[tuple[str, str]] = []
    for (split, p), h in zip(items, hashes):
        if h in seen and seen[h][0] != split:
            leaks.append((str(seen[h][1]), str(p)))
        seen.setdefault(h, (split, p))
    return leaks


# --------------------------------------------------------------------------- loading splits
@dataclass
class SplitData:
    class_names: list[str]
    paths: dict[str, list[str]]
    labels: dict[str, np.ndarray]
    leakage: list[tuple[str, str]]

    def counts(self) -> dict[str, dict[str, int]]:
        return {s: {c: int((self.labels[s] == i).sum()) for i, c in enumerate(self.class_names)} for s in self.paths}


def load_splits(data_dir: Path | str, auto_prepare: bool = True, val_split: float = 0.15,
                test_split: float = 0.15, seed: int = 42, near_distance: int = 2) -> SplitData:
    """Locate train/validation/test image lists, preparing them from raw class folders if needed."""
    data_dir = Path(data_dir)
    info = detect_structure(data_dir)
    if info["kind"] == "missing":
        raise FileNotFoundError(
            f"No dataset found in '{data_dir}'. Put class folders in '{data_dir / 'raw'}' "
            "(e.g. raw/blast/*.jpg) or ready-made train/validation/test folders in the data directory. "
            "See README -> Dataset setup.")
    if info["kind"] == "raw":
        if not auto_prepare:
            raise RuntimeError("Dataset has not been split yet. Run: python -m ml.dataset prepare")
        log.info("Class-folder dataset detected in %s -> creating train/validation/test split", info["source"])
        prepare_dataset(info["source"], data_dir, val_split, test_split, seed, near_distance, force=True)
        info = detect_structure(data_dir)

    train_dir = Path(info["train"])
    class_names = sorted(normalize_class_name(d.name) for d in _class_dirs(train_dir))
    paths: dict[str, list[str]] = {}
    labels: dict[str, np.ndarray] = {}
    for split in SPLIT_NAMES:
        folder = info.get(split)
        p, y = [], []
        if folder:
            for cdir in _class_dirs(Path(folder)):
                key = normalize_class_name(cdir.name)
                if key not in class_names:
                    log.warning("Class '%s' in %s is not present in train - ignored", cdir.name, split)
                    continue
                files = _image_files(cdir)
                p.extend(str(f) for f in files)
                y.extend([class_names.index(key)] * len(files))
        if not p and split == "test":
            log.warning("No test split found - test metrics will be unavailable")
        paths[split], labels[split] = p, np.asarray(y, dtype=np.int32)
    if not paths["validation"]:
        raise FileNotFoundError("No validation split found. Provide a validation folder or use a class-folder dataset.")
    leaks = check_split_leakage(data_dir)
    if leaks:
        log.warning("DATA LEAKAGE: %d identical image(s) appear in more than one split (e.g. %s <-> %s). "
                    "Metrics will be optimistic. Re-split with `python -m ml.dataset prepare --force`.",
                    len(leaks), leaks[0][0], leaks[0][1])
    return SplitData(class_names, paths, labels, leaks)


def compute_class_weights(labels: np.ndarray, num_classes: int, power: float = 1.0) -> dict[int, float]:
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts[counts == 0] = 1
    weights = (len(labels) / (num_classes * counts)) ** power
    if power != 1.0:
        weights = weights / np.mean(weights)
    return {i: float(w) for i, w in enumerate(weights)}


# --------------------------------------------------------------------------- tf.data pipeline
def build_augmentation(cfg: AugmentationConfig):
    """Keras preprocessing layers (active only when called with training=True)."""
    import keras
    from keras import layers

    if not cfg.enabled:
        return None
    steps = []
    if cfg.horizontal_flip or cfg.vertical_flip:
        mode = ("horizontal_and_vertical" if cfg.horizontal_flip and cfg.vertical_flip
                else "horizontal" if cfg.horizontal_flip else "vertical")
        steps.append(layers.RandomFlip(mode))
    if cfg.rotation_degrees > 0:
        steps.append(layers.RandomRotation(cfg.rotation_degrees / 360.0, fill_mode="reflect"))
    if cfg.width_shift > 0 or cfg.height_shift > 0:
        steps.append(layers.RandomTranslation(cfg.height_shift, cfg.width_shift, fill_mode="reflect"))
    if cfg.zoom > 0:
        steps.append(layers.RandomZoom((-cfg.zoom, cfg.zoom), fill_mode="reflect"))
    if cfg.brightness > 0:
        steps.append(layers.RandomBrightness(cfg.brightness, value_range=(0, 255)))
    if cfg.contrast > 0:
        steps.append(layers.RandomContrast(cfg.contrast))
    return keras.Sequential(steps, name="augmentation") if steps else None


def build_tf_dataset(paths: list[str], labels: np.ndarray, cfg: TrainConfig, num_classes: int, training: bool):
    """Decode -> resize -> (shuffle) -> batch -> augment (train only) -> prefetch. Pixels stay in [0, 255]."""
    import tensorflow as tf

    size = cfg.img_size

    def load(path, label):
        data = tf.io.read_file(path)
        img = tf.io.decode_image(data, channels=3, expand_animations=False)
        img = tf.image.resize(img, (size, size), method="bilinear", antialias=True)
        img = tf.clip_by_value(tf.cast(img, tf.float32), 0.0, 255.0)
        img.set_shape((size, size, 3))
        if cfg.label_mode == "categorical":
            label = tf.one_hot(label, num_classes)
        return img, label

    paths_arr = np.asarray(paths)
    labels_arr = np.asarray(labels, dtype=np.int32)
    if training and len(paths_arr) > 1:
        perm = np.random.default_rng(cfg.seed).permutation(len(paths_arr))
        paths_arr, labels_arr = paths_arr[perm], labels_arr[perm]

    ds = tf.data.Dataset.from_tensor_slices((paths_arr, labels_arr))
    if training and len(paths_arr) > 1:
        ds = ds.shuffle(len(paths_arr), seed=cfg.seed, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(cfg.batch_size)
    if training:
        aug = build_augmentation(cfg.augmentation)
        if aug is not None:
            ds = ds.map(lambda x, y: (tf.clip_by_value(aug(x, training=True), 0.0, 255.0), y),
                        num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------------------------------- CLI
def main() -> None:
    import argparse
    setup_logging()
    parser = argparse.ArgumentParser(description="Rice leaf dataset tools")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ins = sub.add_parser("inspect", help="Detect structure and print class distribution / corrupt / duplicates")
    p_ins.add_argument("--data-dir", default=str(DATA_DIR))
    p_prep = sub.add_parser("prepare", help="Split data/raw/<class>/* into train/validation/test")
    p_prep.add_argument("--source", default=None, help="Class-folder directory (default: <data-dir>/raw)")
    p_prep.add_argument("--data-dir", default=str(DATA_DIR))
    p_prep.add_argument("--val-split", type=float, default=0.15)
    p_prep.add_argument("--test-split", type=float, default=0.15)
    p_prep.add_argument("--seed", type=int, default=42)
    p_prep.add_argument("--near-duplicate-distance", type=int, default=2)
    p_prep.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.cmd == "inspect":
        info = detect_structure(args.data_dir)
        print("Structure:", {k: (str(v) if isinstance(v, Path) else v) for k, v in info.items()})
        if info["kind"] == "missing":
            print(f"No dataset found. Place class folders in {Path(args.data_dir) / 'raw'}. See README.")
            return
        if info["kind"] == "raw":
            recs = scan_directory(info["source"])
            good = [r for r in recs if r.ok]
            uniq, dups = remove_exact_duplicates(good)
            dist = class_distribution(uniq)
            print("Class distribution:", dist, "| imbalance ratio:", imbalance_ratio(dist))
            print(f"Corrupt: {len(recs) - len(good)} | exact duplicates: {len(dups)}")
        else:
            data = load_splits(args.data_dir, auto_prepare=False)
            print("Classes:", data.class_names)
            for s, c in data.counts().items():
                print(f"  {s:<11}", c)
            print("Cross-split duplicates:", len(data.leakage))
    else:
        source = Path(args.source) if args.source else Path(args.data_dir) / "raw"
        rep = prepare_dataset(source, Path(args.data_dir), args.val_split, args.test_split, args.seed,
                              args.near_duplicate_distance, args.force)
        print(rep["split_distribution"])


if __name__ == "__main__":
    main()
