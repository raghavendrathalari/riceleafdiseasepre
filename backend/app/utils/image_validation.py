"""Upload validation + basic image-quality heuristics.

IMPORTANT: these checks verify that the upload is a readable, reasonably sized photograph. They do NOT
verify that the picture shows a rice leaf (that would need a dedicated validation model).
"""
from __future__ import annotations

import io
import re
import warnings
from dataclasses import dataclass, field
from pathlib import PurePath

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.utils.errors import AppError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_FORMATS = {"JPEG", "PNG", "BMP", "WEBP"}


@dataclass
class ValidatedImage:
    image: Image.Image                  # RGB, EXIF-rotated, fully decoded
    filename: str                       # sanitised display name
    width: int
    height: int
    format: str
    size_bytes: int
    warnings: list[str] = field(default_factory=list)


def safe_filename(name: str | None, default: str = "upload") -> str:
    """Strip directories and unusual characters; never used as an on-disk path."""
    base = PurePath((name or "").replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._") or default
    stem, dot, ext = base.rpartition(".")
    if not dot:
        stem, ext = base, ""
    return (stem[:60].strip("._-") or default) + (("." + ext[:8].lower()) if ext else "")


def quality_warnings(img: Image.Image, recommended_side: int) -> list[str]:
    """Cheap heuristics (not a guarantee): resolution, blur, exposure, contrast."""
    out: list[str] = []
    w, h = img.size
    if min(w, h) < recommended_side:
        out.append(f"Low resolution ({w}x{h}). Images of at least {recommended_side}x{recommended_side} pixels give more reliable results.")
    small = img.convert("L")
    small.thumbnail((256, 256))
    g = np.asarray(small, dtype=np.float32)
    if g.shape[0] > 4 and g.shape[1] > 4:
        lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
        if float(lap.var()) < 15.0:
            out.append("The image looks blurry or out of focus. Please upload a sharper photo of the leaf.")
    mean, std = float(g.mean()), float(g.std())
    if mean < 40:
        out.append("The image is very dark. Please take the photo in better light.")
    elif mean > 225:
        out.append("The image is over-exposed (very bright). Please avoid direct glare.")
    if std < 12:
        out.append("The image has very low contrast, so details may be lost.")
    return out


def validate_image_bytes(data: bytes, filename: str | None, content_type: str | None, *, max_bytes: int,
                         min_side: int, recommended_side: int, max_pixels: int) -> ValidatedImage:
    safe_name = safe_filename(filename)
    ext = ("." + safe_name.rsplit(".", 1)[-1].lower()) if "." in safe_name else ""
    if not data:
        raise AppError(400, "EMPTY_FILE", "The uploaded file is empty. Please choose an image.")
    if len(data) > max_bytes:
        raise AppError(413, "FILE_TOO_LARGE", f"The image is too large. The maximum allowed size is {max_bytes / 1024 / 1024:.0f} MB.")
    if ext not in ALLOWED_EXTENSIONS:
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "Unsupported file type. Please upload a JPG, PNG, BMP or WEBP image.")
    if content_type and not content_type.lower().startswith(("image/", "application/octet-stream")):
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "The uploaded file is not an image. Please upload a JPG, PNG, BMP or WEBP image.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            probe = Image.open(io.BytesIO(data))
            fmt = probe.format or ""
            if probe.width * probe.height > max_pixels:
                raise AppError(413, "IMAGE_TOO_LARGE", "The image has too many pixels. Please upload a smaller image.")
            probe.verify()
            img = Image.open(io.BytesIO(data))
            img.load()
    except AppError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombWarning, Image.DecompressionBombError):
        raise AppError(400, "INVALID_IMAGE", "The file could not be read as an image. It may be corrupted. Please upload a different image.") from None

    if fmt not in ALLOWED_FORMATS:
        raise AppError(415, "UNSUPPORTED_FILE_TYPE", "Unsupported image format. Please upload a JPG, PNG, BMP or WEBP image.")
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    if min(w, h) < min_side:
        raise AppError(422, "IMAGE_TOO_SMALL", f"Image quality is too low ({w}x{h}). Please upload a clearer rice leaf image.")
    return ValidatedImage(img, safe_name, w, h, fmt, len(data), quality_warnings(img, recommended_side))
