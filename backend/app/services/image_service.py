"""Reading uploads safely and storing sanitised copies for the history page."""
from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import UploadFile
from PIL import Image

from app.config import Settings
from app.utils.errors import AppError
from app.utils.image_validation import ValidatedImage, validate_image_bytes

log = logging.getLogger(__name__)
MAX_STORED_SIDE = 1024


def read_and_validate(upload: UploadFile, settings: Settings) -> ValidatedImage:
    """Read at most max_upload_bytes+1 bytes (never the whole oversized body) and validate."""
    try:
        data = upload.file.read(settings.max_upload_bytes + 1)
    except Exception:
        raise AppError(400, "UPLOAD_FAILED", "The upload could not be read. Please try again.") from None
    return validate_image_bytes(
        data, upload.filename, upload.content_type, max_bytes=settings.max_upload_bytes,
        min_side=settings.min_image_side, recommended_side=settings.recommended_image_side,
        max_pixels=settings.max_image_pixels)


def _store(image: Image.Image, folder: Path, max_side: int | None = MAX_STORED_SIDE) -> str:
    """Save as JPEG under a random name (user-supplied names never touch the file system).
    Re-encoding also removes EXIF metadata such as GPS coordinates."""
    folder.mkdir(parents=True, exist_ok=True)
    img = image.convert("RGB")
    if max_side:
        img.thumbnail((max_side, max_side))
    name = f"{uuid.uuid4().hex}.jpg"
    img.save(folder / name, format="JPEG", quality=90)
    return name


def store_original(image: Image.Image, settings: Settings) -> str | None:
    if not settings.store_uploads:
        return None
    try:
        return _store(image, settings.uploads_dir / "images")
    except OSError:
        log.exception("Could not store uploaded image")
        return None


def store_gradcam(image: Image.Image, settings: Settings) -> str | None:
    if not settings.store_uploads:
        return None
    try:
        return _store(image, settings.uploads_dir / "gradcam")
    except OSError:
        log.exception("Could not store Grad-CAM image")
        return None
