import io

import pytest
from PIL import Image

from app.utils.errors import AppError
from app.utils.image_validation import safe_filename, validate_image_bytes
from tests.conftest import image_bytes

KW = dict(max_bytes=1_000_000, min_side=64, recommended_side=224, max_pixels=10_000_000)


def validate(data, name="leaf.png", ctype="image/png", **over):
    return validate_image_bytes(data, name, ctype, **{**KW, **over})


def test_valid_image_passes():
    v = validate(image_bytes((300, 300)))
    assert (v.width, v.height) == (300, 300) and v.image.mode == "RGB"


def test_empty_file_rejected():
    with pytest.raises(AppError) as e:
        validate(b"")
    assert e.value.status_code == 400


def test_wrong_extension_rejected():
    with pytest.raises(AppError) as e:
        validate(image_bytes(), name="notes.txt", ctype="text/plain")
    assert e.value.status_code == 415


def test_text_pretending_to_be_image_rejected():
    with pytest.raises(AppError) as e:
        validate(b"this is not an image", name="leaf.jpg", ctype="image/jpeg")
    assert e.value.status_code == 400 and e.value.code == "INVALID_IMAGE"


def test_truncated_image_rejected():
    data = image_bytes((300, 300), "PNG")
    with pytest.raises(AppError) as e:
        validate(data[: len(data) // 3])
    assert e.value.status_code == 400


def test_too_large_rejected():
    with pytest.raises(AppError) as e:
        validate(image_bytes((300, 300)), max_bytes=100)
    assert e.value.status_code == 413


def test_too_small_gives_quality_message():
    with pytest.raises(AppError) as e:
        validate(image_bytes((32, 32)))
    assert e.value.status_code == 422 and "too low" in e.value.message


def test_gif_format_rejected():
    buf = io.BytesIO()
    Image.new("RGB", (100, 100)).save(buf, format="GIF")
    with pytest.raises(AppError) as e:
        validate(buf.getvalue(), name="leaf.png")
    assert e.value.status_code == 415


def test_quality_warnings_for_flat_dark_low_res():
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), (5, 5, 5)).save(buf, format="PNG")
    v = validate(buf.getvalue())
    text = " ".join(v.warnings).lower()
    assert "low resolution" in text and "dark" in text and "blurry" in text


def test_safe_filename_blocks_traversal():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("C:\\Users\\me\\leaf photo (1).JPG") == "leaf_photo_1.jpg"
    assert safe_filename("") == "upload"
