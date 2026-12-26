import numpy as np
from PIL import Image

from app.utils.preprocessing import preprocess_image


def test_shape_dtype_range():
    img = Image.fromarray((np.random.rand(120, 200, 3) * 255).astype("uint8"))
    x = preprocess_image(img, 96)
    assert x.shape == (1, 96, 96, 3) and x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 255.0


def test_grayscale_and_rgba_converted():
    for mode in ("L", "RGBA"):
        x = preprocess_image(Image.new(mode, (80, 80)), 64)
        assert x.shape == (1, 64, 64, 3)
