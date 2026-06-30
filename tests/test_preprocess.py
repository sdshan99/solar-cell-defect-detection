import numpy as np

from src.preprocess import preprocess, to_grayscale


def test_to_grayscale_from_bgr():
    img = np.zeros((32, 32, 3), dtype=np.uint8)
    gray = to_grayscale(img)
    assert gray.ndim == 2
    assert gray.shape == (32, 32)


def test_preprocess_returns_uint8_grayscale():
    img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    out = preprocess(img)
    assert out.dtype == np.uint8
    assert out.ndim == 2
    assert out.shape == (64, 64)


def test_preprocess_normalizes_range():
    # A low-contrast image should be stretched towards full range.
    img = np.full((64, 64), 100, dtype=np.uint8)
    img[10:20, 10:20] = 120
    out = preprocess(img, denoise=False)
    assert out.max() > out.min()
