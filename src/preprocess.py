"""EL image preprocessing.

Electroluminescence (EL) images of solar cells are low-contrast, noisy
grayscale captures. Before detection we:

1. Convert to single-channel grayscale.
2. Denoise (Gaussian + optional median) to suppress sensor noise.
3. Normalize intensity to the full 0-255 range.
4. Enhance local contrast with CLAHE so faint micro-cracks become visible.
"""

from __future__ import annotations

import cv2
import numpy as np


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Return a single-channel grayscale image regardless of input channels."""
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def preprocess(
    img: np.ndarray,
    *,
    denoise: bool = True,
    clahe_clip: float = 2.0,
    clahe_grid: int = 8,
) -> np.ndarray:
    """Preprocess a raw EL image into an enhanced grayscale image.

    Args:
        img: Raw image (BGR or grayscale).
        denoise: Apply Gaussian + median denoising.
        clahe_clip: CLAHE clip limit (higher = stronger local contrast).
        clahe_grid: CLAHE tile grid size.

    Returns:
        uint8 grayscale image, normalized and contrast-enhanced.
    """
    gray = to_grayscale(img)

    if denoise:
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        gray = cv2.medianBlur(gray, 3)

    norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    norm = norm.astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
    enhanced = clahe.apply(norm)

    return enhanced
