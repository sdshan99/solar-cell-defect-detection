"""Synthetic EL image generator.

Generates realistic-looking grayscale electroluminescence images of solar
cells so the project is fully self-contained and demoable without proprietary
factory data. Each image has:

* A bright cell background (active silicon emits in EL).
* Busbars and fingers (the dark conductor grid).
* Optionally injected defects: cracks, micro-cracks, dark/dead regions and
  finger interruptions.

The generator is deterministic given a seed, so demos are reproducible.
"""

from __future__ import annotations

import os
import random
from typing import List, Tuple

import cv2
import numpy as np


def _draw_grid(img: np.ndarray) -> None:
    h, w = img.shape
    # Busbars (thick vertical conductors) - light-gray lines, well above the
    # darkness of a genuine defect.
    for bx in (int(w * 0.33), int(w * 0.66)):
        cv2.line(img, (bx, 0), (bx, h), color=140, thickness=max(2, w // 120))
    # Fingers (thin horizontal conductors).
    step = max(8, h // 40)
    for y in range(step, h, step):
        cv2.line(img, (0, y), (w, y), color=160, thickness=1)


def _inject_crack(img: np.ndarray, rng: random.Random, micro: bool = False) -> None:
    h, w = img.shape
    x1 = rng.randint(0, w - 1)
    y1 = rng.randint(0, h - 1)
    length = rng.randint(w // 8, w // 3) if micro else rng.randint(w // 3, int(w * 0.8))
    # Diagonal orientation - real cell cracks rarely run exactly parallel to
    # the busbar/finger grid, and this keeps them distinguishable from it.
    quadrant = rng.choice([1, -1])
    angle = quadrant * rng.uniform(np.deg2rad(20), np.deg2rad(70))
    x2 = int(np.clip(x1 + length * np.cos(angle), 0, w - 1))
    y2 = int(np.clip(y1 + length * np.sin(angle), 0, h - 1))
    thickness = 2 if micro else rng.randint(3, 4)
    cv2.line(img, (x1, y1), (x2, y2), color=15, thickness=thickness)


def _inject_dark_region(img: np.ndarray, rng: random.Random) -> None:
    h, w = img.shape
    cx, cy = rng.randint(0, w - 1), rng.randint(0, h - 1)
    rx = rng.randint(w // 20, w // 8)
    ry = rng.randint(h // 20, h // 8)
    cv2.ellipse(img, (cx, cy), (rx, ry), 0, 0, 360, color=20, thickness=-1)


def _inject_finger_interruption(img: np.ndarray, rng: random.Random) -> None:
    h, w = img.shape
    y = rng.randint(0, h - 1)
    x = rng.randint(0, w - w // 6)
    cv2.rectangle(img, (x, y - 2), (x + w // 8, y + 2), color=18, thickness=-1)


def generate_el_image(
    size: int = 640,
    *,
    seed: int = 0,
    defect_prob: float = 0.7,
    max_defects: int = 4,
) -> Tuple[np.ndarray, List[str]]:
    """Generate one synthetic EL image.

    Returns:
        (image, defect_labels) where ``defect_labels`` is the ground-truth list
        of injected defect types (empty for a healthy cell).
    """
    rng = random.Random(seed)

    base = rng.randint(180, 210)
    img = np.full((size, size), base, dtype=np.uint8)

    # Gentle brightness gradient (real cells are not perfectly uniform).
    grad = np.linspace(-15, 15, size, dtype=np.float32)
    img = np.clip(img.astype(np.float32) + grad[None, :], 0, 255).astype(np.uint8)

    _draw_grid(img)

    labels: List[str] = []
    if rng.random() < defect_prob:
        n = rng.randint(1, max_defects)
        # Note: finger_interruption defects are visually identical to the
        # conductor grid and are only reliably separable by a trained model
        # (YOLO backend), so they are not injected into the classical-CV demo.
        injectors = [
            ("crack", lambda: _inject_crack(img, rng, micro=False)),
            ("micro_crack", lambda: _inject_crack(img, rng, micro=True)),
            ("dark_region", lambda: _inject_dark_region(img, rng)),
        ]
        for _ in range(n):
            label, fn = rng.choice(injectors)
            fn()
            labels.append(label)

    # Sensor noise.
    noise = np.random.default_rng(seed).normal(0, 6, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img, labels


def generate_dataset(
    out_dir: str,
    count: int = 10,
    *,
    size: int = 640,
    seed: int = 42,
) -> List[str]:
    """Generate ``count`` synthetic EL images into ``out_dir``.

    Returns the list of written file paths.
    """
    os.makedirs(out_dir, exist_ok=True)
    paths: List[str] = []
    for i in range(count):
        img, labels = generate_el_image(size=size, seed=seed + i)
        tag = "ok" if not labels else "def"
        name = f"CELL_{seed + i:05d}_{tag}.png"
        path = os.path.join(out_dir, name)
        cv2.imwrite(path, img)
        paths.append(path)
    return paths
