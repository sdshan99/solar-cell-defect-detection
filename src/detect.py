"""Defect detection.

Two backends:

* ``yolo``     - Ultralytics YOLOv8, used when the package is installed and a
                 trained weights file (e.g. ``models/solar_defects.pt``) exists.
* ``classical``- A dependency-light OpenCV detector (adaptive threshold +
                 morphology + contour shape analysis). This makes the repo
                 runnable end-to-end without a trained model, and demonstrates
                 classical CV defect localisation.

The backend is selected automatically: YOLO if available, otherwise classical.
Both return a uniform list of :class:`Detection` objects.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Detection:
    """A single detected defect."""

    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x, y, w, h (pixels)
    area: int

    def as_dict(self) -> dict:
        x, y, w, h = self.bbox
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 3),
            "bbox": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)},
            "area_px": int(self.area),
        }


# Labels the classical detector can produce.
CRACK = "crack"
MICRO_CRACK = "micro_crack"
DARK_REGION = "dark_region"
FINGER_INTERRUPTION = "finger_interruption"


class DefectDetector:
    """Detect defects in a preprocessed EL image."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        conf: float = 0.25,
        backend: str = "auto",
        min_area_ratio: float = 0.0003,
    ):
        """
        Args:
            model_path: Path to YOLOv8 weights (.pt).
            conf: Confidence threshold for the YOLO backend.
            backend: "auto", "yolo", or "classical".
            min_area_ratio: Min contour area (as fraction of image) for the
                classical backend, to reject noise.
        """
        self.conf = conf
        self.min_area_ratio = min_area_ratio
        self.model = None
        self.backend = "classical"

        if backend in ("auto", "yolo"):
            self.model = self._try_load_yolo(model_path)
            if self.model is not None:
                self.backend = "yolo"
            elif backend == "yolo":
                log.warning(
                    "YOLO backend requested but unavailable; "
                    "falling back to classical CV detector."
                )

        log.info("DefectDetector initialised with backend=%s", self.backend)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def detect(self, image: np.ndarray) -> List[Detection]:
        """Return the list of defects found in ``image`` (preprocessed gray)."""
        if self.backend == "yolo":
            return self._detect_yolo(image)
        return self._detect_classical(image)

    # ------------------------------------------------------------------ #
    # YOLO backend
    # ------------------------------------------------------------------ #
    def _try_load_yolo(self, model_path: Optional[str]):
        if not model_path:
            return None
        try:
            import os

            if not os.path.exists(model_path):
                log.info("YOLO weights not found at %s", model_path)
                return None
            from ultralytics import YOLO  # type: ignore

            log.info("Loading YOLOv8 model from %s", model_path)
            return YOLO(model_path)
        except Exception as exc:  # pragma: no cover - optional dependency
            log.info("Could not load YOLO backend: %s", exc)
            return None

    def _detect_yolo(self, image: np.ndarray) -> List[Detection]:  # pragma: no cover
        # YOLO expects a 3-channel image.
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        results = self.model(image, conf=self.conf, verbose=False)
        detections: List[Detection] = []
        for r in results:
            names = r.names
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                w, h = x2 - x1, y2 - y1
                cls_id = int(box.cls[0])
                detections.append(
                    Detection(
                        label=names.get(cls_id, str(cls_id)),
                        confidence=float(box.conf[0]),
                        bbox=(int(x1), int(y1), int(w), int(h)),
                        area=int(w * h),
                    )
                )
        return detections

    # ------------------------------------------------------------------ #
    # Classical CV backend
    # ------------------------------------------------------------------ #
    def _detect_classical(self, gray: np.ndarray) -> List[Detection]:
        if gray.ndim == 3:
            gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape
        img_area = float(h * w)
        min_area = img_area * self.min_area_ratio

        # Defects (cracks, dead/dark regions) appear markedly DARKER than both
        # the healthy cell material AND the regular busbar/finger conductor
        # grid. We isolate the darkest structures with an intensity threshold
        # derived from the image statistics, which ignores the mid-tone grid.
        blur = cv2.medianBlur(gray, 3)
        mean = float(blur.mean())
        cutoff = max(40.0, mean * 0.40)
        _, mask = cv2.threshold(blur, cutoff, 255, cv2.THRESH_BINARY_INV)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        # Bridge small gaps so a fragmented crack reads as one contour.
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detections: List[Detection] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < min_area:
                continue

            x, y, bw, bh = cv2.boundingRect(c)

            # True geometry via the minimum-area (rotated) rectangle, so a
            # diagonal crack is measured along its own axis rather than by its
            # axis-aligned bounding box.
            (_, _), (rw, rh), angle = cv2.minAreaRect(c)
            length = max(rw, rh)
            width = max(1.0, min(rw, rh))
            elong = length / width
            # Distance of the rect orientation from an image axis (0 = aligned).
            axis_dist = min(abs(angle) % 90, 90 - (abs(angle) % 90))

            # Reject the conductor grid: busbars/fingers are long, thin, and
            # axis-aligned. Genuine cracks are diagonal/jagged; dead regions
            # are blob-like (low elongation), so neither is dropped here.
            if elong > 6.0 and axis_dist < 12.0:
                continue

            label, conf = self._classify_shape(elong, length, max(w, h))
            detections.append(
                Detection(
                    label=label,
                    confidence=round(conf, 3),
                    bbox=(int(x), int(y), int(bw), int(bh)),
                    area=int(area),
                )
            )

        # Strongest defects first.
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections

    @staticmethod
    def _classify_shape(elong: float, length: float, img_dim: int) -> Tuple[str, float]:
        """Heuristic mapping of contour geometry to a defect class.

        Args:
            elong: Elongation (length / width) of the rotated bounding rect.
            length: Long side of the rotated rect (pixels).
            img_dim: Larger image dimension (pixels).
        """
        spans_cell = length > 0.4 * img_dim

        if elong >= 4.0:
            # Long and thin -> crack family.
            if spans_cell:
                return CRACK, min(0.97, 0.55 + elong / 40.0)
            return MICRO_CRACK, min(0.9, 0.5 + elong / 40.0)
        if elong >= 2.5:
            return FINGER_INTERRUPTION, 0.7
        # Blobby -> dead / dark region.
        return DARK_REGION, 0.85
