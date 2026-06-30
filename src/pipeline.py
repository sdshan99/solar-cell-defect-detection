"""End-to-end inspection pipeline.

For each EL image:

    preprocess -> detect -> classify -> build MES payload
                -> send to MES (TCP/IP) -> archive image (SMB)
                -> write traceability JSON

Designed to run out-of-the-box: MES/SMB are optional and degrade gracefully,
and a per-image annotated overlay is written for visual inspection.
"""

from __future__ import annotations

import json
import logging
import os
from typing import List, Optional

import cv2

from .classify import classify_severity
from .config import AppConfig
from .detect import DefectDetector, Detection
from .mes import MESClient, build_payload
from .preprocess import preprocess
from .smb_store import ImageArchiver

log = logging.getLogger(__name__)

# BGR colours per defect label for the annotated overlay.
_COLORS = {
    "crack": (0, 0, 255),
    "micro_crack": (0, 128, 255),
    "dark_region": (255, 128, 0),
    "finger_interruption": (0, 200, 255),
}
_SEVERITY_COLOR = {"OK": (0, 180, 0), "MINOR": (0, 200, 255), "CRITICAL": (0, 0, 255)}


def cell_id_from_path(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def annotate(image, detections: List[Detection], severity: str):
    """Return a BGR image with defect boxes and a severity banner drawn on it."""
    if image.ndim == 2:
        canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    else:
        canvas = image.copy()

    for d in detections:
        x, y, w, h = d.bbox
        color = _COLORS.get(d.label, (200, 200, 200))
        cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            canvas,
            f"{d.label} {d.confidence:.2f}",
            (x, max(12, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1,
            cv2.LINE_AA,
        )

    banner = _SEVERITY_COLOR.get(severity, (255, 255, 255))
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 24), banner, -1)
    cv2.putText(
        canvas,
        f"{severity}  ({len(detections)} defects)",
        (8, 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return canvas


class InspectionPipeline:
    """Orchestrates the full inspection of EL images."""

    def __init__(self, config: AppConfig):
        self.config = config
        self.detector = DefectDetector(
            model_path=config.detector.model_path,
            conf=config.detector.conf,
            backend=config.detector.backend,
            min_area_ratio=config.detector.min_area_ratio,
        )
        self.mes = MESClient(
            host=config.mes.host,
            port=config.mes.port,
            timeout=config.mes.timeout,
            enabled=config.mes.enabled,
        )
        self.archiver = ImageArchiver(config.smb)

        os.makedirs(config.output_dir, exist_ok=True)

    def inspect_image(self, image_path: str) -> dict:
        """Run the full pipeline on a single image and return its MES payload."""
        raw = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        cell_id = cell_id_from_path(image_path)

        enhanced = preprocess(raw)
        detections = self.detector.detect(enhanced)
        severity = classify_severity(
            detections,
            critical_count=self.config.severity.critical_count,
            critical_labels=self.config.severity.critical_labels,
            min_confidence=self.config.severity.min_confidence,
        )

        payload = build_payload(
            cell_id,
            severity,
            detections,
            line_id=self.config.mes.line_id,
            station=self.config.mes.station,
            model_version=os.path.basename(self.config.detector.model_path),
        )
        payload["backend"] = self.detector.backend

        # 1. Annotated overlay for human/dashboard review.
        overlay = annotate(enhanced, detections, severity)
        overlay_path = os.path.join(self.config.output_dir, f"{cell_id}_annotated.png")
        cv2.imwrite(overlay_path, overlay)
        payload["annotated_image"] = overlay_path

        # 2. Ship to MES.
        payload["mes_sent"] = self.mes.send(payload)

        # 3. Archive the original EL image (SMB or local fallback).
        payload["archive_uri"] = self.archiver.archive(image_path, f"{cell_id}.png")

        # 4. Durable traceability record.
        json_path = os.path.join(self.config.output_dir, f"{cell_id}.json")
        with open(json_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        payload["traceability_json"] = json_path

        log.info(
            "Inspected %s: %s (%d defects, backend=%s)",
            cell_id,
            severity,
            len(detections),
            self.detector.backend,
        )
        return payload

    def inspect_path(self, path: str) -> List[dict]:
        """Inspect a single image or every image in a directory."""
        results = []
        for image_path in _iter_images(path):
            results.append(self.inspect_image(image_path))
        return results


_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _iter_images(path: str):
    if os.path.isdir(path):
        for name in sorted(os.listdir(path)):
            if name.lower().endswith(_IMG_EXT) and "_annotated" not in name:
                yield os.path.join(path, name)
    else:
        yield path
