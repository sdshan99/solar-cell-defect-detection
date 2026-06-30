"""Severity classification.

Maps a list of detected defects to a manufacturing disposition:

* ``OK``       - no actionable defects, cell passes.
* ``MINOR``    - some defects, but below the reject threshold (pass / rework).
* ``CRITICAL`` - cell fails (any crack, or too many defects).

Thresholds are configurable so the same code maps to different factory
quality gates.
"""

from __future__ import annotations

from typing import Iterable, Sequence

from .detect import CRACK, Detection

OK = "OK"
MINOR = "MINOR"
CRITICAL = "CRITICAL"

# Severities that still let a cell pass down the line.
PASSING = (OK, MINOR)


def classify_severity(
    detections: Sequence[Detection],
    *,
    critical_count: int = 3,
    critical_labels: Iterable[str] = (CRACK,),
    min_confidence: float = 0.3,
) -> str:
    """Classify overall cell severity.

    Args:
        detections: Detected defects.
        critical_count: Number of defects at/above which the cell is CRITICAL.
        critical_labels: Defect labels that are critical on their own.
        min_confidence: Ignore detections below this confidence.

    Returns:
        One of ``OK``, ``MINOR``, ``CRITICAL``.
    """
    relevant = [d for d in detections if d.confidence >= min_confidence]

    if not relevant:
        return OK

    critical_set = set(critical_labels)
    if any(d.label in critical_set for d in relevant):
        return CRITICAL
    if len(relevant) >= critical_count:
        return CRITICAL
    return MINOR


def is_pass(severity: str) -> bool:
    """True if a cell with this severity should continue down the line."""
    return severity in PASSING
