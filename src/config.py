"""Configuration loading.

Defaults are defined in code; ``config.yaml`` (if present) overrides them, and
CLI flags override the file. Keeping the schema as dataclasses makes the
configuration self-documenting and validated at load time.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, asdict
from typing import Optional

from .smb_store import SMBConfig

log = logging.getLogger(__name__)


@dataclass
class DetectorConfig:
    model_path: str = "models/solar_defects.pt"
    backend: str = "auto"  # auto | yolo | classical
    conf: float = 0.25
    min_area_ratio: float = 0.0003


@dataclass
class SeverityConfig:
    critical_count: int = 3
    critical_labels: tuple = ("crack",)
    min_confidence: float = 0.3


@dataclass
class MESConfig:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 9000
    timeout: float = 5.0
    line_id: str = "LINE-01"
    station: str = "EL-INSPECT-01"


@dataclass
class AppConfig:
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    severity: SeverityConfig = field(default_factory=SeverityConfig)
    mes: MESConfig = field(default_factory=MESConfig)
    smb: SMBConfig = field(default_factory=SMBConfig)
    output_dir: str = "output"

    def to_dict(self) -> dict:
        return asdict(self)


def _update(dc, data: dict):
    """Shallow-update a dataclass instance from a dict of known fields."""
    for key, value in (data or {}).items():
        if hasattr(dc, key):
            setattr(dc, key, value)


def load_config(path: Optional[str] = None) -> AppConfig:
    """Load configuration, overlaying ``path`` (YAML) onto the defaults."""
    cfg = AppConfig()
    if not path:
        return cfg

    try:
        import os

        if not os.path.exists(path):
            log.info("Config %s not found; using defaults.", path)
            return cfg
        import yaml  # type: ignore

        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except Exception as exc:
        log.warning("Could not read config %s (%s); using defaults.", path, exc)
        return cfg

    _update(cfg.detector, data.get("detector", {}))
    _update(cfg.severity, data.get("severity", {}))
    _update(cfg.mes, data.get("mes", {}))
    _update(cfg.smb, data.get("smb", {}))
    if "output_dir" in data:
        cfg.output_dir = data["output_dir"]

    # critical_labels may arrive as a list from YAML.
    if isinstance(cfg.severity.critical_labels, list):
        cfg.severity.critical_labels = tuple(cfg.severity.critical_labels)

    log.info("Loaded configuration from %s", path)
    return cfg
