"""MES (Manufacturing Execution System) integration.

Builds a traceability payload for each inspected cell and ships it to the MES
over a TCP/IP socket (newline-delimited JSON). When MES is disabled or
unreachable the client degrades gracefully and the payload is still written to
the local traceability log by the pipeline.
"""

from __future__ import annotations

import json
import logging
import socket
from datetime import datetime, timezone
from typing import List, Optional

from .classify import is_pass
from .detect import Detection

log = logging.getLogger(__name__)


def build_payload(
    cell_id: str,
    severity: str,
    detections: List[Detection],
    *,
    line_id: str = "LINE-01",
    station: str = "EL-INSPECT-01",
    model_version: str = "solar_defects-v1",
) -> dict:
    """Build the MES traceability payload for one cell."""
    return {
        "schema": "solarcell.el.inspection/1.0",
        "cell_id": cell_id,
        "line_id": line_id,
        "station": station,
        "model_version": model_version,
        "severity": severity,
        "result": "PASS" if is_pass(severity) else "FAIL",
        "defect_count": len(detections),
        "defects": [d.as_dict() for d in detections],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


class MESClient:
    """Sends inspection payloads to the MES over TCP/IP."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 9000,
        *,
        timeout: float = 5.0,
        enabled: bool = True,
    ):
        self.host = host
        self.port = port
        self.timeout = timeout
        self.enabled = enabled

    def send(self, payload: dict) -> bool:
        """Send one payload. Returns True on success, False otherwise.

        Never raises on network failure - the caller decides what to do, and
        the local traceability record is always written regardless.
        """
        if not self.enabled:
            log.info("[MES dry-run] %s -> %s", payload["cell_id"], payload["result"])
            return False

        message = (json.dumps(payload) + "\n").encode("utf-8")
        try:
            with socket.create_connection(
                (self.host, self.port), timeout=self.timeout
            ) as sock:
                sock.sendall(message)
                try:
                    sock.settimeout(self.timeout)
                    ack = sock.recv(1024)
                    if ack:
                        log.debug("MES ack: %s", ack.decode("utf-8", "replace").strip())
                except socket.timeout:
                    pass  # ack is optional
            log.info(
                "Sent to MES %s:%s -> cell=%s result=%s",
                self.host,
                self.port,
                payload["cell_id"],
                payload["result"],
            )
            return True
        except OSError as exc:
            log.error("MES send failed (%s:%s): %s", self.host, self.port, exc)
            return False
