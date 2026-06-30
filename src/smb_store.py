"""SMB image archiving.

Archives inspected EL images to a shared network drive (SMB/CIFS) for
traceability. If SMB is not configured or ``pysmb`` is unavailable, images are
copied to a local archive directory instead, so the pipeline always produces a
durable record.
"""

from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger(__name__)


@dataclass
class SMBConfig:
    enabled: bool = False
    username: str = "user"
    password: str = "password"
    client_name: str = "el-inspect-client"
    server_name: str = "fileserver"
    server_ip: str = "192.168.1.10"
    port: int = 445
    share: str = "solar_el_images"
    use_ntlm_v2: bool = True
    local_fallback_dir: str = "archive"


class ImageArchiver:
    """Archives EL images to SMB, with a local-directory fallback."""

    def __init__(self, config: SMBConfig):
        self.config = config

    def archive(self, local_path: str, remote_name: Optional[str] = None) -> str:
        """Archive ``local_path``. Returns the archive location (URI or path)."""
        remote_name = remote_name or os.path.basename(local_path)

        if self.config.enabled:
            uri = self._archive_smb(local_path, remote_name)
            if uri is not None:
                return uri
            log.warning("SMB archive failed; using local fallback.")

        return self._archive_local(local_path, remote_name)

    # ------------------------------------------------------------------ #
    def _archive_smb(self, local_path: str, remote_name: str) -> Optional[str]:
        try:
            from smb.SMBConnection import SMBConnection  # type: ignore
        except Exception as exc:  # pragma: no cover - optional dependency
            log.info("pysmb unavailable: %s", exc)
            return None

        cfg = self.config
        try:  # pragma: no cover - requires a live SMB server
            conn = SMBConnection(
                cfg.username,
                cfg.password,
                cfg.client_name,
                cfg.server_name,
                use_ntlm_v2=cfg.use_ntlm_v2,
            )
            if not conn.connect(cfg.server_ip, cfg.port):
                log.error("SMB connection refused at %s:%s", cfg.server_ip, cfg.port)
                return None
            with open(local_path, "rb") as fh:
                conn.storeFile(cfg.share, remote_name, fh)
            conn.close()
            uri = f"smb://{cfg.server_ip}/{cfg.share}/{remote_name}"
            log.info("Archived to SMB: %s", uri)
            return uri
        except Exception as exc:  # pragma: no cover
            log.error("SMB store failed: %s", exc)
            return None

    def _archive_local(self, local_path: str, remote_name: str) -> str:
        out_dir = self.config.local_fallback_dir
        os.makedirs(out_dir, exist_ok=True)
        dest = os.path.join(out_dir, remote_name)
        if os.path.abspath(local_path) != os.path.abspath(dest):
            shutil.copy2(local_path, dest)
        log.info("Archived locally: %s", dest)
        return dest
