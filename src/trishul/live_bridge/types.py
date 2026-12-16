"""Protocol constants and typed payloads for the live Webots telemetry bridge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

LIVE_SCHEMA_VERSION: int = 1
CAMERA_BINARY_MAGIC: bytes = b"TRCM"
CAMERA_BINARY_HEADER_FMT: str = "<4sIHHd"  # magic(4), cam_seq(4), width(2), height(2), t_sim(8) = 20B


@dataclass(frozen=True)
class LiveBridgeStats:
    """Runtime statistics exposed by the local WebSocket telemetry bridge."""

    clients_connected: int = 0
    telemetry_packets_sent: int = 0
    camera_frames_sent: int = 0
    camera_frames_suppressed: int = 0
    dropped_overwrite_count: int = 0
    errors: int = 0
    url: str = ""
    allowed_origins: Tuple[str, ...] = ()
