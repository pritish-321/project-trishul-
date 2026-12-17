"""Protocol constants and typed payloads for the live Webots telemetry bridge."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

LIVE_SCHEMA_VERSION: int = 1
CAMERA_BINARY_MAGIC: bytes = b"TRCM"
CAMERA_BINARY_HEADER_FMT: str = "<4sIHHd"  # magic(4), cam_seq(4), width(2), height(2), t_sim(8) = 20B
MAX_CLIENT_CMD_BYTES: int = 4096
ALLOWED_CLIENT_COMMANDS: Tuple[str, ...] = (
    "manual_input",
    "set_mode",
    "toggle_mode",
    "set_trajectory",
    "toggle_pause",
    "set_pause",
    "reset",
    "trigger_blackout",
    "save_snapshot",
)


def _clamp_unit(val: Any) -> float:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return 0.0
    if f != f:  # NaN check
        return 0.0
    return max(-1.0, min(1.0, f))


def validate_client_command(raw: Any) -> Optional[Dict[str, Any]]:
    """Validate and normalize an incoming browser command dictionary."""
    if not isinstance(raw, dict) or raw.get("type") != "cmd":
        return None
    cmd = raw.get("cmd")
    if not isinstance(cmd, str) or cmd not in ALLOWED_CLIENT_COMMANDS:
        return None

    if cmd == "manual_input":
        return {
            "type": "cmd",
            "cmd": "manual_input",
            "vx_norm": _clamp_unit(raw.get("vx_norm", 0.0)),
            "vy_norm": _clamp_unit(raw.get("vy_norm", 0.0)),
            "vz_norm": _clamp_unit(raw.get("vz_norm", 0.0)),
            "yaw_norm": _clamp_unit(raw.get("yaw_norm", 0.0)),
            "boost": bool(raw.get("boost", False)),
        }
    if cmd == "set_mode":
        mode = str(raw.get("mode", "")).upper()
        if mode not in ("MANUAL", "AUTOPILOT"):
            return None
        return {"type": "cmd", "cmd": "set_mode", "mode": mode}
    if cmd == "set_trajectory":
        traj = str(raw.get("trajectory", "")).lower()
        if traj not in ("urban_patrol", "figure_eight"):
            return None
        return {"type": "cmd", "cmd": "set_trajectory", "trajectory": traj}
    if cmd == "set_pause":
        return {"type": "cmd", "cmd": "set_pause", "paused": bool(raw.get("paused", False))}
    return {"type": "cmd", "cmd": cmd}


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
