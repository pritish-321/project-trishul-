"""CSV and JSON telemetry logging for sensor streams and session metadata."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from trishul.config import TrishulConfig
from trishul.sensors.types import ImuSample


class ImuTelemetryLogger:
    """Logs `/imu/data` samples (noisy + raw debug values) to CSV."""

    HEADER = [
        "timestamp_sim",
        "seq",
        "accel_x",
        "accel_y",
        "accel_z",
        "gyro_x",
        "gyro_y",
        "gyro_z",
        "raw_accel_x",
        "raw_accel_y",
        "raw_accel_z",
        "raw_gyro_x",
        "raw_gyro_y",
        "raw_gyro_z",
        "status",
    ]

    def __init__(self, csv_path: str | Path) -> None:
        self._path = Path(csv_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADER)
        self._rows_since_flush = 0

    def log(self, sample: ImuSample) -> None:
        raw_a = sample.raw_accel_xyz if sample.raw_accel_xyz is not None else (0.0, 0.0, 0.0)
        raw_g = sample.raw_gyro_xyz if sample.raw_gyro_xyz is not None else (0.0, 0.0, 0.0)
        self._writer.writerow(
            [
                f"{sample.timestamp_sim:.6f}",
                sample.seq,
                f"{sample.accel_xyz[0]:.6f}",
                f"{sample.accel_xyz[1]:.6f}",
                f"{sample.accel_xyz[2]:.6f}",
                f"{sample.gyro_xyz[0]:.6f}",
                f"{sample.gyro_xyz[1]:.6f}",
                f"{sample.gyro_xyz[2]:.6f}",
                f"{raw_a[0]:.6f}",
                f"{raw_a[1]:.6f}",
                f"{raw_a[2]:.6f}",
                f"{raw_g[0]:.6f}",
                f"{raw_g[1]:.6f}",
                f"{raw_g[2]:.6f}",
                sample.status.value,
            ]
        )
        self._rows_since_flush += 1
        if self._rows_since_flush >= 50:
            self._file.flush()
            self._rows_since_flush = 0

    def close(self) -> None:
        if not self._file.closed:
            self._file.flush()
            self._file.close()


def write_session_metadata(
    meta_path: str | Path,
    cfg: TrishulConfig,
    extra: Optional[Dict[str, Any]] = None,
    phase: int | None = None,
) -> Path:
    """Write sensor stream metadata and config snapshot as JSON."""
    out = Path(meta_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    resolved_phase = phase if phase is not None else (3 if cfg.vio.enabled else 2)
    payload: Dict[str, Any] = {
        "project": "Project Trishul: Tactical Dead Reckoning",
        "phase": resolved_phase,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "coordinate_convention": {
            "world_frame": "ENU (+X East, +Y North, +Z Up)",
            "body_frame": "FLU (+X Forward, +Y Left, +Z Up)",
            "gravity_mps2": [0.0, 0.0, -cfg.imu.gravity_mps2],
            "accelerometer_convention": "Proper acceleration R_wb^T * (a_world - g_world)",
        },
        "streams": {
            "camera": {
                "topic": cfg.camera.topic,
                "width": cfg.camera.width,
                "height": cfg.camera.height,
                "pixel_format": cfg.camera.pixel_format,
                "nominal_hz": round(1000.0 / cfg.camera.sampling_period_ms, 3),
                "fov_rad": cfg.camera.fov_rad,
            },
            "imu": {
                "topic": cfg.imu.topic,
                "accel_unit": "m/s^2",
                "gyro_unit": "rad/s",
                "nominal_hz": round(1000.0 / cfg.imu.sampling_period_ms, 3),
                "noise": asdict(cfg.imu.noise),
            },
        },
        "ground_truth": {
            "isolated": True,
            "gps_present": False,
            "csv_path": cfg.logging.ground_truth_csv,
        },
    }
    if extra:
        payload["runtime_summary"] = extra
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out
