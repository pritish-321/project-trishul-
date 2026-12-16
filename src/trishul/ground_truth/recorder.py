"""Ground Truth pose and velocity recorder using Webots Supervisor privileges.

ARCHITECTURAL ISOLATION GUARANTEE:
This module must NEVER be imported by `trishul.sensors`, `trishul.telemetry`, or any
future VIO navigation estimator. It writes exclusively to `logs/ground_truth.csv`
and exposes a read-only snapshot solely for the isolated validation diagnostic pane.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, Tuple


@dataclass(frozen=True)
class GroundTruthSnapshot:
    timestamp_sim: float
    position_xyz: Tuple[float, float, float]
    rpy_rad: Tuple[float, float, float]
    velocity_xyz: Tuple[float, float, float]
    angular_velocity_xyz: Tuple[float, float, float]
    sim_state: str


def rotation_matrix_to_rpy(rot9: Sequence[float]) -> Tuple[float, float, float]:
    """Convert Webots 3x3 row-major rotation matrix to (roll, pitch, yaw) in ENU/FLU."""
    r00, _r01, _r02, r10, r11, r12, r20, r21, r22 = (float(v) for v in rot9)
    sy = math.hypot(r00, r10)
    singular = sy < 1e-6
    if not singular:
        roll = math.atan2(r21, r22)
        pitch = math.atan2(-r20, sy)
        yaw = math.atan2(r10, r00)
    else:
        roll = math.atan2(-r12, r11)
        pitch = math.atan2(-r20, sy)
        yaw = 0.0
    return (roll, pitch, yaw)


class GroundTruthRecorder:
    """Logs privileged Webots Supervisor pose/velocity to `logs/ground_truth.csv`."""

    HEADER = [
        "timestamp_sim",
        "x",
        "y",
        "z",
        "roll",
        "pitch",
        "yaw",
        "vx",
        "vy",
        "vz",
        "wx",
        "wy",
        "wz",
        "sim_state",
    ]

    def __init__(self, robot_node: Any, csv_path: str | Path) -> None:
        self._node = robot_node
        self._path = Path(csv_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(self.HEADER)
        self._rows_since_flush = 0
        self._latest: GroundTruthSnapshot | None = None

    @property
    def latest(self) -> GroundTruthSnapshot | None:
        return self._latest

    @property
    def csv_path(self) -> Path:
        return self._path

    def record(self, timestamp_sim: float, sim_state: str) -> GroundTruthSnapshot:
        pos = self._node.getPosition()
        rot = self._node.getOrientation()
        vel = self._node.getVelocity()

        rpy = rotation_matrix_to_rpy(rot)
        snap = GroundTruthSnapshot(
            timestamp_sim=timestamp_sim,
            position_xyz=(float(pos[0]), float(pos[1]), float(pos[2])),
            rpy_rad=rpy,
            velocity_xyz=(float(vel[0]), float(vel[1]), float(vel[2])),
            angular_velocity_xyz=(float(vel[3]), float(vel[4]), float(vel[5])),
            sim_state=sim_state,
        )
        self._latest = snap

        self._writer.writerow(
            [
                f"{snap.timestamp_sim:.6f}",
                f"{snap.position_xyz[0]:.6f}",
                f"{snap.position_xyz[1]:.6f}",
                f"{snap.position_xyz[2]:.6f}",
                f"{snap.rpy_rad[0]:.6f}",
                f"{snap.rpy_rad[1]:.6f}",
                f"{snap.rpy_rad[2]:.6f}",
                f"{snap.velocity_xyz[0]:.6f}",
                f"{snap.velocity_xyz[1]:.6f}",
                f"{snap.velocity_xyz[2]:.6f}",
                f"{snap.angular_velocity_xyz[0]:.6f}",
                f"{snap.angular_velocity_xyz[1]:.6f}",
                f"{snap.angular_velocity_xyz[2]:.6f}",
                snap.sim_state,
            ]
        )
        self._rows_since_flush += 1
        if self._rows_since_flush >= 50:
            self._file.flush()
            self._rows_since_flush = 0
        return snap

    def close(self) -> None:
        if not self._file.closed:
            self._file.flush()
            self._file.close()
