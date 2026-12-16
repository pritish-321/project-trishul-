"""Transport-independent sensor stream message definitions.

IMPORTANT ARCHITECTURAL RULE:
No Ground Truth position, orientation, velocity, or GPS fields may appear here.
Future VIO estimators subscribe strictly to `/camera/image_raw` and `/imu/data`.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Tuple

import numpy as np


class SensorStatus(str, Enum):
    OK = "OK"
    NOISY = "NOISY"
    UNINITIALIZED = "UNINITIALIZED"
    STALE = "STALE"


@dataclass(frozen=True)
class CameraFrame:
    """Message contract for `/camera/image_raw`."""

    timestamp_sim: float
    seq: int
    width: int
    height: int
    pixel_format: str
    data: np.ndarray
    fov_rad: float = 1.0472
    frame_id: str = "downward_camera_optical"


@dataclass(frozen=True)
class ImuSample:
    """Message contract for `/imu/data`.

    Coordinate Frame: Drone Body FLU (+X forward, +Y left, +Z up).
    Accelerometer measures proper acceleration (m/s^2), which in Webots ENU
    includes reaction against gravity (+9.81 m/s^2 on +Z during level hover).
    Gyroscope measures body angular velocity (rad/s).
    """

    timestamp_sim: float
    seq: int
    accel_xyz: Tuple[float, float, float]
    gyro_xyz: Tuple[float, float, float]
    accel_unit: str = "m/s^2"
    gyro_unit: str = "rad/s"
    status: SensorStatus = SensorStatus.OK
    frame_id: str = "imu_link"
    raw_accel_xyz: Tuple[float, float, float] | None = None
    raw_gyro_xyz: Tuple[float, float, float] | None = None
