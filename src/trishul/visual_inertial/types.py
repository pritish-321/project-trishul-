"""Data contracts for Phase 3 Visual-Inertial Odometry and A2 Blackout Challenge.

STRICT ISOLATION RULE:
No Ground Truth, Supervisor pose, GPS, or evaluation-only fields may exist here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Tuple

import numpy as np

from trishul.sensors.types import CameraFrame, ImuSample


class VioMode(str, Enum):
    VISUAL_IMU_ACTIVE = "VISUAL + IMU ACTIVE"
    CAMERA_BLACKOUT = "CAMERA BLACKOUT"
    IMU_ONLY_PROPAGATION = "IMU-ONLY PROPAGATION"
    VISUAL_RECOVERY = "VISUAL RECOVERY"
    FUSED_NAVIGATION_RESTORED = "FUSED NAVIGATION RESTORED"


@dataclass(frozen=True)
class SyncStats:
    camera_frames_seen: int = 0
    imu_samples_consumed: int = 0
    dropped_camera_frames: int = 0
    missing_imu_gaps: int = 0
    out_of_order_imu: int = 0
    duplicate_imu_rejected: int = 0
    max_imu_dt_s: float = 0.0
    sync_errors: int = 0


@dataclass(frozen=True)
class SyncedBatch:
    """Ordered intermediate IMU samples associated with a camera timestamp or blackout tick."""

    timestamp_sim: float
    camera_frame: Optional[CameraFrame]
    imu_samples: Tuple[ImuSample, ...]
    dt_since_last_s: float
    sync_stats: SyncStats


@dataclass(frozen=True)
class BlackoutEvent:
    event_id: int
    trigger_source: str
    start_time_sim: float
    expected_end_time_sim: float
    actual_end_time_sim: Optional[float] = None
    suppressed_frames: int = 0
    recovery_time_s: Optional[float] = None
    recovery_frames: Optional[int] = None
    pre_recovery_sigma_xy_m: Optional[float] = None
    post_recovery_sigma_xy_m: Optional[float] = None
    correction_norm_m: Optional[float] = None


@dataclass(frozen=True)
class ImuOnlyEstimate:
    timestamp_sim: float
    seq: int
    pos_xyz_m: Tuple[float, float, float]
    vel_xyz_mps: Tuple[float, float, float]
    rpy_rad: Tuple[float, float, float]


@dataclass(frozen=True)
class VioEstimate:
    timestamp_sim: float
    cam_seq: int
    imu_seq: int
    mode: VioMode
    camera_available: bool
    blackout_active: bool
    blackout_elapsed_s: float
    blackout_remaining_s: float
    visual_motion_available: bool
    pos_xyz_m: Tuple[float, float, float]
    vel_xyz_mps: Tuple[float, float, float]
    rpy_rad: Tuple[float, float, float]
    accel_bias_mps2: Tuple[float, float, float]
    gyro_bias_radps: Tuple[float, float, float]
    pos_std_xyz_m: Tuple[float, float, float]
    yaw_std_rad: float
    vo_only_xy_m: Tuple[float, float]
    imu_only_xy_m: Tuple[float, float]
    num_features: int
    num_inliers: int
    tracking_confidence: float
    tracking_status: str
    recovery_status: str
    processing_ms: float
    effective_fps: float
    prev_pts: Optional[np.ndarray] = field(default=None, repr=False)
    curr_pts: Optional[np.ndarray] = field(default=None, repr=False)
    inlier_mask: Optional[np.ndarray] = field(default=None, repr=False)
