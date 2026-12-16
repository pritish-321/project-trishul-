"""Data contracts for camera-only Visual Odometry (Phase 2).

STRICT ISOLATION RULE:
No Ground Truth, Supervisor pose, GPS, or IMU fields may exist here.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class VoStatus(str, Enum):
    INITIALIZING = "INITIALIZING"
    TRACKING = "TRACKING"
    DEGRADED = "DEGRADED"
    LOST = "LOST"


@dataclass(frozen=True)
class TrackedFeatures:
    """Consecutive-frame feature correspondence set."""

    prev_pts: np.ndarray          # Shape (N, 2), float32
    curr_pts: np.ndarray          # Shape (N, 2), float32
    num_detected: int
    num_tracked: int
    reinitialized: bool = False


@dataclass(frozen=True)
class RelativeMotion:
    """Frame-to-frame camera/body relative motion estimate."""

    dx_body_m: float
    dy_body_m: float
    dz_body_m: float
    dyaw_rad: float
    inlier_count: int
    total_correspondences: int
    inlier_mask: np.ndarray       # Shape (N,), bool
    confidence: float
    valid: bool


@dataclass(frozen=True)
class VoEstimate:
    """Output state published by VisualOdometryEstimator."""

    timestamp_sim: float
    seq: int
    est_x_m: float
    est_y_m: float
    est_yaw_rad: float
    dx_body_m: float
    dy_body_m: float
    dyaw_rad: float
    num_features: int
    num_inliers: int
    confidence: float
    status: VoStatus
    processing_ms: float
    vo_fps: float
    prev_pts: Optional[np.ndarray] = None
    curr_pts: Optional[np.ndarray] = None
    inlier_mask: Optional[np.ndarray] = None
