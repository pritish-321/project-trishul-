"""Main camera-only Visual Odometry pipeline (`VisualOdometryEstimator`).

STRICT ISOLATION RULE:
Receives ONLY `/camera/image_raw` (`CameraFrame`) and camera intrinsics derived from
`CameraConfig`. Never accesses Supervisor pose, Ground Truth, GPS, or IMU data.
"""

from __future__ import annotations

import csv
import math
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from trishul.config import CameraConfig, VisualOdometryConfig
from trishul.sensors.types import CameraFrame
from trishul.visual_odometry.calibration import CameraCalibration
from trishul.visual_odometry.feature_tracker import FeatureTracker
from trishul.visual_odometry.motion_estimator import MotionEstimator
from trishul.visual_odometry.types import VoEstimate, VoStatus


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class VisualOdometryEstimator:
    """Monocular downward-facing Visual Odometry estimator."""

    CSV_HEADER = [
        "timestamp_sim",
        "seq",
        "est_x",
        "est_y",
        "est_yaw",
        "dx_body",
        "dy_body",
        "dyaw",
        "num_features",
        "num_inliers",
        "confidence",
        "status",
        "processing_ms",
        "vo_fps",
    ]

    def __init__(
        self,
        camera_config: CameraConfig,
        vo_config: VisualOdometryConfig,
        csv_path: str | Path | None = None,
    ) -> None:
        self._cam_cfg = camera_config
        self._vo_cfg = vo_config
        self._calib = CameraCalibration.from_camera_config(camera_config)

        self._tracker = FeatureTracker(
            max_features=vo_config.max_features,
            min_features=vo_config.min_features,
            quality_level=vo_config.quality_level,
            min_distance_px=vo_config.min_distance_px,
            lk_win_size=vo_config.lk_win_size,
            lk_max_level=vo_config.lk_max_level,
            fb_max_error_px=vo_config.fb_max_error_px,
        )
        self._motion = MotionEstimator(
            calibration=self._calib,
            assumed_altitude_m=vo_config.assumed_altitude_m,
            ransac_reproj_thresh_px=vo_config.ransac_reproj_thresh_px,
            min_inliers=vo_config.min_inliers,
            min_inlier_ratio=vo_config.min_inlier_ratio,
            max_step_translation_m=vo_config.max_step_translation_m,
            max_step_yaw_rad=vo_config.max_step_yaw_rad,
        )

        self._est_x = 0.0
        self._est_y = 0.0
        self._est_yaw = 0.0
        self._latest: Optional[VoEstimate] = None
        self._trajectory_xy: List[Tuple[float, float]] = [(0.0, 0.0)]
        self._proc_times_ms: Deque[float] = deque(maxlen=60)
        self._wall_stamps: Deque[float] = deque(maxlen=60)

        self._csv_file = None
        self._csv_writer = None
        self._rows_since_flush = 0
        if csv_path is not None:
            path = Path(csv_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._csv_file = path.open("w", newline="", encoding="utf-8")
            self._csv_writer = csv.writer(self._csv_file)
            self._csv_writer.writerow(self.CSV_HEADER)

    @property
    def calibration(self) -> CameraCalibration:
        return self._calib

    @property
    def latest(self) -> Optional[VoEstimate]:
        return self._latest

    @property
    def trajectory_xy(self) -> List[Tuple[float, float]]:
        return self._trajectory_xy

    @property
    def mean_processing_ms(self) -> float:
        if not self._proc_times_ms:
            return 0.0
        return float(sum(self._proc_times_ms) / len(self._proc_times_ms))

    def reset(self) -> None:
        self._tracker.reset()
        self._est_x = 0.0
        self._est_y = 0.0
        self._est_yaw = 0.0
        self._latest = None
        self._trajectory_xy = [(0.0, 0.0)]
        self._proc_times_ms.clear()
        self._wall_stamps.clear()

    def close(self) -> None:
        if self._csv_file is not None and not self._csv_file.closed:
            self._csv_file.flush()
            self._csv_file.close()

    def _to_grayscale(self, frame: CameraFrame) -> Optional[np.ndarray]:
        if frame is None or frame.data is None:
            return None
        arr = frame.data
        if not isinstance(arr, np.ndarray) or arr.size == 0 or arr.ndim not in (2, 3):
            return None
        if arr.ndim == 2:
            gray = arr
        elif arr.shape[2] == 3:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            gray = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            return None

        if gray.dtype != np.uint8:
            gray = np.clip(gray, 0, 255).astype(np.uint8)
        return gray

    def process_frame(self, frame: CameraFrame) -> VoEstimate:
        """Process one timestamped CameraFrame and update the relative VO trajectory."""
        t0 = time.perf_counter()
        self._wall_stamps.append(t0)

        gray = self._to_grayscale(frame)
        if gray is None or float(np.std(gray)) < self._vo_cfg.min_image_std:
            # Blank, occluded, or invalid frame -> mark LOST and reinitialize tracker
            self._tracker.reset()
            proc_ms = (time.perf_counter() - t0) * 1000.0
            return self._record_estimate(
                timestamp_sim=frame.timestamp_sim if frame is not None else 0.0,
                seq=frame.seq if frame is not None else 0,
                dx_body=0.0,
                dy_body=0.0,
                dyaw=0.0,
                num_features=0,
                num_inliers=0,
                confidence=0.0,
                status=VoStatus.LOST,
                proc_ms=proc_ms,
                prev_pts=None,
                curr_pts=None,
                inlier_mask=None,
            )

        tracked = self._tracker.update(gray)
        if tracked.num_tracked == 0:
            status = VoStatus.INITIALIZING if tracked.num_detected > 0 else VoStatus.LOST
            proc_ms = (time.perf_counter() - t0) * 1000.0
            return self._record_estimate(
                timestamp_sim=frame.timestamp_sim,
                seq=frame.seq,
                dx_body=0.0,
                dy_body=0.0,
                dyaw=0.0,
                num_features=tracked.num_detected,
                num_inliers=0,
                confidence=0.0,
                status=status,
                proc_ms=proc_ms,
                prev_pts=tracked.prev_pts,
                curr_pts=tracked.curr_pts,
                inlier_mask=None,
            )

        rel = self._motion.estimate(tracked.prev_pts, tracked.curr_pts)
        if not rel.valid:
            status = VoStatus.LOST if tracked.num_tracked < self._vo_cfg.min_inliers else VoStatus.DEGRADED
            proc_ms = (time.perf_counter() - t0) * 1000.0
            return self._record_estimate(
                timestamp_sim=frame.timestamp_sim,
                seq=frame.seq,
                dx_body=0.0,
                dy_body=0.0,
                dyaw=0.0,
                num_features=tracked.num_tracked,
                num_inliers=rel.inlier_count,
                confidence=rel.confidence,
                status=status,
                proc_ms=proc_ms,
                prev_pts=tracked.prev_pts,
                curr_pts=tracked.curr_pts,
                inlier_mask=rel.inlier_mask,
            )

        # Midpoint SE(2) integration in initial camera-start frame
        mid_yaw = self._est_yaw + 0.5 * rel.dyaw_rad
        cos_y = math.cos(mid_yaw)
        sin_y = math.sin(mid_yaw)
        self._est_x += rel.dx_body_m * cos_y - rel.dy_body_m * sin_y
        self._est_y += rel.dx_body_m * sin_y + rel.dy_body_m * cos_y
        self._est_yaw = _wrap_angle(self._est_yaw + rel.dyaw_rad)
        self._trajectory_xy.append((self._est_x, self._est_y))

        status = VoStatus.TRACKING if rel.confidence >= 0.45 else VoStatus.DEGRADED
        proc_ms = (time.perf_counter() - t0) * 1000.0
        return self._record_estimate(
            timestamp_sim=frame.timestamp_sim,
            seq=frame.seq,
            dx_body=rel.dx_body_m,
            dy_body=rel.dy_body_m,
            dyaw=rel.dyaw_rad,
            num_features=tracked.num_tracked,
            num_inliers=rel.inlier_count,
            confidence=rel.confidence,
            status=status,
            proc_ms=proc_ms,
            prev_pts=tracked.prev_pts,
            curr_pts=tracked.curr_pts,
            inlier_mask=rel.inlier_mask,
        )

    def _compute_vo_fps(self) -> float:
        if len(self._wall_stamps) < 2:
            return 0.0
        span = self._wall_stamps[-1] - self._wall_stamps[0]
        if span <= 1e-9:
            return 0.0
        return (len(self._wall_stamps) - 1) / span

    def _record_estimate(
        self,
        timestamp_sim: float,
        seq: int,
        dx_body: float,
        dy_body: float,
        dyaw: float,
        num_features: int,
        num_inliers: int,
        confidence: float,
        status: VoStatus,
        proc_ms: float,
        prev_pts: Optional[np.ndarray],
        curr_pts: Optional[np.ndarray],
        inlier_mask: Optional[np.ndarray],
    ) -> VoEstimate:
        self._proc_times_ms.append(proc_ms)
        vo_fps = self._compute_vo_fps()
        est = VoEstimate(
            timestamp_sim=timestamp_sim,
            seq=seq,
            est_x_m=self._est_x,
            est_y_m=self._est_y,
            est_yaw_rad=self._est_yaw,
            dx_body_m=dx_body,
            dy_body_m=dy_body,
            dyaw_rad=dyaw,
            num_features=num_features,
            num_inliers=num_inliers,
            confidence=confidence,
            status=status,
            processing_ms=proc_ms,
            vo_fps=vo_fps,
            prev_pts=prev_pts,
            curr_pts=curr_pts,
            inlier_mask=inlier_mask,
        )
        self._latest = est

        if self._csv_writer is not None:
            self._csv_writer.writerow(
                [
                    f"{est.timestamp_sim:.6f}",
                    est.seq,
                    f"{est.est_x_m:.6f}",
                    f"{est.est_y_m:.6f}",
                    f"{est.est_yaw_rad:.6f}",
                    f"{est.dx_body_m:.6f}",
                    f"{est.dy_body_m:.6f}",
                    f"{est.dyaw_rad:.6f}",
                    est.num_features,
                    est.num_inliers,
                    f"{est.confidence:.4f}",
                    est.status.value,
                    f"{est.processing_ms:.3f}",
                    f"{est.vo_fps:.2f}",
                ]
            )
            self._rows_since_flush += 1
            if self._rows_since_flush >= 30:
                self._csv_file.flush()
                self._rows_since_flush = 0

        return est
