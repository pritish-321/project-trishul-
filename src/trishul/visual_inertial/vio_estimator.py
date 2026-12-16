"""Phase 3 Visual-Inertial Odometry orchestrator with A2 Smoke Screen Blackout.

STRICT ISOLATION RULE:
Consumes ONLY `/camera/image_raw` (`CameraFrame`), `/imu/data` (`ImuSample`), and
`CameraConfig` calibration. Never accesses Ground Truth, Supervisor pose, or GPS.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from trishul.config import (
    BlackoutConfig,
    CameraConfig,
    ImuConfig,
    VioConfig,
    VisualOdometryConfig,
)
from trishul.sensors.types import CameraFrame, ImuSample
from trishul.visual_inertial.blackout import BlackoutSimulator
from trishul.visual_inertial.es_ekf import ErrorStateEKF
from trishul.visual_inertial.imu_integrator import ImuOnlyDeadReckoner
from trishul.visual_inertial.synchronizer import CameraImuSynchronizer
from trishul.visual_inertial.types import BlackoutEvent, VioEstimate, VioMode
from trishul.visual_odometry.calibration import CameraCalibration
from trishul.visual_odometry.feature_tracker import FeatureTracker
from trishul.visual_odometry.motion_estimator import MotionEstimator


class VioEstimator:
    """Fuses 100 Hz IMU and ~33.3 Hz downward VO via 15-state ES-EKF + blackout handling."""

    VIO_CSV_HEADER = [
        "timestamp_sim",
        "cam_seq",
        "imu_seq",
        "mode",
        "camera_available",
        "blackout_active",
        "visual_motion_available",
        "vio_x",
        "vio_y",
        "vio_z",
        "vio_vx",
        "vio_vy",
        "vio_vz",
        "vio_roll",
        "vio_pitch",
        "vio_yaw",
        "std_x",
        "std_y",
        "std_z",
        "std_yaw",
        "vo_only_x",
        "vo_only_y",
        "imu_only_x",
        "imu_only_y",
        "num_features",
        "num_inliers",
        "tracking_confidence",
        "tracking_status",
        "recovery_status",
        "processing_ms",
        "effective_fps",
    ]

    IMU_ONLY_CSV_HEADER = [
        "timestamp_sim",
        "imu_seq",
        "imu_x",
        "imu_y",
        "imu_z",
        "imu_vx",
        "imu_vy",
        "imu_vz",
        "imu_roll",
        "imu_pitch",
        "imu_yaw",
    ]

    def __init__(
        self,
        camera_config: CameraConfig,
        imu_config: ImuConfig,
        vo_config: VisualOdometryConfig,
        vio_config: VioConfig,
        blackout_config: BlackoutConfig,
        initial_yaw_rad: float = 0.0,
        vio_csv_path: str | Path | None = None,
        imu_only_csv_path: str | Path | None = None,
        blackout_json_path: str | Path | None = None,
    ) -> None:
        self._cam_cfg = camera_config
        self._imu_cfg = imu_config
        self._vo_cfg = vo_config
        self._vio_cfg = vio_config
        self._blackout = BlackoutSimulator(blackout_config)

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
        self._sync = CameraImuSynchronizer(
            expected_imu_period_s=imu_config.sampling_period_ms / 1000.0,
            expected_cam_period_s=camera_config.sampling_period_ms / 1000.0,
        )
        self._ekf = ErrorStateEKF(
            config=vio_config,
            gravity_mps2=imu_config.gravity_mps2,
            initial_yaw_rad=initial_yaw_rad,
        )
        self._imu_only = ImuOnlyDeadReckoner(
            gravity_mps2=imu_config.gravity_mps2,
            initial_yaw_rad=initial_yaw_rad,
        )

        self._initial_yaw = float(initial_yaw_rad)
        self._latest: Optional[VioEstimate] = None
        self._vio_path_xy: List[Tuple[float, float]] = [(0.0, 0.0)]
        self._imu_only_path_xy: List[Tuple[float, float]] = [(0.0, 0.0)]
        self._vo_only_xy: Tuple[float, float] = (0.0, 0.0)
        self._last_cam_seq = 0
        self._last_imu_seq = 0
        self._prev_gated_cam_t: Optional[float] = None
        self._in_recovery = False
        self._recovery_start_t: Optional[float] = None
        self._recovery_frames = 0
        self._restored_banner_left = 0
        self._recovery_status = "NORMAL"

        self._proc_times_ms: Deque[float] = deque(maxlen=60)
        self._wall_stamps: Deque[float] = deque(maxlen=60)

        self._blackout_json_path = Path(blackout_json_path) if blackout_json_path else None
        self._vio_file = None
        self._vio_writer = None
        self._vio_rows = 0
        if vio_csv_path is not None:
            vp = Path(vio_csv_path)
            vp.parent.mkdir(parents=True, exist_ok=True)
            self._vio_file = vp.open("w", newline="", encoding="utf-8")
            self._vio_writer = csv.writer(self._vio_file)
            self._vio_writer.writerow(self.VIO_CSV_HEADER)

        self._imu_file = None
        self._imu_writer = None
        self._imu_rows = 0
        if imu_only_csv_path is not None:
            ip = Path(imu_only_csv_path)
            ip.parent.mkdir(parents=True, exist_ok=True)
            self._imu_file = ip.open("w", newline="", encoding="utf-8")
            self._imu_writer = csv.writer(self._imu_file)
            self._imu_writer.writerow(self.IMU_ONLY_CSV_HEADER)

    @property
    def latest(self) -> Optional[VioEstimate]:
        return self._latest

    @property
    def vio_trajectory_xy(self) -> List[Tuple[float, float]]:
        return self._vio_path_xy

    @property
    def imu_only_trajectory_xy(self) -> List[Tuple[float, float]]:
        return self._imu_only_path_xy

    @property
    def sync_stats(self):
        return self._sync.stats()

    @property
    def blackout_events(self) -> List[BlackoutEvent]:
        return self._blackout.events

    @property
    def mean_processing_ms(self) -> float:
        return float(sum(self._proc_times_ms) / len(self._proc_times_ms)) if self._proc_times_ms else 0.0

    def set_vo_only_xy(self, xy: Tuple[float, float]) -> None:
        self._vo_only_xy = (float(xy[0]), float(xy[1]))

    def trigger_manual_blackout(self, sim_time_s: float) -> bool:
        return self._blackout.trigger_manual(sim_time_s)

    def reset(self) -> None:
        self._sync.reset()
        self._blackout.reset()
        self._tracker.reset()
        self._ekf.reset()
        self._imu_only.reset()
        self._latest = None
        self._vio_path_xy = [(0.0, 0.0)]
        self._imu_only_path_xy = [(0.0, 0.0)]
        self._vo_only_xy = (0.0, 0.0)
        self._last_cam_seq = 0
        self._last_imu_seq = 0
        self._prev_gated_cam_t = None
        self._in_recovery = False
        self._recovery_start_t = None
        self._recovery_frames = 0
        self._restored_banner_left = 0
        self._recovery_status = "NORMAL"
        self._proc_times_ms.clear()
        self._wall_stamps.clear()

    def close(self) -> None:
        if self._vio_file is not None and not self._vio_file.closed:
            self._vio_file.flush()
            self._vio_file.close()
        if self._imu_file is not None and not self._imu_file.closed:
            self._imu_file.flush()
            self._imu_file.close()
        if self._blackout_json_path is not None:
            self._blackout_json_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "sync_stats": asdict(self._sync.stats()),
                "events": [asdict(ev) for ev in self._blackout.events],
            }
            self._blackout_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def on_imu(self, sample: ImuSample) -> None:
        """Buffer an incoming `/imu/data` measurement for timestamped synchronization."""
        self._sync.push_imu(sample)

    def on_camera(self, frame: CameraFrame) -> VioEstimate:
        """Synchronize intermediate IMU samples, gate blackout, and run VIO step."""
        batch = self._sync.step_camera(frame)
        return self._process_batch(
            sim_time_s=batch.timestamp_sim,
            raw_frame=batch.camera_frame,
            imu_samples=batch.imu_samples,
        )

    def step_without_camera(self, sim_time_s: float) -> Optional[VioEstimate]:
        """Advance IMU-only propagation during blackout or between slow camera frames."""
        batch = self._sync.step_imu_tick(sim_time_s)
        if batch is None:
            return None
        return self._process_batch(
            sim_time_s=batch.timestamp_sim,
            raw_frame=None,
            imu_samples=batch.imu_samples,
        )

    def _propagate_imus(self, imu_samples: Tuple[ImuSample, ...]) -> None:
        for sample in imu_samples:
            self._last_imu_seq = sample.seq
            self._ekf.propagate(sample)
            imu_est = self._imu_only.propagate(sample)
            if self._imu_writer is not None:
                self._imu_writer.writerow(
                    [
                        f"{imu_est.timestamp_sim:.6f}",
                        imu_est.seq,
                        f"{imu_est.pos_xyz_m[0]:.6f}",
                        f"{imu_est.pos_xyz_m[1]:.6f}",
                        f"{imu_est.pos_xyz_m[2]:.6f}",
                        f"{imu_est.vel_xyz_mps[0]:.6f}",
                        f"{imu_est.vel_xyz_mps[1]:.6f}",
                        f"{imu_est.vel_xyz_mps[2]:.6f}",
                        f"{imu_est.rpy_rad[0]:.6f}",
                        f"{imu_est.rpy_rad[1]:.6f}",
                        f"{imu_est.rpy_rad[2]:.6f}",
                    ]
                )
                self._imu_rows += 1
                if self._imu_rows >= 50:
                    self._imu_file.flush()
                    self._imu_rows = 0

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

    def _process_batch(
        self,
        sim_time_s: float,
        raw_frame: Optional[CameraFrame],
        imu_samples: Tuple[ImuSample, ...],
    ) -> VioEstimate:
        t0 = time.perf_counter()
        self._wall_stamps.append(t0)

        self._propagate_imus(imu_samples)
        if imu_samples:
            self._ekf.apply_vertical_damping()

        gate_res = self._blackout.gate(sim_time_s, raw_frame)
        if gate_res.just_started:
            # Clear feature tracker & visual gap anchor so no pre-blackout frames leak
            self._tracker.reset()
            self._ekf.mark_visual_gap()
            self._prev_gated_cam_t = None
            self._in_recovery = False
            self._restored_banner_left = 0
            self._recovery_status = "BLACKOUT_ACTIVE"

        if gate_res.just_ended:
            self._in_recovery = True
            self._recovery_start_t = sim_time_s
            self._recovery_frames = 0
            self._recovery_status = "RECOVERING"

        frame = gate_res.frame_delivered
        if frame is not None:
            self._last_cam_seq = frame.seq

        visual_motion_avail = False
        num_features = 0
        num_inliers = 0
        confidence = 0.0
        tracking_status = "BLACKOUT" if gate_res.blackout_active else "IDLE"
        prev_pts = None
        curr_pts = None
        inlier_mask = None

        if gate_res.blackout_active:
            mode = VioMode.CAMERA_BLACKOUT if gate_res.just_started else VioMode.IMU_ONLY_PROPAGATION
        elif frame is None:
            mode = (
                VioMode.VISUAL_RECOVERY
                if self._in_recovery
                else (VioMode.FUSED_NAVIGATION_RESTORED if self._restored_banner_left > 0 else VioMode.VISUAL_IMU_ACTIVE)
            )
        else:
            if self._in_recovery:
                self._recovery_frames += 1

            gray = self._to_grayscale(frame)
            if gray is None or float(np.std(gray)) < self._vo_cfg.min_image_std:
                self._tracker.reset()
                self._ekf.mark_visual_gap()
                self._prev_gated_cam_t = None
                tracking_status = "LOST"
                mode = VioMode.VISUAL_RECOVERY if self._in_recovery else VioMode.IMU_ONLY_PROPAGATION
            else:
                tracked = self._tracker.update(gray)
                prev_pts = tracked.prev_pts
                curr_pts = tracked.curr_pts
                if tracked.num_tracked == 0:
                    num_features = tracked.num_detected
                    tracking_status = "INITIALIZING" if num_features > 0 else "LOST"
                    self._prev_gated_cam_t = frame.timestamp_sim
                    mode = VioMode.VISUAL_RECOVERY if self._in_recovery else VioMode.VISUAL_IMU_ACTIVE
                else:
                    rel = self._motion.estimate(tracked.prev_pts, tracked.curr_pts)
                    num_features = tracked.num_tracked
                    num_inliers = rel.inlier_count
                    confidence = rel.confidence
                    inlier_mask = rel.inlier_mask

                    if not rel.valid:
                        tracking_status = "DEGRADED"
                        self._ekf.mark_visual_gap()
                        self._prev_gated_cam_t = frame.timestamp_sim
                        mode = VioMode.VISUAL_RECOVERY if self._in_recovery else VioMode.IMU_ONLY_PROPAGATION
                    else:
                        dt_cam = (
                            0.0
                            if self._prev_gated_cam_t is None
                            else max(frame.timestamp_sim - self._prev_gated_cam_t, 0.0)
                        )
                        upd = self._ekf.update_visual(
                            timestamp_sim=frame.timestamp_sim,
                            dx_body_m=rel.dx_body_m,
                            dy_body_m=rel.dy_body_m,
                            dyaw_rad=rel.dyaw_rad,
                            dt_cam_s=dt_cam,
                            confidence=rel.confidence,
                            in_recovery=self._in_recovery,
                        )
                        self._prev_gated_cam_t = frame.timestamp_sim
                        visual_motion_avail = upd.accepted
                        tracking_status = "TRACKING" if upd.accepted else "GATED_OUTLIER"

                        if self._in_recovery and upd.accepted:
                            rec_time = max(
                                frame.timestamp_sim - (self._recovery_start_t or frame.timestamp_sim),
                                0.0,
                            )
                            self._blackout.update_recovery_metrics(
                                recovery_time_s=rec_time,
                                recovery_frames=self._recovery_frames,
                                pre_sigma_xy_m=upd.pre_sigma_xy_m,
                                post_sigma_xy_m=upd.post_sigma_xy_m,
                                correction_norm_m=upd.correction_norm_m,
                            )
                            self._in_recovery = False
                            self._restored_banner_left = 10
                            self._recovery_status = f"RESTORED ({rec_time:.2f}s / {self._recovery_frames}f)"
                            mode = VioMode.FUSED_NAVIGATION_RESTORED
                        elif self._in_recovery:
                            mode = VioMode.VISUAL_RECOVERY
                        elif self._restored_banner_left > 0:
                            self._restored_banner_left -= 1
                            mode = VioMode.FUSED_NAVIGATION_RESTORED
                        else:
                            mode = VioMode.VISUAL_IMU_ACTIVE

        pos = self._ekf.pos
        vel = self._ekf.vel
        rpy = self._ekf.rpy
        ba = self._ekf.accel_bias
        bg = self._ekf.gyro_bias
        std_xyz = self._ekf.pos_std_xyz
        imu_latest = self._imu_only.latest
        imu_xy = (
            (imu_latest.pos_xyz_m[0], imu_latest.pos_xyz_m[1])
            if imu_latest is not None
            else (0.0, 0.0)
        )

        self._vio_path_xy.append((float(pos[0]), float(pos[1])))
        self._imu_only_path_xy.append(imu_xy)

        proc_ms = (time.perf_counter() - t0) * 1000.0
        self._proc_times_ms.append(proc_ms)
        eff_fps = self._compute_fps()

        est = VioEstimate(
            timestamp_sim=sim_time_s,
            cam_seq=self._last_cam_seq,
            imu_seq=self._last_imu_seq,
            mode=mode,
            camera_available=not gate_res.blackout_active,
            blackout_active=gate_res.blackout_active,
            blackout_elapsed_s=gate_res.elapsed_s,
            blackout_remaining_s=gate_res.remaining_s,
            visual_motion_available=visual_motion_avail,
            pos_xyz_m=(float(pos[0]), float(pos[1]), float(pos[2])),
            vel_xyz_mps=(float(vel[0]), float(vel[1]), float(vel[2])),
            rpy_rad=rpy,
            accel_bias_mps2=(float(ba[0]), float(ba[1]), float(ba[2])),
            gyro_bias_radps=(float(bg[0]), float(bg[1]), float(bg[2])),
            pos_std_xyz_m=std_xyz,
            yaw_std_rad=self._ekf.yaw_std_rad,
            vo_only_xy_m=self._vo_only_xy,
            imu_only_xy_m=imu_xy,
            num_features=num_features,
            num_inliers=num_inliers,
            tracking_confidence=confidence,
            tracking_status=tracking_status,
            recovery_status=self._recovery_status,
            processing_ms=proc_ms,
            effective_fps=eff_fps,
            prev_pts=prev_pts,
            curr_pts=curr_pts,
            inlier_mask=inlier_mask,
        )
        self._latest = est
        self._log_vio_row(est)
        return est

    def _compute_fps(self) -> float:
        if len(self._wall_stamps) < 2:
            return 0.0
        span = self._wall_stamps[-1] - self._wall_stamps[0]
        if span <= 1e-9:
            return 0.0
        return (len(self._wall_stamps) - 1) / span

    def _log_vio_row(self, est: VioEstimate) -> None:
        if self._vio_writer is None:
            return
        self._vio_writer.writerow(
            [
                f"{est.timestamp_sim:.6f}",
                est.cam_seq,
                est.imu_seq,
                est.mode.value,
                int(est.camera_available),
                int(est.blackout_active),
                int(est.visual_motion_available),
                f"{est.pos_xyz_m[0]:.6f}",
                f"{est.pos_xyz_m[1]:.6f}",
                f"{est.pos_xyz_m[2]:.6f}",
                f"{est.vel_xyz_mps[0]:.6f}",
                f"{est.vel_xyz_mps[1]:.6f}",
                f"{est.vel_xyz_mps[2]:.6f}",
                f"{est.rpy_rad[0]:.6f}",
                f"{est.rpy_rad[1]:.6f}",
                f"{est.rpy_rad[2]:.6f}",
                f"{est.pos_std_xyz_m[0]:.6f}",
                f"{est.pos_std_xyz_m[1]:.6f}",
                f"{est.pos_std_xyz_m[2]:.6f}",
                f"{est.yaw_std_rad:.6f}",
                f"{est.vo_only_xy_m[0]:.6f}",
                f"{est.vo_only_xy_m[1]:.6f}",
                f"{est.imu_only_xy_m[0]:.6f}",
                f"{est.imu_only_xy_m[1]:.6f}",
                est.num_features,
                est.num_inliers,
                f"{est.tracking_confidence:.4f}",
                est.tracking_status,
                est.recovery_status,
                f"{est.processing_ms:.3f}",
                f"{est.effective_fps:.2f}",
            ]
        )
        self._vio_rows += 1
        if self._vio_rows >= 30:
            self._vio_file.flush()
            self._vio_rows = 0
