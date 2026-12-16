"""15-state Error-State Extended Kalman Filter (ES-EKF) for downward monocular VIO.

State Vector (Nominal):
    p  (3): World ENU position [x, y, z] (m)
    v  (3): World ENU velocity [vx, vy, vz] (m/s)
    q  (4): Body FLU -> World ENU quaternion [w, x, y, z]
    ba (3): Accelerometer bias (m/s^2)
    bg (3): Gyroscope bias (rad/s)

Error State (15-dim):
    dx = [dp(0:3), dv(3:6), dtheta(6:9), dba(9:12), dbg(12:15)]
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from trishul.config import VioConfig
from trishul.sensors.types import ImuSample
from trishul.visual_inertial.imu_integrator import (
    quat_mul,
    quat_normalize,
    quat_to_rot,
    rot_to_rpy,
    rotvec_to_quat,
    rpy_to_quat,
    skew,
)


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


@dataclass(frozen=True)
class VisualUpdateResult:
    accepted: bool
    mahalanobis_d2: float
    correction_norm_m: float
    pre_sigma_xy_m: float
    post_sigma_xy_m: float


class ErrorStateEKF:
    """15-state Error-State EKF fusing 100 Hz IMU with ~33 Hz downward VO."""

    def __init__(self, config: VioConfig, gravity_mps2: float = 9.81, initial_yaw_rad: float = 0.0) -> None:
        self._cfg = config
        self._g = float(gravity_mps2)
        self._g_vec = np.array([0.0, 0.0, -self._g], dtype=np.float64)
        self._initial_yaw = float(initial_yaw_rad)

        self.reset()

    def reset(self) -> None:
        self._p = np.zeros(3, dtype=np.float64)
        self._v = np.zeros(3, dtype=np.float64)
        self._q = rpy_to_quat(0.0, 0.0, self._initial_yaw)
        self._ba = np.zeros(3, dtype=np.float64)
        self._bg = np.zeros(3, dtype=np.float64)

        self._P = np.diag(
            [
                1e-4, 1e-4, 1e-4,          # p
                1e-3, 1e-3, 1e-3,          # v
                1e-3, 1e-3, 1e-3,          # theta
                1e-2, 1e-2, 1e-2,          # ba
                1e-4, 1e-4, 1e-4,          # bg
            ]
        ).astype(np.float64)

        self._prev_imu: Optional[ImuSample] = None
        self._last_valid_cam_t: Optional[float] = None
        self._last_valid_cam_yaw: Optional[float] = None

    @property
    def pos(self) -> np.ndarray:
        return self._p.copy()

    @property
    def vel(self) -> np.ndarray:
        return self._v.copy()

    @property
    def quat(self) -> np.ndarray:
        return self._q.copy()

    @property
    def rpy(self) -> Tuple[float, float, float]:
        return rot_to_rpy(quat_to_rot(self._q))

    @property
    def accel_bias(self) -> np.ndarray:
        return self._ba.copy()

    @property
    def gyro_bias(self) -> np.ndarray:
        return self._bg.copy()

    @property
    def covariance(self) -> np.ndarray:
        return self._P.copy()

    @property
    def pos_std_xyz(self) -> Tuple[float, float, float]:
        diag = np.maximum(np.diag(self._P)[0:3], 0.0)
        return (math.sqrt(float(diag[0])), math.sqrt(float(diag[1])), math.sqrt(float(diag[2])))

    @property
    def sigma_xy(self) -> float:
        diag = np.maximum(np.diag(self._P)[0:2], 0.0)
        return math.sqrt(float(diag[0] + diag[1]))

    @property
    def yaw_std_rad(self) -> float:
        return math.sqrt(max(float(self._P[8, 8]), 0.0))

    def mark_visual_gap(self) -> None:
        """Clear consecutive visual yaw anchor when camera is lost or blacked out."""
        self._last_valid_cam_t = None
        self._last_valid_cam_yaw = None

    def propagate(self, sample: ImuSample) -> None:
        """Propagate nominal state and error covariance across one IMU interval."""
        if self._prev_imu is None:
            self._prev_imu = sample
            return

        dt = float(sample.timestamp_sim - self._prev_imu.timestamp_sim)
        if dt <= 1e-9:
            return
        dt = min(dt, 0.25)

        w_prev = np.array(self._prev_imu.gyro_xyz, dtype=np.float64) - self._bg
        w_curr = np.array(sample.gyro_xyz, dtype=np.float64) - self._bg
        w_mid = 0.5 * (w_prev + w_curr)

        a_prev = np.array(self._prev_imu.accel_xyz, dtype=np.float64) - self._ba
        a_curr = np.array(sample.accel_xyz, dtype=np.float64) - self._ba
        a_mid_b = 0.5 * (a_prev + a_curr)

        R_prev = quat_to_rot(self._q)
        q_next = quat_normalize(quat_mul(self._q, rotvec_to_quat(w_mid * dt)))
        R_next = quat_to_rot(q_next)

        a_prev_w = R_prev @ a_prev + self._g_vec
        a_next_w = R_next @ a_curr + self._g_vec
        a_mid_w = 0.5 * (a_prev_w + a_next_w)

        v_next = self._v + a_mid_w * dt
        p_next = self._p + 0.5 * (self._v + v_next) * dt

        self._p = p_next
        self._v = v_next
        self._q = q_next
        self._prev_imu = sample

        # Linearized error-state transition F_x
        Fx = np.eye(15, dtype=np.float64)
        Fx[0:3, 3:6] = np.eye(3, dtype=np.float64) * dt
        Fx[3:6, 6:9] = -R_prev @ skew(a_mid_b) * dt
        Fx[3:6, 9:12] = -R_prev * dt
        Fx[6:9, 6:9] = np.eye(3, dtype=np.float64) - skew(w_mid) * dt
        Fx[6:9, 12:15] = -np.eye(3, dtype=np.float64) * dt

        # Discrete process noise Q_d
        sa2 = (self._cfg.accel_noise_std ** 2) * (dt ** 2)
        sg2 = (self._cfg.gyro_noise_std ** 2) * (dt ** 2)
        sba2 = (self._cfg.accel_bias_rw ** 2) * dt
        sbg2 = (self._cfg.gyro_bias_rw ** 2) * dt
        sp2 = 1e-7 * dt

        Qd = np.diag(
            [
                sp2, sp2, sp2,
                sa2, sa2, sa2,
                sg2, sg2, sg2,
                sba2, sba2, sba2,
                sbg2, sbg2, sbg2,
            ]
        )

        self._P = Fx @ self._P @ Fx.T + Qd
        self._P = 0.5 * (self._P + self._P.T)

        # Gravity-vector attitude correction (roll/pitch observability during low dynamic accel)
        self._update_gravity(a_curr)

    def _update_gravity(self, accel_corr_b: np.ndarray) -> None:
        norm_a = float(np.linalg.norm(accel_corr_b))
        if norm_a < 1e-3:
            return
        dev = abs(norm_a - self._g)
        if dev > self._cfg.gravity_gate_mps2:
            return

        R_wb = quat_to_rot(self._q)
        h_pred = R_wb.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
        z_meas = accel_corr_b / norm_a
        residual = z_meas - h_pred

        H = np.zeros((3, 15), dtype=np.float64)
        H[:, 6:9] = skew(h_pred)

        sigma_g = self._cfg.gravity_meas_std * (1.0 + 2.0 * dev)
        R_cov = (sigma_g ** 2) * np.eye(3, dtype=np.float64)
        self._kalman_update(H, residual, R_cov)

    def apply_vertical_damping(self) -> None:
        """Apply soft v_z ~ 0 pseudo-measurement since monocular planar VO lacks Z scale."""
        H = np.zeros((1, 15), dtype=np.float64)
        H[0, 5] = 1.0
        residual = np.array([-self._v[2]], dtype=np.float64)
        R_cov = np.array([[self._cfg.vertical_vel_damping_std ** 2]], dtype=np.float64)
        self._kalman_update(H, residual, R_cov)

    def update_visual(
        self,
        timestamp_sim: float,
        dx_body_m: float,
        dy_body_m: float,
        dyaw_rad: float,
        dt_cam_s: float,
        confidence: float,
        in_recovery: bool = False,
    ) -> VisualUpdateResult:
        """Fuse valid consecutive-frame VO motion into the 15-state ES-EKF."""
        pre_sigma = self.sigma_xy
        p_before = self._p.copy()

        if dt_cam_s <= 1e-4 or dt_cam_s > 0.5:
            # Large gap (e.g., first frame after blackout) cannot yield finite-diff velocity
            self._last_valid_cam_t = timestamp_sim
            self._last_valid_cam_yaw = self.rpy[2]
            return VisualUpdateResult(False, 0.0, 0.0, pre_sigma, self.sigma_xy)

        # 1. Body-plane horizontal velocity update
        v_meas_b = np.array([dx_body_m / dt_cam_s, dy_body_m / dt_cam_s], dtype=np.float64)
        R_wb = quat_to_rot(self._q)
        v_pred_b3 = R_wb.T @ self._v
        residual_v = v_meas_b - v_pred_b3[0:2]

        H_v = np.zeros((2, 15), dtype=np.float64)
        H_v[:, 3:6] = R_wb.T[0:2, :]
        H_v[:, 6:9] = skew(v_pred_b3)[0:2, :]

        conf_scale = 1.0 / max(float(confidence), 0.25)
        sigma_v = self._cfg.visual_vel_std_mps * conf_scale
        R_v = (sigma_v ** 2) * np.eye(2, dtype=np.float64)

        S_v = H_v @ self._P @ H_v.T + R_v
        try:
            d2 = float(residual_v.T @ np.linalg.solve(S_v, residual_v))
        except np.linalg.LinAlgError:
            return VisualUpdateResult(False, float("inf"), 0.0, pre_sigma, self.sigma_xy)

        gate = self._cfg.mahalanobis_gate_recovery if in_recovery else self._cfg.mahalanobis_gate_normal
        if d2 > gate:
            return VisualUpdateResult(False, d2, 0.0, pre_sigma, self.sigma_xy)

        self._kalman_update(H_v, residual_v, R_v)

        # 2. Consecutive visual yaw update (only when anchored to previous consecutive cam yaw)
        if self._last_valid_cam_t is not None and self._last_valid_cam_yaw is not None:
            if (timestamp_sim - self._last_valid_cam_t) <= 0.5:
                psi_meas = _wrap_angle(self._last_valid_cam_yaw + dyaw_rad)
                psi_pred = self.rpy[2]
                res_yaw = np.array([_wrap_angle(psi_meas - psi_pred)], dtype=np.float64)

                R_wb_post = quat_to_rot(self._q)
                H_y = np.zeros((1, 15), dtype=np.float64)
                H_y[0, 6:9] = R_wb_post[2, :]

                sigma_yaw = self._cfg.visual_yaw_std_rad * conf_scale
                R_y = np.array([[sigma_yaw ** 2]], dtype=np.float64)
                self._kalman_update(H_y, res_yaw, R_y)

        self._last_valid_cam_t = timestamp_sim
        self._last_valid_cam_yaw = self.rpy[2]

        corr_norm = float(np.linalg.norm(self._p - p_before))
        return VisualUpdateResult(True, d2, corr_norm, pre_sigma, self.sigma_xy)

    def _kalman_update(self, H: np.ndarray, residual: np.ndarray, R_cov: np.ndarray) -> None:
        S = H @ self._P @ H.T + R_cov
        try:
            K = np.linalg.solve(S.T, (self._P @ H.T).T).T
        except np.linalg.LinAlgError:
            return

        dx = K @ residual
        self._inject_error_state(dx)

        I15 = np.eye(15, dtype=np.float64)
        IKH = I15 - K @ H
        self._P = IKH @ self._P @ IKH.T + K @ R_cov @ K.T
        self._P = 0.5 * (self._P + self._P.T)

    def _inject_error_state(self, dx: np.ndarray) -> None:
        self._p = self._p + dx[0:3]
        self._v = self._v + dx[3:6]
        self._q = quat_normalize(quat_mul(self._q, rotvec_to_quat(dx[6:9])))
        self._ba = np.clip(self._ba + dx[9:12], -1.5, 1.5)
        self._bg = np.clip(self._bg + dx[12:15], -0.25, 0.25)
