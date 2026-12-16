"""Strapdown IMU kinematics, SO(3)/quaternion helpers, and pure IMU-only baseline.

Coordinate & Gravity Convention (Webots ENU + Drone FLU):
- World frame: ENU (+X East, +Y North, +Z Up), g_world = [0, 0, -9.81] m/s^2.
- Body frame: FLU (+X Forward, +Y Left, +Z Up).
- Webots Accelerometer outputs *proper acceleration*:
    a_meas = R_wb^T * (a_world - g_world) + bias + noise
  Therefore, world linear acceleration is:
    a_world = R_wb * (a_meas - b_a) + g_world
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from trishul.sensors.types import ImuSample
from trishul.visual_inertial.types import ImuOnlyEstimate


def skew(v: np.ndarray) -> np.ndarray:
    vx, vy, vz = float(v[0]), float(v[1]), float(v[2])
    return np.array(
        [
            [0.0, -vz, vy],
            [vz, 0.0, -vx],
            [-vy, vx, 0.0],
        ],
        dtype=np.float64,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    out = q / n
    if out[0] < 0.0:
        out = -out
    return out


def quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def rotvec_to_quat(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        half = 0.5 * rotvec
        return quat_normalize(np.array([1.0, half[0], half[1], half[2]], dtype=np.float64))
    axis = rotvec / theta
    half_t = 0.5 * theta
    s = math.sin(half_t)
    return np.array([math.cos(half_t), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64)


def quat_to_rot(q: np.ndarray) -> np.ndarray:
    w, x, y, z = quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def rot_to_rpy(R: np.ndarray) -> Tuple[float, float, float]:
    sy = math.hypot(float(R[0, 0]), float(R[1, 0]))
    if sy >= 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        pitch = math.atan2(-float(R[2, 0]), sy)
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(-float(R[1, 2]), float(R[1, 1]))
        pitch = math.atan2(-float(R[2, 0]), sy)
        yaw = 0.0
    return (roll, pitch, yaw)


def rpy_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return quat_normalize(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=np.float64,
        )
    )


class ImuOnlyDeadReckoner:
    """Open-loop strapdown IMU integrator for Phase 3 baseline comparison."""

    def __init__(self, gravity_mps2: float = 9.81, initial_yaw_rad: float = 0.0) -> None:
        self._g_vec = np.array([0.0, 0.0, -float(gravity_mps2)], dtype=np.float64)
        self._initial_yaw = float(initial_yaw_rad)
        self._pos = np.zeros(3, dtype=np.float64)
        self._vel = np.zeros(3, dtype=np.float64)
        self._quat = rpy_to_quat(0.0, 0.0, self._initial_yaw)
        self._prev_sample: Optional[ImuSample] = None
        self._latest: Optional[ImuOnlyEstimate] = None

    @property
    def latest(self) -> Optional[ImuOnlyEstimate]:
        return self._latest

    def reset(self) -> None:
        self._pos = np.zeros(3, dtype=np.float64)
        self._vel = np.zeros(3, dtype=np.float64)
        self._quat = rpy_to_quat(0.0, 0.0, self._initial_yaw)
        self._prev_sample = None
        self._latest = None

    def propagate(self, sample: ImuSample) -> ImuOnlyEstimate:
        if self._prev_sample is None:
            self._prev_sample = sample
            rpy = rot_to_rpy(quat_to_rot(self._quat))
            est = ImuOnlyEstimate(
                timestamp_sim=sample.timestamp_sim,
                seq=sample.seq,
                pos_xyz_m=(0.0, 0.0, 0.0),
                vel_xyz_mps=(0.0, 0.0, 0.0),
                rpy_rad=rpy,
            )
            self._latest = est
            return est

        dt = float(sample.timestamp_sim - self._prev_sample.timestamp_sim)
        if dt <= 1e-9:
            rpy = rot_to_rpy(quat_to_rot(self._quat))
            est = ImuOnlyEstimate(
                timestamp_sim=sample.timestamp_sim,
                seq=sample.seq,
                pos_xyz_m=(float(self._pos[0]), float(self._pos[1]), float(self._pos[2])),
                vel_xyz_mps=(float(self._vel[0]), float(self._vel[1]), float(self._vel[2])),
                rpy_rad=rpy,
            )
            self._latest = est
            return est

        # Midpoint strapdown integration
        w_prev = np.array(self._prev_sample.gyro_xyz, dtype=np.float64)
        w_curr = np.array(sample.gyro_xyz, dtype=np.float64)
        w_mid = 0.5 * (w_prev + w_curr)

        a_prev_b = np.array(self._prev_sample.accel_xyz, dtype=np.float64)
        a_curr_b = np.array(sample.accel_xyz, dtype=np.float64)

        R_prev = quat_to_rot(self._quat)
        q_next = quat_normalize(quat_mul(self._quat, rotvec_to_quat(w_mid * dt)))
        R_next = quat_to_rot(q_next)

        a_prev_w = R_prev @ a_prev_b + self._g_vec
        a_next_w = R_next @ a_curr_b + self._g_vec
        a_mid_w = 0.5 * (a_prev_w + a_next_w)

        vel_next = self._vel + a_mid_w * dt
        self._pos = self._pos + 0.5 * (self._vel + vel_next) * dt
        self._vel = vel_next
        self._quat = q_next
        self._prev_sample = sample

        rpy = rot_to_rpy(R_next)
        est = ImuOnlyEstimate(
            timestamp_sim=sample.timestamp_sim,
            seq=sample.seq,
            pos_xyz_m=(float(self._pos[0]), float(self._pos[1]), float(self._pos[2])),
            vel_xyz_mps=(float(self._vel[0]), float(self._vel[1]), float(self._vel[2])),
            rpy_rad=rpy,
        )
        self._latest = est
        return est
