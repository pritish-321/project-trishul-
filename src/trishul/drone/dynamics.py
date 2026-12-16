"""Rigid-body force/torque flight controller for the virtual quadcopter.

SIMPLIFIED FLIGHT DYNAMICS DOCUMENTATION:
- The drone is a Physics-enabled rigid body (`mass_kg`) inside Webots ODE (ENU).
- Rather than modeling blade-element propeller aerodynamics, this Phase 1 plant
  uses a gravity-compensated velocity/altitude/attitude PD force-torque controller
  applied via `Supervisor.node.addForce(..., False)` and `addTorque(..., True)`.
- Why this approach:
  1. ODE integrates real rigid-body motion and reaction forces, so the Webots
     `Accelerometer` outputs true proper acceleration (including +9.81 m/s^2 upward
     in level hover) and `Gyro` outputs real body angular velocities.
  2. Movement is smooth and acceleration-bounded (never teleported).
  3. Ground Truth pose/velocity used internally by the plant actuator is NEVER
     forwarded to `/camera/image_raw`, `/imu/data`, or any future VIO estimator.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Tuple

from trishul.config import DroneConfig
from trishul.drone.autopilot import TrajectoryTarget
from trishul.drone.manual_input import ManualCommand
from trishul.ground_truth.recorder import rotation_matrix_to_rpy


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class DroneFlightController:
    """Applies smooth manual or autopilot commands to the Webots physics drone."""

    def __init__(
        self,
        robot_node: Any,
        propeller_motors: List[Any],
        config: DroneConfig,
        gravity_mps2: float = 9.81,
    ) -> None:
        self._node = robot_node
        self._props = propeller_motors
        self._cfg = config
        self._g = gravity_mps2

        self._target_z = config.spawn_position[2]
        self._cmd_vx_world = 0.0
        self._cmd_vy_world = 0.0
        self._movement_status = "HOVER"

        for idx, motor in enumerate(self._props):
            if motor is not None:
                motor.setPosition(float("inf"))
                sign = 1.0 if idx % 2 == 0 else -1.0
                motor.setVelocity(sign * 45.0)

    @property
    def movement_status(self) -> str:
        return self._movement_status

    def reset_to_spawn(self) -> None:
        """Reset drone pose and zero velocity back to configured Home Base spawn."""
        sx, sy, sz = self._cfg.spawn_position
        trans_field = self._node.getField("translation")
        rot_field = self._node.getField("rotation")
        if trans_field is not None:
            trans_field.setSFVec3f([sx, sy, sz])
        if rot_field is not None:
            rot_field.setSFRotation([0.0, 0.0, 1.0, self._cfg.spawn_yaw_rad])
        self._node.setVelocity([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self._node.resetPhysics()

        self._target_z = sz
        self._cmd_vx_world = 0.0
        self._cmd_vy_world = 0.0
        self._movement_status = "RESET_HOME"

    def step_manual(self, cmd: ManualCommand, dt_s: float) -> None:
        """Apply manual body-frame velocity and yaw-rate commands smoothly."""
        pos = self._node.getPosition()
        rot = self._node.getOrientation()
        vel = self._node.getVelocity()
        roll, pitch, yaw = rotation_matrix_to_rpy(rot)

        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        des_vx_w = cmd.vx_body * cos_y - cmd.vy_body * sin_y
        des_vy_w = cmd.vx_body * sin_y + cmd.vy_body * cos_y

        # Smooth acceleration-limited velocity ramping
        max_dv = self._cfg.max_horizontal_accel_mps2 * max(dt_s, 1e-4)
        self._cmd_vx_world += _clamp(des_vx_w - self._cmd_vx_world, -max_dv, max_dv)
        self._cmd_vy_world += _clamp(des_vy_w - self._cmd_vy_world, -max_dv, max_dv)

        self._target_z = _clamp(
            self._target_z + cmd.vz_world * dt_s,
            self._cfg.min_altitude_m,
            self._cfg.max_altitude_m,
        )

        self._apply_pd_force_torque(
            pos=(float(pos[0]), float(pos[1]), float(pos[2])),
            rpy=(roll, pitch, yaw),
            vel=(float(vel[0]), float(vel[1]), float(vel[2])),
            ang_vel_world=(float(vel[3]), float(vel[4]), float(vel[5])),
            rot=rot,
            des_vx=self._cmd_vx_world,
            des_vy=self._cmd_vy_world,
            des_z=self._target_z,
            des_vz=cmd.vz_world,
            des_yaw=None,
            des_yaw_rate=cmd.yaw_rate,
        )

        speed = math.hypot(self._cmd_vx_world, self._cmd_vy_world)
        if speed > 0.15 or abs(cmd.vz_world) > 0.1 or abs(cmd.yaw_rate) > 0.05:
            self._movement_status = "MANUAL_BOOST" if cmd.boost_active else "MANUAL_MOVING"
        else:
            self._movement_status = "MANUAL_HOVER"

    def step_autopilot(self, target: TrajectoryTarget, dt_s: float) -> None:
        """Track a closed-loop AutopilotTrajectory target smoothly."""
        pos = self._node.getPosition()
        rot = self._node.getOrientation()
        vel = self._node.getVelocity()
        roll, pitch, yaw = rotation_matrix_to_rpy(rot)

        kp_pos = 1.6
        des_vx = _clamp(
            target.vx + kp_pos * (target.x - float(pos[0])),
            -self._cfg.max_horizontal_speed_mps * 1.4,
            self._cfg.max_horizontal_speed_mps * 1.4,
        )
        des_vy = _clamp(
            target.vy + kp_pos * (target.y - float(pos[1])),
            -self._cfg.max_horizontal_speed_mps * 1.4,
            self._cfg.max_horizontal_speed_mps * 1.4,
        )
        self._target_z = _clamp(target.z, self._cfg.min_altitude_m, self._cfg.max_altitude_m)

        self._apply_pd_force_torque(
            pos=(float(pos[0]), float(pos[1]), float(pos[2])),
            rpy=(roll, pitch, yaw),
            vel=(float(vel[0]), float(vel[1]), float(vel[2])),
            ang_vel_world=(float(vel[3]), float(vel[4]), float(vel[5])),
            rot=rot,
            des_vx=des_vx,
            des_vy=des_vy,
            des_z=self._target_z,
            des_vz=target.vz,
            des_yaw=target.yaw_rad,
            des_yaw_rate=target.yaw_rate_radps,
        )
        self._movement_status = f"AUTO:{target.phase_name}"

    def _apply_torque(self, torque: List[float], relative: bool) -> None:
        # Webots R2025a Node.addTorque() erroneously forwards to wb_supervisor_node_add_force;
        # invoke wb_supervisor_node_add_torque directly when running under Webots controller.
        ref = getattr(self._node, "_ref", None)
        if ref is not None:
            try:
                import ctypes
                from controller.wb import wb

                wb.wb_supervisor_node_add_torque(
                    ref, (ctypes.c_double * 3)(*torque), 1 if relative else 0
                )
                return
            except Exception:
                pass
        self._node.addTorque(torque, relative)

    def _apply_pd_force_torque(
        self,
        pos: Tuple[float, float, float],
        rpy: Tuple[float, float, float],
        vel: Tuple[float, float, float],
        ang_vel_world: Tuple[float, float, float],
        rot: Any,
        des_vx: float,
        des_vy: float,
        des_z: float,
        des_vz: float,
        des_yaw: Optional[float],
        des_yaw_rate: float,
    ) -> None:
        roll, pitch, yaw = rpy
        m = self._cfg.mass_kg

        # World-frame linear PD control
        kp_v_xy = 4.2
        ax_w = _clamp(kp_v_xy * (des_vx - vel[0]), -self._cfg.max_horizontal_accel_mps2, self._cfg.max_horizontal_accel_mps2)
        ay_w = _clamp(kp_v_xy * (des_vy - vel[1]), -self._cfg.max_horizontal_accel_mps2, self._cfg.max_horizontal_accel_mps2)

        kp_z = 8.0
        kd_z = 5.2
        az_w = _clamp(kp_z * (des_z - pos[2]) + kd_z * (des_vz - vel[2]), -8.0, 10.0)

        fx = m * ax_w
        fy = m * ay_w
        fz = m * (az_w + self._g)
        self._node.addForce([fx, fy, fz], False)

        # Convert world acceleration to body frame for subtle quadcopter tilt cue
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        ax_b = ax_w * cos_y + ay_w * sin_y
        ay_b = -ax_w * sin_y + ay_w * cos_y

        des_pitch = _clamp(ax_b / self._g, -0.18, 0.18)
        des_roll = _clamp(-ay_b / self._g, -0.18, 0.18)

        # Project world angular velocity into body frame: w_b = R^T * w_w
        wx_w, wy_w, wz_w = ang_vel_world
        wx_b = rot[0] * wx_w + rot[3] * wy_w + rot[6] * wz_w
        wy_b = rot[1] * wx_w + rot[4] * wy_w + rot[7] * wz_w
        wz_b = rot[2] * wx_w + rot[5] * wy_w + rot[8] * wz_w

        # Attitude + yaw torque in body frame (scaled for ~0.015-0.03 kg*m^2 inertia)
        tx = 0.65 * (des_roll - roll) - 0.12 * wx_b
        ty = 0.65 * (des_pitch - pitch) - 0.12 * wy_b

        yaw_err = _wrap_angle(des_yaw - yaw) if des_yaw is not None else 0.0
        yaw_rate_cmd = des_yaw_rate + (2.0 * yaw_err if des_yaw is not None else 0.0)
        tz = 0.25 * (_clamp(yaw_rate_cmd, -2.5, 2.5) - wz_b)

        self._apply_torque([tx, ty, tz], True)
