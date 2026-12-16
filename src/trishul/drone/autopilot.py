"""Configurable closed-loop autonomous trajectories for repeatable testing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from trishul.config import AutopilotConfig


@dataclass(frozen=True)
class TrajectoryTarget:
    x: float
    y: float
    z: float
    vx: float
    vy: float
    vz: float
    yaw_rad: float
    yaw_rate_radps: float
    phase_name: str
    progress_pct: float


def _wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


class AutopilotTrajectory:
    """Generates closed-loop repeatable reference trajectories starting/ending at Home Base."""

    def __init__(self, config: AutopilotConfig, home_xy: Tuple[float, float] = (0.0, 0.0)) -> None:
        self._cfg = config
        self._home_x = float(home_xy[0])
        self._home_y = float(home_xy[1])
        self._elapsed_s = 0.0
        self._completed_loops = 0

        # Estimate closed-loop period from figure-eight arc length or waypoint legs.
        self._fig8_period_s = self._estimate_figure_eight_period()
        self._patrol_segments, self._patrol_total_s = self._build_patrol_segments()

    def reset(self) -> None:
        self._elapsed_s = 0.0
        self._completed_loops = 0

    @property
    def completed_loops(self) -> int:
        return self._completed_loops

    @property
    def trajectory_type(self) -> str:
        return self._cfg.trajectory_type

    def _estimate_figure_eight_period(self) -> float:
        rx = max(self._cfg.figure_eight_radius_x_m, 1.0)
        ry = max(self._cfg.figure_eight_radius_y_m, 1.0)
        # Approximate arc length of Gerono lemniscate (x = rx*sin(u), y = ry*sin(2u)/1)
        samples = 360
        arc = 0.0
        prev_x, prev_y = 0.0, 0.0
        for i in range(1, samples + 1):
            u = 2.0 * math.pi * i / samples
            x = rx * math.sin(u)
            y = ry * math.sin(2.0 * u)
            arc += math.hypot(x - prev_x, y - prev_y)
            prev_x, prev_y = x, y
        return max(arc / max(self._cfg.cruise_speed_mps, 0.5), 10.0)

    def _build_patrol_segments(self):
        pts = list(self._cfg.patrol_waypoints)
        if len(pts) < 2:
            pts = [(0.0, 0.0, self._cfg.altitude_m, self._cfg.cruise_speed_mps)]
        segments = []
        total_t = 0.0
        for idx in range(len(pts) - 1):
            x0, y0, z0, s0 = pts[idx]
            x1, y1, z1, s1 = pts[idx + 1]
            dist = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
            speed = max(0.5 * (s0 + s1), 0.5)
            dur = max(dist / speed, 0.5)
            segments.append((total_t, total_t + dur, pts[idx], pts[idx + 1]))
            total_t += dur
        return segments, max(total_t, 1.0)

    def sample(self, dt_s: float) -> TrajectoryTarget:
        """Advance trajectory clock by dt_s and return instantaneous target state."""
        self._elapsed_s += max(dt_s, 0.0)
        if self._cfg.trajectory_type == "urban_patrol":
            return self._sample_patrol(self._elapsed_s)
        return self._sample_figure_eight(self._elapsed_s)

    def evaluate_at(self, t_s: float) -> TrajectoryTarget:
        """Pure evaluation at arbitrary time t_s (useful for deterministic testing)."""
        if self._cfg.trajectory_type == "urban_patrol":
            return self._sample_patrol(t_s)
        return self._sample_figure_eight(t_s)

    def _sample_figure_eight(self, t_s: float) -> TrajectoryTarget:
        period = self._fig8_period_s
        if not self._cfg.loop_repeat and t_s >= period:
            self._completed_loops = 1
            return TrajectoryTarget(
                x=self._home_x,
                y=self._home_y,
                z=self._cfg.altitude_m,
                vx=0.0,
                vy=0.0,
                vz=0.0,
                yaw_rad=0.0,
                yaw_rate_radps=0.0,
                phase_name="COMPLETE_HOME",
                progress_pct=100.0,
            )

        self._completed_loops = int(t_s // period)
        phase = (t_s % period) / period
        u_base = 2.0 * math.pi * phase
        # Modulate phase slightly so speed varies smoothly along the closed loop
        mod = self._cfg.speed_modulation_amplitude
        u = u_base + (mod * 0.25) * math.sin(2.0 * u_base)
        du_dt = (2.0 * math.pi / period) * (1.0 + mod * 0.5 * math.cos(2.0 * u_base))

        rx = self._cfg.figure_eight_radius_x_m
        ry = self._cfg.figure_eight_radius_y_m
        alt_var = self._cfg.altitude_variation_m

        x = self._home_x + rx * math.sin(u)
        y = self._home_y + ry * math.sin(2.0 * u)
        z = self._cfg.altitude_m + alt_var * math.sin(u)

        vx = rx * math.cos(u) * du_dt
        vy = 2.0 * ry * math.cos(2.0 * u) * du_dt
        vz = alt_var * math.cos(u) * du_dt

        # Second derivatives for analytic yaw rate along tangent
        d2u_dt2 = -((2.0 * math.pi / period) ** 2) * mod * math.sin(2.0 * u_base)
        ax = -rx * math.sin(u) * (du_dt ** 2) + rx * math.cos(u) * d2u_dt2
        ay = -4.0 * ry * math.sin(2.0 * u) * (du_dt ** 2) + 2.0 * ry * math.cos(2.0 * u) * d2u_dt2

        speed_sq = vx * vx + vy * vy
        yaw = math.atan2(vy, vx) if speed_sq > 1e-4 else 0.0
        yaw_rate = (vx * ay - vy * ax) / speed_sq if speed_sq > 1e-4 else 0.0

        quadrant = int(phase * 4.0) % 4
        phase_names = ("FIG8_OUTBOUND_E", "FIG8_CROSSOVER_NW", "FIG8_LOOP_W", "FIG8_RETURN_HOME")
        return TrajectoryTarget(
            x=x,
            y=y,
            z=z,
            vx=vx,
            vy=vy,
            vz=vz,
            yaw_rad=_wrap_angle(yaw),
            yaw_rate_radps=yaw_rate,
            phase_name=phase_names[quadrant],
            progress_pct=phase * 100.0,
        )

    def _sample_patrol(self, t_s: float) -> TrajectoryTarget:
        total = self._patrol_total_s
        if not self._cfg.loop_repeat and t_s >= total:
            self._completed_loops = 1
            last = self._cfg.patrol_waypoints[-1]
            return TrajectoryTarget(
                x=last[0],
                y=last[1],
                z=last[2],
                vx=0.0,
                vy=0.0,
                vz=0.0,
                yaw_rad=0.0,
                yaw_rate_radps=0.0,
                phase_name="PATROL_COMPLETE",
                progress_pct=100.0,
            )

        self._completed_loops = int(t_s // total)
        t_local = t_s % total
        for idx, (t0, t1, p0, p1) in enumerate(self._patrol_segments):
            if t0 <= t_local <= t1 or idx == len(self._patrol_segments) - 1:
                dur = max(t1 - t0, 1e-6)
                alpha = min(max((t_local - t0) / dur, 0.0), 1.0)
                x = p0[0] + alpha * (p1[0] - p0[0])
                y = p0[1] + alpha * (p1[1] - p0[1])
                z = p0[2] + alpha * (p1[2] - p0[2])
                vx = (p1[0] - p0[0]) / dur
                vy = (p1[1] - p0[1]) / dur
                vz = (p1[2] - p0[2]) / dur
                yaw = math.atan2(vy, vx) if math.hypot(vx, vy) > 1e-3 else 0.0
                return TrajectoryTarget(
                    x=x,
                    y=y,
                    z=z,
                    vx=vx,
                    vy=vy,
                    vz=vz,
                    yaw_rad=yaw,
                    yaw_rate_radps=0.0,
                    phase_name=f"WAYPOINT_{idx + 1}/{len(self._patrol_segments)}",
                    progress_pct=(t_local / total) * 100.0,
                )
        return TrajectoryTarget(
            x=self._home_x,
            y=self._home_y,
            z=self._cfg.altitude_m,
            vx=0.0,
            vy=0.0,
            vz=0.0,
            yaw_rad=0.0,
            yaw_rate_radps=0.0,
            phase_name="HOME_HOVER",
            progress_pct=0.0,
        )
