"""Real-time OpenCV sensor, Visual Odometry, and Phase 3 VIO diagnostic window.

Displays:
- Live `/camera/image_raw` feed with tracked feature points & RANSAC inlier trails
  (and obvious Smoke Screen Blackout overlay when Phase 3 blackout is active)
- Camera availability, IMU activity, VIO mode badge, uncertainty, latency, FPS
- Camera-Only VO, IMU-Only, and Fused VIO 2D trajectories
- Clearly isolated Ground Truth panel (validation only)
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

from trishul.config import DiagnosticsConfig
from trishul.ground_truth.recorder import GroundTruthSnapshot
from trishul.sensors.types import CameraFrame, ImuSample
from trishul.telemetry.rate_monitor import StreamStats
from trishul.visual_inertial.types import VioEstimate, VioMode
from trishul.visual_odometry.types import VoEstimate, VoStatus


class DiagnosticUI:
    """Renders a live, non-blocking OpenCV diagnostic dashboard."""

    def __init__(self, config: DiagnosticsConfig) -> None:
        self._cfg = config
        self._window_open = False

    @property
    def enabled(self) -> bool:
        return self._cfg.enabled

    def render(
        self,
        sim_time_s: float,
        mode: str,
        movement_status: str,
        autopilot_status: str,
        sim_status: str,
        sim_fps: float,
        camera_frame: Optional[CameraFrame],
        camera_stats: StreamStats,
        imu_sample: Optional[ImuSample],
        imu_stats: StreamStats,
        ground_truth: Optional[GroundTruthSnapshot],
        vo_estimate: Optional[VoEstimate] = None,
        vo_trajectory_xy: Optional[List[Tuple[float, float]]] = None,
        vio_estimate: Optional[VioEstimate] = None,
        vio_trajectory_xy: Optional[List[Tuple[float, float]]] = None,
        imu_only_trajectory_xy: Optional[List[Tuple[float, float]]] = None,
        gt_trajectory_xy: Optional[List[Tuple[float, float]]] = None,
    ) -> None:
        if not self._cfg.enabled:
            return

        cam_w = int(320 * self._cfg.display_scale)
        cam_h = int(240 * self._cfg.display_scale)
        panel_w = 450
        traj_w = 290
        total_w = cam_w + panel_w + traj_w
        total_h = max(cam_h + 110, 620)

        canvas = np.full((total_h, total_w, 3), (24, 27, 32), dtype=np.uint8)

        # Left pane: Live Downward Camera Feed (or Smoke Screen Blackout Overlay)
        blackout_active = vio_estimate is not None and vio_estimate.blackout_active
        if blackout_active:
            # Visually obvious smoke screen blackout in diagnostic feed
            smoke = np.full((cam_h, cam_w, 3), (38, 40, 46), dtype=np.uint8)
            cv2.rectangle(smoke, (4, 4), (cam_w - 5, cam_h - 5), (0, 60, 235), 3)
            cv2.putText(
                smoke,
                "A2 CAMERA BLACKOUT",
                (cam_w // 2 - 140, cam_h // 2 - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                (70, 90, 255),
                2,
            )
            cv2.putText(
                smoke,
                f"IMU-ONLY PROPAGATION | Rem: {vio_estimate.blackout_remaining_s:.2f}s",
                (cam_w // 2 - 175, cam_h // 2 + 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (120, 210, 255),
                1,
            )
            cv2.putText(
                smoke,
                f"Elapsed: {vio_estimate.blackout_elapsed_s:.2f}s | Visual Frames Blocked",
                (cam_w // 2 - 155, cam_h // 2 + 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (190, 200, 215),
                1,
            )
            canvas[36 : 36 + cam_h, 12 : 12 + cam_w] = smoke
        elif camera_frame is not None:
            resized = cv2.resize(camera_frame.data, (cam_w, cam_h), interpolation=cv2.INTER_LINEAR)
            feat_src = vio_estimate if (vio_estimate is not None and vio_estimate.curr_pts is not None) else vo_estimate
            if feat_src is not None and feat_src.curr_pts is not None:
                sx = cam_w / max(camera_frame.width, 1)
                sy = cam_h / max(camera_frame.height, 1)
                prev_pts = feat_src.prev_pts
                curr_pts = feat_src.curr_pts
                mask = feat_src.inlier_mask
                for i in range(len(curr_pts)):
                    cx_pt = int(round(curr_pts[i, 0] * sx))
                    cy_pt = int(round(curr_pts[i, 1] * sy))
                    is_inlier = bool(mask[i]) if (mask is not None and i < len(mask)) else True
                    col = (60, 235, 110) if is_inlier else (60, 80, 240)
                    if prev_pts is not None and i < len(prev_pts):
                        px_pt = int(round(prev_pts[i, 0] * sx))
                        py_pt = int(round(prev_pts[i, 1] * sy))
                        cv2.line(resized, (px_pt, py_pt), (cx_pt, cy_pt), col, 1)
                    cv2.circle(resized, (cx_pt, cy_pt), 2 if is_inlier else 1, col, -1)

            canvas[36 : 36 + cam_h, 12 : 12 + cam_w] = resized
            cx = 12 + cam_w // 2
            cy = 36 + cam_h // 2
            cv2.line(canvas, (cx - 10, cy), (cx + 10, cy), (0, 220, 180), 1)
            cv2.line(canvas, (cx, cy - 10), (cx, cy + 10), (0, 220, 180), 1)
        else:
            cv2.rectangle(canvas, (12, 36), (12 + cam_w, 36 + cam_h), (55, 60, 70), 1)
            cv2.putText(
                canvas,
                "Waiting for /camera/image_raw...",
                (30, 36 + cam_h // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (160, 170, 180),
                1,
            )

        cam_hdr_col = (70, 90, 255) if blackout_active else (100, 220, 255)
        cam_hdr = (
            "CAMERA: BLACKOUT (SUPPRESSED TO VIO)"
            if blackout_active
            else "CAMERA STREAM + FEATURES (/camera/image_raw)"
        )
        cv2.putText(canvas, cam_hdr, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, cam_hdr_col, 1)

        # Camera + VO/VIO footer below feed
        fy = 36 + cam_h + 22
        if camera_frame is not None:
            cam_info = (
                f"Res: {camera_frame.width}x{camera_frame.height} | Seq: {camera_frame.seq} | "
                f"Cam: {camera_stats.measured_sim_hz:.1f} sim / {camera_stats.measured_wall_hz:.1f} wall FPS"
            )
        else:
            cam_info = "Res: -- | Seq: 0 | Measured FPS: 0.0"
        cv2.putText(canvas, cam_info, (12, fy), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (210, 220, 230), 1)

        if vio_estimate is not None:
            v_col = _mode_color(vio_estimate.mode)
            cv2.putText(
                canvas,
                f"VIO Mode: {vio_estimate.mode.value} | Recovery: {vio_estimate.recovery_status}",
                (12, fy + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.44,
                v_col,
                1,
            )
            cv2.putText(
                canvas,
                f"CamAvail: {'YES' if vio_estimate.camera_available else 'NO'} | "
                f"Feat: {vio_estimate.num_features} | Inl: {vio_estimate.num_inliers} | "
                f"Conf: {vio_estimate.tracking_confidence:.2f} | "
                f"{vio_estimate.processing_ms:.1f}ms ({vio_estimate.effective_fps:.1f} FPS)",
                (12, fy + 44),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.41,
                (210, 220, 230),
                1,
            )
        elif vo_estimate is not None:
            status_col = (
                (90, 235, 130)
                if vo_estimate.status == VoStatus.TRACKING
                else (70, 200, 255)
                if vo_estimate.status in (VoStatus.INITIALIZING, VoStatus.DEGRADED)
                else (80, 90, 250)
            )
            vo_line = (
                f"VO: {vo_estimate.status.value} | Feat: {vo_estimate.num_features} | "
                f"Inliers: {vo_estimate.num_inliers} | Conf: {vo_estimate.confidence:.2f} | "
                f"{vo_estimate.processing_ms:.1f}ms ({vo_estimate.vo_fps:.1f} FPS)"
            )
            cv2.putText(canvas, vo_line, (12, fy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.43, status_col, 1)

        # Middle pane: Simulation, VIO/VO State, IMU, and Isolated Ground Truth
        rx = cam_w + 26
        y = 26

        def put_header(title: str, color=(100, 220, 255)) -> None:
            nonlocal y
            cv2.putText(canvas, title, (rx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, color, 1)
            y += 7
            cv2.line(canvas, (rx, y), (rx + panel_w - 22, y), (60, 68, 80), 1)
            y += 16

        def put_line(text: str, color=(225, 230, 235)) -> None:
            nonlocal y
            cv2.putText(canvas, text, (rx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.43, color, 1)
            y += 18

        put_header("SIMULATION STATUS")
        put_line(f"Sim Time: {sim_time_s:8.2f} s   | Step FPS: {sim_fps:5.1f}")
        put_line(f"State:    {sim_status:<10s} | Mode: {mode}")
        put_line(f"Motion:   {movement_status}")
        put_line(f"Autopilot:{autopilot_status}")
        y += 5

        if vio_estimate is not None:
            put_header("FUSED VIO (15-STATE ES-EKF)", color=_mode_color(vio_estimate.mode))
            vx_p, vy_p, vz_p = vio_estimate.pos_xyz_m
            sx_u, sy_u, sz_u = vio_estimate.pos_std_xyz_m
            sig_xy = math.hypot(sx_u, sy_u)
            put_line(
                f"Fused VIO: X={vx_p:+6.2f}  Y={vy_p:+6.2f}  Z={vz_p:+5.2f} | Yaw={math.degrees(vio_estimate.rpy_rad[2]):+6.1f}d"
            )
            put_line(
                f"VO-Only:   X={vio_estimate.vo_only_xy_m[0]:+6.2f}  Y={vio_estimate.vo_only_xy_m[1]:+6.2f} | "
                f"IMU-Only: X={vio_estimate.imu_only_xy_m[0]:+6.2f} Y={vio_estimate.imu_only_xy_m[1]:+6.2f}"
            )
            put_line(
                f"Vel (m/s): {vio_estimate.vel_xyz_mps[0]:+5.2f}, {vio_estimate.vel_xyz_mps[1]:+5.2f}, {vio_estimate.vel_xyz_mps[2]:+5.2f} | "
                f"Uncertainty sXY={sig_xy:.3f}m"
            )
            put_line(
                f"Lat={vio_estimate.processing_ms:4.1f}ms | FPS={vio_estimate.effective_fps:4.1f} | "
                f"Blackout: {'ACTIVE' if vio_estimate.blackout_active else 'OFF'}"
            )
            y += 5
        else:
            put_header("VISUAL ODOMETRY (CAMERA ONLY)", color=(110, 240, 175))
            if vo_estimate is not None:
                put_line(
                    f"Est Rel (m): X={vo_estimate.est_x_m:+6.2f}  Y={vo_estimate.est_y_m:+6.2f}  "
                    f"Yaw={math.degrees(vo_estimate.est_yaw_rad):+6.1f} deg"
                )
                put_line(
                    f"Step (m):   dx={vo_estimate.dx_body_m:+5.3f} dy={vo_estimate.dy_body_m:+5.3f} | "
                    f"Latency={vo_estimate.processing_ms:4.1f}ms"
                )
                put_line(
                    f"Features: {vo_estimate.num_features:3d} | Inliers: {vo_estimate.num_inliers:3d} | "
                    f"VO FPS: {vo_estimate.vo_fps:5.1f}"
                )
            else:
                put_line("Waiting for Visual Odometry...")
            y += 5

        put_header("IMU STREAM: /imu/data (ACTIVE)", color=(120, 215, 255))
        if imu_sample is not None:
            ax, ay, az = imu_sample.accel_xyz
            gx, gy, gz = imu_sample.gyro_xyz
            put_line(
                f"Seq: {imu_sample.seq} | Rate: {imu_stats.measured_sim_hz:5.1f} sim / "
                f"{imu_stats.measured_wall_hz:5.1f} wall Hz"
            )
            put_line(f"Accel (m/s^2): X={ax:+6.3f}  Y={ay:+6.3f}  Z={az:+6.3f}")
            put_line(f"Gyro  (rad/s): X={gx:+6.3f}  Y={gy:+6.3f}  Z={gz:+6.3f}")
        else:
            put_line("Waiting for /imu/data...")
        y += 6

        # Isolated Ground Truth Panel
        cv2.rectangle(canvas, (rx - 6, y - 14), (rx + panel_w - 18, total_h - 30), (36, 30, 32), -1)
        cv2.rectangle(canvas, (rx - 6, y - 14), (rx + panel_w - 18, total_h - 30), (110, 90, 150), 1)
        put_header("GROUND TRUTH (EVALUATION ONLY)", color=(215, 165, 255))
        if ground_truth is not None:
            gx_p, gy_p, gz_p = ground_truth.position_xyz
            roll, pitch, yaw = (math.degrees(v) for v in ground_truth.rpy_rad)
            vx, vy, vz = ground_truth.velocity_xyz
            speed = math.sqrt(vx * vx + vy * vy + vz * vz)
            put_line(f"Pos (m):   X={gx_p:+6.2f}  Y={gy_p:+6.2f}  Z={gz_p:+5.2f}", (235, 215, 255))
            put_line(f"RPY (deg): R={roll:+5.1f}  P={pitch:+5.1f}  Y={yaw:+6.1f}", (235, 215, 255))
            put_line(f"Vel (m/s): {vx:+5.2f}, {vy:+5.2f}, {vz:+5.2f} (|v|={speed:.2f})", (235, 215, 255))
        else:
            put_line("Ground Truth unavailable", (200, 180, 220))

        # Right pane: 2D Trajectory Comparison Plot
        tx = cam_w + panel_w + 8
        tw = traj_w - 20
        th = tw
        ty = 36
        traj_title = "TRAJECTORIES: VIO / VO / IMU / GT" if vio_estimate is not None else "VO ESTIMATED 2D PATH"
        cv2.putText(canvas, traj_title, (tx, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 240, 175), 1)
        cv2.rectangle(canvas, (tx, ty), (tx + tw, ty + th), (18, 20, 24), -1)
        cv2.rectangle(canvas, (tx, ty), (tx + tw, ty + th), (70, 82, 95), 1)

        self._draw_paths(
            canvas,
            tx,
            ty,
            tw,
            th,
            vo_pts=vo_trajectory_xy,
            vio_pts=vio_trajectory_xy,
            imu_pts=imu_only_trajectory_xy,
            gt_pts=gt_trajectory_xy,
            heading_yaw=(vio_estimate.rpy_rad[2] if vio_estimate is not None else (vo_estimate.est_yaw_rad if vo_estimate is not None else 0.0)),
        )

        cv2.putText(
            canvas,
            "Controls: WASD Move | QE Yaw | Shift Boost | Up/Dn Alt | M Mode | B Blackout | R Reset | P Pause | K Snap",
            (12, total_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (150, 160, 175),
            1,
        )

        cv2.imshow(self._cfg.window_name, canvas)
        cv2.waitKey(1)
        self._window_open = True

    @staticmethod
    def _draw_paths(
        canvas: np.ndarray,
        x0: int,
        y0: int,
        w: int,
        h: int,
        vo_pts: Optional[List[Tuple[float, float]]],
        vio_pts: Optional[List[Tuple[float, float]]],
        imu_pts: Optional[List[Tuple[float, float]]],
        gt_pts: Optional[List[Tuple[float, float]]],
        heading_yaw: float,
    ) -> None:
        all_pts: List[Tuple[float, float]] = []
        for series in (gt_pts, vio_pts, vo_pts, imu_pts):
            if series:
                all_pts.extend(series[-400:])
        if not all_pts:
            all_pts = [(0.0, 0.0)]

        xs = [p[0] for p in all_pts]
        ys = [p[1] for p in all_pts]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        span = max(max_x - min_x, max_y - min_y, 8.0) * 1.25
        cx_m = 0.5 * (min_x + max_x)
        cy_m = 0.5 * (min_y + max_y)

        def to_px(wx: float, wy: float) -> Tuple[int, int]:
            px = int(round(x0 + 0.5 * w + ((wx - cx_m) / span) * (w - 24)))
            py = int(round(y0 + 0.5 * h - ((wy - cy_m) / span) * (h - 24)))
            return (px, py)

        cv2.line(canvas, (x0 + w // 2, y0 + 4), (x0 + w // 2, y0 + h - 4), (35, 40, 48), 1)
        cv2.line(canvas, (x0 + 4, y0 + h // 2), (x0 + w - 4, y0 + h // 2), (35, 40, 48), 1)

        def draw_poly(pts: Optional[List[Tuple[float, float]]], color: Tuple[int, int, int], thickness: int) -> Optional[Tuple[int, int]]:
            if not pts:
                return None
            sub = pts[:: max(1, len(pts) // 300)]
            if pts[-1] != sub[-1]:
                sub.append(pts[-1])
            pxs = [to_px(px, py) for px, py in sub]
            for idx in range(1, len(pxs)):
                cv2.line(canvas, pxs[idx - 1], pxs[idx], color, thickness)
            return pxs[-1]

        draw_poly(gt_pts, (220, 140, 255), 1)       # Isolated GT reference (lavender)
        draw_poly(imu_pts, (60, 165, 255), 1)       # IMU-Only (orange)
        vo_end = draw_poly(vo_pts, (235, 200, 70), 1)   # VO-Only (cyan)
        vio_end = draw_poly(vio_pts, (85, 240, 130), 2) # Fused VIO (bright green)

        end_pt = vio_end or vo_end
        if end_pt is not None:
            cv2.circle(canvas, end_pt, 4, (0, 240, 255), -1)
            hx = int(round(end_pt[0] + 13.0 * math.cos(heading_yaw)))
            hy = int(round(end_pt[1] - 13.0 * math.sin(heading_yaw)))
            cv2.arrowedLine(canvas, end_pt, (hx, hy), (0, 240, 255), 2, tipLength=0.35)

        ly = y0 + h + 18
        cv2.putText(canvas, f"Span: {span:.1f}m", (x0 + 6, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (175, 190, 200), 1)
        if vio_pts is not None:
            cv2.putText(canvas, "Green: VIO | Cyan: VO", (x0 + 6, ly + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (150, 230, 175), 1)
            cv2.putText(canvas, "Orange: IMU | Violet: GT(eval)", (x0 + 6, ly + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (195, 185, 230), 1)

    def close(self) -> None:
        if self._window_open:
            cv2.destroyWindow(self._cfg.window_name)
            self._window_open = False


def _mode_color(mode: VioMode) -> Tuple[int, int, int]:
    if mode == VioMode.VISUAL_IMU_ACTIVE:
        return (90, 235, 130)
    if mode in (VioMode.CAMERA_BLACKOUT, VioMode.IMU_ONLY_PROPAGATION):
        return (70, 95, 255)
    if mode == VioMode.VISUAL_RECOVERY:
        return (60, 210, 255)
    return (80, 255, 210)
