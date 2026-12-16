"""Pure, non-mutating serializers for live Webots telemetry and JPEG camera frames."""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from trishul.config import TrishulConfig
from trishul.ground_truth.recorder import GroundTruthSnapshot
from trishul.live_bridge.types import CAMERA_BINARY_HEADER_FMT, CAMERA_BINARY_MAGIC, LIVE_SCHEMA_VERSION
from trishul.sensors.types import CameraFrame, ImuSample
from trishul.telemetry.rate_monitor import StreamStats
from trishul.visual_inertial.types import BlackoutEvent, SyncStats, VioEstimate
from trishul.visual_odometry.types import VoEstimate

_BUILDING_RE = re.compile(
    r'Solid\s*\{\s*'
    r'translation\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*'
    r'rotation\s+0\s+0\s+1\s+([-0-9.]+)\s*'
    r'name\s+"(building_\d+)"[\s\S]*?'
    r'geometry\s+Box\s*\{\s*size\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*\}'
)
_LANDMARK_RE = re.compile(
    r'Solid\s*\{\s*'
    r'translation\s+([-0-9.]+)\s+([-0-9.]+)\s+([-0-9.]+)\s*'
    r'name\s+"(comms_tower_e|depot_marker_nw|supply_hub_sw|outpost_ne)"[\s\S]*?'
    r'geometry\s+Cylinder\s*\{\s*height\s+([-0-9.]+)\s+radius\s+([-0-9.]+)\s*\}'
)


def _finite(val: Any, decimals: int = 4) -> Optional[float]:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, decimals)


def _finite_vec(seq: Optional[Sequence[Any]], decimals: int = 4) -> Optional[List[Optional[float]]]:
    if seq is None:
        return None
    return [_finite(v, decimals) for v in seq]


def extract_world_geometry(
    world_path: str | Path,
    size_x_m: float = 100.0,
    size_y_m: float = 100.0,
) -> Dict[str, Any]:
    """Read-only parser returning battlefield buildings, landmarks, and beacons from `.wbt`."""
    path = Path(world_path)
    buildings: List[Dict[str, Any]] = []
    landmarks: List[Dict[str, Any]] = []

    if path.is_file():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for m in _BUILDING_RE.finditer(text):
            bx, by, bz_mid, yaw, name, bw, bd, bh = m.groups()
            buildings.append(
                {
                    "name": name,
                    "x": round(float(bx), 3),
                    "y": round(float(by), 3),
                    "z_base": round(float(bz_mid) - 0.5 * float(bh), 3),
                    "w": round(float(bw), 3),
                    "d": round(float(bd), 3),
                    "h": round(float(bh), 3),
                    "yaw": round(float(yaw), 4),
                }
            )
        for m in _LANDMARK_RE.finditer(text):
            lx, ly, lz_mid, name, lh, lr = m.groups()
            landmarks.append(
                {
                    "name": name,
                    "x": round(float(lx), 3),
                    "y": round(float(ly), 3),
                    "z_base": round(float(lz_mid) - 0.5 * float(lh), 3),
                    "r": round(float(lr), 3),
                    "h": round(float(lh), 3),
                }
            )

    return {
        "size_x_m": float(size_x_m),
        "size_y_m": float(size_y_m),
        "buildings": buildings,
        "landmarks": landmarks,
        "home_beacons": [
            {"x": 4.2, "y": 4.2, "r": 0.22, "h": 0.3},
            {"x": -4.2, "y": -4.2, "r": 0.22, "h": 0.3},
        ],
    }


def encode_camera_jpeg(
    camera_frame: Optional[CameraFrame],
    quality: int = 70,
    blackout_active: bool = False,
) -> Optional[bytes]:
    """Encode a Webots `CameraFrame` into binary header + JPEG payload without mutating input.

    Returns `None` when `blackout_active` is True or no valid frame exists.
    """
    if blackout_active or camera_frame is None or camera_frame.data is None:
        return None
    if not isinstance(camera_frame.data, np.ndarray) or camera_frame.data.size == 0:
        return None

    q = max(10, min(100, int(quality)))
    ok, encoded = cv2.imencode(".jpg", camera_frame.data, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        return None

    header = struct.pack(
        CAMERA_BINARY_HEADER_FMT,
        CAMERA_BINARY_MAGIC,
        int(camera_frame.seq) & 0xFFFFFFFF,
        int(camera_frame.width) & 0xFFFF,
        int(camera_frame.height) & 0xFFFF,
        float(camera_frame.timestamp_sim),
    )
    return header + encoded.tobytes()


def serialize_hello(cfg: TrishulConfig, world_info: Dict[str, Any]) -> Dict[str, Any]:
    """Build initial handshake metadata packet for connecting dashboards."""
    return {
        "type": "hello",
        "schema_version": LIVE_SCHEMA_VERSION,
        "source": "LIVE_WEBOTS_BRIDGE",
        "world": world_info,
        "config": {
            "trajectory_type": cfg.autopilot.trajectory_type,
            "spawn_position": list(cfg.drone.spawn_position),
            "spawn_yaw_deg": round(math.degrees(cfg.drone.spawn_yaw_rad), 2),
            "vo_enabled": bool(cfg.visual_odometry.enabled),
            "vio_enabled": bool(cfg.vio.enabled),
            "blackout_enabled": bool(cfg.blackout.enabled),
            "blackout_scheduled": bool(cfg.blackout.scheduled),
            "blackout_start_s": float(cfg.blackout.start_time_s),
            "blackout_duration_s": float(cfg.blackout.duration_s),
            "camera_width": int(cfg.camera.width),
            "camera_height": int(cfg.camera.height),
            "camera_nominal_hz": round(1000.0 / max(cfg.camera.sampling_period_ms, 1), 2),
            "imu_nominal_hz": round(1000.0 / max(cfg.imu.sampling_period_ms, 1), 2),
            "include_ground_truth": bool(cfg.live_bridge.include_ground_truth),
        },
    }


def _stats_dict(stats: Optional[StreamStats]) -> Optional[Dict[str, Any]]:
    if stats is None:
        return None
    return {
        "sample_count": int(stats.sample_count),
        "last_seq": int(stats.last_seq),
        "last_timestamp_sim": _finite(stats.last_timestamp_sim, 4),
        "measured_sim_hz": _finite(stats.measured_sim_hz, 2),
        "measured_wall_hz": _finite(stats.measured_wall_hz, 2),
        "dropped_seq_count": int(stats.dropped_seq_count),
        "delayed_sample_count": int(stats.delayed_sample_count),
    }


def _serialize_blackout_events(events: Optional[Sequence[BlackoutEvent]]) -> List[Dict[str, Any]]:
    if not events:
        return []
    out: List[Dict[str, Any]] = []
    for ev in events:
        out.append(
            {
                "event_id": int(ev.event_id),
                "trigger_source": str(ev.trigger_source),
                "start_time_sim": _finite(ev.start_time_sim, 4),
                "expected_end_time_sim": _finite(ev.expected_end_time_sim, 4),
                "actual_end_time_sim": _finite(ev.actual_end_time_sim, 4),
                "suppressed_frames": int(ev.suppressed_frames),
                "recovery_time_s": _finite(ev.recovery_time_s, 4),
                "recovery_frames": int(ev.recovery_frames) if ev.recovery_frames is not None else None,
                "pre_recovery_sigma_xy_m": _finite(ev.pre_recovery_sigma_xy_m, 4),
                "post_recovery_sigma_xy_m": _finite(ev.post_recovery_sigma_xy_m, 4),
                "correction_norm_m": _finite(ev.correction_norm_m, 4),
            }
        )
    return out


def _serialize_overlay(
    vio_estimate: Optional[VioEstimate],
    vo_estimate: Optional[VoEstimate],
    camera_frame: Optional[CameraFrame],
    blackout_active: bool,
) -> Optional[Dict[str, Any]]:
    if blackout_active or camera_frame is None:
        return None
    src = vio_estimate if (vio_estimate is not None and vio_estimate.curr_pts is not None) else vo_estimate
    if src is None or src.curr_pts is None:
        return None
    curr = src.curr_pts
    mask = src.inlier_mask
    # Limit serialized feature points to keep packets small
    limit = min(len(curr), 180)
    pts: List[int] = []
    for i in range(limit):
        px = int(round(float(curr[i, 0])))
        py = int(round(float(curr[i, 1])))
        inl = 1 if (mask is None or i >= len(mask) or bool(mask[i])) else 0
        pts.extend((px, py, inl))
    return {
        "width": int(camera_frame.width),
        "height": int(camera_frame.height),
        "pts": pts,  # Flat [x, y, inlier_flag, ...]
    }


def serialize_telemetry_step(
    *,
    packet_seq: int,
    sim_time_s: float,
    mode_label: str,
    sim_state: str,
    movement_status: str,
    autopilot_status: str,
    sim_fps: float,
    spawn_xyz: Tuple[float, float, float],
    camera_frame: Optional[CameraFrame],
    camera_stats: Optional[StreamStats],
    imu_sample: Optional[ImuSample],
    imu_stats: Optional[StreamStats],
    vo_estimate: Optional[VoEstimate],
    vio_estimate: Optional[VioEstimate],
    sync_stats: Optional[SyncStats],
    blackout_events: Optional[Sequence[BlackoutEvent]],
    ground_truth: Optional[GroundTruthSnapshot],
    include_ground_truth: bool = True,
) -> Dict[str, Any]:
    """Serialize a live controller step into validated telemetry JSON.

    Privileged ground truth is isolated strictly inside `evaluation_gt`.
    """
    blackout_active = bool(vio_estimate.blackout_active) if vio_estimate is not None else False

    imu_dict: Optional[Dict[str, Any]] = None
    if imu_sample is not None:
        imu_dict = {
            "seq": int(imu_sample.seq),
            "t": _finite(imu_sample.timestamp_sim, 4),
            "ax": _finite(imu_sample.accel_xyz[0], 4),
            "ay": _finite(imu_sample.accel_xyz[1], 4),
            "az": _finite(imu_sample.accel_xyz[2], 4),
            "gx": _finite(imu_sample.gyro_xyz[0], 5),
            "gy": _finite(imu_sample.gyro_xyz[1], 5),
            "gz": _finite(imu_sample.gyro_xyz[2], 5),
            "status": str(imu_sample.status.value if hasattr(imu_sample.status, "value") else imu_sample.status),
        }

    vo_dict: Optional[Dict[str, Any]] = None
    vo_world_xy: Optional[List[Optional[float]]] = None
    if vo_estimate is not None:
        vx = float(spawn_xyz[0]) + float(vo_estimate.est_x_m)
        vy = float(spawn_xyz[1]) + float(vo_estimate.est_y_m)
        vo_world_xy = [_finite(vx, 3), _finite(vy, 3)]
        vo_dict = {
            "seq": int(vo_estimate.seq),
            "t": _finite(vo_estimate.timestamp_sim, 4),
            "xy": vo_world_xy,
            "yaw_deg": _finite(math.degrees(vo_estimate.est_yaw_rad), 2),
            "feat": int(vo_estimate.num_features),
            "inl": int(vo_estimate.num_inliers),
            "conf": _finite(vo_estimate.confidence, 4),
            "status": str(vo_estimate.status.value if hasattr(vo_estimate.status, "value") else vo_estimate.status),
            "ms": _finite(vo_estimate.processing_ms, 3),
            "fps": _finite(vo_estimate.vo_fps, 2),
        }

    vio_dict: Optional[Dict[str, Any]] = None
    vio_world_xyz: Optional[List[Optional[float]]] = None
    imu_only_world_xy: Optional[List[Optional[float]]] = None
    if vio_estimate is not None:
        px = float(spawn_xyz[0]) + float(vio_estimate.pos_xyz_m[0])
        py = float(spawn_xyz[1]) + float(vio_estimate.pos_xyz_m[1])
        pz = float(spawn_xyz[2]) + float(vio_estimate.pos_xyz_m[2])
        vio_world_xyz = [_finite(px, 3), _finite(py, 3), _finite(pz, 3)]
        ix = float(spawn_xyz[0]) + float(vio_estimate.imu_only_xy_m[0])
        iy = float(spawn_xyz[1]) + float(vio_estimate.imu_only_xy_m[1])
        imu_only_world_xy = [_finite(ix, 3), _finite(iy, 3)]
        vo_xy_in_vio = [
            _finite(float(spawn_xyz[0]) + float(vio_estimate.vo_only_xy_m[0]), 3),
            _finite(float(spawn_xyz[1]) + float(vio_estimate.vo_only_xy_m[1]), 3),
        ]
        sig_xy = math.hypot(float(vio_estimate.pos_std_xyz_m[0]), float(vio_estimate.pos_std_xyz_m[1]))
        vio_dict = {
            "t": _finite(vio_estimate.timestamp_sim, 4),
            "cam_seq": int(vio_estimate.cam_seq),
            "imu_seq": int(vio_estimate.imu_seq),
            "mode": str(vio_estimate.mode.value if hasattr(vio_estimate.mode, "value") else vio_estimate.mode),
            "cam_avail": bool(vio_estimate.camera_available),
            "vis_upd": bool(vio_estimate.visual_motion_available),
            "pos_xyz": vio_world_xyz,
            "rel_z": _finite(vio_estimate.pos_xyz_m[2], 3),
            "vel_xyz": _finite_vec(vio_estimate.vel_xyz_mps, 3),
            "rpy_deg": [
                _finite(math.degrees(vio_estimate.rpy_rad[0]), 2),
                _finite(math.degrees(vio_estimate.rpy_rad[1]), 2),
                _finite(math.degrees(vio_estimate.rpy_rad[2]), 2),
            ],
            "std": [
                _finite(vio_estimate.pos_std_xyz_m[0], 3),
                _finite(vio_estimate.pos_std_xyz_m[1], 3),
                _finite(vio_estimate.pos_std_xyz_m[2], 3),
                _finite(math.degrees(vio_estimate.yaw_std_rad), 2),
            ],
            "sig_xy": _finite(sig_xy, 3),
            "vo_only_xy": vo_xy_in_vio,
            "imu_only_xy": imu_only_world_xy,
            "feat": int(vio_estimate.num_features),
            "inl": int(vio_estimate.num_inliers),
            "conf": _finite(vio_estimate.tracking_confidence, 4),
            "tstat": str(vio_estimate.tracking_status),
            "rec": str(vio_estimate.recovery_status),
            "ms": _finite(vio_estimate.processing_ms, 3),
            "fps": _finite(vio_estimate.effective_fps, 2),
        }

    sync_dict: Optional[Dict[str, Any]] = None
    if sync_stats is not None:
        sync_dict = {
            "camera_frames_seen": int(sync_stats.camera_frames_seen),
            "imu_samples_consumed": int(sync_stats.imu_samples_consumed),
            "dropped_camera_frames": int(sync_stats.dropped_camera_frames),
            "missing_imu_gaps": int(sync_stats.missing_imu_gaps),
            "out_of_order_imu": int(sync_stats.out_of_order_imu),
            "duplicate_imu_rejected": int(sync_stats.duplicate_imu_rejected),
            "max_imu_dt_s": _finite(sync_stats.max_imu_dt_s, 4),
            "sync_errors": int(sync_stats.sync_errors),
        }

    eval_gt: Optional[Dict[str, Any]] = None
    if include_ground_truth and ground_truth is not None:
        gx, gy, gz = ground_truth.position_xyz
        err_vio = (
            _finite(math.hypot(float(vio_world_xyz[0]) - gx, float(vio_world_xyz[1]) - gy), 3)
            if (vio_world_xyz and vio_world_xyz[0] is not None and vio_world_xyz[1] is not None)
            else None
        )
        err_vo = (
            _finite(math.hypot(float(vo_world_xy[0]) - gx, float(vo_world_xy[1]) - gy), 3)
            if (vo_world_xy and vo_world_xy[0] is not None and vo_world_xy[1] is not None)
            else None
        )
        err_imu = (
            _finite(math.hypot(float(imu_only_world_xy[0]) - gx, float(imu_only_world_xy[1]) - gy), 3)
            if (imu_only_world_xy and imu_only_world_xy[0] is not None and imu_only_world_xy[1] is not None)
            else None
        )
        eval_gt = {
            "t": _finite(ground_truth.timestamp_sim, 4),
            "pos_xyz": [_finite(gx, 3), _finite(gy, 3), _finite(gz, 3)],
            "rpy_deg": [
                _finite(math.degrees(ground_truth.rpy_rad[0]), 2),
                _finite(math.degrees(ground_truth.rpy_rad[1]), 2),
                _finite(math.degrees(ground_truth.rpy_rad[2]), 2),
            ],
            "vel_xyz": _finite_vec(ground_truth.velocity_xyz, 3),
            "err_vio_xy": err_vio,
            "err_vo_xy": err_vo,
            "err_imu_xy": err_imu,
        }

    return {
        "type": "telemetry",
        "schema_version": LIVE_SCHEMA_VERSION,
        "packet_seq": int(packet_seq),
        "t": _finite(sim_time_s, 4),
        "sim": {
            "mode": str(mode_label),
            "state": str(sim_state),
            "movement": str(movement_status),
            "autopilot": str(autopilot_status),
            "sim_fps": _finite(sim_fps, 2),
        },
        "camera": {
            "seq": int(camera_frame.seq) if camera_frame is not None else 0,
            "t": _finite(camera_frame.timestamp_sim, 4) if camera_frame is not None else None,
            "width": int(camera_frame.width) if camera_frame is not None else 320,
            "height": int(camera_frame.height) if camera_frame is not None else 240,
            "suppressed": blackout_active,
            "stats": _stats_dict(camera_stats),
        },
        "imu": imu_dict,
        "imu_stats": _stats_dict(imu_stats),
        "vo": vo_dict,
        "vio": vio_dict,
        "blackout": {
            "active": blackout_active,
            "elapsed_s": _finite(vio_estimate.blackout_elapsed_s, 3) if vio_estimate is not None else 0.0,
            "remaining_s": _finite(vio_estimate.blackout_remaining_s, 3) if vio_estimate is not None else 0.0,
            "events": _serialize_blackout_events(blackout_events),
        },
        "sync": sync_dict,
        "overlay": _serialize_overlay(vio_estimate, vo_estimate, camera_frame, blackout_active),
        "evaluation_gt": eval_gt,
    }
