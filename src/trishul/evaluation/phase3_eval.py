"""Independent Phase 3 evaluation comparing GT vs VO-Only, IMU-Only, and Fused VIO.

Resamples all trajectories onto a common uniform simulation-time grid (`resample_dt_s`)
before computing overall and segment RMSEs so normal flight (33.33 Hz) and blackout
periods (100 Hz) receive equal time weighting.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from trishul.evaluation.trajectory_eval import _umeyama_sim2


@dataclass(frozen=True)
class Phase3EvaluationReport:
    num_samples: int
    uniform_samples: int
    resample_dt_s: float
    duration_s: float
    # Start-aligned uniform-time raw metric errors (m)
    vio_rmse_xy_m: float
    vio_max_error_m: float
    vio_final_drift_m: float
    vo_rmse_xy_m: float
    vo_max_error_m: float
    vo_final_drift_m: float
    imu_rmse_xy_m: float
    imu_max_error_m: float
    imu_final_drift_m: float
    # Scale/rotation-aligned Sim(2) comparison (explicitly separated)
    vio_sim2_rmse_m: float
    vio_sim2_scale: float
    # Disjoint time-segment breakdown (uniform time weighting)
    blackout_count: int
    blackout_duration_s: float
    vio_normal_flight_rmse_m: float
    vio_normal_flight_max_m: float
    vio_blackout_rmse_m: float
    vio_blackout_max_m: float
    imu_blackout_max_m: float
    vio_post_recovery_rmse_m: float
    vio_post_recovery_max_m: float
    recovery_time_s: Optional[float]
    recovery_frames: Optional[int]
    pre_recovery_sigma_xy_m: Optional[float]
    post_recovery_sigma_xy_m: Optional[float]
    # Timing & sync metrics
    effective_fps: float
    mean_processing_ms: float
    dropped_camera_frames: int
    missing_imu_gaps: int
    sync_errors: int


def _load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _align_start(rel_xy: np.ndarray, gt_x0: float, gt_y0: float, gt_yaw0: float) -> np.ndarray:
    cos0, sin0 = math.cos(gt_yaw0), math.sin(gt_yaw0)
    wx = gt_x0 + (rel_xy[:, 0] * cos0 - rel_xy[:, 1] * sin0)
    wy = gt_y0 + (rel_xy[:, 0] * sin0 + rel_xy[:, 1] * cos0)
    return np.column_stack([wx, wy])


def _interp_xy(t_target: np.ndarray, t_src: np.ndarray, xy_src: np.ndarray) -> np.ndarray:
    return np.column_stack(
        [
            np.interp(t_target, t_src, xy_src[:, 0]),
            np.interp(t_target, t_src, xy_src[:, 1]),
        ]
    )


def evaluate_phase3_run(
    ground_truth_csv: str | Path,
    vio_csv: str | Path,
    blackout_json: str | Path | None = None,
    output_json: str | Path | None = None,
    resample_dt_s: float = 0.01,
) -> Tuple[Phase3EvaluationReport, Dict[str, np.ndarray], List[Dict]]:
    gt_rows = _load_csv(Path(ground_truth_csv))
    vio_rows = _load_csv(Path(vio_csv))
    if len(gt_rows) < 2 or len(vio_rows) < 2:
        raise ValueError("Need at least 2 Ground Truth rows and 2 VIO rows for Phase 3 evaluation")
    if resample_dt_s <= 0.0:
        raise ValueError("resample_dt_s must be > 0")

    gt_t = np.array([float(r["timestamp_sim"]) for r in gt_rows], dtype=np.float64)
    gt_x = np.array([float(r["x"]) for r in gt_rows], dtype=np.float64)
    gt_y = np.array([float(r["y"]) for r in gt_rows], dtype=np.float64)
    gt_yaw_unwrapped = np.unwrap(np.array([float(r["yaw"]) for r in gt_rows], dtype=np.float64))

    t_raw = np.array([float(r["timestamp_sim"]) for r in vio_rows], dtype=np.float64)
    vio_rel_raw = np.column_stack(
        [
            np.array([float(r["vio_x"]) for r in vio_rows], dtype=np.float64),
            np.array([float(r["vio_y"]) for r in vio_rows], dtype=np.float64),
        ]
    )
    vo_rel_raw = np.column_stack(
        [
            np.array([float(r["vo_only_x"]) for r in vio_rows], dtype=np.float64),
            np.array([float(r["vo_only_y"]) for r in vio_rows], dtype=np.float64),
        ]
    )
    imu_rel_raw = np.column_stack(
        [
            np.array([float(r["imu_only_x"]) for r in vio_rows], dtype=np.float64),
            np.array([float(r["imu_only_y"]) for r in vio_rows], dtype=np.float64),
        ]
    )
    blackout_raw = np.array([int(r["blackout_active"]) == 1 for r in vio_rows], dtype=bool)
    std_xy_raw = np.hypot(
        np.array([float(r["std_x"]) for r in vio_rows], dtype=np.float64),
        np.array([float(r["std_y"]) for r in vio_rows], dtype=np.float64),
    )
    proc_ms = np.array([float(r["processing_ms"]) for r in vio_rows], dtype=np.float64)
    fps_arr = np.array([float(r["effective_fps"]) for r in vio_rows], dtype=np.float64)
    feat_raw = np.array([float(r["num_features"]) for r in vio_rows], dtype=np.float64)
    inl_raw = np.array([float(r["num_inliers"]) for r in vio_rows], dtype=np.float64)

    # Common uniform timestamp grid so normal (33.33 Hz) & blackout (100 Hz) get equal time weight
    t_start = float(t_raw[0])
    t_end = float(t_raw[-1])
    n_steps = max(int(math.floor((t_end - t_start) / resample_dt_s)) + 1, 2)
    t_u = np.linspace(t_start, t_start + (n_steps - 1) * resample_dt_s, n_steps, dtype=np.float64)
    t_u = t_u[t_u <= t_end + 1e-9]

    gt_xy_u = np.column_stack([np.interp(t_u, gt_t, gt_x), np.interp(t_u, gt_t, gt_y)])
    gt_yaw0 = float(np.interp(t_u[0], gt_t, gt_yaw_unwrapped))

    vio_xy_u = _align_start(_interp_xy(t_u, t_raw, vio_rel_raw), float(gt_xy_u[0, 0]), float(gt_xy_u[0, 1]), gt_yaw0)
    vo_xy_u = _align_start(_interp_xy(t_u, t_raw, vo_rel_raw), float(gt_xy_u[0, 0]), float(gt_xy_u[0, 1]), gt_yaw0)
    imu_xy_u = _align_start(_interp_xy(t_u, t_raw, imu_rel_raw), float(gt_xy_u[0, 0]), float(gt_xy_u[0, 1]), gt_yaw0)

    vio_err_u = np.linalg.norm(vio_xy_u - gt_xy_u, axis=1)
    vo_err_u = np.linalg.norm(vo_xy_u - gt_xy_u, axis=1)
    imu_err_u = np.linalg.norm(imu_xy_u - gt_xy_u, axis=1)

    scale_sim2, rot_s, trans_s = _umeyama_sim2(vio_xy_u, gt_xy_u)
    vio_sim2_u = (scale_sim2 * (rot_s @ vio_xy_u.T)).T + trans_s
    vio_sim2_err_u = np.linalg.norm(vio_sim2_u - gt_xy_u, axis=1)

    # Blackout & recovery window analysis on uniform time grid
    events: List[Dict] = []
    sync_stats: Dict = {}
    if blackout_json is not None and Path(blackout_json).exists():
        b_data = json.loads(Path(blackout_json).read_text(encoding="utf-8"))
        events = b_data.get("events", [])
        sync_stats = b_data.get("sync_stats", {})

    blackout_u = np.zeros(len(t_u), dtype=bool)
    b_dur = 0.0
    if events:
        for ev in events:
            t0_ev = ev.get("start_time_sim")
            t1_ev = ev.get("actual_end_time_sim") or ev.get("expected_end_time_sim")
            if t0_ev is not None and t1_ev is not None:
                blackout_u |= (t_u >= float(t0_ev) - 1e-9) & (t_u < float(t1_ev) - 1e-9)
                b_dur += max(float(t1_ev) - float(t0_ev), 0.0)
    elif np.any(blackout_raw):
        # Fallback if blackout_events.json was not supplied: nearest sample lookup on t_u
        nearest_idx = np.clip(np.searchsorted(t_raw, t_u, side="right") - 1, 0, len(t_raw) - 1)
        blackout_u = blackout_raw[nearest_idx]
        b_idx_raw = np.where(blackout_raw)[0]
        b_dur = float(t_raw[b_idx_raw[-1]] - t_raw[b_idx_raw[0]])

    if np.any(blackout_u):
        b_indices = np.where(blackout_u)[0]
        first_b = int(b_indices[0])
        last_b = int(b_indices[-1])
        normal_mask = np.arange(len(t_u)) < first_b
        post_mask = np.arange(len(t_u)) > last_b

        vio_norm_rmse = float(np.sqrt(np.mean(vio_err_u[normal_mask] ** 2))) if np.any(normal_mask) else 0.0
        vio_norm_max = float(np.max(vio_err_u[normal_mask])) if np.any(normal_mask) else 0.0
        vio_b_rmse = float(np.sqrt(np.mean(vio_err_u[blackout_u] ** 2)))
        vio_b_max = float(np.max(vio_err_u[blackout_u]))
        imu_b_max = float(np.max(imu_err_u[blackout_u]))
        vio_post_rmse = float(np.sqrt(np.mean(vio_err_u[post_mask] ** 2))) if np.any(post_mask) else vio_b_rmse
        vio_post_max = float(np.max(vio_err_u[post_mask])) if np.any(post_mask) else vio_b_max
    else:
        vio_norm_rmse = float(np.sqrt(np.mean(vio_err_u ** 2)))
        vio_norm_max = float(np.max(vio_err_u))
        vio_b_rmse = 0.0
        vio_b_max = 0.0
        imu_b_max = 0.0
        vio_post_rmse = vio_norm_rmse
        vio_post_max = vio_norm_max

    first_ev = events[0] if events else {}
    valid_fps = fps_arr[fps_arr > 0.0]
    report = Phase3EvaluationReport(
        num_samples=len(t_raw),
        uniform_samples=len(t_u),
        resample_dt_s=float(resample_dt_s),
        duration_s=float(t_u[-1] - t_u[0]),
        vio_rmse_xy_m=float(np.sqrt(np.mean(vio_err_u ** 2))),
        vio_max_error_m=float(np.max(vio_err_u)),
        vio_final_drift_m=float(vio_err_u[-1]),
        vo_rmse_xy_m=float(np.sqrt(np.mean(vo_err_u ** 2))),
        vo_max_error_m=float(np.max(vo_err_u)),
        vo_final_drift_m=float(vo_err_u[-1]),
        imu_rmse_xy_m=float(np.sqrt(np.mean(imu_err_u ** 2))),
        imu_max_error_m=float(np.max(imu_err_u)),
        imu_final_drift_m=float(imu_err_u[-1]),
        vio_sim2_rmse_m=float(np.sqrt(np.mean(vio_sim2_err_u ** 2))),
        vio_sim2_scale=scale_sim2,
        blackout_count=len(events) if events else (1 if np.any(blackout_u) else 0),
        blackout_duration_s=b_dur,
        vio_normal_flight_rmse_m=vio_norm_rmse,
        vio_normal_flight_max_m=vio_norm_max,
        vio_blackout_rmse_m=vio_b_rmse,
        vio_blackout_max_m=vio_b_max,
        imu_blackout_max_m=imu_b_max,
        vio_post_recovery_rmse_m=vio_post_rmse,
        vio_post_recovery_max_m=vio_post_max,
        recovery_time_s=first_ev.get("recovery_time_s"),
        recovery_frames=first_ev.get("recovery_frames"),
        pre_recovery_sigma_xy_m=first_ev.get("pre_recovery_sigma_xy_m"),
        post_recovery_sigma_xy_m=first_ev.get("post_recovery_sigma_xy_m"),
        effective_fps=float(np.mean(valid_fps)) if len(valid_fps) > 0 else 0.0,
        mean_processing_ms=float(np.mean(proc_ms)),
        dropped_camera_frames=int(sync_stats.get("dropped_camera_frames", 0)),
        missing_imu_gaps=int(sync_stats.get("missing_imu_gaps", 0)),
        sync_errors=int(sync_stats.get("sync_errors", 0)),
    )

    if output_json is not None:
        out_j = Path(output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    series = {
        "t": t_u,
        "gt_x": gt_xy_u[:, 0],
        "gt_y": gt_xy_u[:, 1],
        "vio_x": vio_xy_u[:, 0],
        "vio_y": vio_xy_u[:, 1],
        "vo_x": vo_xy_u[:, 0],
        "vo_y": vo_xy_u[:, 1],
        "imu_x": imu_xy_u[:, 0],
        "imu_y": imu_xy_u[:, 1],
        "vio_err": vio_err_u,
        "vo_err": vo_err_u,
        "imu_err": imu_err_u,
        "blackout": blackout_u,
        "t_raw": t_raw,
        "std_xy_raw": std_xy_raw,
        "features_raw": feat_raw,
        "inliers_raw": inl_raw,
    }
    return report, series, events


def plot_phase3_comparison(
    ground_truth_csv: str | Path,
    vio_csv: str | Path,
    blackout_json: str | Path | None = None,
    output_png: str | Path | None = None,
    output_json: str | Path | None = None,
    resample_dt_s: float = 0.01,
) -> Tuple[Phase3EvaluationReport, Path]:
    report, s, events = evaluate_phase3_run(
        ground_truth_csv=ground_truth_csv,
        vio_csv=vio_csv,
        blackout_json=blackout_json,
        output_json=output_json,
        resample_dt_s=resample_dt_s,
    )

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    fig.suptitle(
        f"Project Trishul Phase 3 — Uniform-Time VIO vs VO-Only vs IMU-Only vs GT | "
        f"VIO RMSE={report.vio_rmse_xy_m:.2f}m (Sim2={report.vio_sim2_rmse_m:.2f}m) | "
        f"Normal={report.vio_normal_flight_rmse_m:.2f}m, Blackout={report.vio_blackout_rmse_m:.2f}m, "
        f"Post={report.vio_post_recovery_rmse_m:.2f}m"
    )

    axes[0, 0].plot(s["gt_x"], s["gt_y"], color="#1d4ed8", linewidth=2.2, label="Ground Truth")
    axes[0, 0].plot(s["vo_x"], s["vo_y"], color="#06b6d4", linewidth=1.4, linestyle="--", label="VO-Only (Unblacked Baseline)")
    axes[0, 0].plot(s["imu_x"], s["imu_y"], color="#f97316", linewidth=1.2, alpha=0.8, label="IMU-Only")
    axes[0, 0].plot(s["vio_x"], s["vio_y"], color="#16a34a", linewidth=2.0, label="Fused VIO (With Blackout)")
    if np.any(s["blackout"]):
        axes[0, 0].scatter(
            s["vio_x"][s["blackout"]],
            s["vio_y"][s["blackout"]],
            color="#dc2626",
            s=8,
            alpha=0.55,
            label="Blackout (IMU-Only Segment)",
        )
    axes[0, 0].set_title("2D Trajectories (ENU XY)")
    axes[0, 0].set_xlabel("East X (m)")
    axes[0, 0].set_ylabel("North Y (m)")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(s["t"], s["vio_err"], color="#16a34a", linewidth=1.8, label=f"Fused VIO (RMSE={report.vio_rmse_xy_m:.2f}m)")
    axes[0, 1].plot(s["t"], s["vo_err"], color="#06b6d4", linewidth=1.2, linestyle="--", label=f"VO-Only (RMSE={report.vo_rmse_xy_m:.2f}m)")
    axes[0, 1].plot(s["t"], s["imu_err"], color="#f97316", linewidth=1.2, alpha=0.85, label=f"IMU-Only (RMSE={report.imu_rmse_xy_m:.2f}m)")
    for ev in events:
        t0 = ev.get("start_time_sim")
        t1 = ev.get("actual_end_time_sim") or ev.get("expected_end_time_sim")
        if t0 is not None and t1 is not None:
            axes[0, 1].axvspan(t0, t1, color="#ef4444", alpha=0.18, label="3s Blackout Window")
    axes[0, 1].set_title("Uniform-Time Position Error vs Time")
    axes[0, 1].set_xlabel("Sim Time (s)")
    axes[0, 1].set_ylabel("XY Error (m)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    ax_u = axes[1, 0]
    ax_u.plot(s["t_raw"], s["std_xy_raw"], color="#7c3aed", linewidth=1.6, label="EKF Pos Std (sigma_xy, m)")
    for ev in events:
        t0 = ev.get("start_time_sim")
        t1 = ev.get("actual_end_time_sim") or ev.get("expected_end_time_sim")
        if t0 is not None and t1 is not None:
            ax_u.axvspan(t0, t1, color="#ef4444", alpha=0.18)
    ax_u.set_title("VIO Uncertainty Growth & Recovery")
    ax_u.set_xlabel("Sim Time (s)")
    ax_u.set_ylabel("sigma_xy (m)")
    ax_u.grid(True, alpha=0.3)
    ax_u.legend(fontsize=8)

    axes[1, 1].plot(s["t_raw"], s["features_raw"], color="#0284c7", label="Tracked Features (VIO)")
    axes[1, 1].plot(s["t_raw"], s["inliers_raw"], color="#16a34a", label="RANSAC Inliers (VIO)")
    for ev in events:
        t0 = ev.get("start_time_sim")
        t1 = ev.get("actual_end_time_sim") or ev.get("expected_end_time_sim")
        if t0 is not None and t1 is not None:
            axes[1, 1].axvspan(t0, t1, color="#ef4444", alpha=0.18)
    axes[1, 1].set_title("VIO Visual Features (Zero During Blackout)")
    axes[1, 1].set_xlabel("Sim Time (s)")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    out_png = Path(output_png) if output_png is not None else Path("logs/phase3/phase3_comparison.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)
    return report, out_png
