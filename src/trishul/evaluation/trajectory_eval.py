"""Independent Ground Truth vs Visual Odometry evaluation pipeline.

Reads `logs/ground_truth.csv` and `logs/visual_odometry.csv` offline/post-run,
aligns timestamps via interpolation, computes ATE RMSE, drift, scale ratio,
Sim(2)-aligned RMSE, and generates comparison plots.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class EvaluationReport:
    num_samples: int
    duration_s: float
    rmse_xy_m: float
    mean_error_m: float
    max_error_m: float
    final_drift_m: float
    rmse_sim2_aligned_m: float
    sim2_scale: float
    gt_path_length_m: float
    vo_path_length_m: float
    scale_ratio: float
    mean_processing_ms: float
    mean_vo_fps: float
    mean_features: float
    mean_inliers: float
    lost_frames: int


def _load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _path_length(xy: np.ndarray) -> float:
    if len(xy) < 2:
        return 0.0
    diffs = np.diff(xy, axis=0)
    return float(np.sum(np.linalg.norm(diffs, axis=1)))


def _umeyama_sim2(src_xy: np.ndarray, dst_xy: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Find optimal (scale, 2x2 R, 2D t) mapping src_xy -> dst_xy minimizing squared error."""
    if len(src_xy) < 2:
        return 1.0, np.eye(2), np.zeros(2)
    mu_src = np.mean(src_xy, axis=0)
    mu_dst = np.mean(dst_xy, axis=0)
    src_c = src_xy - mu_src
    dst_c = dst_xy - mu_dst
    var_src = float(np.mean(np.sum(src_c ** 2, axis=1)))
    if var_src < 1e-9:
        return 1.0, np.eye(2), mu_dst - mu_src
    cov = (dst_c.T @ src_c) / len(src_xy)
    u, d, vt = np.linalg.svd(cov)
    s = np.eye(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s[1, 1] = -1.0
    r = u @ s @ vt
    scale = float(np.trace(np.diag(d) @ s) / var_src)
    t = mu_dst - scale * (r @ mu_src)
    return scale, r, t


def evaluate_vo_against_ground_truth(
    ground_truth_csv: str | Path,
    vo_csv: str | Path,
    output_json: str | Path | None = None,
) -> Tuple[EvaluationReport, Dict[str, np.ndarray]]:
    """Timestamp-align VO against Ground Truth and compute trajectory metrics."""
    gt_rows = _load_csv(Path(ground_truth_csv))
    vo_rows = _load_csv(Path(vo_csv))
    if len(gt_rows) < 2 or len(vo_rows) < 2:
        raise ValueError("Need at least 2 Ground Truth rows and 2 Visual Odometry rows to evaluate")

    gt_t = np.array([float(r["timestamp_sim"]) for r in gt_rows], dtype=np.float64)
    gt_x = np.array([float(r["x"]) for r in gt_rows], dtype=np.float64)
    gt_y = np.array([float(r["y"]) for r in gt_rows], dtype=np.float64)
    gt_yaw_unwrapped = np.unwrap(np.array([float(r["yaw"]) for r in gt_rows], dtype=np.float64))

    vo_t = np.array([float(r["timestamp_sim"]) for r in vo_rows], dtype=np.float64)
    vo_rel_x = np.array([float(r["est_x"]) for r in vo_rows], dtype=np.float64)
    vo_rel_y = np.array([float(r["est_y"]) for r in vo_rows], dtype=np.float64)
    vo_feat = np.array([float(r["num_features"]) for r in vo_rows], dtype=np.float64)
    vo_inl = np.array([float(r["num_inliers"]) for r in vo_rows], dtype=np.float64)
    vo_ms = np.array([float(r["processing_ms"]) for r in vo_rows], dtype=np.float64)
    vo_fps = np.array([float(r["vo_fps"]) for r in vo_rows], dtype=np.float64)
    lost_frames = sum(1 for r in vo_rows if r.get("status") == "LOST")

    # Align GT onto VO timestamps via linear interpolation
    gt_x_interp = np.interp(vo_t, gt_t, gt_x)
    gt_y_interp = np.interp(vo_t, gt_t, gt_y)
    gt_yaw0 = float(np.interp(vo_t[0], gt_t, gt_yaw_unwrapped))

    # Align initial VO pose (0, 0, 0) to initial GT pose (gt_x0, gt_y0, gt_yaw0)
    cos0, sin0 = math.cos(gt_yaw0), math.sin(gt_yaw0)
    vo_world_x = float(gt_x_interp[0]) + (vo_rel_x * cos0 - vo_rel_y * sin0)
    vo_world_y = float(gt_y_interp[0]) + (vo_rel_x * sin0 + vo_rel_y * cos0)

    gt_xy = np.column_stack([gt_x_interp, gt_y_interp])
    vo_xy = np.column_stack([vo_world_x, vo_world_y])

    errors = np.linalg.norm(vo_xy - gt_xy, axis=1)
    rmse_xy = float(np.sqrt(np.mean(errors ** 2)))
    mean_err = float(np.mean(errors))
    max_err = float(np.max(errors))
    final_drift = float(errors[-1])

    scale, rot_s, trans_s = _umeyama_sim2(vo_xy, gt_xy)
    vo_aligned = (scale * (rot_s @ vo_xy.T)).T + trans_s
    aligned_errors = np.linalg.norm(vo_aligned - gt_xy, axis=1)
    rmse_sim2 = float(np.sqrt(np.mean(aligned_errors ** 2)))

    gt_len = _path_length(gt_xy)
    vo_len = _path_length(vo_xy)
    scale_ratio = (vo_len / gt_len) if gt_len > 1e-6 else 1.0

    valid_fps = vo_fps[vo_fps > 0.0]
    report = EvaluationReport(
        num_samples=len(vo_t),
        duration_s=float(vo_t[-1] - vo_t[0]),
        rmse_xy_m=rmse_xy,
        mean_error_m=mean_err,
        max_error_m=max_err,
        final_drift_m=final_drift,
        rmse_sim2_aligned_m=rmse_sim2,
        sim2_scale=scale,
        gt_path_length_m=gt_len,
        vo_path_length_m=vo_len,
        scale_ratio=scale_ratio,
        mean_processing_ms=float(np.mean(vo_ms)),
        mean_vo_fps=float(np.mean(valid_fps)) if len(valid_fps) > 0 else 0.0,
        mean_features=float(np.mean(vo_feat)),
        mean_inliers=float(np.mean(vo_inl)),
        lost_frames=lost_frames,
    )

    if output_json is not None:
        out_j = Path(output_json)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")

    series = {
        "t": vo_t,
        "gt_x": gt_x_interp,
        "gt_y": gt_y_interp,
        "vo_x": vo_world_x,
        "vo_y": vo_world_y,
        "vo_aligned_x": vo_aligned[:, 0],
        "vo_aligned_y": vo_aligned[:, 1],
        "errors": errors,
        "features": vo_feat,
        "inliers": vo_inl,
        "proc_ms": vo_ms,
    }
    return report, series


def plot_vo_vs_gt_comparison(
    ground_truth_csv: str | Path,
    vo_csv: str | Path,
    output_png: str | Path | None = None,
    output_json: str | Path | None = None,
) -> Tuple[EvaluationReport, Path]:
    """Evaluate VO against Ground Truth and save comparison figure + optional JSON report."""
    report, series = evaluate_vo_against_ground_truth(
        ground_truth_csv=ground_truth_csv,
        vo_csv=vo_csv,
        output_json=output_json,
    )

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"Project Trishul Phase 2 — Camera VO vs Ground Truth | "
        f"RMSE={report.rmse_xy_m:.2f}m (Sim2={report.rmse_sim2_aligned_m:.2f}m) | "
        f"VO Latency={report.mean_processing_ms:.2f}ms"
    )

    axes[0, 0].plot(series["gt_x"], series["gt_y"], color="#1d4ed8", linewidth=2.0, label="Ground Truth")
    axes[0, 0].plot(series["vo_x"], series["vo_y"], color="#10b981", linewidth=1.8, linestyle="--", label="Camera VO (Start-Aligned)")
    axes[0, 0].plot(series["vo_aligned_x"], series["vo_aligned_y"], color="#f59e0b", linewidth=1.2, alpha=0.8, label=f"VO Sim(2) Aligned (s={report.sim2_scale:.2f})")
    axes[0, 0].scatter([series["gt_x"][0]], [series["gt_y"][0]], color="#111827", s=50, zorder=5, label="Start")
    axes[0, 0].set_title("2D Trajectory (ENU XY)")
    axes[0, 0].set_xlabel("East X (m)")
    axes[0, 0].set_ylabel("North Y (m)")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(series["t"], series["errors"], color="#dc2626", linewidth=1.5, label="Position Error")
    axes[0, 1].axhline(report.rmse_xy_m, color="#7f1d1d", linestyle="--", label=f"RMSE={report.rmse_xy_m:.2f}m")
    axes[0, 1].set_title("Absolute Trajectory Error Over Time")
    axes[0, 1].set_xlabel("Sim Time (s)")
    axes[0, 1].set_ylabel("Error (m)")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].plot(series["t"], series["gt_x"], color="#1d4ed8", label="GT X")
    axes[1, 0].plot(series["t"], series["vo_x"], color="#60a5fa", linestyle="--", label="VO X")
    axes[1, 0].plot(series["t"], series["gt_y"], color="#7c3aed", label="GT Y")
    axes[1, 0].plot(series["t"], series["vo_y"], color="#c084fc", linestyle="--", label="VO Y")
    axes[1, 0].set_title("X / Y Position Comparison")
    axes[1, 0].set_xlabel("Sim Time (s)")
    axes[1, 0].set_ylabel("Position (m)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8, ncol=2)

    axes[1, 1].plot(series["t"], series["features"], color="#0284c7", label="Tracked Features")
    axes[1, 1].plot(series["t"], series["inliers"], color="#16a34a", label="RANSAC Inliers")
    axes[1, 1].set_title("Feature Tracking & RANSAC Inliers")
    axes[1, 1].set_xlabel("Sim Time (s)")
    axes[1, 1].set_ylabel("Count")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    fig.tight_layout()
    out_png = Path(output_png) if output_png is not None else Path("logs/vo_vs_gt_comparison.png")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_png), dpi=150)
    plt.close(fig)
    return report, out_png
