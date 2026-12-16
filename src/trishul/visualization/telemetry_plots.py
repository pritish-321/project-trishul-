"""Optional post-run Matplotlib telemetry plotting for Ground Truth and IMU verification."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt


def plot_session_telemetry(
    ground_truth_csv: str | Path,
    imu_csv: str | Path,
    output_png: str | Path | None = None,
) -> Path:
    """Plot Ground Truth 2D path + altitude and IMU accel/gyro time series."""
    gt_t, gt_x, gt_y, gt_z = _read_columns(ground_truth_csv, ["timestamp_sim", "x", "y", "z"])
    imu_t, ax, ay, az, gx, gy, gz = _read_columns(
        imu_csv,
        ["timestamp_sim", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"],
    )

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Project Trishul — Phase 1 Telemetry & Ground Truth Inspection")

    axes[0, 0].plot(gt_x, gt_y, color="#2563eb", linewidth=1.6, label="Ground Truth XY")
    if gt_x:
        axes[0, 0].scatter([gt_x[0]], [gt_y[0]], color="#16a34a", s=60, label="Home Base Spawn")
    axes[0, 0].set_title("Ground Truth Trajectory (ENU XY)")
    axes[0, 0].set_xlabel("East X (m)")
    axes[0, 0].set_ylabel("North Y (m)")
    axes[0, 0].axis("equal")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()

    axes[0, 1].plot(gt_t, gt_z, color="#7c3aed", linewidth=1.5)
    axes[0, 1].set_title("Ground Truth Altitude (Z)")
    axes[0, 1].set_xlabel("Sim Time (s)")
    axes[0, 1].set_ylabel("Altitude (m)")
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].plot(imu_t, ax, label="ax", alpha=0.85)
    axes[1, 0].plot(imu_t, ay, label="ay", alpha=0.85)
    axes[1, 0].plot(imu_t, az, label="az", alpha=0.85)
    axes[1, 0].set_title("IMU Accelerometer (/imu/data)")
    axes[1, 0].set_xlabel("Sim Time (s)")
    axes[1, 0].set_ylabel("Proper Accel (m/s^2)")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].plot(imu_t, gx, label="gx", alpha=0.85)
    axes[1, 1].plot(imu_t, gy, label="gy", alpha=0.85)
    axes[1, 1].plot(imu_t, gz, label="gz", alpha=0.85)
    axes[1, 1].set_title("IMU Gyroscope (/imu/data)")
    axes[1, 1].set_xlabel("Sim Time (s)")
    axes[1, 1].set_ylabel("Angular Rate (rad/s)")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    fig.tight_layout()
    out_path = Path(output_png) if output_png is not None else Path("logs/telemetry_summary.png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=150)
    plt.close(fig)
    return out_path


def _read_columns(csv_path: str | Path, columns: List[str]) -> List[List[float]]:
    data: List[List[float]] = [[] for _ in columns]
    path = Path(csv_path)
    if not path.exists():
        return data
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            for idx, col in enumerate(columns):
                data[idx].append(float(row[col]))
    return data
