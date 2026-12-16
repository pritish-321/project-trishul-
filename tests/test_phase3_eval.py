import csv
import json
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trishul.evaluation import evaluate_phase3_run, plot_phase3_comparison


def _write_gt(path: Path, t_end: float = 10.0) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_sim", "x", "y", "z", "roll", "pitch", "yaw", "vx", "vy", "vz", "wx", "wy", "wz", "sim_state"])
        for i in range(int(t_end / 0.01) + 1):
            t = round(i * 0.01, 4)
            w.writerow([t, t * 2.0, 0.0, 8.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, "RUNNING:AUTOPILOT"])


def _write_vio_rows(path: Path, timestamps) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "timestamp_sim", "cam_seq", "imu_seq", "mode", "camera_available", "blackout_active",
            "visual_motion_available", "vio_x", "vio_y", "vio_z", "vio_vx", "vio_vy", "vio_vz",
            "vio_roll", "vio_pitch", "vio_yaw", "std_x", "std_y", "std_z", "std_yaw",
            "vo_only_x", "vo_only_y", "imu_only_x", "imu_only_y", "num_features", "num_inliers",
            "tracking_confidence", "tracking_status", "recovery_status", "processing_ms", "effective_fps",
        ])
        for idx, t in enumerate(timestamps):
            in_b = 1 if (3.0 <= t < 6.0) else 0
            vio_err = 0.4 if in_b else 0.1
            w.writerow([
                t, idx + 1, idx + 1, "IMU-ONLY PROPAGATION" if in_b else "VISUAL + IMU ACTIVE",
                1 - in_b, in_b, 1 - in_b, t * 2.0 + vio_err, 0.0, 0.0, 2.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.5 if in_b else 0.05, 0.5 if in_b else 0.05, 0.1, 0.01,
                t * 2.0 + 0.2, 0.0, t * 2.0 + 1.5, 0.0, 0 if in_b else 80, 0 if in_b else 75,
                0.0 if in_b else 0.9, "BLACKOUT" if in_b else "TRACKING", "NORMAL", 2.5, 30.0,
            ])


def test_phase3_evaluation_metrics_and_plot(tmp_path):
    gt_csv = tmp_path / "ground_truth.csv"
    vio_csv = tmp_path / "vio_odometry.csv"
    b_json = tmp_path / "blackout_events.json"

    _write_gt(gt_csv, 10.0)
    _write_vio_rows(vio_csv, [round(i * 0.1, 4) for i in range(101)])

    b_json.write_text(
        json.dumps(
            {
                "sync_stats": {"dropped_camera_frames": 0, "missing_imu_gaps": 0, "sync_errors": 0},
                "events": [
                    {
                        "event_id": 1,
                        "start_time_sim": 3.0,
                        "actual_end_time_sim": 6.0,
                        "recovery_time_s": 0.06,
                        "recovery_frames": 2,
                        "pre_recovery_sigma_xy_m": 0.7,
                        "post_recovery_sigma_xy_m": 0.1,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    out_json = tmp_path / "eval.json"
    out_png = tmp_path / "comp.png"
    report, saved_png = plot_phase3_comparison(gt_csv, vio_csv, b_json, out_png, out_json)

    assert report.blackout_count == 1
    assert np.isclose(report.blackout_duration_s, 3.0)
    assert np.isclose(report.vio_normal_flight_rmse_m, 0.1, atol=0.02)
    assert np.isclose(report.vio_blackout_rmse_m, 0.4, atol=0.02)
    assert np.isclose(report.vio_post_recovery_rmse_m, 0.1, atol=0.02)
    assert report.imu_rmse_xy_m > report.vio_rmse_xy_m
    assert saved_png.exists()
    assert out_json.exists()


def test_phase3_evaluation_gives_equal_time_weight_across_sampling_rates(tmp_path):
    gt_csv = tmp_path / "ground_truth.csv"
    vio_uniform_csv = tmp_path / "vio_uniform.csv"
    vio_mixed_csv = tmp_path / "vio_mixed.csv"
    b_json = tmp_path / "blackout_events.json"

    _write_gt(gt_csv, 10.0)
    b_json.write_text(
        json.dumps({"sync_stats": {}, "events": [{"start_time_sim": 3.0, "actual_end_time_sim": 6.0}]}),
        encoding="utf-8",
    )

    # Uniform 100 Hz timestamps vs mixed (33.33 Hz normal + 100 Hz blackout)
    t_uniform = [round(i * 0.01, 4) for i in range(1001)]
    t_mixed = []
    for i in range(1001):
        t = round(i * 0.01, 4)
        if 3.0 <= t < 6.0 or (i % 3 == 0) or i == 1000:
            t_mixed.append(t)

    _write_vio_rows(vio_uniform_csv, t_uniform)
    _write_vio_rows(vio_mixed_csv, t_mixed)

    rep_u, _, _ = evaluate_phase3_run(gt_csv, vio_uniform_csv, b_json, resample_dt_s=0.01)
    rep_m, _, _ = evaluate_phase3_run(gt_csv, vio_mixed_csv, b_json, resample_dt_s=0.01)

    # Overall RMSE must agree closely despite 3x denser blackout logging in vio_mixed_csv
    assert np.isclose(rep_u.vio_rmse_xy_m, rep_m.vio_rmse_xy_m, atol=0.01)
    assert np.isclose(rep_u.vio_normal_flight_rmse_m, 0.1, atol=0.01)
    assert np.isclose(rep_m.vio_blackout_rmse_m, 0.4, atol=0.01)
