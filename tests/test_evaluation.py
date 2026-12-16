import csv
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trishul.evaluation import evaluate_vo_against_ground_truth, plot_vo_vs_gt_comparison


def test_evaluation_computes_rmse_and_saves_comparison_plot(tmp_path):
    gt_csv = tmp_path / "ground_truth.csv"
    vo_csv = tmp_path / "visual_odometry.csv"

    with gt_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_sim", "x", "y", "z", "roll", "pitch", "yaw", "vx", "vy", "vz", "wx", "wy", "wz", "sim_state"])
        for i in range(51):
            t = i * 0.1
            w.writerow([t, t * 2.0, t * 0.5, 8.0, 0.0, 0.0, 0.0, 2.0, 0.5, 0.0, 0.0, 0.0, 0.0, "RUNNING:AUTOPILOT"])

    with vo_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_sim", "seq", "est_x", "est_y", "est_yaw", "dx_body", "dy_body", "dyaw", "num_features", "num_inliers", "confidence", "status", "processing_ms", "vo_fps"])
        for i in range(0, 26):
            t = i * 0.2
            # Known constant 0.5 m offset on X relative to start (0, 0)
            w.writerow([t, i + 1, t * 2.0 + 0.5, t * 0.5, 0.0, 0.4, 0.1, 0.0, 100, 85, 0.85, "TRACKING", 4.2, 33.3])

    out_json = tmp_path / "eval.json"
    out_png = tmp_path / "comp.png"
    report, saved_png = plot_vo_vs_gt_comparison(gt_csv, vo_csv, out_png, out_json)

    assert np.isclose(report.rmse_xy_m, 0.5, atol=1e-4)
    assert report.num_samples == 26
    assert report.lost_frames == 0
    assert saved_png.exists()
    assert out_json.exists()
