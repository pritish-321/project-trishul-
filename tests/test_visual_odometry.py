import ast
import math
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trishul.config import CameraConfig, VisualOdometryConfig
from trishul.sensors.types import CameraFrame
from trishul.visual_odometry import (
    CameraCalibration,
    FeatureTracker,
    MotionEstimator,
    VisualOdometryEstimator,
    VoStatus,
)


def _make_textured_ground(w: int = 640, h: int = 480, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = rng.integers(50, 180, size=(h, w, 3), dtype=np.uint8)
    for _ in range(90):
        x1, y1 = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        x2, y2 = x1 + int(rng.integers(-40, 40)), y1 + int(rng.integers(-40, 40))
        col = tuple(int(c) for c in rng.integers(20, 240, size=3))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, -1)
    for _ in range(60):
        cx, cy = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        col = tuple(int(c) for c in rng.integers(30, 250, size=3))
        cv2.circle(canvas, (cx, cy), int(rng.integers(4, 14)), col, 2)
    return canvas


def _crop_view(ground: np.ndarray, cx: float, cy: float, angle_deg: float, w: int = 320, h: int = 240) -> np.ndarray:
    # angle_deg > 0 = drone yaw left (CCW) => ground rotates CW in image (OpenCV negative angle)
    mat = cv2.getRotationMatrix2D((cx, cy), -angle_deg, 1.0)
    mat[0, 2] += (w / 2.0) - cx
    mat[1, 2] += (h / 2.0) - cy
    return cv2.warpAffine(ground, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_camera_calibration_intrinsics():
    cfg = CameraConfig(width=320, height=240, fov_rad=1.0472)
    calib = CameraCalibration.from_camera_config(cfg)
    assert math.isclose(calib.cx, 160.0)
    assert math.isclose(calib.cy, 120.0)
    assert math.isclose(calib.fx, 160.0 / math.tan(0.5 * 1.0472), rel_tol=1e-6)
    assert calib.K.shape == (3, 3)


def test_feature_detection_and_tracking():
    ground = _make_textured_ground()
    f1 = cv2.cvtColor(_crop_view(ground, 320.0, 240.0, 0.0), cv2.COLOR_BGR2GRAY)
    # Drone moves forward -> camera view center moves UP (-y in ground image)
    f2 = cv2.cvtColor(_crop_view(ground, 320.0, 232.0, 0.0), cv2.COLOR_BGR2GRAY)

    tracker = FeatureTracker(max_features=120, min_features=30)
    init = tracker.update(f1)
    assert init.num_detected > 40
    assert init.num_tracked == 0

    tracked = tracker.update(f2)
    assert tracked.num_tracked > 40
    # Forward motion shifts ground pixels downward (+dv > 0)
    mean_dv = float(np.mean(tracked.curr_pts[:, 1] - tracked.prev_pts[:, 1]))
    assert mean_dv > 5.0


def test_motion_estimator_rejects_outliers_and_recovers_sign():
    cfg = CameraConfig(width=320, height=240, fov_rad=1.0472)
    calib = CameraCalibration.from_camera_config(cfg)
    est = MotionEstimator(calib, assumed_altitude_m=8.0, ransac_reproj_thresh_px=2.0, min_inliers=12)

    rng = np.random.default_rng(11)
    prev = rng.uniform([20, 20], [300, 220], size=(60, 2)).astype(np.float32)
    # Pure forward motion: ground shifts downward by +8 px
    curr = prev.copy()
    curr[:, 1] += 8.0
    # Corrupt 18 correspondences with gross outliers (30%)
    curr[:18] += rng.uniform(-60, 60, size=(18, 2)).astype(np.float32)

    rel = est.estimate(prev, curr)
    assert rel.valid
    assert rel.inlier_count >= 35
    assert rel.dx_body_m > 0.15
    assert abs(rel.dy_body_m) < 0.05
    assert abs(rel.dyaw_rad) < 0.05


def test_vo_estimator_accumulates_motion_and_handles_tracking_loss(tmp_path):
    cam_cfg = CameraConfig(width=320, height=240, fov_rad=1.0472)
    vo_cfg = VisualOdometryConfig(assumed_altitude_m=8.0)
    vo_csv = tmp_path / "vo.csv"
    vo = VisualOdometryEstimator(cam_cfg, vo_cfg, csv_path=vo_csv)

    ground = _make_textured_ground(800, 600, seed=19)
    # Simulate 6 forward frames (moving up in ground image -> +dx_body), then 2 yaw-left frames
    poses = [
        (400.0, 340.0, 0.0),
        (400.0, 332.0, 0.0),
        (400.0, 324.0, 0.0),
        (400.0, 316.0, 0.0),
        (400.0, 308.0, 0.0),
        (400.0, 300.0, 5.0),
        (400.0, 300.0, 10.0),
    ]
    t = 0.0
    for seq, (cx, cy, ang) in enumerate(poses, start=1):
        img = _crop_view(ground, cx, cy, ang)
        out = vo.process_frame(CameraFrame(t, seq, 320, 240, "BGR8", img, 1.0472))
        t += 0.03

    assert out.status == VoStatus.TRACKING
    assert out.est_x_m > 0.5
    assert math.degrees(out.est_yaw_rad) > 5.0

    # Inject blank/occluded frame -> LOST without corrupting accumulated pose
    saved_x, saved_y = out.est_x_m, out.est_y_m
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    lost_out = vo.process_frame(CameraFrame(t, 8, 320, 240, "BGR8", blank, 1.0472))
    assert lost_out.status == VoStatus.LOST
    assert lost_out.est_x_m == saved_x
    assert lost_out.est_y_m == saved_y

    # Inject invalid empty frame -> graceful LOST
    invalid_out = vo.process_frame(CameraFrame(t + 0.03, 9, 320, 240, "BGR8", np.empty((0, 0, 3), dtype=np.uint8), 1.0472))
    assert invalid_out.status == VoStatus.LOST

    # Recover tracking on valid textured frames
    rec1 = vo.process_frame(CameraFrame(t + 0.06, 10, 320, 240, "BGR8", _crop_view(ground, 400.0, 300.0, 10.0), 1.0472))
    rec2 = vo.process_frame(CameraFrame(t + 0.09, 11, 320, 240, "BGR8", _crop_view(ground, 392.0, 300.0, 10.0), 1.0472))
    assert rec1.status in (VoStatus.INITIALIZING, VoStatus.TRACKING)
    assert rec2.status == VoStatus.TRACKING

    vo.close()
    assert vo_csv.exists()
    assert len(vo_csv.read_text(encoding="utf-8").strip().splitlines()) == 12


def test_visual_odometry_strict_ground_truth_and_imu_isolation():
    vo_dir = PROJECT_ROOT / "src" / "trishul" / "visual_odometry"
    forbidden = ("ground_truth", "imu", "supervisor", "gps", "controller")
    for py_file in vo_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not any(tok in alias.name.lower() for tok in forbidden), (
                        f"Forbidden import '{alias.name}' in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not any(tok in node.module.lower() for tok in forbidden), (
                    f"Forbidden import '{node.module}' in {py_file.name}"
                )
