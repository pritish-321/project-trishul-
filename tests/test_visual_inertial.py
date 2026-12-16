import ast
import math
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trishul.config import (
    BlackoutConfig,
    CameraConfig,
    ImuConfig,
    ImuNoiseConfig,
    VioConfig,
    VisualOdometryConfig,
)
from trishul.sensors.types import CameraFrame, ImuSample, SensorStatus
from trishul.visual_inertial import (
    BlackoutSimulator,
    CameraImuSynchronizer,
    ErrorStateEKF,
    ImuOnlyDeadReckoner,
    VioEstimator,
    VioMode,
)


def _make_textured_ground(w: int = 900, h: int = 700, seed: int = 23) -> np.ndarray:
    rng = np.random.default_rng(seed)
    canvas = rng.integers(50, 180, size=(h, w, 3), dtype=np.uint8)
    for _ in range(140):
        x1, y1 = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        x2, y2 = x1 + int(rng.integers(-50, 50)), y1 + int(rng.integers(-50, 50))
        col = tuple(int(c) for c in rng.integers(20, 240, size=3))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, -1)
    for _ in range(90):
        cx, cy = int(rng.integers(20, w - 20)), int(rng.integers(20, h - 20))
        col = tuple(int(c) for c in rng.integers(30, 250, size=3))
        cv2.circle(canvas, (cx, cy), int(rng.integers(4, 15)), col, 2)
    return canvas


def _crop_view(ground: np.ndarray, cx: float, cy: float, w: int = 320, h: int = 240) -> np.ndarray:
    mat = np.array([[1.0, 0.0, (w / 2.0) - cx], [0.0, 1.0, (h / 2.0) - cy]], dtype=np.float32)
    return cv2.warpAffine(ground, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def test_imu_gravity_compensation_and_yaw_frame_transform():
    # Stationary ENU hover: proper accel = [0, 0, +9.81] -> zero displacement
    dr = ImuOnlyDeadReckoner(gravity_mps2=9.81, initial_yaw_rad=0.0)
    for i in range(101):
        est = dr.propagate(ImuSample(i * 0.01, i + 1, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)))
    assert np.linalg.norm(est.pos_xyz_m) < 1e-6

    # Body pitched/yawed +90 deg (facing +Y North), forward accel +2.0 m/s^2 -> world +Y accel
    dr_yaw = ImuOnlyDeadReckoner(gravity_mps2=9.81, initial_yaw_rad=math.pi / 2.0)
    for i in range(101):
        est_y = dr_yaw.propagate(ImuSample(i * 0.01, i + 1, (2.0, 0.0, 9.81), (0.0, 0.0, 0.0)))
    assert abs(est_y.pos_xyz_m[0]) < 1e-5
    assert math.isclose(est_y.pos_xyz_m[1], 1.0, rel_tol=1e-2)


def test_camera_imu_synchronizer_handles_rates_duplicates_and_gaps():
    sync = CameraImuSynchronizer(expected_imu_period_s=0.01, expected_cam_period_s=0.03)
    # Push out-of-order and duplicate IMU samples
    assert sync.push_imu(ImuSample(0.01, 1, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)))
    assert sync.push_imu(ImuSample(0.03, 3, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)))
    assert sync.push_imu(ImuSample(0.02, 2, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)))
    assert not sync.push_imu(ImuSample(0.02, 2, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)))  # duplicate

    dummy_img = np.zeros((240, 320, 3), dtype=np.uint8)
    batch1 = sync.step_camera(CameraFrame(0.03, 1, 320, 240, "BGR8", dummy_img, 1.0472))
    assert [s.seq for s in batch1.imu_samples] == [1, 2, 3]

    # Missing IMU gap (jump 0.03 -> 0.07)
    assert sync.push_imu(ImuSample(0.07, 7, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)))
    batch2 = sync.step_camera(CameraFrame(0.07, 2, 320, 240, "BGR8", dummy_img, 1.0472))
    assert [s.seq for s in batch2.imu_samples] == [7]
    assert batch2.sync_stats.missing_imu_gaps >= 1
    assert batch2.sync_stats.duplicate_imu_rejected >= 1
    assert batch2.sync_stats.out_of_order_imu >= 1


def test_blackout_gate_enforces_exact_3_second_window():
    gate = BlackoutSimulator(BlackoutConfig(enabled=True, scheduled=True, start_time_s=6.0, duration_s=3.0))
    frame = CameraFrame(0.0, 1, 320, 240, "BGR8", np.ones((240, 320, 3), dtype=np.uint8), 1.0472)

    r_pre = gate.gate(5.97, frame)
    assert not r_pre.blackout_active and r_pre.frame_delivered is frame

    r_start = gate.gate(6.00, frame)
    assert r_start.blackout_active and r_start.just_started and r_start.frame_delivered is None

    r_mid = gate.gate(7.50, frame)
    assert r_mid.blackout_active and r_mid.frame_delivered is None

    r_end = gate.gate(9.00, frame)
    assert not r_end.blackout_active and r_end.just_ended and r_end.frame_delivered is frame
    assert gate.events[0].suppressed_frames >= 2


def test_vio_normal_blackout_propagation_and_visual_recovery(tmp_path):
    cam_cfg = CameraConfig(width=320, height=240, fov_rad=1.0472, sampling_period_ms=30)
    imu_cfg = ImuConfig(sampling_period_ms=10, noise=ImuNoiseConfig(enabled=False))
    vo_cfg = VisualOdometryConfig(assumed_altitude_m=8.0)
    vio_cfg = VioConfig(enabled=True)
    blackout_cfg = BlackoutConfig(enabled=True, scheduled=True, start_time_s=1.2, duration_s=3.0)

    vio = VioEstimator(
        camera_config=cam_cfg,
        imu_config=imu_cfg,
        vo_config=vo_cfg,
        vio_config=vio_cfg,
        blackout_config=blackout_cfg,
        vio_csv_path=tmp_path / "vio.csv",
        imu_only_csv_path=tmp_path / "imu_only.csv",
        blackout_json_path=tmp_path / "blackout.json",
    )

    ground = _make_textured_ground(1200, 900, seed=31)
    # 34.64 px/m at 8m alt and 60deg FOV. Fly forward at 2.0 m/s (+x_body -> -y in ground image)
    px_per_m = (160.0 / math.tan(0.5236)) / 8.0
    vx_true = 2.0

    cam_seq = 0
    imu_seq = 0
    pre_std = None
    max_blackout_std = 0.0
    post_std = None
    saw_blackout = False
    saw_recovery = False

    for step in range(550):  # 5.50 seconds at 10 ms
        t = round(step * 0.01, 4)
        imu_seq += 1
        # Inject slight accel bias during blackout to verify uncertainty & velocity drift
        ax_meas = 0.15 if 1.2 <= t < 4.2 else 0.0
        vio.on_imu(ImuSample(t, imu_seq, (ax_meas, 0.0, 9.81), (0.0, 0.0, 0.0), status=SensorStatus.OK))

        if step % 3 == 0:
            cam_seq += 1
            cy = 750.0 - (vx_true * t) * px_per_m
            img = _crop_view(ground, 600.0, cy)
            est = vio.on_camera(CameraFrame(t, cam_seq, 320, 240, "BGR8", img, 1.0472))
            sigma_xy = math.hypot(est.pos_std_xyz_m[0], est.pos_std_xyz_m[1])

            if t < 1.2:
                pre_std = sigma_xy
            elif 1.2 <= t < 4.2:
                saw_blackout = True
                assert not est.visual_motion_available
                assert not est.camera_available
                assert est.mode in (VioMode.CAMERA_BLACKOUT, VioMode.IMU_ONLY_PROPAGATION)
                max_blackout_std = max(max_blackout_std, sigma_xy)
            else:
                if est.mode == VioMode.FUSED_NAVIGATION_RESTORED:
                    saw_recovery = True
                post_std = sigma_xy

    vio.close()
    assert saw_blackout
    assert saw_recovery
    assert pre_std is not None and max_blackout_std > pre_std
    assert post_std is not None and post_std < max_blackout_std
    assert vio.latest is not None and vio.latest.pos_xyz_m[0] > 5.0
    assert len(vio.blackout_events) == 1
    assert vio.blackout_events[0].recovery_time_s is not None
    assert (tmp_path / "vio.csv").exists()
    assert (tmp_path / "blackout.json").exists()


def test_vio_handles_invalid_frames_and_maintains_gt_isolation():
    ekf = ErrorStateEKF(VioConfig(enabled=True))
    res = ekf.update_visual(0.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    assert not res.accepted

    vio = VioEstimator(
        camera_config=CameraConfig(),
        imu_config=ImuConfig(),
        vo_config=VisualOdometryConfig(),
        vio_config=VioConfig(enabled=True),
        blackout_config=BlackoutConfig(enabled=False),
    )
    bad_est = vio.on_camera(CameraFrame(0.03, 1, 320, 240, "BGR8", np.empty((0, 0, 3), dtype=np.uint8), 1.0472))
    assert bad_est.tracking_status == "LOST"

    vio_dir = PROJECT_ROOT / "src" / "trishul" / "visual_inertial"
    forbidden = ("ground_truth", "supervisor", "gps")
    for py_file in vio_dir.glob("*.py"):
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
