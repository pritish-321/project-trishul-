"""Project Trishul Phase 1 & 2 Webots Supervisor Controller.

Wires together:
- Virtual drone flight controller (Manual keyboard + Autopilot closed-loop)
- Downward-facing Camera -> `/camera/image_raw`
- Virtual Accelerometer & Gyro -> `/imu/data`
- Isolated Ground Truth Recorder -> `logs/ground_truth.csv`
- OpenCV Diagnostic UI
"""

from __future__ import annotations

import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import Deque

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from controller import Supervisor  # noqa: E402

from trishul.config import LiveBridgeConfig, TrishulConfig, load_config  # noqa: E402
from trishul.live_bridge import LiveTelemetryBridge  # noqa: E402
from trishul.drone import (  # noqa: E402
    AutopilotTrajectory,
    DroneFlightController,
    ManualCommand,
    ManualInputHandler,
)
from trishul.ground_truth import GroundTruthRecorder  # noqa: E402
from trishul.sensors import CameraSensor, ImuSensor  # noqa: E402
from trishul.telemetry import (  # noqa: E402
    ImuTelemetryLogger,
    StreamBus,
    StreamRateMonitor,
    write_session_metadata,
)
from trishul.visual_inertial import VioEstimator  # noqa: E402
from trishul.visual_odometry import VisualOdometryEstimator  # noqa: E402
from trishul.visualization import DiagnosticUI  # noqa: E402


def main() -> None:
    cfg_path = Path(
        os.environ.get("TRISHUL_CONFIG_PATH", str(PROJECT_ROOT / "config" / "simulation.yaml"))
    )
    cfg = load_config(cfg_path)
    supervisor = Supervisor()

    basic_dt_ms = int(supervisor.getBasicTimeStep())
    dt_s = basic_dt_ms / 1000.0

    robot_node = supervisor.getFromDef(cfg.drone.def_name)
    if robot_node is None:
        robot_node = supervisor.getSelf()

    prop_names = ["prop_fl", "prop_fr", "prop_rl", "prop_rr"]
    prop_motors = [supervisor.getDevice(name) for name in prop_names]

    bus = StreamBus()
    cam_monitor = StreamRateMonitor(
        cfg.camera.topic,
        expected_period_s=cfg.camera.sampling_period_ms / 1000.0,
    )
    imu_monitor = StreamRateMonitor(
        cfg.imu.topic,
        expected_period_s=cfg.imu.sampling_period_ms / 1000.0,
    )

    imu_logger = (
        ImuTelemetryLogger(PROJECT_ROOT / cfg.logging.imu_csv)
        if cfg.logging.log_imu_csv
        else None
    )

    bus.subscribe(
        cfg.camera.topic,
        lambda frame: cam_monitor.record(frame.seq, frame.timestamp_sim, time.perf_counter()),
    )
    bus.subscribe(
        cfg.imu.topic,
        lambda sample: imu_monitor.record(sample.seq, sample.timestamp_sim, time.perf_counter()),
    )
    if imu_logger is not None:
        bus.subscribe(cfg.imu.topic, imu_logger.log)

    vo_estimator = (
        VisualOdometryEstimator(
            camera_config=cfg.camera,
            vo_config=cfg.visual_odometry,
            csv_path=(PROJECT_ROOT / cfg.logging.vo_csv) if cfg.logging.log_vo_csv else None,
        )
        if cfg.visual_odometry.enabled
        else None
    )
    if vo_estimator is not None:
        # Strict Phase 2 Isolation: VO subscribes ONLY to `/camera/image_raw`
        bus.subscribe(cfg.camera.topic, vo_estimator.process_frame)

    blackout_cfg = (
        type(cfg.blackout)(**{**cfg.blackout.__dict__, "enabled": False})
        if os.environ.get("TRISHUL_DISABLE_BLACKOUT", "0") == "1"
        else cfg.blackout
    )
    vio_estimator = (
        VioEstimator(
            camera_config=cfg.camera,
            imu_config=cfg.imu,
            vo_config=cfg.visual_odometry,
            vio_config=cfg.vio,
            blackout_config=blackout_cfg,
            initial_yaw_rad=cfg.drone.spawn_yaw_rad,
            vio_csv_path=(PROJECT_ROOT / cfg.logging.vio_csv) if cfg.logging.log_vio_csv else None,
            imu_only_csv_path=(PROJECT_ROOT / cfg.logging.imu_only_csv) if cfg.logging.log_vio_csv else None,
            blackout_json_path=PROJECT_ROOT / cfg.logging.blackout_json,
        )
        if cfg.vio.enabled
        else None
    )
    if vio_estimator is not None:
        # Strict Phase 3 Isolation: VIO subscribes ONLY to `/imu/data` and `/camera/image_raw`
        bus.subscribe(cfg.imu.topic, vio_estimator.on_imu)
        bus.subscribe(cfg.camera.topic, vio_estimator.on_camera)

    camera = CameraSensor(
        device=supervisor.getDevice(cfg.camera.device_name),
        config=cfg.camera,
        bus=bus,
        snapshot_root=PROJECT_ROOT / cfg.camera.snapshot_dir,
    )
    imu = ImuSensor(
        accel_device=supervisor.getDevice(cfg.imu.accel_device_name),
        gyro_device=supervisor.getDevice(cfg.imu.gyro_device_name),
        config=cfg.imu,
        bus=bus,
    )
    gt_recorder = GroundTruthRecorder(
        robot_node=robot_node,
        csv_path=PROJECT_ROOT / cfg.logging.ground_truth_csv,
    )

    manual_input = ManualInputHandler(
        keyboard=supervisor.getKeyboard(),
        max_h_speed=cfg.drone.max_horizontal_speed_mps,
        boost_mult=cfg.drone.boost_multiplier,
        max_v_speed=cfg.drone.max_vertical_speed_mps,
        max_yaw_rate=cfg.drone.max_yaw_rate_radps,
        timestep_ms=basic_dt_ms,
    )
    ap_type_override = os.environ.get("TRISHUL_TRAJECTORY_TYPE")
    ap_cfg = (
        type(cfg.autopilot)(**{**cfg.autopilot.__dict__, "trajectory_type": ap_type_override})
        if ap_type_override in ("figure_eight", "urban_patrol")
        else cfg.autopilot
    )
    autopilot = AutopilotTrajectory(
        config=ap_cfg,
        home_xy=(cfg.environment.home_base[0], cfg.environment.home_base[1]),
    )
    flight = DroneFlightController(
        robot_node=robot_node,
        propeller_motors=prop_motors,
        config=cfg.drone,
        gravity_mps2=cfg.imu.gravity_mps2,
    )
    ui = DiagnosticUI(cfg.diagnostics)

    live_bridge: LiveTelemetryBridge | None = None
    bridge_enabled = cfg.live_bridge.enabled or (os.environ.get("TRISHUL_LIVE_BRIDGE", "0") == "1")
    if bridge_enabled:
        bcfg = cfg.live_bridge
        port_env = os.environ.get("TRISHUL_LIVE_BRIDGE_PORT")
        tok_env = os.environ.get("TRISHUL_LIVE_BRIDGE_TOKEN")
        bridge_cfg = LiveBridgeConfig(
            enabled=True,
            host=bcfg.host,
            port=int(port_env) if port_env else bcfg.port,
            telemetry_hz=bcfg.telemetry_hz,
            camera_hz=bcfg.camera_hz,
            jpeg_quality=bcfg.jpeg_quality,
            include_ground_truth=bcfg.include_ground_truth,
            auth_token=tok_env if tok_env is not None else bcfg.auth_token,
            allowed_origins=bcfg.allowed_origins,
        )
        bridge_root_cfg = TrishulConfig(**{**cfg.__dict__, "live_bridge": bridge_cfg})
        live_bridge = LiveTelemetryBridge(bridge_root_cfg, project_root=PROJECT_ROOT)
        live_bridge.start()
        print(f"[TrishulController] Live telemetry bridge listening at {live_bridge.url}")

    autopilot_active = cfg.autopilot.enabled_on_start or (
        os.environ.get("TRISHUL_FORCE_AUTOPILOT", "0") == "1"
    )
    max_sim_s_env = os.environ.get("TRISHUL_MAX_SIM_SECONDS")
    max_sim_s = float(max_sim_s_env) if max_sim_s_env else None
    paused = False
    remote_manual_cmd = ManualCommand()
    remote_manual_expire_wall = 0.0
    gt_path_xy = []
    last_ui_wall_s = 0.0
    ui_period_s = cfg.diagnostics.refresh_period_ms / 1000.0
    step_wall_times: Deque[float] = deque(maxlen=100)

    print(
        f"[TrishulController] Started | basicTimeStep={basic_dt_ms}ms | "
        f"Mode={'AUTOPILOT' if autopilot_active else 'MANUAL'}"
    )

    try:
        while supervisor.step(basic_dt_ms) != -1:
            now_wall = time.perf_counter()
            step_wall_times.append(now_wall)
            sim_time_s = float(supervisor.getTime())
            if max_sim_s is not None and sim_time_s >= max_sim_s:
                supervisor.simulationQuit(0)
                break

            cmd = manual_input.poll()
            if live_bridge is not None:
                for bcmd in live_bridge.poll_commands():
                    cname = bcmd.get("cmd")
                    if cname == "manual_input":
                        has_stick = (
                            abs(bcmd["vx_norm"]) > 1e-3
                            or abs(bcmd["vy_norm"]) > 1e-3
                            or abs(bcmd["vz_norm"]) > 1e-3
                            or abs(bcmd["yaw_norm"]) > 1e-3
                        )
                        spd = cfg.drone.max_horizontal_speed_mps * (
                            cfg.drone.boost_multiplier if bcmd["boost"] else 1.0
                        )
                        remote_manual_cmd = ManualCommand(
                            vx_body=bcmd["vx_norm"] * spd,
                            vy_body=bcmd["vy_norm"] * spd,
                            vz_world=bcmd["vz_norm"] * cfg.drone.max_vertical_speed_mps,
                            yaw_rate=bcmd["yaw_norm"] * cfg.drone.max_yaw_rate_radps,
                            boost_active=bcmd["boost"],
                        )
                        remote_manual_expire_wall = now_wall + 0.30
                        if has_stick and autopilot_active:
                            autopilot_active = False
                            print("[TrishulController] Browser manual input -> Switched mode -> MANUAL")
                    elif cname == "toggle_mode":
                        cmd.toggle_mode = True
                    elif cname == "set_mode":
                        want_auto = bcmd.get("mode") == "AUTOPILOT"
                        if want_auto != autopilot_active:
                            cmd.toggle_mode = True
                    elif cname == "set_trajectory":
                        new_traj = bcmd.get("trajectory")
                        if new_traj in ("urban_patrol", "figure_eight"):
                            ap_cfg = type(cfg.autopilot)(
                                **{**cfg.autopilot.__dict__, "trajectory_type": new_traj}
                            )
                            autopilot = AutopilotTrajectory(
                                config=ap_cfg,
                                home_xy=(cfg.environment.home_base[0], cfg.environment.home_base[1]),
                            )
                            print(f"[TrishulController] Switched trajectory -> {new_traj}")
                    elif cname == "toggle_pause":
                        cmd.toggle_pause = True
                    elif cname == "set_pause":
                        paused = bool(bcmd.get("paused", False))
                    elif cname == "reset":
                        cmd.reset_requested = True
                    elif cname == "trigger_blackout":
                        cmd.trigger_blackout = True
                    elif cname == "save_snapshot":
                        cmd.save_snapshot = True

            if cmd.toggle_mode:
                autopilot_active = not autopilot_active
                if autopilot_active:
                    autopilot.reset()
                print(f"[TrishulController] Switched mode -> {'AUTOPILOT' if autopilot_active else 'MANUAL'}")

            if cmd.toggle_pause:
                paused = not paused
                print(f"[TrishulController] Simulation {'PAUSED' if paused else 'RUNNING'}")

            if cmd.reset_requested:
                flight.reset_to_spawn()
                autopilot.reset()
                imu.reset_noise()
                if vo_estimator is not None:
                    vo_estimator.reset()
                if vio_estimator is not None:
                    vio_estimator.reset()
                gt_path_xy.clear()
                print("[TrishulController] Reset drone to Home Base")

            if cmd.trigger_blackout and vio_estimator is not None:
                if vio_estimator.trigger_manual_blackout(sim_time_s):
                    print(f"[TrishulController] Manual A2 Smoke Screen Blackout triggered at t={sim_time_s:.2f}s")

            if cmd.save_snapshot:
                snap_path = camera.save_snapshot()
                if snap_path is not None:
                    print(f"[TrishulController] Saved snapshot: {snap_path}")

            mode_label = "AUTOPILOT" if autopilot_active else "MANUAL"
            sim_state = "PAUSED" if paused else "RUNNING"

            if paused:
                # Hold hover cleanly while paused so Webots keeps UI & keyboard responsive
                flight.step_manual(ManualCommand(), dt_s)
                ap_status = "PAUSED"
            elif autopilot_active:
                target = autopilot.sample(dt_s)
                flight.step_autopilot(target, dt_s)
                ap_status = (
                    f"{autopilot.trajectory_type} | {target.phase_name} "
                    f"({target.progress_pct:.0f}%, loop #{autopilot.completed_loops})"
                )
            else:
                local_active = (
                    abs(cmd.vx_body) > 1e-6
                    or abs(cmd.vy_body) > 1e-6
                    or abs(cmd.vz_world) > 1e-6
                    or abs(cmd.yaw_rate) > 1e-6
                )
                effective_cmd = (
                    cmd
                    if local_active
                    else (remote_manual_cmd if now_wall <= remote_manual_expire_wall else cmd)
                )
                flight.step_manual(effective_cmd, dt_s)
                ap_status = "STANDBY (press M or AUTOPILOT)"

            # Non-blocking sensor acquisition at configured rates
            imu.poll(sim_time_s)
            cam_polled = camera.poll(sim_time_s)
            if vio_estimator is not None:
                if vo_estimator is not None and vo_estimator.latest is not None:
                    vio_estimator.set_vo_only_xy((vo_estimator.latest.est_x_m, vo_estimator.latest.est_y_m))
                if cam_polled is None and (vio_estimator.latest is not None and vio_estimator.latest.blackout_active):
                    vio_estimator.step_without_camera(sim_time_s)
            gt_snap = gt_recorder.record(sim_time_s, f"{sim_state}:{mode_label}")
            gt_path_xy.append((gt_snap.position_xyz[0], gt_snap.position_xyz[1]))

            sim_fps = 0.0
            if len(step_wall_times) >= 2:
                span = step_wall_times[-1] - step_wall_times[0]
                if span > 1e-9:
                    sim_fps = (len(step_wall_times) - 1) / span

            cam_stats_now = cam_monitor.stats()
            imu_stats_now = imu_monitor.stats()

            if live_bridge is not None:
                live_bridge.publish_step(
                    sim_time_s=sim_time_s,
                    mode_label=mode_label,
                    sim_state=sim_state,
                    movement_status=flight.movement_status,
                    autopilot_status=ap_status,
                    sim_fps=sim_fps,
                    camera_frame=camera.latest_frame,
                    camera_stats=cam_stats_now,
                    imu_sample=imu.latest_sample,
                    imu_stats=imu_stats_now,
                    vo_estimate=vo_estimator.latest if vo_estimator is not None else None,
                    vio_estimate=vio_estimator.latest if vio_estimator is not None else None,
                    sync_stats=vio_estimator.sync_stats if vio_estimator is not None else None,
                    blackout_events=vio_estimator.blackout_events if vio_estimator is not None else None,
                    ground_truth=gt_snap,
                )

            # Refresh diagnostic UI at configured display rate
            if ui.enabled and (now_wall - last_ui_wall_s) >= ui_period_s:
                last_ui_wall_s = now_wall
                ui.render(
                    sim_time_s=sim_time_s,
                    mode=mode_label,
                    movement_status=flight.movement_status,
                    autopilot_status=ap_status,
                    sim_status=sim_state,
                    sim_fps=sim_fps,
                    camera_frame=camera.latest_frame,
                    camera_stats=cam_stats_now,
                    imu_sample=imu.latest_sample,
                    imu_stats=imu_stats_now,
                    ground_truth=gt_snap,
                    vo_estimate=vo_estimator.latest if vo_estimator is not None else None,
                    vo_trajectory_xy=vo_estimator.trajectory_xy if vo_estimator is not None else None,
                    vio_estimate=vio_estimator.latest if vio_estimator is not None else None,
                    vio_trajectory_xy=vio_estimator.vio_trajectory_xy if vio_estimator is not None else None,
                    imu_only_trajectory_xy=vio_estimator.imu_only_trajectory_xy if vio_estimator is not None else None,
                    gt_trajectory_xy=gt_path_xy if vio_estimator is not None else None,
                )
    finally:
        cam_stats = cam_monitor.stats()
        imu_stats = imu_monitor.stats()
        vo_latest = vo_estimator.latest if vo_estimator is not None else None
        vio_latest = vio_estimator.latest if vio_estimator is not None else None
        extra_meta = {
            "camera_samples": cam_stats.sample_count,
            "camera_measured_sim_hz": round(cam_stats.measured_sim_hz, 2),
            "camera_measured_wall_hz": round(cam_stats.measured_wall_hz, 2),
            "camera_dropped_seq": cam_stats.dropped_seq_count,
            "camera_delayed_samples": cam_stats.delayed_sample_count,
            "imu_samples": imu_stats.sample_count,
            "imu_measured_sim_hz": round(imu_stats.measured_sim_hz, 2),
            "imu_measured_wall_hz": round(imu_stats.measured_wall_hz, 2),
            "vo_enabled": vo_estimator is not None,
            "vo_mean_processing_ms": (
                round(vo_estimator.mean_processing_ms, 3) if vo_estimator is not None else 0.0
            ),
            "vo_fps": round(vo_latest.vo_fps, 2) if vo_latest is not None else 0.0,
            "vo_final_rel_xy": (
                [round(vo_latest.est_x_m, 3), round(vo_latest.est_y_m, 3)]
                if vo_latest is not None
                else [0.0, 0.0]
            ),
            "vio_enabled": vio_estimator is not None,
        }
        if vio_estimator is not None:
            extra_meta["vio_mean_processing_ms"] = round(vio_estimator.mean_processing_ms, 3)
            extra_meta["vio_fps"] = round(vio_latest.effective_fps, 2) if vio_latest is not None else 0.0
            extra_meta["vio_final_xyz"] = (
                [round(v, 3) for v in vio_latest.pos_xyz_m] if vio_latest is not None else [0.0, 0.0, 0.0]
            )
            extra_meta["blackout_events"] = len(vio_estimator.blackout_events)
        write_session_metadata(
            PROJECT_ROOT / cfg.logging.session_meta_json,
            cfg,
            extra=extra_meta,
        )
        if live_bridge is not None:
            live_bridge.stop()
        if imu_logger is not None:
            imu_logger.close()
        if vo_estimator is not None:
            vo_estimator.close()
        if vio_estimator is not None:
            vio_estimator.close()
        gt_recorder.close()
        ui.close()


if __name__ == "__main__":
    main()
