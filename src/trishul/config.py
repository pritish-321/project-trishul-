"""Configuration loader and typed settings for Project Trishul (Phase 1 & 2)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "simulation.yaml"


@dataclass(frozen=True)
class SimulationConfig:
    basic_time_step_ms: int = 10
    real_time_factor: float = 1.0
    random_seed: int = 42
    headless: bool = False


@dataclass(frozen=True)
class EnvironmentConfig:
    world_file: str = "worlds/trishul_battlefield.wbt"
    size_x_m: float = 100.0
    size_y_m: float = 100.0
    terrain_resolution: int = 101
    max_elevation_m: float = 1.6
    num_buildings: int = 18
    num_craters: int = 8
    num_rubble_clusters: int = 26
    num_vegetation_patches: int = 22
    num_landmarks: int = 8
    home_base: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    texture_seed: int = 101


@dataclass(frozen=True)
class DroneConfig:
    def_name: str = "TRISHUL_DRONE"
    spawn_position: Tuple[float, float, float] = (0.0, 0.0, 8.0)
    spawn_yaw_rad: float = 0.0
    mass_kg: float = 1.5
    max_horizontal_speed_mps: float = 5.0
    boost_multiplier: float = 1.8
    max_vertical_speed_mps: float = 2.5
    max_yaw_rate_radps: float = 1.8
    max_horizontal_accel_mps2: float = 6.0
    min_altitude_m: float = 1.5
    max_altitude_m: float = 30.0
    hover_altitude_m: float = 8.0


@dataclass(frozen=True)
class AutopilotConfig:
    enabled_on_start: bool = False
    trajectory_type: str = "figure_eight"
    figure_eight_radius_x_m: float = 22.0
    figure_eight_radius_y_m: float = 14.0
    cruise_speed_mps: float = 3.5
    speed_modulation_amplitude: float = 0.35
    altitude_m: float = 8.0
    altitude_variation_m: float = 0.0
    loop_repeat: bool = True
    patrol_waypoints: Tuple[Tuple[float, float, float, float], ...] = (
        (0.0, 0.0, 8.0, 2.5),
        (18.0, 0.0, 8.0, 4.0),
        (24.0, 16.0, 9.5, 5.0),
        (0.0, 14.0, 8.0, 3.0),
        (-24.0, 10.0, 8.0, 4.5),
        (-24.0, -16.0, 8.0, 3.5),
        (12.0, -18.0, 9.0, 4.0),
        (0.0, 0.0, 8.0, 2.5),
    )


@dataclass(frozen=True)
class CameraConfig:
    device_name: str = "downward_camera"
    topic: str = "/camera/image_raw"
    width: int = 320
    height: int = 240
    fov_rad: float = 1.0472
    sampling_period_ms: int = 30
    pixel_format: str = "BGR8"
    save_snapshots: bool = False
    snapshot_dir: str = "logs/snapshots"


@dataclass(frozen=True)
class ImuNoiseConfig:
    enabled: bool = True
    seed: int = 42
    accel_noise_std_mps2: float = 0.04
    gyro_noise_std_radps: float = 0.005
    accel_bias_mps2: Tuple[float, float, float] = (0.02, -0.015, 0.03)
    gyro_bias_radps: Tuple[float, float, float] = (0.001, -0.0015, 0.0008)
    accel_bias_drift_rw_mps2_sqrt_s: float = 0.002
    gyro_bias_drift_rw_radps_sqrt_s: float = 0.0002


@dataclass(frozen=True)
class ImuConfig:
    accel_device_name: str = "imu_accel"
    gyro_device_name: str = "imu_gyro"
    topic: str = "/imu/data"
    sampling_period_ms: int = 10
    gravity_mps2: float = 9.81
    noise: ImuNoiseConfig = field(default_factory=ImuNoiseConfig)


@dataclass(frozen=True)
class LoggingConfig:
    log_dir: str = "logs"
    ground_truth_csv: str = "logs/ground_truth.csv"
    imu_csv: str = "logs/imu_data.csv"
    vo_csv: str = "logs/visual_odometry.csv"
    vio_csv: str = "logs/phase3/vio_odometry.csv"
    imu_only_csv: str = "logs/phase3/imu_only.csv"
    blackout_json: str = "logs/phase3/blackout_events.json"
    session_meta_json: str = "logs/session_meta.json"
    log_imu_csv: bool = True
    log_vo_csv: bool = True
    log_vio_csv: bool = True


@dataclass(frozen=True)
class VioConfig:
    enabled: bool = False
    accel_noise_std: float = 0.12
    gyro_noise_std: float = 0.015
    accel_bias_rw: float = 0.005
    gyro_bias_rw: float = 0.0005
    visual_vel_std_mps: float = 0.18
    visual_yaw_std_rad: float = 0.035
    gravity_gate_mps2: float = 1.2
    gravity_meas_std: float = 0.18
    vertical_vel_damping_std: float = 0.65
    mahalanobis_gate_normal: float = 16.0
    mahalanobis_gate_recovery: float = 25.0


@dataclass(frozen=True)
class BlackoutConfig:
    enabled: bool = False
    scheduled: bool = True
    start_time_s: float = 6.0
    duration_s: float = 3.0


@dataclass(frozen=True)
class VisualOdometryConfig:
    enabled: bool = True
    assumed_altitude_m: float = 8.0
    max_features: int = 180
    min_features: int = 45
    quality_level: float = 0.01
    min_distance_px: int = 10
    lk_win_size: int = 21
    lk_max_level: int = 3
    fb_max_error_px: float = 1.5
    ransac_reproj_thresh_px: float = 2.0
    min_inliers: int = 12
    min_inlier_ratio: float = 0.35
    max_step_translation_m: float = 1.5
    max_step_yaw_rad: float = 0.45
    min_image_std: float = 3.0


@dataclass(frozen=True)
class DiagnosticsConfig:
    enabled: bool = True
    window_name: str = "Project Trishul - Sensor & Visual Odometry Diagnostics"
    refresh_period_ms: int = 33
    display_scale: float = 1.5


@dataclass(frozen=True)
class LiveBridgeConfig:
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8765
    telemetry_hz: float = 20.0
    camera_hz: float = 15.0
    jpeg_quality: int = 70
    include_ground_truth: bool = True
    auth_token: str = ""
    allowed_origins: Tuple[str, ...] = (
        "https://project-trishul.vercel.app",
        "https://*-pritish-321s-projects.vercel.app",
        "http://127.0.0.1",
        "http://localhost",
        "https://127.0.0.1",
        "https://localhost",
    )


@dataclass(frozen=True)
class TrishulConfig:
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    environment: EnvironmentConfig = field(default_factory=EnvironmentConfig)
    drone: DroneConfig = field(default_factory=DroneConfig)
    autopilot: AutopilotConfig = field(default_factory=AutopilotConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    imu: ImuConfig = field(default_factory=ImuConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    visual_odometry: VisualOdometryConfig = field(default_factory=VisualOdometryConfig)
    vio: VioConfig = field(default_factory=VioConfig)
    blackout: BlackoutConfig = field(default_factory=BlackoutConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    live_bridge: LiveBridgeConfig = field(default_factory=LiveBridgeConfig)

    def validate(self) -> None:
        dt = self.simulation.basic_time_step_ms
        if dt <= 0:
            raise ValueError("simulation.basic_time_step_ms must be > 0")
        if self.environment.size_x_m <= 0 or self.environment.size_y_m <= 0:
            raise ValueError("environment size_x_m and size_y_m must be > 0")
        if self.camera.width <= 0 or self.camera.height <= 0:
            raise ValueError("camera dimensions must be > 0")
        if self.camera.sampling_period_ms < dt or self.camera.sampling_period_ms % dt != 0:
            raise ValueError(
                f"camera.sampling_period_ms ({self.camera.sampling_period_ms}) "
                f"must be a positive multiple of basic_time_step_ms ({dt})"
            )
        if self.imu.sampling_period_ms < dt or self.imu.sampling_period_ms % dt != 0:
            raise ValueError(
                f"imu.sampling_period_ms ({self.imu.sampling_period_ms}) "
                f"must be a positive multiple of basic_time_step_ms ({dt})"
            )
        if self.autopilot.trajectory_type not in ("figure_eight", "urban_patrol"):
            raise ValueError(
                f"Unsupported autopilot.trajectory_type: {self.autopilot.trajectory_type}"
            )
        if self.imu.noise.accel_noise_std_mps2 < 0 or self.imu.noise.gyro_noise_std_radps < 0:
            raise ValueError("IMU noise standard deviations must be >= 0")
        if self.visual_odometry.assumed_altitude_m <= 0:
            raise ValueError("visual_odometry.assumed_altitude_m must be > 0")
        if self.visual_odometry.min_inliers < 4:
            raise ValueError("visual_odometry.min_inliers must be >= 4")
        if self.blackout.duration_s <= 0:
            raise ValueError("blackout.duration_s must be > 0")
        if self.blackout.start_time_s < 0:
            raise ValueError("blackout.start_time_s must be >= 0")
        if not (1 <= self.live_bridge.port <= 65535):
            raise ValueError("live_bridge.port must be in 1..65535")
        if self.live_bridge.telemetry_hz <= 0 or self.live_bridge.camera_hz <= 0:
            raise ValueError("live_bridge telemetry_hz and camera_hz must be > 0")
        if not (10 <= self.live_bridge.jpeg_quality <= 100):
            raise ValueError("live_bridge.jpeg_quality must be in 10..100")


def _to_vec3(values: Any) -> Tuple[float, float, float]:
    if len(values) != 3:
        raise ValueError(f"Expected 3-element vector, got {values}")
    return (float(values[0]), float(values[1]), float(values[2]))


def load_config(path: str | Path | None = None) -> TrishulConfig:
    """Load and validate simulation configuration from YAML."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw: Dict[str, Any] = yaml.safe_load(handle) or {}

    sim_raw = raw.get("simulation", {})
    env_raw = raw.get("environment", {})
    drone_raw = raw.get("drone", {})
    ap_raw = raw.get("autopilot", {})
    cam_raw = raw.get("camera", {})
    imu_raw = raw.get("imu", {})
    noise_raw = imu_raw.get("noise", {})
    log_raw = raw.get("logging", {})
    vo_raw = raw.get("visual_odometry", {})
    vio_raw = raw.get("vio", {})
    blackout_raw = raw.get("blackout", {})
    diag_raw = raw.get("diagnostics", {})
    bridge_raw = raw.get("live_bridge", {})

    waypoints_raw: List[List[float]] = ap_raw.get("patrol_waypoints", [])
    waypoints = (
        tuple((float(w[0]), float(w[1]), float(w[2]), float(w[3])) for w in waypoints_raw)
        if waypoints_raw
        else AutopilotConfig.patrol_waypoints
    )

    cfg = TrishulConfig(
        simulation=SimulationConfig(**sim_raw),
        environment=EnvironmentConfig(
            world_file=str(env_raw.get("world_file", EnvironmentConfig.world_file)),
            size_x_m=float(env_raw.get("size_x_m", EnvironmentConfig.size_x_m)),
            size_y_m=float(env_raw.get("size_y_m", EnvironmentConfig.size_y_m)),
            terrain_resolution=int(
                env_raw.get("terrain_resolution", EnvironmentConfig.terrain_resolution)
            ),
            max_elevation_m=float(
                env_raw.get("max_elevation_m", EnvironmentConfig.max_elevation_m)
            ),
            num_buildings=int(env_raw.get("num_buildings", EnvironmentConfig.num_buildings)),
            num_craters=int(env_raw.get("num_craters", EnvironmentConfig.num_craters)),
            num_rubble_clusters=int(
                env_raw.get("num_rubble_clusters", EnvironmentConfig.num_rubble_clusters)
            ),
            num_vegetation_patches=int(
                env_raw.get(
                    "num_vegetation_patches", EnvironmentConfig.num_vegetation_patches
                )
            ),
            num_landmarks=int(env_raw.get("num_landmarks", EnvironmentConfig.num_landmarks)),
            home_base=_to_vec3(env_raw.get("home_base", EnvironmentConfig.home_base)),
            texture_seed=int(env_raw.get("texture_seed", EnvironmentConfig.texture_seed)),
        ),
        drone=DroneConfig(
            def_name=str(drone_raw.get("def_name", DroneConfig.def_name)),
            spawn_position=_to_vec3(
                drone_raw.get("spawn_position", DroneConfig.spawn_position)
            ),
            spawn_yaw_rad=float(drone_raw.get("spawn_yaw_rad", DroneConfig.spawn_yaw_rad)),
            mass_kg=float(drone_raw.get("mass_kg", DroneConfig.mass_kg)),
            max_horizontal_speed_mps=float(
                drone_raw.get(
                    "max_horizontal_speed_mps", DroneConfig.max_horizontal_speed_mps
                )
            ),
            boost_multiplier=float(
                drone_raw.get("boost_multiplier", DroneConfig.boost_multiplier)
            ),
            max_vertical_speed_mps=float(
                drone_raw.get("max_vertical_speed_mps", DroneConfig.max_vertical_speed_mps)
            ),
            max_yaw_rate_radps=float(
                drone_raw.get("max_yaw_rate_radps", DroneConfig.max_yaw_rate_radps)
            ),
            max_horizontal_accel_mps2=float(
                drone_raw.get(
                    "max_horizontal_accel_mps2", DroneConfig.max_horizontal_accel_mps2
                )
            ),
            min_altitude_m=float(
                drone_raw.get("min_altitude_m", DroneConfig.min_altitude_m)
            ),
            max_altitude_m=float(
                drone_raw.get("max_altitude_m", DroneConfig.max_altitude_m)
            ),
            hover_altitude_m=float(
                drone_raw.get("hover_altitude_m", DroneConfig.hover_altitude_m)
            ),
        ),
        autopilot=AutopilotConfig(
            enabled_on_start=bool(
                ap_raw.get("enabled_on_start", AutopilotConfig.enabled_on_start)
            ),
            trajectory_type=str(
                ap_raw.get("trajectory_type", AutopilotConfig.trajectory_type)
            ),
            figure_eight_radius_x_m=float(
                ap_raw.get(
                    "figure_eight_radius_x_m", AutopilotConfig.figure_eight_radius_x_m
                )
            ),
            figure_eight_radius_y_m=float(
                ap_raw.get(
                    "figure_eight_radius_y_m", AutopilotConfig.figure_eight_radius_y_m
                )
            ),
            cruise_speed_mps=float(
                ap_raw.get("cruise_speed_mps", AutopilotConfig.cruise_speed_mps)
            ),
            speed_modulation_amplitude=float(
                ap_raw.get(
                    "speed_modulation_amplitude",
                    AutopilotConfig.speed_modulation_amplitude,
                )
            ),
            altitude_m=float(ap_raw.get("altitude_m", AutopilotConfig.altitude_m)),
            altitude_variation_m=float(
                ap_raw.get("altitude_variation_m", AutopilotConfig.altitude_variation_m)
            ),
            loop_repeat=bool(ap_raw.get("loop_repeat", AutopilotConfig.loop_repeat)),
            patrol_waypoints=waypoints,
        ),
        camera=CameraConfig(**cam_raw),
        imu=ImuConfig(
            accel_device_name=str(
                imu_raw.get("accel_device_name", ImuConfig.accel_device_name)
            ),
            gyro_device_name=str(
                imu_raw.get("gyro_device_name", ImuConfig.gyro_device_name)
            ),
            topic=str(imu_raw.get("topic", ImuConfig.topic)),
            sampling_period_ms=int(
                imu_raw.get("sampling_period_ms", ImuConfig.sampling_period_ms)
            ),
            gravity_mps2=float(imu_raw.get("gravity_mps2", ImuConfig.gravity_mps2)),
            noise=ImuNoiseConfig(
                enabled=bool(noise_raw.get("enabled", ImuNoiseConfig.enabled)),
                seed=int(noise_raw.get("seed", ImuNoiseConfig.seed)),
                accel_noise_std_mps2=float(
                    noise_raw.get(
                        "accel_noise_std_mps2", ImuNoiseConfig.accel_noise_std_mps2
                    )
                ),
                gyro_noise_std_radps=float(
                    noise_raw.get(
                        "gyro_noise_std_radps", ImuNoiseConfig.gyro_noise_std_radps
                    )
                ),
                accel_bias_mps2=_to_vec3(
                    noise_raw.get("accel_bias_mps2", ImuNoiseConfig.accel_bias_mps2)
                ),
                gyro_bias_radps=_to_vec3(
                    noise_raw.get("gyro_bias_radps", ImuNoiseConfig.gyro_bias_radps)
                ),
                accel_bias_drift_rw_mps2_sqrt_s=float(
                    noise_raw.get(
                        "accel_bias_drift_rw_mps2_sqrt_s",
                        ImuNoiseConfig.accel_bias_drift_rw_mps2_sqrt_s,
                    )
                ),
                gyro_bias_drift_rw_radps_sqrt_s=float(
                    noise_raw.get(
                        "gyro_bias_drift_rw_radps_sqrt_s",
                        ImuNoiseConfig.gyro_bias_drift_rw_radps_sqrt_s,
                    )
                ),
            ),
        ),
        logging=LoggingConfig(**log_raw),
        visual_odometry=VisualOdometryConfig(**vo_raw),
        vio=VioConfig(**vio_raw),
        blackout=BlackoutConfig(**blackout_raw),
        diagnostics=DiagnosticsConfig(**diag_raw),
        live_bridge=LiveBridgeConfig(
            enabled=bool(bridge_raw.get("enabled", LiveBridgeConfig.enabled)),
            host=str(bridge_raw.get("host", LiveBridgeConfig.host)),
            port=int(bridge_raw.get("port", LiveBridgeConfig.port)),
            telemetry_hz=float(
                bridge_raw.get("telemetry_hz", LiveBridgeConfig.telemetry_hz)
            ),
            camera_hz=float(bridge_raw.get("camera_hz", LiveBridgeConfig.camera_hz)),
            jpeg_quality=int(
                bridge_raw.get("jpeg_quality", LiveBridgeConfig.jpeg_quality)
            ),
            include_ground_truth=bool(
                bridge_raw.get(
                    "include_ground_truth", LiveBridgeConfig.include_ground_truth
                )
            ),
            auth_token=str(bridge_raw.get("auth_token", LiveBridgeConfig.auth_token)),
            allowed_origins=tuple(
                str(o)
                for o in bridge_raw.get(
                    "allowed_origins", LiveBridgeConfig.allowed_origins
                )
            ),
        ),
    )
    cfg.validate()
    return cfg
