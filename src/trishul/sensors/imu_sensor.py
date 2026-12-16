"""Virtual IMU (Accelerometer + Gyroscope) driver publishing `/imu/data`."""

from __future__ import annotations

from typing import Any, Optional, Tuple

from trishul.config import ImuConfig
from trishul.sensors.noise_model import ImuNoiseModel
from trishul.sensors.types import ImuSample, SensorStatus
from trishul.telemetry.stream_bus import StreamBus


def _safe_vec3(values: Any) -> Tuple[float, float, float]:
    return (float(values[0]), float(values[1]), float(values[2]))


class ImuSensor:
    """Reads Webots Accelerometer and Gyroscope at ~100 Hz and publishes `/imu/data`.

    Gravity & Coordinate Convention:
    - Webots WorldInfo is configured with `coordinateSystem "ENU"`.
    - Both `Accelerometer` and `Gyro` are mounted in the drone body FLU frame
      (+X forward, +Y left, +Z up).
    - Webots Accelerometer outputs *proper acceleration* in m/s^2:
        a_meas = R_wb^T * (a_world - g_world)
      where g_world = [0, 0, -9.81] in ENU. During stationary hover, a_meas reads
      approximately [0, 0, +9.81] m/s^2. We preserve this physical convention and
      never subtract or double-count gravity.
    """

    def __init__(
        self,
        accel_device: Any,
        gyro_device: Any,
        config: ImuConfig,
        bus: StreamBus,
        noise_model: Optional[ImuNoiseModel] = None,
    ) -> None:
        self._accel = accel_device
        self._gyro = gyro_device
        self._cfg = config
        self._bus = bus
        self._noise = noise_model if noise_model is not None else ImuNoiseModel(config.noise)
        self._seq = 0
        self._last_sample_time_s: Optional[float] = None
        self._latest_sample: Optional[ImuSample] = None

        self._accel.enable(self._cfg.sampling_period_ms)
        self._gyro.enable(self._cfg.sampling_period_ms)

    @property
    def topic(self) -> str:
        return self._cfg.topic

    @property
    def latest_sample(self) -> Optional[ImuSample]:
        return self._latest_sample

    @property
    def noise_model(self) -> ImuNoiseModel:
        return self._noise

    @property
    def sampling_period_s(self) -> float:
        return self._cfg.sampling_period_ms / 1000.0

    def reset_noise(self) -> None:
        self._noise.reset()

    def is_due(self, sim_time_s: float) -> bool:
        if self._last_sample_time_s is None:
            return True
        return (sim_time_s - self._last_sample_time_s) >= (self.sampling_period_s - 1e-6)

    def poll(self, sim_time_s: float) -> Optional[ImuSample]:
        """Read accelerometer & gyroscope, apply noise/bias layer, and publish `/imu/data`."""
        if not self.is_due(sim_time_s):
            return None

        raw_accel_vals = self._accel.getValues()
        raw_gyro_vals = self._gyro.getValues()
        if raw_accel_vals is None or raw_gyro_vals is None:
            return None

        raw_accel = _safe_vec3(raw_accel_vals)
        raw_gyro = _safe_vec3(raw_gyro_vals)

        if any(v != v for v in raw_accel + raw_gyro):
            return None

        dt_s = (
            self.sampling_period_s
            if self._last_sample_time_s is None
            else max(sim_time_s - self._last_sample_time_s, 0.0)
        )
        corrupted = self._noise.apply(raw_accel, raw_gyro, dt_s)
        status = SensorStatus.NOISY if self._noise.enabled else SensorStatus.OK

        self._seq += 1
        self._last_sample_time_s = sim_time_s
        sample = ImuSample(
            timestamp_sim=sim_time_s,
            seq=self._seq,
            accel_xyz=corrupted.accel_noisy,
            gyro_xyz=corrupted.gyro_noisy,
            status=status,
            raw_accel_xyz=raw_accel,
            raw_gyro_xyz=raw_gyro,
        )
        self._latest_sample = sample
        self._bus.publish(self._cfg.topic, sample)
        return sample
