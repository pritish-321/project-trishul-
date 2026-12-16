from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trishul.config import ImuConfig, ImuNoiseConfig
from trishul.sensors import ImuNoiseModel, ImuSensor, SensorStatus
from trishul.telemetry import StreamBus


class _FakeVecDevice:
    def __init__(self, values):
        self.values = values
        self.enabled_period = None

    def enable(self, period_ms: int) -> None:
        self.enabled_period = period_ms

    def getValues(self):
        return self.values


def test_imu_noise_is_deterministic_for_seed():
    cfg = ImuNoiseConfig(enabled=True, seed=123)
    m1 = ImuNoiseModel(cfg)
    m2 = ImuNoiseModel(cfg)

    for _ in range(10):
        r1 = m1.apply((0.0, 0.0, 9.81), (0.0, 0.0, 0.0), 0.01)
        r2 = m2.apply((0.0, 0.0, 9.81), (0.0, 0.0, 0.0), 0.01)
        assert r1.accel_noisy == r2.accel_noisy
        assert r1.gyro_noisy == r2.gyro_noisy


def test_imu_preserves_proper_acceleration_gravity_and_raw_values():
    bus = StreamBus()
    cfg = ImuConfig(
        sampling_period_ms=10,
        noise=ImuNoiseConfig(
            enabled=True,
            seed=42,
            accel_noise_std_mps2=0.05,
            gyro_noise_std_radps=0.005,
            accel_bias_mps2=(0.1, -0.1, 0.2),
            gyro_bias_radps=(0.01, 0.0, -0.01),
        ),
    )
    accel = _FakeVecDevice([0.0, 0.0, 9.81])
    gyro = _FakeVecDevice([0.0, 0.0, 0.5])
    imu = ImuSensor(accel, gyro, cfg, bus)

    samples = [imu.poll(i * 0.01) for i in range(50)]
    assert all(s is not None for s in samples)
    assert samples[0].status == SensorStatus.NOISY
    assert samples[0].raw_accel_xyz == (0.0, 0.0, 9.81)
    assert samples[0].raw_gyro_xyz == (0.0, 0.0, 0.5)

    mean_az = float(np.mean([s.accel_xyz[2] for s in samples]))
    # Proper accel 9.81 + bias 0.20 = ~10.01
    assert 9.85 < mean_az < 10.18
