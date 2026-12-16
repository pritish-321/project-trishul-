"""Configurable sensor noise, bias, and random-walk drift model for the virtual IMU."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

from trishul.config import ImuNoiseConfig


@dataclass(frozen=True)
class ImuCorruptedReading:
    accel_noisy: Tuple[float, float, float]
    gyro_noisy: Tuple[float, float, float]
    accel_bias_current: Tuple[float, float, float]
    gyro_bias_current: Tuple[float, float, float]


class ImuNoiseModel:
    """Applies Gaussian white noise, constant bias, and random-walk bias drift."""

    def __init__(self, config: ImuNoiseConfig) -> None:
        self._cfg = config
        self._rng = np.random.default_rng(config.seed)
        self._accel_bias = np.array(config.accel_bias_mps2, dtype=np.float64)
        self._gyro_bias = np.array(config.gyro_bias_radps, dtype=np.float64)

    def reset(self) -> None:
        """Reset RNG and bias states to configured turn-on values."""
        self._rng = np.random.default_rng(self._cfg.seed)
        self._accel_bias = np.array(self._cfg.accel_bias_mps2, dtype=np.float64)
        self._gyro_bias = np.array(self._cfg.gyro_bias_radps, dtype=np.float64)

    @property
    def enabled(self) -> bool:
        return self._cfg.enabled

    @property
    def current_accel_bias(self) -> Tuple[float, float, float]:
        return (float(self._accel_bias[0]), float(self._accel_bias[1]), float(self._accel_bias[2]))

    @property
    def current_gyro_bias(self) -> Tuple[float, float, float]:
        return (float(self._gyro_bias[0]), float(self._gyro_bias[1]), float(self._gyro_bias[2]))

    def apply(
        self,
        raw_accel: Tuple[float, float, float],
        raw_gyro: Tuple[float, float, float],
        dt_s: float,
    ) -> ImuCorruptedReading:
        """Apply noise + bias + bias random walk to ideal simulator IMU readings."""
        accel_arr = np.array(raw_accel, dtype=np.float64)
        gyro_arr = np.array(raw_gyro, dtype=np.float64)

        if not self._cfg.enabled:
            return ImuCorruptedReading(
                accel_noisy=(float(accel_arr[0]), float(accel_arr[1]), float(accel_arr[2])),
                gyro_noisy=(float(gyro_arr[0]), float(gyro_arr[1]), float(gyro_arr[2])),
                accel_bias_current=(0.0, 0.0, 0.0),
                gyro_bias_current=(0.0, 0.0, 0.0),
            )

        sqrt_dt = np.sqrt(max(dt_s, 0.0))
        if sqrt_dt > 0.0:
            if self._cfg.accel_bias_drift_rw_mps2_sqrt_s > 0.0:
                self._accel_bias += self._rng.normal(
                    0.0,
                    self._cfg.accel_bias_drift_rw_mps2_sqrt_s * sqrt_dt,
                    size=3,
                )
            if self._cfg.gyro_bias_drift_rw_radps_sqrt_s > 0.0:
                self._gyro_bias += self._rng.normal(
                    0.0,
                    self._cfg.gyro_bias_drift_rw_radps_sqrt_s * sqrt_dt,
                    size=3,
                )

        accel_noise = (
            self._rng.normal(0.0, self._cfg.accel_noise_std_mps2, size=3)
            if self._cfg.accel_noise_std_mps2 > 0.0
            else np.zeros(3, dtype=np.float64)
        )
        gyro_noise = (
            self._rng.normal(0.0, self._cfg.gyro_noise_std_radps, size=3)
            if self._cfg.gyro_noise_std_radps > 0.0
            else np.zeros(3, dtype=np.float64)
        )

        noisy_accel = accel_arr + self._accel_bias + accel_noise
        noisy_gyro = gyro_arr + self._gyro_bias + gyro_noise

        return ImuCorruptedReading(
            accel_noisy=(float(noisy_accel[0]), float(noisy_accel[1]), float(noisy_accel[2])),
            gyro_noisy=(float(noisy_gyro[0]), float(noisy_gyro[1]), float(noisy_gyro[2])),
            accel_bias_current=self.current_accel_bias,
            gyro_bias_current=self.current_gyro_bias,
        )
