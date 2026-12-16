"""Pinhole camera intrinsics derived strictly from Webots Camera configuration."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from trishul.config import CameraConfig


@dataclass(frozen=True)
class CameraCalibration:
    """Intrinsic camera parameters for `/camera/image_raw`."""

    width: int
    height: int
    fov_rad: float
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_camera_config(cls, cfg: CameraConfig) -> "CameraCalibration":
        if cfg.width <= 0 or cfg.height <= 0:
            raise ValueError("Camera width and height must be positive")
        if not (0.05 < cfg.fov_rad < math.pi - 0.05):
            raise ValueError(f"Camera fov_rad out of valid pinhole range: {cfg.fov_rad}")

        # Webots `Camera.fieldOfView` defines horizontal field of view for square pixels.
        fx = (0.5 * cfg.width) / math.tan(0.5 * cfg.fov_rad)
        fy = fx
        cx = 0.5 * cfg.width
        cy = 0.5 * cfg.height
        return cls(
            width=cfg.width,
            height=cfg.height,
            fov_rad=cfg.fov_rad,
            fx=float(fx),
            fy=float(fy),
            cx=float(cx),
            cy=float(cy),
        )

    @property
    def K(self) -> np.ndarray:
        """3x3 camera intrinsic matrix."""
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
