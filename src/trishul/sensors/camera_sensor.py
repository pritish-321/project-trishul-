"""Downward-facing virtual camera driver publishing `/camera/image_raw`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from trishul.config import CameraConfig
from trishul.sensors.types import CameraFrame
from trishul.telemetry.stream_bus import StreamBus


class CameraSensor:
    """Acquires frames from Webots Camera at `sampling_period_ms` without blocking IMU."""

    def __init__(
        self,
        device: Any,
        config: CameraConfig,
        bus: StreamBus,
        snapshot_root: Optional[Path] = None,
    ) -> None:
        self._device = device
        self._cfg = config
        self._bus = bus
        self._seq = 0
        self._last_sample_time_s: Optional[float] = None
        self._latest_frame: Optional[CameraFrame] = None
        self._snapshot_dir = (
            snapshot_root if snapshot_root is not None else Path(config.snapshot_dir)
        )

        self._device.enable(self._cfg.sampling_period_ms)

    @property
    def topic(self) -> str:
        return self._cfg.topic

    @property
    def latest_frame(self) -> Optional[CameraFrame]:
        return self._latest_frame

    @property
    def sampling_period_s(self) -> float:
        return self._cfg.sampling_period_ms / 1000.0

    def is_due(self, sim_time_s: float) -> bool:
        if self._last_sample_time_s is None:
            return True
        return (sim_time_s - self._last_sample_time_s) >= (self.sampling_period_s - 1e-6)

    def poll(self, sim_time_s: float) -> Optional[CameraFrame]:
        """Poll Webots Camera if sampling period has elapsed and publish `/camera/image_raw`."""
        if not self.is_due(sim_time_s):
            return None

        raw_bytes = self._device.getImage()
        if raw_bytes is None:
            return None

        width = int(self._device.getWidth())
        height = int(self._device.getHeight())
        fov = float(self._device.getFov()) if hasattr(self._device, "getFov") else self._cfg.fov_rad

        bgra = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, 4))
        bgr = np.ascontiguousarray(bgra[:, :, :3])

        self._seq += 1
        self._last_sample_time_s = sim_time_s
        frame = CameraFrame(
            timestamp_sim=sim_time_s,
            seq=self._seq,
            width=width,
            height=height,
            pixel_format=self._cfg.pixel_format,
            data=bgr,
            fov_rad=fov,
        )
        self._latest_frame = frame
        self._bus.publish(self._cfg.topic, frame)

        if self._cfg.save_snapshots and (self._seq % 30 == 0):
            self.save_snapshot(frame)

        return frame

    def save_snapshot(self, frame: Optional[CameraFrame] = None) -> Optional[Path]:
        """Save a single diagnostic camera frame to disk on demand."""
        target = frame if frame is not None else self._latest_frame
        if target is None:
            return None
        self._snapshot_dir.mkdir(parents=True, exist_ok=True)
        out_path = self._snapshot_dir / f"cam_seq_{target.seq:06d}_{target.timestamp_sim:.3f}s.png"
        cv2.imwrite(str(out_path), target.data)
        return out_path
