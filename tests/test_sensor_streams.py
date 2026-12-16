from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from trishul.config import CameraConfig
from trishul.sensors import CameraFrame, CameraSensor
from trishul.telemetry import StreamBus, StreamRateMonitor


class _FakeWebotsCamera:
    def __init__(self, width: int = 320, height: int = 240) -> None:
        self._w = width
        self._h = height
        self.enabled_period = None
        self._frame_idx = 0

    def enable(self, period_ms: int) -> None:
        self.enabled_period = period_ms

    def getWidth(self) -> int:
        return self._w

    def getHeight(self) -> int:
        return self._h

    def getFov(self) -> float:
        return 1.0472

    def getImage(self) -> bytes:
        self._frame_idx += 1
        arr = np.full((self._h, self._w, 4), self._frame_idx % 255, dtype=np.uint8)
        arr[:, :, 3] = 255
        return arr.tobytes()


def test_camera_sensor_sampling_and_bus():
    bus = StreamBus()
    received: list[CameraFrame] = []
    bus.subscribe("/camera/image_raw", received.append)

    cam_cfg = CameraConfig(sampling_period_ms=30)
    cam = CameraSensor(_FakeWebotsCamera(), cam_cfg, bus)

    # At 0.00, 0.01, 0.02 -> only 0.00 should publish
    assert cam.poll(0.00) is not None
    assert cam.poll(0.01) is None
    assert cam.poll(0.02) is None
    assert cam.poll(0.03) is not None

    assert len(received) == 2
    assert received[0].seq == 1
    assert received[1].seq == 2
    assert received[1].data.shape == (240, 320, 3)
    assert received[1].pixel_format == "BGR8"


def test_rate_monitor_detects_rate_and_gaps():
    mon = StreamRateMonitor("/imu/data", expected_period_s=0.01, window_size=20)
    for i in range(1, 11):
        mon.record(seq=i, timestamp_sim=i * 0.01, wall_time_s=i * 0.01)
    # Introduce a dropped sequence (11 skipped) and a delayed timestamp (+0.03s)
    mon.record(seq=12, timestamp_sim=0.13, wall_time_s=0.13)

    stats = mon.stats()
    assert stats.sample_count == 11
    assert stats.dropped_seq_count == 1
    assert stats.delayed_sample_count == 1
    assert 75.0 < stats.measured_sim_hz < 105.0
