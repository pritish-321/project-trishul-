from dataclasses import fields
from pathlib import Path
import sys

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from trishul.sensors.types import CameraFrame, ImuSample
from trishul.telemetry.stream_bus import ALLOWED_SENSOR_TOPICS, StreamBus


def test_stream_bus_rejects_ground_truth_and_gps_topics():
    bus = StreamBus()
    assert ALLOWED_SENSOR_TOPICS == frozenset({"/camera/image_raw", "/imu/data"})

    for forbidden in ("/ground_truth", "/gt/pose", "/gps/fix", "/odom"):
        with pytest.raises(ValueError):
            bus.subscribe(forbidden, lambda _: None)
        with pytest.raises(ValueError):
            bus.publish(forbidden, {})


def test_sensor_dataclasses_contain_no_ground_truth_fields():
    forbidden_names = {"x", "y", "z", "position", "pose", "orientation", "roll", "pitch", "yaw", "gps"}
    cam_fields = {f.name.lower() for f in fields(CameraFrame)}
    imu_fields = {f.name.lower() for f in fields(ImuSample)}

    assert cam_fields.isdisjoint(forbidden_names)
    assert imu_fields.isdisjoint(forbidden_names)


def test_proto_and_world_contain_no_gps_device():
    proto_text = (PROJECT_ROOT / "protos" / "TrishulDrone.proto").read_text(encoding="utf-8")
    assert "GPS {" not in proto_text

    world_path = PROJECT_ROOT / "worlds" / "trishul_battlefield.wbt"
    if world_path.exists():
        world_text = world_path.read_text(encoding="utf-8")
        assert "GPS {" not in world_text
