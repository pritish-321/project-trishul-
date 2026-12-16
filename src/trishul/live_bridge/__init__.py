"""Real-time local telemetry bridge for Project Trishul Webots simulations."""

from trishul.live_bridge.bridge import LiveTelemetryBridge
from trishul.live_bridge.serializer import (
    encode_camera_jpeg,
    extract_world_geometry,
    serialize_hello,
    serialize_telemetry_step,
)
from trishul.live_bridge.types import CAMERA_BINARY_MAGIC, LIVE_SCHEMA_VERSION

__all__ = [
    "CAMERA_BINARY_MAGIC",
    "LIVE_SCHEMA_VERSION",
    "LiveTelemetryBridge",
    "encode_camera_jpeg",
    "extract_world_geometry",
    "serialize_hello",
    "serialize_telemetry_step",
]
