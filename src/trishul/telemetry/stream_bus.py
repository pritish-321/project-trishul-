"""Transport-independent sensor stream bus.

Strictly limited to sensor topics (`/camera/image_raw` and `/imu/data`).
Ground Truth and GPS topics are explicitly forbidden on this bus so future VIO
consumers can never accidentally ingest privileged simulation pose data.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, DefaultDict, FrozenSet, List

from trishul.sensors.types import CameraFrame, ImuSample

ALLOWED_SENSOR_TOPICS: FrozenSet[str] = frozenset({"/camera/image_raw", "/imu/data"})
Subscriber = Callable[[Any], None]


class StreamBus:
    """In-process pub/sub bus mirroring ROS-style topic contracts without ROS 2."""

    def __init__(self) -> None:
        self._subscribers: DefaultDict[str, List[Subscriber]] = defaultdict(list)
        self._latest: dict[str, Any] = {}

    @staticmethod
    def _validate_topic(topic: str) -> None:
        if topic not in ALLOWED_SENSOR_TOPICS:
            raise ValueError(
                f"Topic '{topic}' is not allowed on the sensor StreamBus. "
                f"Allowed topics: {sorted(ALLOWED_SENSOR_TOPICS)}"
            )

    @staticmethod
    def _validate_payload(topic: str, message: Any) -> None:
        if topic == "/camera/image_raw" and not isinstance(message, CameraFrame):
            raise TypeError(f"Topic {topic} requires CameraFrame, got {type(message).__name__}")
        if topic == "/imu/data" and not isinstance(message, ImuSample):
            raise TypeError(f"Topic {topic} requires ImuSample, got {type(message).__name__}")

    def subscribe(self, topic: str, callback: Subscriber) -> None:
        self._validate_topic(topic)
        self._subscribers[topic].append(callback)

    def publish(self, topic: str, message: Any) -> None:
        self._validate_topic(topic)
        self._validate_payload(topic, message)
        self._latest[topic] = message
        for cb in self._subscribers.get(topic, ()):
            cb(message)

    def latest(self, topic: str) -> Any:
        self._validate_topic(topic)
        return self._latest.get(topic)
