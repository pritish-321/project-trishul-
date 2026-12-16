"""Sampling rate measurement and missing/delayed sample detection."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional


@dataclass(frozen=True)
class StreamStats:
    topic: str
    sample_count: int
    last_seq: int
    last_timestamp_sim: float
    measured_sim_hz: float
    measured_wall_hz: float
    dropped_seq_count: int
    delayed_sample_count: int


class StreamRateMonitor:
    """Tracks actual sampling rates (sim-time and wall-clock) and sequence integrity."""

    def __init__(
        self,
        topic: str,
        expected_period_s: float,
        window_size: int = 60,
        delay_tolerance_factor: float = 1.5,
    ) -> None:
        self._topic = topic
        self._expected_period_s = expected_period_s
        self._delay_threshold_s = expected_period_s * delay_tolerance_factor
        self._sim_times: Deque[float] = deque(maxlen=window_size)
        self._wall_times: Deque[float] = deque(maxlen=window_size)
        self._count = 0
        self._last_seq = 0
        self._last_sim_t = 0.0
        self._dropped_count = 0
        self._delayed_count = 0

    def record(self, seq: int, timestamp_sim: float, wall_time_s: float) -> None:
        if self._count > 0:
            if seq > self._last_seq + 1:
                self._dropped_count += seq - (self._last_seq + 1)
            dt_sim = timestamp_sim - self._last_sim_t
            if dt_sim > self._delay_threshold_s:
                self._delayed_count += 1

        self._count += 1
        self._last_seq = seq
        self._last_sim_t = timestamp_sim
        self._sim_times.append(timestamp_sim)
        self._wall_times.append(wall_time_s)

    def _compute_hz(self, stamps: Deque[float]) -> float:
        if len(stamps) < 2:
            return 0.0
        span = stamps[-1] - stamps[0]
        if span <= 1e-9:
            return 0.0
        return (len(stamps) - 1) / span

    def stats(self) -> StreamStats:
        return StreamStats(
            topic=self._topic,
            sample_count=self._count,
            last_seq=self._last_seq,
            last_timestamp_sim=self._last_sim_t,
            measured_sim_hz=self._compute_hz(self._sim_times),
            measured_wall_hz=self._compute_hz(self._wall_times),
            dropped_seq_count=self._dropped_count,
            delayed_sample_count=self._delayed_count,
        )
