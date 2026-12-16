"""Timestamp-based synchronization between ~33.33 Hz camera and ~100 Hz IMU streams."""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Optional

from trishul.sensors.types import CameraFrame, ImuSample
from trishul.visual_inertial.types import SyncStats, SyncedBatch


class CameraImuSynchronizer:
    """Orders and slices `/imu/data` samples between consecutive camera/tick timestamps.

    Guarantees:
    - Never processes the same IMU measurement twice.
    - Detects duplicate, out-of-order, and missing IMU gaps using simulation timestamps.
    - Never relies on wall-clock time for sensor association.
    """

    def __init__(
        self,
        expected_imu_period_s: float = 0.01,
        expected_cam_period_s: float = 0.03,
        max_buffer_len: int = 2000,
    ) -> None:
        self._exp_imu_dt = max(float(expected_imu_period_s), 1e-4)
        self._exp_cam_dt = max(float(expected_cam_period_s), 1e-4)
        self._imu_gap_thresh = self._exp_imu_dt * 1.8
        self._cam_gap_thresh = self._exp_cam_dt * 1.8

        self._imu_buffer: Deque[ImuSample] = deque(maxlen=max_buffer_len)
        self._last_ingested_imu_t: Optional[float] = None
        self._last_consumed_imu_t: Optional[float] = None
        self._last_consumed_imu_seq: int = 0
        self._last_cam_t: Optional[float] = None
        self._last_cam_seq: int = 0
        self._last_batch_t: Optional[float] = None

        self._cam_seen = 0
        self._imu_consumed = 0
        self._dropped_cam = 0
        self._missing_imu_gaps = 0
        self._out_of_order_imu = 0
        self._dup_imu = 0
        self._max_imu_dt = 0.0
        self._sync_errors = 0

    def reset(self) -> None:
        self._imu_buffer.clear()
        self._last_ingested_imu_t = None
        self._last_consumed_imu_t = None
        self._last_consumed_imu_seq = 0
        self._last_cam_t = None
        self._last_cam_seq = 0
        self._last_batch_t = None
        self._cam_seen = 0
        self._imu_consumed = 0
        self._dropped_cam = 0
        self._missing_imu_gaps = 0
        self._out_of_order_imu = 0
        self._dup_imu = 0
        self._max_imu_dt = 0.0
        self._sync_errors = 0

    def push_imu(self, sample: ImuSample) -> bool:
        """Buffer an incoming IMU sample; reject duplicates and insert out-of-order samples safely."""
        if sample is None or sample.timestamp_sim != sample.timestamp_sim:
            self._sync_errors += 1
            return False

        t = float(sample.timestamp_sim)
        if self._last_consumed_imu_t is not None and t <= self._last_consumed_imu_t + 1e-9:
            # Too late or already consumed past this timestamp
            if t == self._last_consumed_imu_t and sample.seq == self._last_consumed_imu_seq:
                self._dup_imu += 1
            else:
                self._out_of_order_imu += 1
                self._sync_errors += 1
            return False

        for existing in self._imu_buffer:
            if abs(existing.timestamp_sim - t) <= 1e-9 or existing.seq == sample.seq:
                self._dup_imu += 1
                return False

        if self._last_ingested_imu_t is not None:
            dt = t - self._last_ingested_imu_t
            if dt < 0.0:
                self._out_of_order_imu += 1
            else:
                self._max_imu_dt = max(self._max_imu_dt, dt)
                if dt > self._imu_gap_thresh:
                    self._missing_imu_gaps += 1
        self._last_ingested_imu_t = max(t, self._last_ingested_imu_t or t)

        # Insert sorted by simulation timestamp
        if not self._imu_buffer or t >= self._imu_buffer[-1].timestamp_sim:
            self._imu_buffer.append(sample)
        else:
            items = list(self._imu_buffer)
            items.append(sample)
            items.sort(key=lambda s: s.timestamp_sim)
            self._imu_buffer = deque(items, maxlen=self._imu_buffer.maxlen)
        return True

    def stats(self) -> SyncStats:
        return SyncStats(
            camera_frames_seen=self._cam_seen,
            imu_samples_consumed=self._imu_consumed,
            dropped_camera_frames=self._dropped_cam,
            missing_imu_gaps=self._missing_imu_gaps,
            out_of_order_imu=self._out_of_order_imu,
            duplicate_imu_rejected=self._dup_imu,
            max_imu_dt_s=self._max_imu_dt,
            sync_errors=self._sync_errors,
        )

    def _drain_imu_up_to(self, target_t: float) -> List[ImuSample]:
        drained: List[ImuSample] = []
        while self._imu_buffer and self._imu_buffer[0].timestamp_sim <= target_t + 1e-9:
            sample = self._imu_buffer.popleft()
            if (
                self._last_consumed_imu_t is not None
                and sample.timestamp_sim <= self._last_consumed_imu_t + 1e-9
            ):
                self._dup_imu += 1
                continue
            self._last_consumed_imu_t = sample.timestamp_sim
            self._last_consumed_imu_seq = sample.seq
            self._imu_consumed += 1
            drained.append(sample)
        return drained

    def step_camera(self, frame: CameraFrame) -> SyncedBatch:
        """Consume all IMU samples up to `frame.timestamp_sim` and pair with `frame`."""
        if frame is None or frame.timestamp_sim != frame.timestamp_sim:
            self._sync_errors += 1
            raise ValueError("Invalid CameraFrame timestamp")

        t = float(frame.timestamp_sim)
        if self._last_cam_t is not None:
            if frame.seq > self._last_cam_seq + 1:
                self._dropped_cam += frame.seq - (self._last_cam_seq + 1)
            if (t - self._last_cam_t) > self._cam_gap_thresh:
                self._sync_errors += 1

        self._cam_seen += 1
        self._last_cam_t = t
        self._last_cam_seq = frame.seq

        dt_batch = 0.0 if self._last_batch_t is None else max(t - self._last_batch_t, 0.0)
        self._last_batch_t = t

        imus = self._drain_imu_up_to(t)
        return SyncedBatch(
            timestamp_sim=t,
            camera_frame=frame,
            imu_samples=tuple(imus),
            dt_since_last_s=dt_batch,
            sync_stats=self.stats(),
        )

    def step_imu_tick(self, target_sim_time_s: float) -> Optional[SyncedBatch]:
        """Drain buffered IMU samples up to `target_sim_time_s` when no camera frame is delivered."""
        if not self._imu_buffer:
            return None
        imus = self._drain_imu_up_to(float(target_sim_time_s))
        if not imus:
            return None
        t = imus[-1].timestamp_sim
        dt_batch = 0.0 if self._last_batch_t is None else max(t - self._last_batch_t, 0.0)
        self._last_batch_t = t
        return SyncedBatch(
            timestamp_sim=t,
            camera_frame=None,
            imu_samples=tuple(imus),
            dt_since_last_s=dt_batch,
            sync_stats=self.stats(),
        )
