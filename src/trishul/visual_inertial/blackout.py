"""Software-only A2 Smoke Screen Blackout simulator.

SAFETY GUARANTEE:
Operates exclusively by gating virtual `CameraFrame` objects inside the software
VIO pipeline. Never touches Webots physical devices, Windows settings, or webcam drivers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from trishul.config import BlackoutConfig
from trishul.sensors.types import CameraFrame
from trishul.visual_inertial.types import BlackoutEvent


@dataclass(frozen=True)
class BlackoutGateResult:
    frame_delivered: Optional[CameraFrame]
    blackout_active: bool
    just_started: bool
    just_ended: bool
    elapsed_s: float
    remaining_s: float


class BlackoutSimulator:
    """Suppresses virtual camera frames delivered to VIO for configurable durations."""

    def __init__(self, config: BlackoutConfig) -> None:
        self._cfg = config
        self._active = False
        self._scheduled_triggered = False
        self._start_t: Optional[float] = None
        self._end_t: Optional[float] = None
        self._suppressed_count = 0
        self._events: List[BlackoutEvent] = []
        self._active_event_idx: Optional[int] = None

    @property
    def active(self) -> bool:
        return self._active

    @property
    def events(self) -> List[BlackoutEvent]:
        return list(self._events)

    def reset(self) -> None:
        self._active = False
        self._scheduled_triggered = False
        self._start_t = None
        self._end_t = None
        self._suppressed_count = 0
        self._events.clear()
        self._active_event_idx = None

    def trigger_manual(self, sim_time_s: float) -> bool:
        """Start a manual blackout of `duration_s` if not already active."""
        if not self._cfg.enabled or self._active:
            return False
        self._begin(sim_time_s, source="MANUAL_HOTKEY")
        return True

    def _begin(self, sim_time_s: float, source: str) -> None:
        self._active = True
        self._start_t = float(sim_time_s)
        self._end_t = self._start_t + float(self._cfg.duration_s)
        self._suppressed_count = 0
        ev = BlackoutEvent(
            event_id=len(self._events) + 1,
            trigger_source=source,
            start_time_sim=self._start_t,
            expected_end_time_sim=self._end_t,
        )
        self._events.append(ev)
        self._active_event_idx = len(self._events) - 1

    def _finish(self, sim_time_s: float) -> None:
        if self._active_event_idx is not None:
            ev = self._events[self._active_event_idx]
            self._events[self._active_event_idx] = BlackoutEvent(
                event_id=ev.event_id,
                trigger_source=ev.trigger_source,
                start_time_sim=ev.start_time_sim,
                expected_end_time_sim=ev.expected_end_time_sim,
                actual_end_time_sim=float(sim_time_s),
                suppressed_frames=self._suppressed_count,
            )
        self._active = False
        self._active_event_idx = None

    def update_recovery_metrics(
        self,
        recovery_time_s: float,
        recovery_frames: int,
        pre_sigma_xy_m: float,
        post_sigma_xy_m: float,
        correction_norm_m: float,
    ) -> None:
        if not self._events:
            return
        idx = len(self._events) - 1
        ev = self._events[idx]
        if ev.recovery_time_s is not None:
            return
        self._events[idx] = BlackoutEvent(
            event_id=ev.event_id,
            trigger_source=ev.trigger_source,
            start_time_sim=ev.start_time_sim,
            expected_end_time_sim=ev.expected_end_time_sim,
            actual_end_time_sim=ev.actual_end_time_sim,
            suppressed_frames=ev.suppressed_frames,
            recovery_time_s=recovery_time_s,
            recovery_frames=recovery_frames,
            pre_recovery_sigma_xy_m=pre_sigma_xy_m,
            post_recovery_sigma_xy_m=post_sigma_xy_m,
            correction_norm_m=correction_norm_m,
        )

    def gate(self, sim_time_s: float, frame: Optional[CameraFrame]) -> BlackoutGateResult:
        """Advance blackout state to `sim_time_s` and suppress `frame` if blacked out."""
        t = float(sim_time_s)
        just_started = False
        just_ended = False

        if (
            self._cfg.enabled
            and self._cfg.scheduled
            and not self._scheduled_triggered
            and not self._active
            and t >= self._cfg.start_time_s - 1e-9
        ):
            self._scheduled_triggered = True
            self._begin(t, source="SCHEDULED_A2")
            just_started = True

        if self._active and self._end_t is not None and t >= self._end_t - 1e-9:
            self._finish(t)
            just_ended = True

        if self._active:
            if frame is not None:
                self._suppressed_count += 1
            elapsed = max(t - (self._start_t or t), 0.0)
            remaining = max((self._end_t or t) - t, 0.0)
            return BlackoutGateResult(
                frame_delivered=None,
                blackout_active=True,
                just_started=just_started,
                just_ended=just_ended,
                elapsed_s=elapsed,
                remaining_s=remaining,
            )

        return BlackoutGateResult(
            frame_delivered=frame,
            blackout_active=False,
            just_started=just_started,
            just_ended=just_ended,
            elapsed_s=0.0,
            remaining_s=0.0,
        )
