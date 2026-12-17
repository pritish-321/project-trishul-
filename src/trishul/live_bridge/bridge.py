"""High-level rate-controlled LiveTelemetryBridge facade for Webots controller steps."""

from __future__ import annotations

import json
import queue
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from trishul.config import PROJECT_ROOT, TrishulConfig
from trishul.ground_truth.recorder import GroundTruthSnapshot
from trishul.live_bridge.serializer import (
    encode_camera_jpeg,
    extract_world_geometry,
    serialize_hello,
    serialize_telemetry_step,
)
from trishul.live_bridge.types import LiveBridgeStats
from trishul.live_bridge.ws_server import LocalWebSocketServer
from trishul.sensors.types import CameraFrame, ImuSample
from trishul.telemetry.rate_monitor import StreamStats
from trishul.visual_inertial.types import BlackoutEvent, SyncStats, VioEstimate
from trishul.visual_odometry.types import VoEstimate


class LiveTelemetryBridge:
    """Publishes non-blocking Webots telemetry and JPEG frames to local WebSocket clients."""

    def __init__(
        self,
        cfg: TrishulConfig,
        project_root: str | Path | None = None,
    ) -> None:
        self._cfg = cfg
        self._root = Path(project_root) if project_root is not None else PROJECT_ROOT
        self._world_info = extract_world_geometry(
            self._root / cfg.environment.world_file,
            size_x_m=cfg.environment.size_x_m,
            size_y_m=cfg.environment.size_y_m,
        )
        bcfg = cfg.live_bridge
        self._cmd_queue: queue.Queue[Dict[str, Any]] = queue.Queue(maxsize=64)
        self._server = LocalWebSocketServer(
            host=bcfg.host,
            port=bcfg.port,
            auth_token=bcfg.auth_token,
            allowed_origins=bcfg.allowed_origins,
            on_command=self._enqueue_command,
        )
        self._server.set_hello(serialize_hello(cfg, self._world_info))

        self._telemetry_period_s = 1.0 / max(bcfg.telemetry_hz, 1.0)
        self._camera_period_s = 1.0 / max(bcfg.camera_hz, 1.0)
        self._last_tel_wall = 0.0
        self._last_cam_wall = 0.0
        self._last_blackout_state: Optional[bool] = None
        self._last_cam_seq_sent = -1
        self._packet_seq = 0
        self._camera_frames_suppressed = 0
        self._started = False

    @property
    def url(self) -> str:
        return self._server.url

    @property
    def port(self) -> int:
        return self._server.port

    def start(self) -> None:
        if self._started:
            return
        self._server.start()
        self._started = True

    def stop(self) -> None:
        if not self._started:
            return
        self._server.stop()
        self._started = False

    def _enqueue_command(self, cmd: Dict[str, Any]) -> None:
        try:
            self._cmd_queue.put_nowait(cmd)
        except queue.Full:
            try:
                self._cmd_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._cmd_queue.put_nowait(cmd)
            except queue.Full:
                pass

    def poll_commands(self) -> List[Dict[str, Any]]:
        """Drain any pending validated browser control commands (non-blocking)."""
        out: List[Dict[str, Any]] = []
        while True:
            try:
                out.append(self._cmd_queue.get_nowait())
            except queue.Empty:
                break
        return out

    def stats(self) -> LiveBridgeStats:
        snap = self._server.stats_snapshot
        return LiveBridgeStats(
            clients_connected=snap["clients_connected"],
            telemetry_packets_sent=snap["text_frames_sent"],
            camera_frames_sent=snap["binary_frames_sent"],
            camera_frames_suppressed=self._camera_frames_suppressed,
            dropped_overwrite_count=snap["dropped_overwrites"],
            errors=snap["errors"],
            url=self._server.url,
            allowed_origins=self._cfg.live_bridge.allowed_origins,
        )

    def publish_step(
        self,
        *,
        sim_time_s: float,
        mode_label: str,
        sim_state: str,
        movement_status: str,
        autopilot_status: str,
        sim_fps: float,
        camera_frame: Optional[CameraFrame],
        camera_stats: Optional[StreamStats],
        imu_sample: Optional[ImuSample],
        imu_stats: Optional[StreamStats],
        vo_estimate: Optional[VoEstimate],
        vio_estimate: Optional[VioEstimate],
        sync_stats: Optional[SyncStats],
        blackout_events: Optional[Sequence[BlackoutEvent]],
        ground_truth: Optional[GroundTruthSnapshot],
        force: bool = False,
    ) -> None:
        if not self._started:
            return

        now_wall = time.perf_counter()
        blackout_active = bool(vio_estimate.blackout_active) if vio_estimate is not None else False
        blackout_changed = self._last_blackout_state is not None and blackout_active != self._last_blackout_state

        if force or blackout_changed or (now_wall - self._last_tel_wall) >= self._telemetry_period_s:
            self._last_tel_wall = now_wall
            self._last_blackout_state = blackout_active
            self._packet_seq += 1
            payload = serialize_telemetry_step(
                packet_seq=self._packet_seq,
                sim_time_s=sim_time_s,
                mode_label=mode_label,
                sim_state=sim_state,
                movement_status=movement_status,
                autopilot_status=autopilot_status,
                sim_fps=sim_fps,
                spawn_xyz=self._cfg.drone.spawn_position,
                camera_frame=camera_frame,
                camera_stats=camera_stats,
                imu_sample=imu_sample,
                imu_stats=imu_stats,
                vo_estimate=vo_estimate,
                vio_estimate=vio_estimate,
                sync_stats=sync_stats,
                blackout_events=blackout_events,
                ground_truth=ground_truth,
                include_ground_truth=self._cfg.live_bridge.include_ground_truth,
            )
            self._server.broadcast_text(json.dumps(payload, separators=(",", ":")))

        if blackout_active:
            if camera_frame is not None and camera_frame.seq != self._last_cam_seq_sent:
                self._camera_frames_suppressed += 1
                self._last_cam_seq_sent = camera_frame.seq
            return

        if (
            camera_frame is not None
            and (camera_frame.seq != self._last_cam_seq_sent or force)
            and (force or (now_wall - self._last_cam_wall) >= self._camera_period_s)
        ):
            self._last_cam_wall = now_wall
            self._last_cam_seq_sent = camera_frame.seq
            jpg_bytes = encode_camera_jpeg(
                camera_frame,
                quality=self._cfg.live_bridge.jpeg_quality,
                blackout_active=False,
            )
            if jpg_bytes is not None:
                self._server.broadcast_binary(jpg_bytes)
