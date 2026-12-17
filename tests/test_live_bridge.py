"""Automated tests for the isolated local WebSocket live telemetry bridge."""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import sys
import time
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from trishul.config import LiveBridgeConfig, TrishulConfig, load_config
from trishul.ground_truth.recorder import GroundTruthSnapshot
from trishul.live_bridge import (
    CAMERA_BINARY_MAGIC,
    LIVE_SCHEMA_VERSION,
    LiveTelemetryBridge,
    encode_camera_jpeg,
    extract_world_geometry,
    serialize_telemetry_step,
)
from trishul.sensors.types import CameraFrame, ImuSample, SensorStatus
from trishul.telemetry.rate_monitor import StreamStats
from trishul.visual_inertial.types import BlackoutEvent, SyncStats, VioEstimate, VioMode
from trishul.visual_odometry.types import VoEstimate, VoStatus


def _ws_connect(host: str, port: int, path: str = "/", origin: str | None = None):
    sock = socket.create_connection((host, port), timeout=5.0)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    lines = [
        f"GET {path} HTTP/1.1",
        f"Host: {host}:{port}",
        "Upgrade: websocket",
        "Connection: Upgrade",
        f"Sec-WebSocket-Key: {key}",
        "Sec-WebSocket-Version: 13",
    ]
    if origin is not None:
        lines.append(f"Origin: {origin}")
    req = "\r\n".join(lines) + "\r\n\r\n"
    sock.sendall(req.encode("ascii"))
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            break
        buf += chunk
    hdr, leftover = buf.split(b"\r\n\r\n", 1) if b"\r\n\r\n" in buf else (buf, b"")
    return sock, hdr, leftover


def _recv_exact(sock: socket.socket, extra: bytearray, n: int) -> bytes:
    while len(extra) < n:
        chunk = sock.recv(65536)
        if not chunk:
            raise EOFError("Socket closed")
        extra.extend(chunk)
    out = bytes(extra[:n])
    del extra[:n]
    return out


def _recv_ws_frame(sock: socket.socket, extra: bytearray):
    b1, b2 = _recv_exact(sock, extra, 2)
    opcode = b1 & 0x0F
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", _recv_exact(sock, extra, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", _recv_exact(sock, extra, 8))[0]
    payload = _recv_exact(sock, extra, length) if length else b""
    return opcode, payload


def _make_sample_frame(seq: int = 5, t: float = 0.15) -> CameraFrame:
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    img[60:180, 80:240] = (90, 180, 210)
    return CameraFrame(
        timestamp_sim=t,
        seq=seq,
        width=320,
        height=240,
        pixel_format="BGR8",
        data=img,
    )


def _make_sample_vio(blackout: bool = False) -> VioEstimate:
    return VioEstimate(
        timestamp_sim=6.2 if blackout else 1.5,
        cam_seq=50,
        imu_seq=150,
        mode=VioMode.IMU_ONLY_PROPAGATION if blackout else VioMode.VISUAL_IMU_ACTIVE,
        camera_available=not blackout,
        blackout_active=blackout,
        blackout_elapsed_s=0.2 if blackout else 0.0,
        blackout_remaining_s=2.8 if blackout else 0.0,
        visual_motion_available=not blackout,
        pos_xyz_m=(4.2, 1.1, -0.05),
        vel_xyz_mps=(3.1, 0.2, 0.01),
        rpy_rad=(0.01, -0.02, 0.25),
        accel_bias_mps2=(0.0, 0.0, 0.0),
        gyro_bias_radps=(0.0, 0.0, 0.0),
        pos_std_xyz_m=(0.08, 0.09, 0.15),
        yaw_std_rad=0.01,
        vo_only_xy_m=(4.0, 1.0),
        imu_only_xy_m=(4.3, 1.2),
        num_features=0 if blackout else 85,
        num_inliers=0 if blackout else 82,
        tracking_confidence=0.0 if blackout else 0.96,
        tracking_status="BLACKOUT" if blackout else "TRACKING",
        recovery_status="BLACKOUT_ACTIVE" if blackout else "NORMAL",
        processing_ms=3.4,
        effective_fps=30.1,
        curr_pts=None if blackout else np.array([[100.0, 120.0], [150.0, 140.0]], dtype=np.float32),
        inlier_mask=None if blackout else np.array([True, False], dtype=bool),
    )


def test_serializer_gt_isolation_and_blackout_suppression():
    cam = _make_sample_frame()
    cam_before = cam.data.copy()
    imu = ImuSample(timestamp_sim=1.5, seq=150, accel_xyz=(0.1, -0.2, 9.81), gyro_xyz=(0.0, 0.01, -0.02), status=SensorStatus.NOISY)
    vo = VoEstimate(
        timestamp_sim=1.5, seq=50, est_x_m=4.0, est_y_m=1.0, est_yaw_rad=0.2,
        dx_body_m=0.1, dy_body_m=0.0, dyaw_rad=0.01, num_features=85, num_inliers=82,
        confidence=0.96, status=VoStatus.TRACKING, processing_ms=2.5, vo_fps=30.0,
    )
    gt = GroundTruthSnapshot(
        timestamp_sim=1.5, position_xyz=(4.15, 1.05, 8.0), rpy_rad=(0.0, 0.0, 0.25),
        velocity_xyz=(3.0, 0.1, 0.0), angular_velocity_xyz=(0.0, 0.0, 0.0), sim_state="RUNNING:AUTOPILOT",
    )

    pkt = serialize_telemetry_step(
        packet_seq=1, sim_time_s=1.5, mode_label="AUTOPILOT", sim_state="RUNNING",
        movement_status="MOVING", autopilot_status="figure_eight (20%)", sim_fps=30.0,
        spawn_xyz=(0.0, 0.0, 8.0), camera_frame=cam,
        camera_stats=StreamStats("/camera/image_raw", 50, 50, 1.5, 33.33, 30.0, 0, 0),
        imu_sample=imu, imu_stats=StreamStats("/imu/data", 150, 150, 1.5, 100.0, 99.0, 0, 0),
        vo_estimate=vo, vio_estimate=_make_sample_vio(blackout=False),
        sync_stats=SyncStats(camera_frames_seen=50, imu_samples_consumed=150),
        blackout_events=(), ground_truth=gt, include_ground_truth=True,
    )

    assert pkt["schema_version"] == LIVE_SCHEMA_VERSION
    assert np.array_equal(cam.data, cam_before)
    assert "evaluation_gt" in pkt and pkt["evaluation_gt"]["pos_xyz"] == [4.15, 1.05, 8.0]
    assert "evaluation_gt" not in str(pkt["imu"]) and "evaluation_gt" not in str(pkt["vio"])
    assert pkt["overlay"]["pts"] == [100, 120, 1, 150, 140, 0]

    # JPEG encoding works during normal flight and is suppressed during blackout
    jpg_ok = encode_camera_jpeg(cam, quality=70, blackout_active=False)
    assert jpg_ok is not None and jpg_ok[:4] == CAMERA_BINARY_MAGIC
    assert encode_camera_jpeg(cam, quality=70, blackout_active=True) is None

    # Excluding GT removes evaluation_gt completely
    pkt_no_gt = serialize_telemetry_step(
        packet_seq=2, sim_time_s=6.2, mode_label="AUTOPILOT", sim_state="RUNNING",
        movement_status="MOVING", autopilot_status="figure_eight", sim_fps=30.0,
        spawn_xyz=(0.0, 0.0, 8.0), camera_frame=cam, camera_stats=None,
        imu_sample=imu, imu_stats=None, vo_estimate=vo,
        vio_estimate=_make_sample_vio(blackout=True),
        sync_stats=SyncStats(), blackout_events=[BlackoutEvent(1, "SCHEDULED_A2", 6.0, 9.0, suppressed_frames=6)],
        ground_truth=gt, include_ground_truth=False,
    )
    assert pkt_no_gt["evaluation_gt"] is None
    assert pkt_no_gt["camera"]["suppressed"] is True
    assert pkt_no_gt["overlay"] is None


def test_world_geometry_extraction_matches_battlefield():
    world = extract_world_geometry(Path(__file__).resolve().parents[1] / "worlds" / "trishul_battlefield.wbt")
    assert len(world["buildings"]) == 13
    assert len(world["landmarks"]) == 4
    assert len(world["home_beacons"]) == 2


def test_ws_bridge_streams_telemetry_jpeg_and_enforces_origin_token():
    base_cfg = load_config()
    cfg = TrishulConfig(
        **{
            **base_cfg.__dict__,
            "live_bridge": LiveBridgeConfig(
                enabled=True,
                host="127.0.0.1",
                port=0,
                telemetry_hz=50.0,
                camera_hz=50.0,
                auth_token="secret123",
                allowed_origins=("https://project-trishul.vercel.app", "http://127.0.0.1"),
            ),
        }
    )
    bridge = LiveTelemetryBridge(cfg)
    bridge.start()
    try:
        # 1. Reject disallowed Origin
        s_bad_origin, resp_bad, _ = _ws_connect("127.0.0.1", bridge.port, "/?token=secret123", origin="https://evil.example")
        s_bad_origin.close()
        assert b"403 Forbidden" in resp_bad

        # 2. Reject wrong token
        s_bad_tok, resp_tok, _ = _ws_connect("127.0.0.1", bridge.port, "/?token=wrong", origin="https://project-trishul.vercel.app")
        s_bad_tok.close()
        assert b"403 Forbidden" in resp_tok

        # 3. Connect allowed Origin + valid token
        sock, resp_ok, leftover = _ws_connect("127.0.0.1", bridge.port, "/?token=secret123", origin="https://project-trishul.vercel.app")
        sock.settimeout(5.0)
        extra = bytearray(leftover)
        try:
            assert b"101 Switching Protocols" in resp_ok
            op1, hello_raw = _recv_ws_frame(sock, extra)
            assert op1 == 0x1
            hello = json.loads(hello_raw.decode("utf-8"))
            assert hello["type"] == "hello" and hello["source"] == "LIVE_WEBOTS_BRIDGE"

            # Publish a live step -> expect JSON telemetry + binary TRCM JPEG frame
            cam = _make_sample_frame(seq=10, t=1.5)
            imu = ImuSample(timestamp_sim=1.5, seq=150, accel_xyz=(0.1, 0.0, 9.81), gyro_xyz=(0.0, 0.0, 0.05), status=SensorStatus.NOISY)
            bridge.publish_step(
                sim_time_s=1.5, mode_label="AUTOPILOT", sim_state="RUNNING",
                movement_status="MOVING", autopilot_status="figure_eight", sim_fps=30.0,
                camera_frame=cam, camera_stats=None, imu_sample=imu, imu_stats=None,
                vo_estimate=None, vio_estimate=_make_sample_vio(blackout=False),
                sync_stats=SyncStats(), blackout_events=(), ground_truth=None, force=True,
            )

            got_tel = False
            got_bin = False
            deadline = time.time() + 3.0
            while time.time() < deadline and not (got_tel and got_bin):
                op, data = _recv_ws_frame(sock, extra)
                if op == 0x1:
                    msg = json.loads(data.decode("utf-8"))
                    if msg.get("type") == "telemetry":
                        got_tel = True
                        assert msg["vio"]["pos_xyz"][0] == 4.2
                elif op == 0x2:
                    got_bin = True
                    magic, cseq, w, h, tsim = struct.unpack("<4sIHHd", data[:20])
                    assert magic == CAMERA_BINARY_MAGIC and cseq == 10 and w == 320 and h == 240
                    assert data[20:22] == b"\xff\xd8"  # Valid JPEG SOI header
            assert got_tel and got_bin
        finally:
            sock.close()
    finally:
        bridge.stop()


def _send_ws_text(sock: socket.socket, text: str) -> None:
    payload = text.encode("utf-8")
    n = len(payload)
    header = bytearray([0x81])
    if n < 126:
        header.append(0x80 | n)
    elif n < 65536:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", n))
    mask = b"\x12\x34\x56\x78"
    header.extend(mask)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def test_ws_bridge_receives_and_validates_browser_commands():
    base_cfg = load_config()
    cfg = type(base_cfg)(
        **{
            **base_cfg.__dict__,
            "live_bridge": LiveBridgeConfig(
                enabled=True,
                host="127.0.0.1",
                port=0,
                allowed_origins=("http://127.0.0.1",),
            ),
        }
    )
    bridge = LiveTelemetryBridge(cfg)
    bridge.start()
    try:
        sock, resp, _ = _ws_connect("127.0.0.1", bridge.port, "/", origin="http://127.0.0.1")
        assert b"101 Switching Protocols" in resp
        try:
            # Valid commands (including out-of-range clamping)
            _send_ws_text(
                sock,
                json.dumps({"type": "cmd", "cmd": "manual_input", "vx_norm": 5.0, "vy_norm": -3.0, "vz_norm": 0.5, "yaw_norm": -1.0, "boost": True}),
            )
            _send_ws_text(sock, json.dumps({"type": "cmd", "cmd": "set_trajectory", "trajectory": "figure_eight"}))
            _send_ws_text(sock, json.dumps({"type": "cmd", "cmd": "trigger_blackout"}))

            # Malformed, unknown, and oversized commands must be silently ignored
            _send_ws_text(sock, "{not valid json")
            _send_ws_text(sock, json.dumps({"type": "cmd", "cmd": "unknown_action"}))
            _send_ws_text(sock, json.dumps({"type": "cmd", "cmd": "set_trajectory", "trajectory": "invalid_path"}))
            _send_ws_text(sock, json.dumps({"type": "cmd", "cmd": "reset", "pad": "x" * 5000}))
            _send_ws_text(sock, json.dumps({"type": "cmd", "cmd": "reset"}))

            collected = []
            deadline = time.time() + 2.0
            while time.time() < deadline and len(collected) < 4:
                collected.extend(bridge.poll_commands())
                if len(collected) < 4:
                    time.sleep(0.02)

            assert len(collected) == 4
            assert collected[0]["cmd"] == "manual_input"
            assert collected[0]["vx_norm"] == 1.0
            assert collected[0]["vy_norm"] == -1.0
            assert collected[0]["vz_norm"] == 0.5
            assert collected[0]["yaw_norm"] == -1.0
            assert collected[0]["boost"] is True
            assert collected[1] == {"type": "cmd", "cmd": "set_trajectory", "trajectory": "figure_eight"}
            assert collected[2] == {"type": "cmd", "cmd": "trigger_blackout"}
            assert collected[3] == {"type": "cmd", "cmd": "reset"}
        finally:
            sock.close()
    finally:
        bridge.stop()
