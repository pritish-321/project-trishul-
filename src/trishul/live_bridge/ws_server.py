"""Zero-dependency RFC 6455 asyncio WebSocket server for local telemetry streaming."""

from __future__ import annotations

import asyncio
import base64
import fnmatch
import hashlib
import json
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Set, Tuple
from urllib.parse import parse_qs, urlparse

from trishul.live_bridge.types import MAX_CLIENT_CMD_BYTES, validate_client_command

_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def _encode_ws_frame(opcode: int, payload: bytes) -> bytes:
    header = bytearray([0x80 | (opcode & 0x0F)])
    n = len(payload)
    if n < 126:
        header.append(n)
    elif n < 65536:
        header.append(126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", n))
    return bytes(header) + payload


async def _read_ws_frame(reader: asyncio.StreamReader) -> Tuple[int, bytes]:
    hdr = await reader.readexactly(2)
    b1, b2 = hdr[0], hdr[1]
    opcode = b1 & 0x0F
    masked = (b2 & 0x80) != 0
    length = b2 & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    if length > 2 * 1024 * 1024:
        raise ValueError(f"Client WebSocket frame too large: {length}")
    mask_key = await reader.readexactly(4) if masked else b""
    data = await reader.readexactly(length) if length > 0 else b""
    if masked and data:
        data = bytes(b ^ mask_key[i % 4] for i, b in enumerate(data))
    return opcode, data


def is_origin_allowed(origin: Optional[str], allowed_patterns: Tuple[str, ...]) -> bool:
    """Validate browser Origin header against localhost / Vercel allowlist."""
    if not origin:
        return True  # Non-browser loopback clients (CLI / unit tests)
    norm = origin.strip().rstrip("/")
    parsed = urlparse(norm)
    host_only = f"{parsed.scheme}://{parsed.hostname}" if parsed.scheme and parsed.hostname else norm
    for pattern in allowed_patterns:
        pat = pattern.strip().rstrip("/")
        if norm == pat or host_only == pat or fnmatch.fnmatch(norm, pat) or fnmatch.fnmatch(host_only, pat):
            return True
    return False


@dataclass(eq=False)
class _ClientState:
    writer: asyncio.StreamWriter
    notify: asyncio.Event = field(default_factory=asyncio.Event)
    write_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending_text: Optional[bytes] = None
    pending_binary: Optional[bytes] = None
    closed: bool = False


class LocalWebSocketServer:
    """Non-blocking RFC 6455 WebSocket broadcast server running on a background thread."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8765,
        auth_token: str = "",
        allowed_origins: Tuple[str, ...] = (
            "https://project-trishul.vercel.app",
            "https://*-pritish-321s-projects.vercel.app",
            "http://127.0.0.1",
            "http://localhost",
            "https://127.0.0.1",
            "https://localhost",
        ),
        heartbeat_interval_s: float = 0.75,
        on_command: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self._host = str(host)
        self._port = int(port)
        self._auth_token = str(auth_token)
        self._allowed_origins = tuple(allowed_origins)
        self._heartbeat_s = float(heartbeat_interval_s)
        self._on_command = on_command

        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None
        self._server: Optional[asyncio.base_events.Server] = None
        self._clients: Set[_ClientState] = set()
        self._started_evt = threading.Event()
        self._start_error: Optional[BaseException] = None
        self._actual_port: int = self._port

        self._hello_bytes: Optional[bytes] = None
        self._latest_text_bytes: Optional[bytes] = None
        self._dropped_overwrites: int = 0
        self._text_frames_sent: int = 0
        self._binary_frames_sent: int = 0
        self._errors: int = 0
        self._last_publish_wall: float = 0.0

    @property
    def port(self) -> int:
        return self._actual_port

    @property
    def url(self) -> str:
        return f"ws://{self._host}:{self._actual_port}"

    @property
    def client_count(self) -> int:
        return len(self._clients)

    @property
    def stats_snapshot(self) -> Dict[str, int]:
        return {
            "clients_connected": len(self._clients),
            "text_frames_sent": self._text_frames_sent,
            "binary_frames_sent": self._binary_frames_sent,
            "dropped_overwrites": self._dropped_overwrites,
            "errors": self._errors,
        }

    def set_hello(self, hello_dict: Dict) -> None:
        encoded = json.dumps(hello_dict, separators=(",", ":")).encode("utf-8")
        self._hello_bytes = encoded

    def start(self, timeout_s: float = 5.0) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._started_evt.clear()
        self._start_error = None
        self._thread = threading.Thread(target=self._run_loop, name="TrishulLiveWS", daemon=True)
        self._thread.start()
        if not self._started_evt.wait(timeout=timeout_s):
            raise TimeoutError("Timed out starting LocalWebSocketServer")
        if self._start_error is not None:
            raise RuntimeError(f"Failed to start WebSocket server: {self._start_error}") from self._start_error

    def stop(self) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(self._async_shutdown(), loop)
            try:
                fut.result(timeout=3.0)
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._thread = None
        self._loop = None

    def broadcast_text(self, text_json: str) -> None:
        loop = self._loop
        if loop is None or not loop.is_running():
            return
        raw = text_json.encode("utf-8")
        self._latest_text_bytes = raw
        self._last_publish_wall = time.perf_counter()
        if not self._clients:
            return
        loop.call_soon_threadsafe(self._enqueue_text_on_loop, raw)

    def broadcast_binary(self, payload: bytes) -> None:
        loop = self._loop
        if loop is None or not loop.is_running() or not self._clients:
            return
        loop.call_soon_threadsafe(self._enqueue_binary_on_loop, payload)

    def _enqueue_text_on_loop(self, raw: bytes) -> None:
        for client in list(self._clients):
            if client.closed:
                continue
            if client.pending_text is not None:
                self._dropped_overwrites += 1
            client.pending_text = raw
            client.notify.set()

    def _enqueue_binary_on_loop(self, raw: bytes) -> None:
        for client in list(self._clients):
            if client.closed:
                continue
            if client.pending_binary is not None:
                self._dropped_overwrites += 1
            client.pending_binary = raw
            client.notify.set()

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._async_start())
        except BaseException as exc:
            self._start_error = exc
            self._started_evt.set()
            loop.close()
            return

        self._started_evt.set()
        try:
            loop.run_forever()
        finally:
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
            loop.close()

    async def _async_start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self._host, self._port)
        sockets = self._server.sockets
        if sockets:
            self._actual_port = int(sockets[0].getsockname()[1])

    async def _async_shutdown(self) -> None:
        for client in list(self._clients):
            client.closed = True
            client.notify.set()
            try:
                client.writer.write(_encode_ws_frame(0x8, b""))
                await client.writer.drain()
                client.writer.close()
            except Exception:
                pass
        self._clients.clear()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        if self._loop is not None:
            self._loop.stop()

    async def _reject_http(self, writer: asyncio.StreamWriter, status: int, reason: str, body: str) -> None:
        resp = (
            f"HTTP/1.1 {status} {reason}\r\n"
            f"Content-Type: text/plain; charset=utf-8\r\n"
            f"Access-Control-Allow-Private-Network: true\r\n"
            f"Content-Length: {len(body.encode('utf-8'))}\r\n"
            f"Connection: close\r\n\r\n{body}"
        )
        writer.write(resp.encode("utf-8"))
        await writer.drain()
        writer.close()

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        client: Optional[_ClientState] = None
        try:
            raw_hdr = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
        except Exception:
            writer.close()
            return

        lines = raw_hdr.decode("utf-8", errors="ignore").split("\r\n")
        if not lines or " " not in lines[0]:
            await self._reject_http(writer, 400, "Bad Request", "Malformed HTTP request")
            return

        req_parts = lines[0].split(" ")
        target = req_parts[1] if len(req_parts) >= 2 else "/"
        headers: Dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        origin = headers.get("origin")
        if not is_origin_allowed(origin, self._allowed_origins):
            await self._reject_http(writer, 403, "Forbidden", f"Disallowed Origin: {origin}")
            return

        if self._auth_token:
            qs = parse_qs(urlparse(target).query)
            token = qs.get("token", [""])[0]
            if token != self._auth_token:
                await self._reject_http(writer, 403, "Forbidden", "Invalid or missing session token")
                return

        ws_key = headers.get("sec-websocket-key")
        if headers.get("upgrade", "").lower() != "websocket" or not ws_key:
            await self._reject_http(writer, 400, "Bad Request", "WebSocket upgrade required")
            return

        accept = base64.b64encode(hashlib.sha1((ws_key + _WS_GUID).encode("ascii")).digest()).decode("ascii")
        handshake = (
            "HTTP/1.1 101 Switching Protocols\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Accept: {accept}\r\n"
            "Access-Control-Allow-Private-Network: true\r\n\r\n"
        )
        writer.write(handshake.encode("ascii"))
        await writer.drain()

        client = _ClientState(writer=writer)
        self._clients.add(client)

        async with client.write_lock:
            if self._hello_bytes is not None:
                writer.write(_encode_ws_frame(0x1, self._hello_bytes))
                self._text_frames_sent += 1
            if self._latest_text_bytes is not None:
                writer.write(_encode_ws_frame(0x1, self._latest_text_bytes))
                self._text_frames_sent += 1
            await writer.drain()

        sender_task = asyncio.create_task(self._client_sender_loop(client))
        reader_task = asyncio.create_task(self._client_reader_loop(reader, client))
        try:
            await asyncio.wait({sender_task, reader_task}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            client.closed = True
            client.notify.set()
            sender_task.cancel()
            reader_task.cancel()
            self._clients.discard(client)
            try:
                writer.close()
            except Exception:
                pass

    async def _client_sender_loop(self, client: _ClientState) -> None:
        while not client.closed:
            try:
                await asyncio.wait_for(client.notify.wait(), timeout=self._heartbeat_s)
            except asyncio.TimeoutError:
                hb = json.dumps(
                    {
                        "type": "heartbeat",
                        "server_wall_s": round(time.time(), 3),
                        "sim_active": (time.perf_counter() - self._last_publish_wall) < 1.5,
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                async with client.write_lock:
                    client.writer.write(_encode_ws_frame(0x1, hb))
                    await client.writer.drain()
                continue

            client.notify.clear()
            text_payload = client.pending_text
            bin_payload = client.pending_binary
            client.pending_text = None
            client.pending_binary = None

            if text_payload is not None or bin_payload is not None:
                async with client.write_lock:
                    if text_payload is not None:
                        client.writer.write(_encode_ws_frame(0x1, text_payload))
                        self._text_frames_sent += 1
                    if bin_payload is not None:
                        client.writer.write(_encode_ws_frame(0x2, bin_payload))
                        self._binary_frames_sent += 1
                    await client.writer.drain()

    async def _client_reader_loop(self, reader: asyncio.StreamReader, client: _ClientState) -> None:
        while not client.closed:
            try:
                opcode, data = await _read_ws_frame(reader)
            except Exception:
                break
            if opcode == 0x8:  # Close
                try:
                    async with client.write_lock:
                        client.writer.write(_encode_ws_frame(0x8, data[:2]))
                        await client.writer.drain()
                except Exception:
                    pass
                break
            if opcode == 0x9:  # Ping -> Pong
                async with client.write_lock:
                    client.writer.write(_encode_ws_frame(0xA, data))
                    await client.writer.drain()
                continue
            if opcode == 0x1 and self._on_command is not None:  # Text command
                if len(data) > MAX_CLIENT_CMD_BYTES:
                    continue
                try:
                    parsed = json.loads(data.decode("utf-8"))
                except Exception:
                    continue
                cmd_dict = validate_client_command(parsed)
                if cmd_dict is not None:
                    try:
                        self._on_command(cmd_dict)
                    except Exception:
                        self._errors += 1
