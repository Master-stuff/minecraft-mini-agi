"""Portable Python IPC client for /dev/shm 3-slot frames and Unix domain control socket."""

from __future__ import annotations

import asyncio
import json
import mmap
import os
import socket
import struct
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from contracts.body import BodyTelemetry, CameraPose, HidAction
from contracts.ipc import (
    DEPTH_BYTES,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    IPC_MSG_HEADER_SIZE,
    RGB_BYTES,
    SHM_SLOT_COUNT,
    SLOT_HEADER_SIZE,
    SLOT_STRIDE_BYTES,
    IpcMsgType,
    SlotHeader,
    pack_ipc_message,
    unpack_ipc_header,
    unpack_slot_header,
)
from contracts.voice import AudioFlushCmd


@dataclass(frozen=True, slots=True)
class DecodedFrame:
    """Zero-copy or decoded frame view + player telemetry."""

    header: SlotHeader
    telemetry: BodyTelemetry
    rgb: np.ndarray
    raw_gl_depth: np.ndarray


def degrees_to_mc_mouse_delta(
    dx_deg: float,
    dy_deg: float,
    *,
    mouse_sensitivity: float = 0.5,
    invert_y: bool = False,
) -> tuple[float, float]:
    """Convert yaw/pitch degrees to MC ``MouseHandler`` accumulated deltas (1 deg == 1 deg in-game).

    Matches ``MouseHandlerMixin`` and Minecraft's ``Entity.turn(accum * sensScale, ...)`` where
    ``sens = mouse_sensitivity * 0.6 + 0.2``, ``sensScale = sens**3 * 8.0`` (``1.0`` at ``0.5``),
    and ``Entity.turn`` multiplies by ``0.15`` degrees per unit.
    Sign convention: ``dx_deg > 0`` turns right (+yaw), ``dy_deg > 0`` looks down (+pitch).
    """
    sens = float(mouse_sensitivity) * 0.6 + 0.2
    sens_scale = max(1e-6, sens * sens * sens * 8.0)
    deg_to_accum = 1.0 / (0.15 * sens_scale)
    y_sign = -1.0 if invert_y else 1.0
    return float(dx_deg) * deg_to_accum, float(dy_deg) * deg_to_accum * y_sign


def mc_mouse_delta_to_degrees(
    accum_dx: float,
    accum_dy: float,
    *,
    mouse_sensitivity: float = 0.5,
    invert_y: bool = False,
) -> tuple[float, float]:
    """Inverse of :func:`degrees_to_mc_mouse_delta` (models MC ``turnPlayer`` + ``Entity.turn``)."""
    sens = float(mouse_sensitivity) * 0.6 + 0.2
    sens_scale = max(1e-6, sens * sens * sens * 8.0)
    accum_to_deg = 0.15 * sens_scale
    y_sign = -1.0 if invert_y else 1.0
    return float(accum_dx) * accum_to_deg, float(accum_dy) * accum_to_deg * y_sign


def header_to_telemetry(header: SlotHeader) -> BodyTelemetry:
    """Convert a binary ``SlotHeader`` into a typed ``BodyTelemetry`` contract."""
    return BodyTelemetry(
        timestamp_ns=header.timestamp_ns,
        source="fabric_bridge",
        pose=CameraPose(
            x=header.x,
            y=header.y,
            z=header.z,
            yaw_deg=header.yaw_deg,
            pitch_deg=header.pitch_deg,
            fov_deg=header.fov_deg,
            near_plane=header.near_plane,
            far_plane=header.far_plane,
        ),
        health=header.health,
        hurt_time=header.hurt_time,
        in_gui=header.in_gui,
        hotbar_slot=header.hotbar_slot,
        on_ground=header.on_ground,
    )


def decode_slot_bytes(buf: bytes | memoryview, slot_index: int) -> DecodedFrame:
    """Decode one 64B header + RGB + float32 raw GL depth slot from shared memory."""
    if not (0 <= slot_index < SHM_SLOT_COUNT):
        raise ValueError(f"slot_index {slot_index} out of range [0, {SHM_SLOT_COUNT})")
    base = slot_index * SLOT_STRIDE_BYTES
    header = unpack_slot_header(buf[base : base + SLOT_HEADER_SIZE])

    rgb_start = base + SLOT_HEADER_SIZE
    rgb_end = rgb_start + RGB_BYTES
    depth_end = rgb_end + DEPTH_BYTES

    rgb = np.frombuffer(buf[rgb_start:rgb_end], dtype=np.uint8).reshape(
        (FRAME_HEIGHT, FRAME_WIDTH, 3)
    )
    raw_depth = np.frombuffer(buf[rgb_end:depth_end], dtype="<f4").reshape(
        (FRAME_HEIGHT, FRAME_WIDTH)
    )
    return DecodedFrame(
        header=header,
        telemetry=header_to_telemetry(header),
        rgb=rgb,
        raw_gl_depth=raw_depth,
    )


def encode_hid_action(action: HidAction) -> bytes:
    """Serialize ``HidAction`` into compact JSON payload wrapped with binary IPC header."""
    payload = action.model_dump_json().encode("utf-8")
    return pack_ipc_message(IpcMsgType.HID_ACTION, action.timestamp_ns, payload)


def encode_flush_cmd(cmd: AudioFlushCmd) -> bytes:
    """Serialize priority audio flush command for <10 ms Java ring-buffer clear."""
    payload = json.dumps({"reason": cmd.reason, "interrupt_id": cmd.interrupt_id}).encode("utf-8")
    return pack_ipc_message(IpcMsgType.CMD_FLUSH_AUDIO, cmd.timestamp_ns, payload)


def decode_svc_rx_payload(payload: bytes) -> tuple[str, float, bytes, float]:
    """Decode ``SVC_RX_PCM`` payload into ``(speaker_uuid, azimuth_deg, pcm48_le, rms_level)``."""
    if len(payload) < 20:
        raise ValueError(f"Expected >= 20 bytes in SVC_RX_PCM payload, got {len(payload)}")
    msb, lsb, azimuth_deg = struct.unpack_from("<QQf", payload, 0)
    speaker_uuid = str(uuid.UUID(int=((msb << 64) | lsb)))
    pcm48_le = payload[20:]
    if len(pcm48_le) >= 2:
        samples = np.frombuffer(pcm48_le, dtype="<i2").astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
    else:
        rms = 0.0
    return speaker_uuid, float(azimuth_deg), pcm48_le, rms


class InMemoryShmFrameReader:
    """Portable in-memory frame ring reader for Windows/unit testing without /dev/shm."""

    def __init__(self, backing: bytearray | memoryview) -> None:
        required = SHM_SLOT_COUNT * SLOT_STRIDE_BYTES
        if len(backing) < required:
            raise ValueError(f"Backing buffer too small: {len(backing)} < {required}")
        self._buf = backing

    def read_slot(self, slot_index: int) -> DecodedFrame:
        return decode_slot_bytes(self._buf, slot_index)


class ShmBodyIpcClient:
    """Linux/Colab production client reading ``/dev/shm`` frames and Unix socket events."""

    def __init__(
        self,
        shm_path: str = "/dev/shm/mc_agi_frames",
        sock_path: str = "/tmp/mc_agi_ctrl.sock",
    ) -> None:
        self.shm_path = shm_path
        self.sock_path = sock_path
        self._fd: Optional[int] = None
        self._mmap: Optional[mmap.mmap] = None
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None

    @property
    def is_shm_open(self) -> bool:
        return self._mmap is not None

    @property
    def is_socket_connected(self) -> bool:
        return self._writer is not None and not self._writer.is_closing()

    def open_shm(self) -> None:
        total_size = SHM_SLOT_COUNT * SLOT_STRIDE_BYTES
        self._fd = os.open(self.shm_path, os.O_RDONLY)
        self._mmap = mmap.mmap(self._fd, total_size, access=mmap.ACCESS_READ)

    def read_slot(self, slot_index: int) -> DecodedFrame:
        if self._mmap is None:
            raise RuntimeError("Shared memory is not open")
        return decode_slot_bytes(self._mmap, slot_index)

    def read_latest_slot(self) -> Optional[DecodedFrame]:
        """Scan the 3-slot /dev/shm ring and return the newest frame (``seq > 0``)."""
        if self._mmap is None:
            return None
        best_idx = -1
        best_seq = 0
        for idx in range(SHM_SLOT_COUNT):
            base = idx * SLOT_STRIDE_BYTES
            hdr = unpack_slot_header(self._mmap[base : base + SLOT_HEADER_SIZE])
            if hdr.seq > best_seq:
                best_seq = hdr.seq
                best_idx = idx
        if best_idx < 0:
            return None
        return self.read_slot(best_idx)

    async def connect_socket(self) -> None:
        if not hasattr(socket, "AF_UNIX"):
            raise RuntimeError("AF_UNIX sockets are not supported on this platform")
        self._reader, self._writer = await asyncio.open_unix_connection(self.sock_path)

    async def send_hid_action(self, action: HidAction) -> None:
        if self._writer is None:
            return
        self._writer.write(encode_hid_action(action))
        await self._writer.drain()

    async def send_outgoing_pcm_48k(self, timestamp_ns: int, pcm_bytes: bytes) -> None:
        if self._writer is None:
            return
        self._writer.write(pack_ipc_message(IpcMsgType.SVC_TX_PCM, timestamp_ns, pcm_bytes))
        await self._writer.drain()

    async def send_audio_flush(self, cmd: AudioFlushCmd) -> None:
        if self._writer is None:
            return
        self._writer.write(encode_flush_cmd(cmd))
        await self._writer.drain()

    async def read_loop(
        self,
        on_frame_ready: Optional[Callable[[int, DecodedFrame], None]] = None,
        on_svc_rx_pcm: Optional[Callable[[int, bytes], None]] = None,
    ) -> None:
        if self._reader is None:
            raise RuntimeError("Unix socket is not connected")
        while True:
            raw_hdr = await self._reader.readexactly(IPC_MSG_HEADER_SIZE)
            msg_type, length, ts_ns = unpack_ipc_header(raw_hdr)
            payload = await self._reader.readexactly(length)
            if msg_type == IpcMsgType.FRAME_READY and on_frame_ready is not None:
                (slot_idx,) = struct.unpack("<B", payload[:1])
                on_frame_ready(ts_ns, self.read_slot(slot_idx))
            elif msg_type == IpcMsgType.SVC_RX_PCM and on_svc_rx_pcm is not None:
                on_svc_rx_pcm(ts_ns, payload)

    async def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            try:
                await self._writer.wait_closed()
            except Exception:
                pass
            self._writer = None
        self._reader = None
        if self._mmap is not None:
            self._mmap.close()
            self._mmap = None
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None
