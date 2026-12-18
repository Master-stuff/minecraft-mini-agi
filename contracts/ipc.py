"""Portable binary IPC framing for /dev/shm frame rings and control sockets.

NOTE: Pure stdlib ``struct``/``dataclasses`` only — zero Linux-specific OS calls
or imports (no ``fcntl``, no ``/dev/shm`` access, no ``AF_UNIX`` side effects)
so this module imports cleanly on Windows Python 3.13+.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import IntEnum

SHM_SLOT_COUNT = 3
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
RGB_BYTES = FRAME_WIDTH * FRAME_HEIGHT * 3  # 921,600 bytes
DEPTH_BYTES = FRAME_WIDTH * FRAME_HEIGHT * 4  # 1,228,800 bytes (float32)

# 64-byte fixed slot header:
# <Q (8B seq) + Q (8B timestamp_ns) + 8f (32B x,y,z,yaw,pitch,fov,near_plane,far_plane)
# + f (4B health) + H (2B hurt_time) + B (1B in_gui) + B (1B hotbar_slot)
# + B (1B on_ground) + 7x (7B reserved) = 64 bytes
SLOT_HEADER_FORMAT = "<QQ8ffHBBB7x"
SLOT_HEADER_SIZE = struct.calcsize(SLOT_HEADER_FORMAT)
assert SLOT_HEADER_SIZE == 64

SLOT_STRIDE_BYTES = SLOT_HEADER_SIZE + RGB_BYTES + DEPTH_BYTES

# Socket frame prefix: <B (1B msg_type) + I (4B payload_len) + Q (8B timestamp_ns) = 13 bytes
IPC_MSG_HEADER_FORMAT = "<BIQ"
IPC_MSG_HEADER_SIZE = struct.calcsize(IPC_MSG_HEADER_FORMAT)
assert IPC_MSG_HEADER_SIZE == 13


class IpcMsgType(IntEnum):
    """Length-prefixed message types sent over the control/audio socket."""

    FRAME_READY = 1
    SVC_RX_PCM = 2
    HID_ACTION = 3
    SVC_TX_PCM = 4
    CMD_FLUSH_AUDIO = 5
    HEARTBEAT = 6


@dataclass(frozen=True, slots=True)
class SlotHeader:
    """Decoded 64-byte header preceding RGB + Depth bytes in a shared-memory slot."""

    seq: int
    timestamp_ns: int
    x: float
    y: float
    z: float
    yaw_deg: float
    pitch_deg: float
    fov_deg: float
    near_plane: float = 0.05
    far_plane: float = 128.0
    health: float = 20.0
    hurt_time: int = 0
    in_gui: bool = False
    hotbar_slot: int = 0
    on_ground: bool = True


def pack_slot_header(header: SlotHeader) -> bytes:
    """Pack a ``SlotHeader`` into exactly 64 little-endian bytes."""
    return struct.pack(
        SLOT_HEADER_FORMAT,
        header.seq,
        header.timestamp_ns,
        header.x,
        header.y,
        header.z,
        header.yaw_deg,
        header.pitch_deg,
        header.fov_deg,
        header.near_plane,
        header.far_plane,
        header.health,
        header.hurt_time,
        1 if header.in_gui else 0,
        header.hotbar_slot,
        1 if header.on_ground else 0,
    )


def unpack_slot_header(buf: bytes | memoryview) -> SlotHeader:
    """Unpack 64 bytes into a ``SlotHeader``."""
    if len(buf) < SLOT_HEADER_SIZE:
        raise ValueError(f"Expected >= {SLOT_HEADER_SIZE} bytes, got {len(buf)}")
    (
        seq,
        ts,
        x,
        y,
        z,
        yaw,
        pitch,
        fov,
        near_plane,
        far_plane,
        hp,
        hurt,
        in_gui,
        slot,
        on_ground,
    ) = struct.unpack_from(SLOT_HEADER_FORMAT, buf, 0)
    return SlotHeader(
        seq=seq,
        timestamp_ns=ts,
        x=x,
        y=y,
        z=z,
        yaw_deg=yaw,
        pitch_deg=pitch,
        fov_deg=fov,
        near_plane=near_plane,
        far_plane=far_plane,
        health=hp,
        hurt_time=hurt,
        in_gui=bool(in_gui),
        hotbar_slot=slot,
        on_ground=bool(on_ground),
    )


def pack_ipc_message(msg_type: IpcMsgType, timestamp_ns: int, payload: bytes) -> bytes:
    """Wrap a payload with a 13-byte binary IPC header."""
    header = struct.pack(IPC_MSG_HEADER_FORMAT, int(msg_type), len(payload), timestamp_ns)
    return header + payload


def unpack_ipc_header(buf: bytes | memoryview) -> tuple[IpcMsgType, int, int]:
    """Return ``(msg_type, payload_len, timestamp_ns)`` from a 13-byte header."""
    if len(buf) < IPC_MSG_HEADER_SIZE:
        raise ValueError(f"Expected >= {IPC_MSG_HEADER_SIZE} bytes, got {len(buf)}")
    raw_type, payload_len, ts = struct.unpack_from(IPC_MSG_HEADER_FORMAT, buf, 0)
    return IpcMsgType(raw_type), payload_len, ts
