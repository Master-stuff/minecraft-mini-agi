"""Tests for v1.0-beta executive, stateful streaming PCM resamplers, and portable IPC."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from body_client import InMemoryShmFrameReader, encode_flush_cmd, encode_hid_action
from contracts import (
    ActionTier,
    AudioFlushCmd,
    BodyTelemetry,
    CameraPose,
    DEPTH_BYTES,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    HidAction,
    ManualClock,
    RGB_BYTES,
    SHM_SLOT_COUNT,
    SLOT_HEADER_SIZE,
    SLOT_STRIDE_BYTES,
    SlotHeader,
    pack_slot_header,
)
from executive import (
    GeminiLiveConfig,
    GeminiLiveExecutive,
    StatefulDownsampler48To16,
    StatefulUpsampler24To48,
    ToolResponsePacket,
)
from executive.tools import ExecutiveToolRouter
from orchestrator import Blackboard, ProgressWatcher


class FakeLiveTransport:
    """In-memory mock LiveTransport capturing audio, JPEG POV, context updates, and tool responses."""

    def __init__(self) -> None:
        self.audio_chunks_16k: list[bytes] = []
        self.audio_stream_ends: int = 0
        self.images_jpeg: list[bytes] = []
        self.context_updates: list[str] = []
        self.tool_responses: list[ToolResponsePacket] = []

    async def send_realtime_audio(self, pcm16_bytes: bytes, sample_rate_hz: int = 16000) -> None:
        assert sample_rate_hz == 16000
        self.audio_chunks_16k.append(pcm16_bytes)

    async def send_audio_stream_end(self) -> None:
        self.audio_stream_ends += 1

    async def send_realtime_image(self, jpeg_bytes: bytes) -> None:
        self.images_jpeg.append(jpeg_bytes)

    async def send_context_update(self, text: str) -> None:
        self.context_updates.append(text)

    async def send_tool_response(self, packet: ToolResponsePacket) -> None:
        self.tool_responses.append(packet)

    async def receive_messages(self):
        while True:
            await asyncio.sleep(0.05)
            if False:
                yield {}


def test_stateful_downsampler_48k_to_16k_continuous_sine_no_clicks() -> None:
    """Safeguard #2: 50 consecutive 20 ms chunks match single-shot filtering with zero boundary clicks."""
    sr = 48000
    duration_s = 1.0
    t = np.arange(int(sr * duration_s), dtype=np.float64) / sr
    sine_48k = np.rint(12000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)

    single_shot = StatefulDownsampler48To16().process(sine_48k)

    stream_resampler = StatefulDownsampler48To16()
    chunk_outputs: list[np.ndarray] = []
    latencies_ms: list[float] = []
    for i in range(0, len(sine_48k), 960):
        t0 = time.perf_counter_ns()
        out = stream_resampler.process(sine_48k[i : i + 960])
        latencies_ms.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        chunk_outputs.append(out)

    streamed = np.concatenate(chunk_outputs)
    assert len(streamed) == len(single_shot) == 16000
    # Streaming output must be sample-exact with whole-buffer filtering -> zero boundary clicks!
    assert int(np.max(np.abs(streamed.astype(np.int32) - single_shot.astype(np.int32)))) == 0
    # Also verify smooth second differences in steady-state (after 63-tap filter warmup).
    d2 = np.diff(streamed[100:].astype(np.float64), n=2)
    assert float(np.max(np.abs(d2))) < 400.0
    assert float(np.percentile(latencies_ms, 99)) < 2.0


def test_stateful_upsampler_24k_to_48k_continuous_sine_no_clicks() -> None:
    """Safeguard #2: 24 kHz -> 48 kHz streaming upsampler produces zero boundary discontinuities."""
    sr = 24000
    t = np.arange(sr, dtype=np.float64) / sr
    sine_24k = np.rint(12000.0 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.int16)

    single_shot = StatefulUpsampler24To48().process(sine_24k)

    stream_up = StatefulUpsampler24To48()
    chunks = [stream_up.process(sine_24k[i : i + 480]) for i in range(0, len(sine_24k), 480)]
    streamed = np.concatenate(chunks)

    assert len(streamed) == len(single_shot) == 48000
    assert int(np.max(np.abs(streamed.astype(np.int32) - single_shot.astype(np.int32)))) == 0
    d2 = np.diff(streamed[200:].astype(np.float64), n=2)
    assert float(np.max(np.abs(d2))) < 200.0


def test_gemini_live_config_enforces_minimal_thinking() -> None:
    """Phase 3 Guardrail: thinking_level=MINIMAL & valid realtime_input_config."""
    cfg = GeminiLiveConfig()
    assert cfg.model == "gemini-4-live"
    assert cfg.thinking_level == "MINIMAL"
    setup = cfg.to_setup_dict(resumption_handle="hdl-1")
    assert setup["thinking_config"] == {"thinking_level": "MINIMAL"}
    assert setup["session_resumption"] == {"handle": "hdl-1"}
    assert "context_window_compression" in setup

    rt = setup["realtime_input_config"]
    assert rt["activity_handling"] == "START_OF_ACTIVITY_INTERRUPTS"
    aad = rt["automatic_activity_detection"]
    assert "start_of_activity_interrupts" not in aad
    assert aad["end_of_speech_sensitivity"] == "END_SENSITIVITY_HIGH"
    assert aad["silence_duration_ms"] == 300

    for bad in ("LOW", "MEDIUM", "HIGH", "low"):
        with pytest.raises(ValidationError):
            GeminiLiveConfig(thinking_level=bad)  # type: ignore[arg-type]


async def test_audio_batching_100ms_and_stream_end_after_silence() -> None:
    """20 ms chunks batch into 100 ms (3200B) sends and emit audio_stream_end after silence."""
    clock = ManualClock(start_ns=7_000_000_000)
    bb = Blackboard(clock)
    exec_client = GeminiLiveExecutive(clock)
    transport = FakeLiveTransport()

    audio_q: asyncio.Queue[tuple[bytes, bool]] = asyncio.Queue(maxsize=10)
    img_q: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=1)
    ctx_q: asyncio.Queue[Any] = asyncio.Queue(maxsize=2)
    stop = asyncio.Event()

    # Feed 6 x 20ms active speech chunks (total 1920 samples @ 16k = 3840 bytes -> 1 full 3200B batch + 640B partial).
    chunk_48k = (np.ones(960, dtype=np.int16) * 2000).tobytes()
    for _ in range(6):
        audio_q.put_nowait((chunk_48k, True))

    # Also verify context updates are deferred while is_speaking=True.
    exec_client._in_audio_turn = True
    ctx_q.put_nowait(bb.snapshot())

    task = asyncio.create_task(
        exec_client._pump_session(
            transport,
            stop_event=stop,
            audio_in_queue=audio_q,
            image_in_queue=img_q,
            context_in_queue=ctx_q,
            batch_bytes=3200,
            end_of_speech_silence_s=0.12,
        )
    )
    await asyncio.sleep(0.06)
    assert len(transport.audio_chunks_16k) >= 1
    assert len(transport.audio_chunks_16k[0]) == 3200
    assert len(transport.context_updates) == 0  # deferred while speaking!

    # Wait past silence window -> partial batch flushed & audio_stream_end=True sent; turn ends -> context flushed.
    await asyncio.sleep(0.16)
    assert transport.audio_stream_ends >= 1
    exec_client._in_audio_turn = False
    await asyncio.sleep(0.06)
    assert len(transport.context_updates) == 1

    stop.set()
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass


async def test_non_blocking_silent_tools_duplicate_guard_and_resumption() -> None:
    clock = ManualClock(start_ns=5_000_000_000)
    bb = Blackboard(clock)
    watcher = ProgressWatcher(bb, clock, min_commit_s=6.0)
    transport = FakeLiveTransport()
    emitted_48k: list[bytes] = []
    flushed: list[AudioFlushCmd] = []

    router = ExecutiveToolRouter(
        clock,
        on_set_goal=lambda g: watcher.request_goal_change(g, is_emergency=False),
        on_set_plan=watcher.set_plan,
        on_query_3d_map=lambda: bb.snapshot().spatial_facts,
    )
    exec_client = GeminiLiveExecutive(
        clock,
        tool_router=router,
        on_outgoing_48k_pcm=emitted_48k.append,
        on_audio_flush=flushed.append,
    )

    # 1. Stream isolated 48 kHz player speech + send context update with POV JPEG.
    await exec_client.send_svc_audio_48k(transport, b"\x00\x00" * 960)
    assert len(transport.audio_chunks_16k) == 1 and len(transport.audio_chunks_16k[0]) == 640
    rgb = np.full((480, 640, 3), 128, dtype=np.uint8)
    await exec_client.send_context_update(transport, bb.snapshot(), pov_rgb=rgb)
    assert len(transport.images_jpeg) == 1
    assert len(transport.context_updates) == 1

    # 2. Server sends session resumption update + NON_BLOCKING tool call mid-sentence.
    msg_tool: dict[str, Any] = {
        "session_resumption_update": {"new_handle": "resume-xyz"},
        "tool_call": {
            "function_calls": [
                {
                    "id": "call-1",
                    "name": "set_motor_goal",
                    "args": {"text_prompt": "chop oak tree", "mode": "semantic_steve"},
                }
            ]
        },
    }
    resps = await exec_client.handle_incoming_message(msg_tool, transport)
    assert exec_client.resumption_handle == "resume-xyz"
    assert len(resps) == 1
    assert resps[0].scheduling == "SILENT"
    assert transport.tool_responses[0].response["accepted"] is True
    assert bb.snapshot().active_goal is not None
    assert bb.snapshot().active_goal.text_prompt == "chop oak tree"

    # 3. Duplicate-Speech Guard: unsolicited audio turn immediately after SILENT ACK is suppressed.
    clock.advance_ms(200)
    dup_audio = (np.ones(480, dtype=np.int16) * 1000).tobytes()
    await exec_client.handle_incoming_message(
        {
            "server_content": {
                "model_turn": {"parts": [{"inline_data": {"mime_type": "audio/pcm", "data": dup_audio}}]},
                "turn_complete": True,
            }
        },
        transport,
    )
    assert exec_client.suppressed_audio_turns == 1
    assert len(emitted_48k) == 0

    # 4. Genuine new user turn / crisis clears guard and emits upsampled 48 kHz PCM.
    exec_client.speech_guard.mark_user_turn_or_interrupt()
    await exec_client.handle_incoming_message(
        {
            "server_content": {
                "output_transcription": {"text": "On it!"},
                "model_turn": {"parts": [{"inline_data": {"mime_type": "audio/pcm", "data": dup_audio}}]},
                "turn_complete": True,
            }
        },
        transport,
    )
    assert len(emitted_48k) == 1
    assert len(emitted_48k[0]) == 960 * 2
    assert exec_client.transcript_log == ["On it!"]

    # 5. Crisis flush resets upsampler and triggers flush callback.
    cmd = AudioFlushCmd(timestamp_ns=clock.now_ns(), reason="damage", interrupt_id="i-1")
    exec_client.flush_on_crisis(cmd)
    assert len(flushed) == 1


def test_portable_body_client_shm_slot_decoder_on_windows() -> None:
    """Safeguard #3 & Portability: decode 64B header (with near/far/in_gui) + RGB + raw GL depth."""
    backing = bytearray(SHM_SLOT_COUNT * SLOT_STRIDE_BYTES)
    hdr = SlotHeader(
        seq=7,
        timestamp_ns=555_000,
        x=1.25,
        y=65.62,
        z=-3.5,
        yaw_deg=15.0,
        pitch_deg=-5.0,
        fov_deg=70.0,
        near_plane=0.05,
        far_plane=128.0,
        health=17.0,
        hurt_time=2,
        in_gui=True,
        hotbar_slot=2,
        on_ground=True,
    )
    rgb = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 200, dtype=np.uint8).tobytes()
    raw_depth = np.full((FRAME_HEIGHT, FRAME_WIDTH), 0.75, dtype="<f4").tobytes()

    slot_idx = 1
    base = slot_idx * SLOT_STRIDE_BYTES
    backing[base : base + SLOT_HEADER_SIZE] = pack_slot_header(hdr)
    backing[base + SLOT_HEADER_SIZE : base + SLOT_HEADER_SIZE + RGB_BYTES] = rgb
    backing[base + SLOT_HEADER_SIZE + RGB_BYTES : base + SLOT_STRIDE_BYTES] = raw_depth

    reader = InMemoryShmFrameReader(backing)
    frame = reader.read_slot(slot_idx)
    assert frame.telemetry.in_gui is True
    assert pytest.approx(frame.telemetry.pose.near_plane, rel=1e-6) == 0.05
    assert pytest.approx(frame.telemetry.pose.far_plane, rel=1e-6) == 128.0
    assert frame.rgb.shape == (480, 640, 3) and int(frame.rgb[0, 0, 0]) == 200
    assert frame.raw_gl_depth.shape == (480, 640) and pytest.approx(float(frame.raw_gl_depth[0, 0]), rel=1e-6) == 0.75

    # Also validate HID & flush wire framing helpers.
    hid_wire = encode_hid_action(HidAction(timestamp_ns=555_001, tier=ActionTier.TIER_0_REFLEX, escape=True))
    flush_wire = encode_flush_cmd(AudioFlushCmd(timestamp_ns=555_002, reason="crisis", interrupt_id="c1"))
    assert len(hid_wire) > 13 and len(flush_wire) > 13
