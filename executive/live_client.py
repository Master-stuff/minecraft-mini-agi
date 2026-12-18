"""Cloud Gemini Live API client (sole semantic/voice executive, v1beta)."""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from typing import Any, AsyncIterator, Callable, Literal, Optional, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from contracts.blackboard import BlackboardSnapshot
from contracts.clock import MonotonicClock
from contracts.voice import AudioFlushCmd
from executive.audio_resampler import StatefulDownsampler48To16, StatefulUpsampler24To48
from executive.context_manager import DuplicateSpeechGuard, encode_pov_jpeg, format_context_update
from executive.tools import EXECUTIVE_TOOL_DECLARATIONS, ExecutiveToolRouter, ToolResponsePacket


class GeminiLiveConfig(BaseModel):
    """Validated Gemini Live session config enforcing Phase 3 MINIMAL thinking guardrails."""

    model_config = ConfigDict(frozen=True)

    model: str = Field(default_factory=lambda: os.getenv("GEMINI_LIVE_MODEL", "gemini-4-live"))
    api_version: str = "v1beta"
    response_modalities: list[str] = Field(default_factory=lambda: ["AUDIO"])
    thinking_level: Optional[Literal["MINIMAL"]] = "MINIMAL"
    enable_context_window_compression: bool = True
    enable_session_resumption: bool = True
    barge_in_enabled: bool = True
    system_instruction: str = (
        "You are MiniAGI, an embodied Minecraft companion talking over proximity voice chat. "
        "You have a real Minecraft body controlled ONLY through your NON_BLOCKING tools. "
        "Whenever the player asks you to move, walk, follow, jump, look around, chop, mine, craft, "
        "build, hunt, or perform ANY physical action, you MUST immediately call set_motor_goal while speaking. "
        "Default to mode='semantic_steve' with a clear short action text_prompt (e.g. 'chop down an oak tree', "
        "'walk forward', 'mine stone') unless you have exact 3D target_xyz coordinates for mode='spatial_rocket'. "
        "For brief movement commands like 'walk forward' or 'step back', pass a short duration_s (e.g. 2.0-4.0) "
        "so you stop naturally instead of running away. Whenever the player asks you to stop or cancel, "
        "immediately call stop_action. Never claim you are performing a physical action without calling "
        "set_motor_goal first, and never assume a motor goal succeeded until Blackboard ground-truth confirms it."
    )

    @field_validator("thinking_level", mode="before")
    @classmethod
    def _enforce_minimal_thinking(cls, value: object) -> Optional[str]:
        if value is None:
            return None
        text = str(value).upper()
        if text != "MINIMAL":
            raise ValueError(
                f"thinking_level={text!r} forbidden in live loop; must be 'MINIMAL' or None"
            )
        return "MINIMAL"

    def to_setup_dict(self, resumption_handle: Optional[str] = None) -> dict[str, Any]:
        """Build the ``BidiGenerateContentSetup`` config dictionary."""
        cfg: dict[str, Any] = {
            "response_modalities": list(self.response_modalities),
            "output_audio_transcription": {},
            "system_instruction": self.system_instruction,
            "tools": [{"function_declarations": EXECUTIVE_TOOL_DECLARATIONS}],
        }
        if self.thinking_level is not None:
            cfg["thinking_config"] = {"thinking_level": self.thinking_level}
        if self.enable_context_window_compression:
            cfg["context_window_compression"] = {"sliding_window": {}}
        if self.enable_session_resumption:
            cfg["session_resumption"] = (
                {"handle": resumption_handle} if resumption_handle else {}
            )
        if self.barge_in_enabled:
            cfg["realtime_input_config"] = {
                "activity_handling": "START_OF_ACTIVITY_INTERRUPTS",
                "automatic_activity_detection": {
                    "disabled": False,
                    "end_of_speech_sensitivity": "END_SENSITIVITY_HIGH",
                    "silence_duration_ms": 300,
                },
            }
        return cfg


class LiveTransport(Protocol):
    """Minimal async transport interface satisfied by google-genai Live sessions or mocks."""

    async def send_realtime_audio(self, pcm16_bytes: bytes, sample_rate_hz: int = 16000) -> None: ...

    async def send_audio_stream_end(self) -> None: ...

    async def send_realtime_image(self, jpeg_bytes: bytes) -> None: ...

    async def send_context_update(self, text: str) -> None: ...

    async def send_tool_response(self, packet: ToolResponsePacket) -> None: ...


def normalize_genai_server_message(response: Any) -> dict[str, Any]:
    """Convert a ``google-genai`` LiveServerMessage object (or dict) into normalized event dict."""
    if isinstance(response, dict):
        return response

    out: dict[str, Any] = {}
    res_upd = getattr(response, "session_resumption_update", None)
    if res_upd is not None:
        handle = getattr(res_upd, "new_handle", None)
        if handle:
            out["session_resumption_update"] = {"new_handle": handle}

    tool_call = getattr(response, "tool_call", None)
    if tool_call is not None:
        calls = []
        for fc in getattr(tool_call, "function_calls", None) or []:
            calls.append(
                {
                    "id": getattr(fc, "id", ""),
                    "name": getattr(fc, "name", ""),
                    "args": dict(getattr(fc, "args", None) or {}),
                }
            )
        if calls:
            out["tool_call"] = {"function_calls": calls}

    sc = getattr(response, "server_content", None)
    if sc is not None:
        sc_dict: dict[str, Any] = {
            "interrupted": bool(getattr(sc, "interrupted", False)),
            "turn_complete": bool(getattr(sc, "turn_complete", False)),
        }
        out_tx = getattr(sc, "output_transcription", None)
        if out_tx is not None and getattr(out_tx, "text", None):
            sc_dict["output_transcription"] = {"text": out_tx.text}

        mt = getattr(sc, "model_turn", None)
        if mt is not None:
            parts_list = []
            for part in getattr(mt, "parts", None) or []:
                inline = getattr(part, "inline_data", None)
                if inline is not None and getattr(inline, "data", None):
                    parts_list.append(
                        {
                            "inline_data": {
                                "mime_type": getattr(inline, "mime_type", "audio/pcm"),
                                "data": inline.data,
                            }
                        }
                    )
            if parts_list:
                sc_dict["model_turn"] = {"parts": parts_list}
        out["server_content"] = sc_dict

    return out


class GoogleGenAiLiveTransport:
    """Async LiveTransport backed by ``google.genai`` v1beta WebSocket session."""

    def __init__(self, session: Any) -> None:
        self._session = session

    async def send_realtime_audio(self, pcm16_bytes: bytes, sample_rate_hz: int = 16000) -> None:
        from google.genai import types

        await self._session.send_realtime_input(
            audio=types.Blob(data=pcm16_bytes, mime_type=f"audio/pcm;rate={sample_rate_hz}")
        )

    async def send_audio_stream_end(self) -> None:
        await self._session.send_realtime_input(audio_stream_end=True)

    async def send_realtime_image(self, jpeg_bytes: bytes) -> None:
        from google.genai import types

        await self._session.send_realtime_input(
            video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg")
        )

    async def send_context_update(self, text: str) -> None:
        from google.genai import types

        await self._session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=text)]),
            turn_complete=False,
        )

    async def send_tool_response(self, packet: ToolResponsePacket) -> None:
        from google.genai import types

        try:
            fr = types.FunctionResponse(
                id=packet.call_id,
                name=packet.name,
                response=packet.response,
                scheduling=packet.scheduling,
            )
        except TypeError:
            fr = types.FunctionResponse(
                id=packet.call_id,
                name=packet.name,
                response=packet.response,
            )
        await self._session.send_tool_response(function_responses=[fr])

    async def receive_messages(self) -> AsyncIterator[dict[str, Any]]:
        async for resp in self._session.receive():
            yield normalize_genai_server_message(resp)


class GeminiLiveExecutive:
    """Orchestrates bidirectional SVC PCM, on-demand POV frames, and non-blocking tools."""

    def __init__(
        self,
        clock: MonotonicClock,
        config: Optional[GeminiLiveConfig] = None,
        tool_router: Optional[ExecutiveToolRouter] = None,
        on_outgoing_48k_pcm: Optional[Callable[[bytes], None]] = None,
        on_audio_flush: Optional[Callable[[AudioFlushCmd], None]] = None,
    ) -> None:
        self._clock = clock
        self.config = config or GeminiLiveConfig()
        self.tool_router = tool_router or ExecutiveToolRouter(clock)
        self._on_outgoing_48k_pcm = on_outgoing_48k_pcm
        self._on_audio_flush = on_audio_flush

        self.downsampler = StatefulDownsampler48To16()
        self.upsampler = StatefulUpsampler24To48()
        self.speech_guard = DuplicateSpeechGuard(clock)

        self.resumption_handle: Optional[str] = None
        self.suppressed_audio_turns: int = 0
        self.transcript_log: list[str] = []
        self._in_audio_turn: bool = False

    @property
    def is_speaking(self) -> bool:
        """True while Gemini Live is actively streaming an outgoing audio turn."""
        return self._in_audio_turn

    def build_connect_kwargs(self) -> dict[str, Any]:
        """Return exact parameters for ``genai.Client(...).aio.live.connect(...)``."""
        return {
            "model": self.config.model,
            "config": self.config.to_setup_dict(self.resumption_handle),
        }

    async def send_svc_audio_48k(self, transport: LiveTransport, pcm48_bytes: bytes) -> bytes:
        """Downsample isolated 48 kHz player PCM to 16 kHz statefully and stream to Live API."""
        pcm16_bytes = self.downsampler.process_bytes(pcm48_bytes)
        if pcm16_bytes:
            await transport.send_realtime_audio(pcm16_bytes, sample_rate_hz=16000)
        return pcm16_bytes

    async def send_context_update(
        self,
        transport: LiveTransport,
        snapshot: BlackboardSnapshot,
        pov_rgb: Optional[np.ndarray] = None,
    ) -> None:
        """Send non-interrupting Blackboard summary and optional on-demand POV JPEG frame."""
        if pov_rgb is not None:
            await transport.send_realtime_image(encode_pov_jpeg(pov_rgb))
        await transport.send_context_update(format_context_update(snapshot))

    def flush_on_crisis(self, cmd: AudioFlushCmd) -> None:
        """Reset upsampler filter state and clear duplicate-speech state on urgent barge-in."""
        self.upsampler.reset()
        self._in_audio_turn = False
        self.speech_guard.mark_user_turn_or_interrupt()
        if self._on_audio_flush is not None:
            self._on_audio_flush(cmd)

    async def handle_incoming_message(
        self, msg: dict[str, Any], transport: LiveTransport
    ) -> list[ToolResponsePacket]:
        """Process one incoming server event dict from Gemini Live."""
        responses: list[ToolResponsePacket] = []

        if "session_resumption_update" in msg:
            handle = msg["session_resumption_update"].get("new_handle")
            if handle:
                self.resumption_handle = str(handle)

        if "tool_call" in msg:
            for call in msg["tool_call"].get("function_calls", []):
                pkt = self.tool_router.handle_call(
                    call_id=str(call["id"]),
                    name=str(call["name"]),
                    args=dict(call.get("args", {})),
                )
                responses.append(pkt)
                if pkt.scheduling == "SILENT":
                    self.speech_guard.mark_silent_tool_ack(pkt.call_id)
                await transport.send_tool_response(pkt)

        server_content = msg.get("server_content")
        if server_content:
            if server_content.get("interrupted"):
                self.upsampler.reset()
                self._in_audio_turn = False
                self.speech_guard.mark_turn_complete()

            transcript = server_content.get("output_transcription", {}).get("text")
            if transcript:
                self.transcript_log.append(str(transcript))

            model_turn = server_content.get("model_turn", {})
            for part in model_turn.get("parts", []):
                inline = part.get("inline_data")
                if inline and str(inline.get("mime_type", "")).startswith("audio/pcm"):
                    is_new_turn = not self._in_audio_turn
                    if self.speech_guard.should_suppress_new_audio_turn(
                        is_new_turn_start=is_new_turn
                    ):
                        self.suppressed_audio_turns += 1
                        continue
                    self._in_audio_turn = True
                    self.speech_guard.mark_audio_emitted()
                    pcm48 = self.upsampler.process_bytes(bytes(inline["data"]))
                    if pcm48 and self._on_outgoing_48k_pcm is not None:
                        self._on_outgoing_48k_pcm(pcm48)

            if server_content.get("turn_complete"):
                self._in_audio_turn = False
                self.speech_guard.mark_turn_complete()

        return responses

    async def run_session_loop(
        self,
        stop_event: Any,
        *,
        api_key: Optional[str],
        audio_in_queue: asyncio.Queue[bytes],
        image_in_queue: asyncio.Queue[np.ndarray],
        context_in_queue: asyncio.Queue[BlackboardSnapshot],
        status_cb: Optional[Callable[[str], None]] = None,
        transport_factory: Optional[Callable[..., Any]] = None,
        reconnect_delay_s: float = 2.0,
    ) -> None:
        """Maintain persistent Gemini Live WebSocket session with resumption & reconnect."""

        def _set_status(msg: str) -> None:
            if status_cb is not None:
                status_cb(msg)

        while not stop_event.is_set():
            self.upsampler.reset()
            self.downsampler.reset()
            self._in_audio_turn = False
            try:
                if transport_factory is not None:
                    async with transport_factory(self) as transport:
                        _set_status(f"connected ({self.config.model})")
                        await self._pump_session(
                            transport,
                            stop_event=stop_event,
                            audio_in_queue=audio_in_queue,
                            image_in_queue=image_in_queue,
                            context_in_queue=context_in_queue,
                        )
                else:
                    from google import genai

                    client = genai.Client(
                        api_key=api_key,
                        http_options={"api_version": self.config.api_version},
                    )
                    kwargs = self.build_connect_kwargs()
                    async with client.aio.live.connect(**kwargs) as session:
                        transport = GoogleGenAiLiveTransport(session)
                        _set_status(f"connected ({self.config.model})")
                        await self._pump_session(
                            transport,
                            stop_event=stop_event,
                            audio_in_queue=audio_in_queue,
                            image_in_queue=image_in_queue,
                            context_in_queue=context_in_queue,
                        )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                _set_status(f"reconnecting ({type(exc).__name__}: {exc})")
                await asyncio.sleep(reconnect_delay_s)

        _set_status("stopped")

    async def _pump_session(
        self,
        transport: Any,
        *,
        stop_event: Any,
        audio_in_queue: asyncio.Queue[Any],
        image_in_queue: asyncio.Queue[np.ndarray],
        context_in_queue: asyncio.Queue[BlackboardSnapshot],
        batch_bytes: int = 3200,
        end_of_speech_silence_s: float = 0.35,
    ) -> None:
        async def _recv() -> None:
            async for msg in transport.receive_messages():
                if stop_event.is_set():
                    break
                await self.handle_incoming_message(msg, transport)

        async def _audio_send() -> None:
            batch_buf = bytearray()
            speech_active_since_last_end = False
            last_speech_m = time.monotonic()

            while not stop_event.is_set():
                try:
                    item = await asyncio.wait_for(audio_in_queue.get(), timeout=0.05)
                    if isinstance(item, tuple):
                        pcm48, is_speech = item
                    else:
                        pcm48, is_speech = item, True
                    pcm16 = self.downsampler.process_bytes(pcm48)
                    if pcm16:
                        batch_buf.extend(pcm16)
                    if is_speech:
                        speech_active_since_last_end = True
                        last_speech_m = time.monotonic()

                    # Drain any already-queued chunks up to batch boundary without blocking recv.
                    while len(batch_buf) < batch_bytes:
                        try:
                            nxt = audio_in_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            break
                        if isinstance(nxt, tuple):
                            p2, sp2 = nxt
                        else:
                            p2, sp2 = nxt, True
                        pcm16_2 = self.downsampler.process_bytes(p2)
                        if pcm16_2:
                            batch_buf.extend(pcm16_2)
                        if sp2:
                            speech_active_since_last_end = True
                            last_speech_m = time.monotonic()

                    if len(batch_buf) >= batch_bytes:
                        await transport.send_realtime_audio(bytes(batch_buf), sample_rate_hz=16000)
                        batch_buf.clear()
                except asyncio.TimeoutError:
                    pass

                if (
                    speech_active_since_last_end
                    and (time.monotonic() - last_speech_m) >= end_of_speech_silence_s
                ):
                    if batch_buf:
                        await transport.send_realtime_audio(bytes(batch_buf), sample_rate_hz=16000)
                        batch_buf.clear()
                    if hasattr(transport, "send_audio_stream_end"):
                        await transport.send_audio_stream_end()
                    speech_active_since_last_end = False

        async def _vision_ctx_send() -> None:
            while not stop_event.is_set():
                sent_any = False
                # Always prefer latest POV frame; maxsize=1 guarantees freshness.
                with contextlib.suppress(asyncio.QueueEmpty):
                    rgb = image_in_queue.get_nowait()
                    await transport.send_realtime_image(encode_pov_jpeg(rgb))
                    sent_any = True
                # Defer non-urgent background context updates while MiniAGI is speaking.
                if not self.is_speaking:
                    with contextlib.suppress(asyncio.QueueEmpty):
                        snap = context_in_queue.get_nowait()
                        await transport.send_context_update(format_context_update(snap))
                        sent_any = True
                if not sent_any:
                    await asyncio.sleep(0.02)

        recv_task = asyncio.create_task(_recv())
        audio_task = asyncio.create_task(_audio_send())
        vision_task = asyncio.create_task(_vision_ctx_send())
        tasks = [recv_task, audio_task, vision_task]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for t in done:
                exc = t.exception()
                if exc is not None:
                    raise exc
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
