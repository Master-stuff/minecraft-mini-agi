"""On-demand POV JPEG encoding, context_update formatting, and duplicate-speech guard."""

from __future__ import annotations

import io
import json
from typing import Optional

import numpy as np
from PIL import Image

from contracts.blackboard import BlackboardSnapshot
from contracts.clock import MonotonicClock


def encode_pov_jpeg(rgb: np.ndarray, quality: int = 82) -> bytes:
    """Encode a ``(H, W, 3)`` uint8 RGB frame to crisp JPEG bytes for Gemini Live."""
    img = Image.fromarray(rgb.astype(np.uint8, copy=False))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def format_context_update(snapshot: BlackboardSnapshot) -> str:
    """Format a compact non-interrupting Blackboard diff for ``send_context_update``."""
    payload: dict[str, object] = {
        "ts_ns": snapshot.snapshot_ns,
        "bot_speaking": snapshot.bot_speaking,
        "active_tier": snapshot.metrics.active_tier.value,
    }
    if snapshot.telemetry is not None:
        p = snapshot.telemetry.pose
        payload["pose"] = {
            "xyz": [round(p.x, 2), round(p.y, 2), round(p.z, 2)],
            "yaw": round(p.yaw_deg, 1),
            "pitch": round(p.pitch_deg, 1),
            "hp": snapshot.telemetry.health,
            "in_gui": snapshot.telemetry.in_gui,
        }
    if snapshot.active_goal is not None:
        g = snapshot.active_goal
        payload["goal"] = {
            "id": g.goal_id,
            "prompt": g.text_prompt,
            "status": g.status.value,
            "progress": round(g.progress_score, 2),
            "reason": g.status_reason,
        }
    if snapshot.spatial_facts is not None:
        sf = snapshot.spatial_facts
        payload["spatial"] = {
            "enclosed": sf.is_enclosed,
            "enclosure_ratio": round(sf.enclosure_ratio, 2),
            "roof_gaps": len(sf.roof_gaps),
            "wall_gaps": len(sf.wall_gaps),
            "stuck": sf.stuck_detected,
        }
    return json.dumps(payload, separators=(",", ":"))


class DuplicateSpeechGuard:
    """Suppresses spurious duplicate audio restarts immediately after SILENT tool ACKs."""

    def __init__(self, clock: MonotonicClock, suppression_window_s: float = 1.2) -> None:
        self._clock = clock
        self._window_ns = int(suppression_window_s * 1_000_000_000)
        self._last_silent_ack_ns: int = -10_000_000_000
        self._last_user_or_interrupt_ns: int = -10_000_000_000
        self._active_turn_audio_seen: bool = False

    def mark_audio_emitted(self) -> None:
        self._active_turn_audio_seen = True

    def mark_turn_complete(self) -> None:
        self._active_turn_audio_seen = False

    def mark_silent_tool_ack(self, call_id: str) -> None:
        del call_id
        self._last_silent_ack_ns = self._clock.now_ns()

    def mark_user_turn_or_interrupt(self) -> None:
        """Clear suppression when genuine user speech or a crisis interrupt arrives."""
        self._last_user_or_interrupt_ns = self._clock.now_ns()
        self._active_turn_audio_seen = False

    def should_suppress_new_audio_turn(self, *, is_new_turn_start: bool) -> bool:
        """Return True if a new audio turn looks like a duplicate restart post-SILENT ACK."""
        if not is_new_turn_start:
            return False
        now_ns = self._clock.now_ns()
        since_ack = now_ns - self._last_silent_ack_ns
        ack_after_user = self._last_silent_ack_ns > self._last_user_or_interrupt_ns
        return ack_after_user and 0 <= since_ack <= self._window_ns
