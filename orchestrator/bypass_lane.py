"""Priority Bypass Lane for <100 ms crisis barge-in and urgent interrupts."""

from __future__ import annotations

import uuid
from typing import Callable, Optional

from contracts.body import BodyTelemetry
from contracts.clock import MonotonicClock
from contracts.interrupts import InterruptKind, InterruptSeverity, UrgentInterrupt
from contracts.voice import AudioFlushCmd, VoiceActivityEvent
from orchestrator.blackboard import Blackboard


class PriorityBypassLane:
    """Routes raw damage, ambush, and speaker VAD interrupts immediately without async lag."""

    def __init__(
        self,
        blackboard: Blackboard,
        clock: MonotonicClock,
        on_audio_flush: Optional[Callable[[AudioFlushCmd], float | None]] = None,
        on_executive_interrupt: Optional[Callable[[UrgentInterrupt], None]] = None,
        vad_min_consecutive_chunks: int = 1,
    ) -> None:
        self._bb = blackboard
        self._clock = clock
        self._on_audio_flush = on_audio_flush
        self._on_executive_interrupt = on_executive_interrupt
        self._vad_min_consecutive_chunks = max(1, vad_min_consecutive_chunks)
        self._consecutive_active_vad: int = 0
        self._prev_health: Optional[float] = None
        self._prev_hurt_time: int = 0

    def _trigger_flush(self, now_ns: int, reason: str, interrupt_id: str) -> None:
        cmd = AudioFlushCmd(timestamp_ns=now_ns, reason=reason, interrupt_id=interrupt_id)
        if self._on_audio_flush is not None:
            measured = self._on_audio_flush(cmd)
            flush_ms = float(measured) if measured is not None else (self._clock.now_ns() - now_ns) / 1_000_000.0
            self._bb.update_metrics(barge_in_flush_ms=flush_ms)
        self._bb.set_bot_speaking(False, timestamp_ns=now_ns)

    def ingest_telemetry(self, telemetry: BodyTelemetry) -> Optional[UrgentInterrupt]:
        """Detect damage or hurt_time rising edge and fire immediate barge-in if needed."""
        health_dropped = self._prev_health is not None and telemetry.health < self._prev_health - 1e-4
        hurt_rising = telemetry.hurt_time > 0 and self._prev_hurt_time == 0
        self._prev_health = telemetry.health
        self._prev_hurt_time = telemetry.hurt_time

        if not (health_dropped or hurt_rising):
            return None

        now_ns = max(self._clock.now_ns(), telemetry.timestamp_ns)
        int_id = f"dmg-{uuid.uuid4().hex[:8]}"
        interrupt = UrgentInterrupt(
            interrupt_id=int_id,
            kind=InterruptKind.DAMAGE_TAKEN,
            severity=InterruptSeverity.CRITICAL,
            timestamp_ns=now_ns,
            source="bypass_lane",
            summary=f"Damage taken (hp={telemetry.health:.1f}, az={telemetry.damage_source_azimuth_deg})",
            azimuth_deg=telemetry.damage_source_azimuth_deg,
            requires_audio_flush=True,
            bypasses_hysteresis=True,
        )
        self._trigger_flush(now_ns, reason="damage_taken", interrupt_id=int_id)
        self._bb.push_interrupt(interrupt)
        if self._on_executive_interrupt is not None:
            self._on_executive_interrupt(interrupt)
        return interrupt

    def inject_ambush(self, azimuth_deg: float, summary: str = "Mob ambush detected") -> UrgentInterrupt:
        """Directly inject a critical mob-ambush interrupt."""
        now_ns = self._clock.now_ns()
        int_id = f"amb-{uuid.uuid4().hex[:8]}"
        interrupt = UrgentInterrupt(
            interrupt_id=int_id,
            kind=InterruptKind.MOB_AMBUSH,
            severity=InterruptSeverity.CRITICAL,
            timestamp_ns=now_ns,
            source="bypass_lane",
            summary=summary,
            azimuth_deg=azimuth_deg,
            requires_audio_flush=True,
            bypasses_hysteresis=True,
        )
        self._trigger_flush(now_ns, reason="mob_ambush", interrupt_id=int_id)
        self._bb.push_interrupt(interrupt)
        if self._on_executive_interrupt is not None:
            self._on_executive_interrupt(interrupt)
        return interrupt

    def ingest_voice_activity(self, event: VoiceActivityEvent) -> Optional[UrgentInterrupt]:
        """Track active speaker bearing and barge-in only after sustained speech."""
        if not event.active:
            self._consecutive_active_vad = 0
            return None

        self._consecutive_active_vad += 1
        self._bb.update_speaker(event.bearing)

        if self._consecutive_active_vad < self._vad_min_consecutive_chunks:
            return None

        if self._bb.bot_speaking:
            now_ns = max(self._clock.now_ns(), event.timestamp_ns)
            int_id = f"vad-{uuid.uuid4().hex[:8]}"
            interrupt = UrgentInterrupt(
                interrupt_id=int_id,
                kind=InterruptKind.PLAYER_SPEECH_START,
                severity=InterruptSeverity.HIGH,
                timestamp_ns=now_ns,
                source="bypass_lane",
                summary=f"Player {event.bearing.speaker_name or event.speaker_uuid} started speaking",
                azimuth_deg=event.bearing.azimuth_deg,
                requires_audio_flush=True,
                bypasses_hysteresis=False,
            )
            self._trigger_flush(now_ns, reason="player_barge_in", interrupt_id=int_id)
            self._bb.push_interrupt(interrupt)
            if self._on_executive_interrupt is not None:
                self._on_executive_interrupt(interrupt)
            return interrupt
        return None
