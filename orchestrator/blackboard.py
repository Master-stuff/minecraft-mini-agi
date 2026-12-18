"""Thread-safe RAM Blackboard enforcing monotonic timestamp freshness."""

from __future__ import annotations

import threading
from typing import Optional

from contracts.blackboard import BlackboardSnapshot, LoopLatencyMetrics
from contracts.body import ActionTier, BodyTelemetry
from contracts.clock import MonotonicClock
from contracts.goals import ExecutionPlan, MotorGoal
from contracts.interrupts import UrgentInterrupt
from contracts.spatial import SpatialFacts
from contracts.voice import SpeakerBearing


class Blackboard:
    """Single source of truth shared across motor, spatial, memory, and executive modules."""

    def __init__(self, clock: MonotonicClock) -> None:
        self._clock = clock
        self._lock = threading.RLock()

        self._telemetry: Optional[BodyTelemetry] = None
        self._telemetry_ts_ns: int = -1

        self._spatial_facts: Optional[SpatialFacts] = None
        self._spatial_ts_ns: int = -1

        self._active_goal: Optional[MotorGoal] = None
        self._goal_ts_ns: int = -1

        self._active_plan: Optional[ExecutionPlan] = None
        self._plan_ts_ns: int = -1

        self._active_speaker: Optional[SpeakerBearing] = None
        self._speaker_ts_ns: int = -1

        self._bot_speaking: bool = False
        self._bot_speaking_ts_ns: int = -1
        self._last_bot_utterance: str = ""

        self._pending_interrupts: list[UrgentInterrupt] = []
        self._stale_writes_rejected: int = 0
        self._metrics = LoopLatencyMetrics(timestamp_ns=clock.now_ns())

    @property
    def stale_writes_rejected(self) -> int:
        with self._lock:
            return self._stale_writes_rejected

    @property
    def bot_speaking(self) -> bool:
        with self._lock:
            return self._bot_speaking

    def update_telemetry(self, telemetry: BodyTelemetry) -> bool:
        with self._lock:
            if telemetry.timestamp_ns < self._telemetry_ts_ns:
                self._stale_writes_rejected += 1
                return False
            self._telemetry = telemetry
            self._telemetry_ts_ns = telemetry.timestamp_ns
            return True

    def update_spatial_facts(self, facts: SpatialFacts) -> bool:
        with self._lock:
            if facts.timestamp_ns < self._spatial_ts_ns:
                self._stale_writes_rejected += 1
                return False
            self._spatial_facts = facts
            self._spatial_ts_ns = facts.timestamp_ns
            self._metrics = self._metrics.model_copy(
                update={
                    "timestamp_ns": facts.timestamp_ns,
                    "geometry_bridge_ms": facts.compute_ms,
                }
            )
            return True

    def set_active_goal(self, goal: MotorGoal) -> bool:
        with self._lock:
            if goal.updated_ns < self._goal_ts_ns:
                self._stale_writes_rejected += 1
                return False
            self._active_goal = goal
            self._goal_ts_ns = goal.updated_ns
            return True

    def set_active_plan(self, plan: ExecutionPlan) -> bool:
        with self._lock:
            if plan.updated_ns < self._plan_ts_ns:
                self._stale_writes_rejected += 1
                return False
            self._active_plan = plan
            self._plan_ts_ns = plan.updated_ns
            return True

    def update_speaker(self, bearing: SpeakerBearing) -> bool:
        with self._lock:
            if bearing.timestamp_ns < self._speaker_ts_ns:
                self._stale_writes_rejected += 1
                return False
            self._active_speaker = bearing
            self._speaker_ts_ns = bearing.timestamp_ns
            return True

    def set_bot_speaking(
        self, speaking: bool, timestamp_ns: Optional[int] = None, utterance: Optional[str] = None
    ) -> bool:
        ts = self._clock.now_ns() if timestamp_ns is None else timestamp_ns
        with self._lock:
            if ts < self._bot_speaking_ts_ns:
                self._stale_writes_rejected += 1
                return False
            self._bot_speaking = speaking
            self._bot_speaking_ts_ns = ts
            if utterance is not None:
                self._last_bot_utterance = utterance
            return True

    def push_interrupt(self, interrupt: UrgentInterrupt) -> None:
        """Append an urgent raw event that bypasses async summarization."""
        with self._lock:
            self._pending_interrupts.append(interrupt)

    def peek_interrupts(self) -> list[UrgentInterrupt]:
        with self._lock:
            return list(self._pending_interrupts)

    def pop_interrupts(self) -> list[UrgentInterrupt]:
        with self._lock:
            items = list(self._pending_interrupts)
            self._pending_interrupts.clear()
            return items

    def update_metrics(
        self,
        *,
        motor_tick_ms: Optional[float] = None,
        geometry_bridge_ms: Optional[float] = None,
        mask_projection_ms: Optional[float] = None,
        barge_in_flush_ms: Optional[float] = None,
        vram_allocated_mb: Optional[float] = None,
        vram_reserved_mb: Optional[float] = None,
        active_tier: Optional[ActionTier] = None,
    ) -> None:
        with self._lock:
            updates: dict[str, object] = {
                "timestamp_ns": self._clock.now_ns(),
                "stale_writes_rejected": self._stale_writes_rejected,
            }
            if motor_tick_ms is not None:
                updates["motor_tick_ms"] = motor_tick_ms
            if geometry_bridge_ms is not None:
                updates["geometry_bridge_ms"] = geometry_bridge_ms
            if mask_projection_ms is not None:
                updates["mask_projection_ms"] = mask_projection_ms
            if barge_in_flush_ms is not None:
                updates["barge_in_flush_ms"] = barge_in_flush_ms
            if vram_allocated_mb is not None:
                updates["vram_allocated_mb"] = vram_allocated_mb
            if vram_reserved_mb is not None:
                updates["vram_reserved_mb"] = vram_reserved_mb
            if active_tier is not None:
                updates["active_tier"] = active_tier
            self._metrics = self._metrics.model_copy(update=updates)

    def snapshot(self) -> BlackboardSnapshot:
        """Return an immutable point-in-time snapshot of all Blackboard domains."""
        with self._lock:
            metrics = self._metrics.model_copy(
                update={"stale_writes_rejected": self._stale_writes_rejected}
            )
            return BlackboardSnapshot(
                snapshot_ns=self._clock.now_ns(),
                telemetry=self._telemetry,
                spatial_facts=self._spatial_facts,
                active_goal=self._active_goal,
                active_plan=self._active_plan,
                active_speaker=self._active_speaker,
                bot_speaking=self._bot_speaking,
                last_bot_utterance=self._last_bot_utterance,
                pending_interrupts=list(self._pending_interrupts),
                metrics=metrics,
            )
