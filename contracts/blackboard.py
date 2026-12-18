"""Shared Blackboard snapshot and per-loop latency metric contracts."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from contracts.body import ActionTier, BodyTelemetry
from contracts.goals import ExecutionPlan, MotorGoal
from contracts.interrupts import UrgentInterrupt
from contracts.spatial import SpatialFacts
from contracts.voice import SpeakerBearing


class LoopLatencyMetrics(BaseModel):
    """Measured latencies and health counters published to the lazy dashboard."""

    model_config = ConfigDict(frozen=True)

    timestamp_ns: int = Field(ge=0)
    motor_tick_ms: float = Field(default=0.0, ge=0.0)
    geometry_bridge_ms: float = Field(default=0.0, ge=0.0)
    mask_projection_ms: float = Field(default=0.0, ge=0.0)
    barge_in_flush_ms: float = Field(default=0.0, ge=0.0)
    stale_writes_rejected: int = Field(default=0, ge=0)
    vram_allocated_mb: float = Field(default=0.0, ge=0.0)
    vram_reserved_mb: float = Field(default=0.0, ge=0.0)
    active_tier: ActionTier = ActionTier.IDLE


class BlackboardSnapshot(BaseModel):
    """Immutable point-in-time view of the shared Blackboard."""

    model_config = ConfigDict(frozen=True)

    snapshot_ns: int = Field(ge=0)
    telemetry: Optional[BodyTelemetry] = None
    spatial_facts: Optional[SpatialFacts] = None
    active_goal: Optional[MotorGoal] = None
    active_plan: Optional[ExecutionPlan] = None
    active_speaker: Optional[SpeakerBearing] = None
    bot_speaking: bool = False
    last_bot_utterance: str = ""
    pending_interrupts: list[UrgentInterrupt] = Field(default_factory=list)
    metrics: LoopLatencyMetrics
