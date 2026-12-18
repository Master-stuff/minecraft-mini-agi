"""Priority bypass lane interrupt contracts."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class InterruptKind(str, Enum):
    """Event classes capable of waking the Executive or preempting motor control."""

    DAMAGE_TAKEN = "damage_taken"
    MOB_AMBUSH = "mob_ambush"
    PLAYER_SPEECH_START = "player_speech_start"
    GOAL_STUCK = "goal_stuck"
    PLAN_STEP_DONE = "plan_step_done"
    HEARTBEAT = "heartbeat"


class InterruptSeverity(str, Enum):
    """Priority tier for interrupt routing and audio barge-in."""

    CRITICAL = "critical"
    HIGH = "high"
    NORMAL = "normal"


class UrgentInterrupt(BaseModel):
    """Timestamped interrupt bypassing async summaries."""

    model_config = ConfigDict(frozen=True)

    interrupt_id: str
    kind: InterruptKind
    severity: InterruptSeverity
    timestamp_ns: int = Field(ge=0)
    source: str
    summary: str
    azimuth_deg: Optional[float] = None
    requires_audio_flush: bool = False
    bypasses_hysteresis: bool = False
