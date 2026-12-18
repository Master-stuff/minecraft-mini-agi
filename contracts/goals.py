"""Motor goals, ground-truth verification statuses, and multi-step plan contracts."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

from contracts.spatial import VoxelTarget


class GoalMode(str, Enum):
    """Execution routing mode for a MotorGoal."""

    SPATIAL_ROCKET = "spatial_rocket"
    SEMANTIC_STEVE = "semantic_steve"
    SOCIAL_IDLE = "social_idle"
    REFLEX_EVADE = "reflex_evade"


class GoalStatus(str, Enum):
    """Ground-truth lifecycle status maintained by the 5 Hz Progress Watcher."""

    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED_STUCK = "failed_stuck"
    PREEMPTED_EMERGENCY = "preempted_emergency"
    CANCELLED = "cancelled"


class MotorGoal(BaseModel):
    """Current embodied objective evaluated against ground-truth world state."""

    model_config = ConfigDict(frozen=True)

    goal_id: str
    text_prompt: str
    mode: GoalMode = GoalMode.SEMANTIC_STEVE
    spatial_target: Optional[VoxelTarget] = None
    status: GoalStatus = GoalStatus.IN_PROGRESS
    status_reason: str = ""
    progress_score: float = Field(default=0.0, ge=0.0, le=1.0)
    created_ns: int = Field(ge=0)
    updated_ns: int = Field(ge=0)
    min_commit_s: float = Field(default=6.0, ge=0.0, le=30.0)
    duration_s: Optional[float] = Field(default=None, gt=0.0, le=300.0)
    source: str = "executive"


class PlanStep(BaseModel):
    """Single step inside an Executive multi-step plan."""

    model_config = ConfigDict(frozen=True)

    step_id: str
    description: str
    goal_prompt: str
    mode: GoalMode = GoalMode.SEMANTIC_STEVE
    spatial_target: Optional[VoxelTarget] = None
    duration_s: Optional[float] = Field(default=None, gt=0.0, le=300.0)
    status: GoalStatus = GoalStatus.IN_PROGRESS


class ExecutionPlan(BaseModel):
    """Ordered plan advanced deterministically at 5 Hz without speech interrupts."""

    model_config = ConfigDict(frozen=True)

    plan_id: str
    title: str
    steps: list[PlanStep] = Field(default_factory=list)
    active_step_index: int = Field(default=0, ge=0)
    updated_ns: int = Field(ge=0)
    source: str = "executive"
