"""Long-term episodic memory, failure lessons, and player relationship contracts."""

from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class EpisodeRecord(BaseModel):
    """Stored episodic experience with optional 512-dim MineCLIP/text embedding."""

    model_config = ConfigDict(frozen=True)

    episode_id: str
    timestamp_ns: int = Field(ge=0)
    kind: str
    summary: str
    world_xyz: Optional[tuple[float, float, float]] = None
    outcome: str = "neutral"
    embedding: Optional[list[float]] = None
    metadata: dict[str, str] = Field(default_factory=dict)


class FailureLesson(BaseModel):
    """Structured failure-to-adaptation record for v1 trial-and-error."""

    model_config = ConfigDict(frozen=True)

    lesson_id: str
    timestamp_ns: int = Field(ge=0)
    failed_goal_prompt: str
    reason: str
    suggested_adaptation: str
    spatial_context: str = ""


class PlayerProfile(BaseModel):
    """Tracked social memory for a player encountered over Simple Voice Chat."""

    model_config = ConfigDict(frozen=True)

    player_uuid: str
    display_name: str
    trust_score: float = Field(default=0.5, ge=0.0, le=1.0)
    last_seen_ns: int = Field(default=0, ge=0)
    notes: list[str] = Field(default_factory=list)
