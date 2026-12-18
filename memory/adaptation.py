"""v1 trial-and-error adaptation: MineCLIP progress scoring + failure-lesson retrieval."""

from __future__ import annotations

import uuid
from collections import deque
from typing import Optional

from contracts.clock import MonotonicClock
from contracts.goals import GoalStatus, MotorGoal
from contracts.memory import EpisodeRecord, FailureLesson
from contracts.spatial import SpatialFacts
from memory.store import EpisodicMemoryStore


class TrialAndErrorAdapter:
    """Tracks visual progress trends and turns FAILED_STUCK outcomes into actionable lessons."""

    def __init__(self, store: EpisodicMemoryStore, clock: MonotonicClock) -> None:
        self._store = store
        self._clock = clock
        self._progress_window: dict[str, deque[float]] = {}
        self._recorded_failures: set[str] = set()

    def record_progress(self, goal_id: str, score: float) -> str:
        """Track recent visual/MineCLIP scores and return ``improving | stalled | regressing``."""
        buf = self._progress_window.setdefault(goal_id, deque(maxlen=10))
        buf.append(float(score))
        if len(buf) < 4:
            return "improving"
        delta = buf[-1] - buf[0]
        if delta >= 0.05:
            return "improving"
        if delta <= -0.05:
            return "regressing"
        return "stalled"

    def handle_goal_outcome(
        self,
        goal: MotorGoal,
        *,
        world_xyz: Optional[tuple[float, float, float]] = None,
        spatial_facts: Optional[SpatialFacts] = None,
        embedding: Optional[list[float]] = None,
    ) -> Optional[FailureLesson]:
        """Persist episode + adaptation lesson whenever a goal fails stuck."""
        if goal.status != GoalStatus.FAILED_STUCK or goal.goal_id in self._recorded_failures:
            return None

        self._recorded_failures.add(goal.goal_id)
        now_ns = self._clock.now_ns()
        spatial_summary = ""
        suggestion = "Reposition and retry with a clearer line-of-sight or break obstacle."
        if spatial_facts is not None:
            spatial_summary = (
                f"enclosed={spatial_facts.is_enclosed}, obstacle={spatial_facts.nearest_obstacle_m:.2f}m, "
                f"roof_gaps={len(spatial_facts.roof_gaps)}, wall_gaps={len(spatial_facts.wall_gaps)}"
            )
            if spatial_facts.nearest_obstacle_m < 1.5:
                suggestion = "Obstacle blocking path (<1.5 m): jump/strafe around or break blocking voxel."
            elif spatial_facts.roof_gaps:
                suggestion = "Target elevated (roof gap): pillar up or use ROCKET-1 PLACE mask from side wall."

        ep = EpisodeRecord(
            episode_id=f"fail-{uuid.uuid4().hex[:8]}",
            timestamp_ns=now_ns,
            kind="failure",
            summary=f"Stuck on '{goal.text_prompt}': {goal.status_reason}",
            world_xyz=world_xyz,
            outcome="failed_stuck",
            embedding=embedding,
            metadata={"goal_prompt": goal.text_prompt, "reason": goal.status_reason},
        )
        self._store.save_episode(ep)

        lesson = FailureLesson(
            lesson_id=f"lesson-{uuid.uuid4().hex[:8]}",
            timestamp_ns=now_ns,
            failed_goal_prompt=goal.text_prompt,
            reason=goal.status_reason or "failed_stuck",
            suggested_adaptation=suggestion,
            spatial_context=spatial_summary,
        )
        self._store.save_failure_lesson(lesson)
        return lesson

    def get_adaptation_hints(self, goal_prompt: str, limit: int = 3) -> list[str]:
        """Retrieve past failure lessons relevant to ``goal_prompt`` for Executive refinement."""
        lessons = self._store.find_lessons_for_goal(goal_prompt, limit=limit)
        return [f"[{l.reason}] -> {l.suggested_adaptation}" for l in lessons]
