"""Single async off-GPU episodic memory Curator (every 3-5 min / idle, zero live locks)."""

from __future__ import annotations

import asyncio
import hashlib
from collections import defaultdict

from contracts.clock import MonotonicClock
from contracts.memory import FailureLesson
from memory.store import EpisodicMemoryStore


class AsyncMemoryCurator:
    """Periodically consolidates repeated failure episodes into structured FailureLessons."""

    def __init__(
        self,
        store: EpisodicMemoryStore,
        clock: MonotonicClock,
        *,
        interval_s: float = 240.0,
    ) -> None:
        self._store = store
        self._clock = clock
        self.interval_s = interval_s
        self.curated_lessons_count: int = 0

    def curate_once(self) -> int:
        """Consolidate repeated failure episodes into lessons off-GPU without Blackboard locks."""
        failures = self._store.list_episodes(kind="failure", limit=200)
        if not failures:
            return 0

        grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
        for ep in failures:
            goal_prompt = ep.metadata.get("goal_prompt", ep.summary).strip().lower()
            reason = ep.metadata.get("reason", ep.outcome).strip().lower()
            grouped[(goal_prompt, reason)].append(ep.summary)

        created = 0
        now_ns = self._clock.now_ns()
        for (goal_prompt, reason), summaries in grouped.items():
            if len(summaries) < 2:
                continue
            digest = hashlib.sha1(f"{goal_prompt}|{reason}".encode("utf-8")).hexdigest()[:12]
            lesson = FailureLesson(
                lesson_id=f"curated-{digest}",
                timestamp_ns=now_ns,
                failed_goal_prompt=goal_prompt,
                reason=reason,
                suggested_adaptation=(
                    f"Repeated failure ({len(summaries)}x) on '{goal_prompt}' due to '{reason}'. "
                    "Try repositioning, jumping/pillaring, or selecting a spatial mask target."
                ),
                spatial_context="curated_offline",
            )
            self._store.save_failure_lesson(lesson)
            created += 1

        self.curated_lessons_count += created
        return created

    async def run_periodic(self, stop_event: asyncio.Event) -> None:
        """Run periodic curation every 3-5 minutes without touching live Blackboard locks."""
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                self.curate_once()
