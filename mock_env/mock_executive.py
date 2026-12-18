"""Scripted mock conscious Executive validating non-blocking tools & ground-truth checks."""

from __future__ import annotations

from typing import Optional

from contracts.clock import MonotonicClock
from contracts.goals import GoalMode, GoalStatus, MotorGoal
from contracts.interrupts import UrgentInterrupt
from contracts.spatial import VoxelTarget
from mock_env.audio_sim import MockSvcAudioEngine
from orchestrator.blackboard import Blackboard
from orchestrator.progress_watcher import ProgressWatcher


class MockExecutive:
    """Test double simulating Gemini Live API non-blocking mid-sentence behavior."""

    def __init__(
        self,
        clock: MonotonicClock,
        blackboard: Blackboard,
        progress_watcher: ProgressWatcher,
        audio_engine: MockSvcAudioEngine,
    ) -> None:
        self._clock = clock
        self._bb = blackboard
        self._watcher = progress_watcher
        self._audio = audio_engine
        self.received_interrupts: list[UrgentInterrupt] = []

    def on_interrupt(self, interrupt: UrgentInterrupt) -> None:
        self.received_interrupts.append(interrupt)

    def speak_and_set_goal_mid_sentence(
        self,
        utterance: str,
        goal_id: str,
        prompt: str,
        mode: GoalMode = GoalMode.SEMANTIC_STEVE,
        spatial_target: Optional[VoxelTarget] = None,
    ) -> tuple[bool, str]:
        """Simulate Gemini speaking mid-sentence while issuing a NON_BLOCKING/SILENT tool call."""
        now_ns = self._clock.now_ns()
        self._audio.start_speaking(utterance)
        self._bb.set_bot_speaking(True, timestamp_ns=now_ns, utterance=utterance)
        goal = MotorGoal(
            goal_id=goal_id,
            text_prompt=prompt,
            mode=mode,
            spatial_target=spatial_target,
            status=GoalStatus.IN_PROGRESS,
            created_ns=now_ns,
            updated_ns=now_ns,
        )
        return self._watcher.request_goal_change(goal, is_emergency=False)

    def ground_truth_goal_status(self) -> Optional[GoalStatus]:
        """Executive must query ground-truth status from Blackboard instead of assuming success."""
        snap = self._bb.snapshot()
        return None if snap.active_goal is None else snap.active_goal.status
