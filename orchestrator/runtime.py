"""Unified async/deterministic orchestrator runtime wiring Blackboard, Bypass, Watcher, Gate & Arbitrator."""

from __future__ import annotations

import time
from typing import Optional

from contracts.body import BodyTelemetry, HidAction
from contracts.clock import MonotonicClock
from contracts.spatial import SpatialFacts
from contracts.voice import VoiceActivityEvent
from orchestrator.attention_gate import AttentionDecision, AttentionGate
from orchestrator.blackboard import Blackboard
from orchestrator.bypass_lane import PriorityBypassLane
from orchestrator.motor_arbitrator import MotorArbitrator
from orchestrator.progress_watcher import ProgressWatcher


class OrchestratorRuntime:
    """Coordinates all live control-loop bridges around the single RAM Blackboard."""

    def __init__(
        self,
        clock: MonotonicClock,
        blackboard: Optional[Blackboard] = None,
        bypass_lane: Optional[PriorityBypassLane] = None,
        progress_watcher: Optional[ProgressWatcher] = None,
        attention_gate: Optional[AttentionGate] = None,
        motor_arbitrator: Optional[MotorArbitrator] = None,
    ) -> None:
        self.clock = clock
        self.blackboard = blackboard or Blackboard(clock)
        self.bypass_lane = bypass_lane or PriorityBypassLane(self.blackboard, clock)
        self.progress_watcher = progress_watcher or ProgressWatcher(self.blackboard, clock)
        self.attention_gate = attention_gate or AttentionGate(clock)
        self.motor_arbitrator = motor_arbitrator or MotorArbitrator(clock)

    def step_tick(
        self,
        telemetry: BodyTelemetry,
        *,
        spatial_facts: Optional[SpatialFacts] = None,
        voice_event: Optional[VoiceActivityEvent] = None,
        progress_score: float = 0.0,
        goal_completed_signal: bool = False,
        run_watcher: bool = True,
        inspection_requested: bool = False,
        dt_s: float = 0.05,
        rocket_action: Optional[HidAction] = None,
        steve_action: Optional[HidAction] = None,
        gui_action: Optional[HidAction] = None,
    ) -> tuple[HidAction, AttentionDecision]:
        """Execute one deterministic 20 Hz control tick."""
        t0 = time.perf_counter_ns()

        self.blackboard.update_telemetry(telemetry)
        self.bypass_lane.ingest_telemetry(telemetry)

        if spatial_facts is not None:
            self.blackboard.update_spatial_facts(spatial_facts)

        if voice_event is not None:
            self.bypass_lane.ingest_voice_activity(voice_event)

        if run_watcher:
            self.progress_watcher.tick(
                progress_score=progress_score,
                goal_completed_signal=goal_completed_signal,
            )

        snap = self.blackboard.snapshot()
        decision = self.attention_gate.evaluate(snap, inspection_requested=inspection_requested)
        action = self.motor_arbitrator.step(
            snap,
            dt_s=dt_s,
            rocket_action=rocket_action,
            steve_action=steve_action,
            gui_action=gui_action,
        )

        # Consume interrupts once handled by motor + attention gate.
        self.blackboard.pop_interrupts()

        mask_ms = (
            self.motor_arbitrator.last_mask_prompt.compute_ms
            if self.motor_arbitrator.last_mask_prompt is not None
            else 0.0
        )
        motor_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        self.blackboard.update_metrics(
            motor_tick_ms=motor_ms,
            mask_projection_ms=mask_ms,
            active_tier=action.tier,
        )
        return action, decision
