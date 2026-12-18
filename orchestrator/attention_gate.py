"""Typed Attention Gate deciding when to wake the Executive or attach a POV frame."""

from __future__ import annotations

from dataclasses import dataclass, field

from contracts.blackboard import BlackboardSnapshot
from contracts.clock import MonotonicClock
from contracts.goals import GoalStatus
from contracts.interrupts import InterruptKind, InterruptSeverity


@dataclass(frozen=True, slots=True)
class AttentionDecision:
    """Routing decision emitted by the deterministic Attention Gate."""

    should_wake_executive: bool
    attach_pov_frame: bool
    use_context_update_only: bool
    reasons: tuple[str, ...] = field(default_factory=tuple)


class AttentionGate:
    """Non-LLM typed router preventing continuous POV video spam and wake thrashing."""

    def __init__(
        self,
        clock: MonotonicClock,
        heartbeat_interval_s: float = 20.0,
        pov_min_cooldown_s: float = 1.0,
    ) -> None:
        self._clock = clock
        self._heartbeat_ns = int(heartbeat_interval_s * 1_000_000_000)
        self._pov_cooldown_ns = int(pov_min_cooldown_s * 1_000_000_000)
        self._last_wake_ns: int = 0
        self._last_pov_ns: int = -10_000_000_000

    def evaluate(
        self, snap: BlackboardSnapshot, *, inspection_requested: bool = False
    ) -> AttentionDecision:
        """Evaluate whether to wake the Executive and whether an on-demand POV frame is warranted."""
        now_ns = self._clock.now_ns()
        reasons: list[str] = []
        critical = False
        high = False
        wants_pov = inspection_requested

        for intr in snap.pending_interrupts:
            reasons.append(intr.kind.value)
            if intr.severity == InterruptSeverity.CRITICAL:
                critical = True
                wants_pov = True
            elif intr.severity == InterruptSeverity.HIGH:
                high = True
                if intr.kind in (InterruptKind.PLAYER_SPEECH_START, InterruptKind.GOAL_STUCK):
                    wants_pov = True

        if snap.active_goal is not None and snap.active_goal.status == GoalStatus.FAILED_STUCK:
            if "goal_failed_stuck" not in reasons:
                reasons.append("goal_failed_stuck")
            high = True
            wants_pov = True

        if inspection_requested:
            reasons.append("spatial_inspection")

        if critical or high or inspection_requested:
            pov_ready = critical or (now_ns - self._last_pov_ns) >= self._pov_cooldown_ns
            attach_pov = bool(wants_pov and pov_ready)
            self._last_wake_ns = now_ns
            if attach_pov:
                self._last_pov_ns = now_ns
            return AttentionDecision(
                should_wake_executive=True,
                attach_pov_frame=attach_pov,
                use_context_update_only=False,
                reasons=tuple(reasons),
            )

        if (now_ns - self._last_wake_ns) >= self._heartbeat_ns:
            self._last_wake_ns = now_ns
            pov_ready = (now_ns - self._last_pov_ns) >= self._pov_cooldown_ns
            if pov_ready:
                self._last_pov_ns = now_ns
            return AttentionDecision(
                should_wake_executive=True,
                attach_pov_frame=pov_ready,
                use_context_update_only=True,
                reasons=("slow_heartbeat",),
            )

        return AttentionDecision(
            should_wake_executive=False,
            attach_pov_frame=False,
            use_context_update_only=False,
            reasons=(),
        )
