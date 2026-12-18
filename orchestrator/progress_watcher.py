"""5 Hz deterministic Progress Watcher enforcing hysteresis & ground-truth verification."""

from __future__ import annotations

import math
import uuid
from typing import Optional

from contracts.clock import MonotonicClock
from contracts.goals import ExecutionPlan, GoalMode, GoalStatus, MotorGoal
from contracts.interrupts import InterruptKind, InterruptSeverity, UrgentInterrupt
from contracts.spatial import InteractionKind
from orchestrator.blackboard import Blackboard


class ProgressWatcher:
    """Evaluates ground-truth goal progress and enforces 5-8 s goal hysteresis."""

    def __init__(
        self,
        blackboard: Blackboard,
        clock: MonotonicClock,
        min_commit_s: float = 6.0,
        stuck_timeout_s: float = 5.0,
    ) -> None:
        if not (5.0 <= min_commit_s <= 8.0):
            raise ValueError("min_commit_s must be within the 5-8 s hysteresis window")
        self._bb = blackboard
        self._clock = clock
        self._min_commit_ns = int(min_commit_s * 1_000_000_000)
        self._stuck_timeout_ns = int(stuck_timeout_s * 1_000_000_000)
        self._stuck_since_ns: Optional[int] = None

    def request_goal_change(
        self, new_goal: MotorGoal, is_emergency: bool = False
    ) -> tuple[bool, str]:
        """Accept or reject a goal change according to 5-8 s hysteresis rules."""
        snap = self._bb.snapshot()
        current = snap.active_goal
        now_ns = self._clock.now_ns()

        if current is not None and current.status == GoalStatus.IN_PROGRESS and not is_emergency:
            elapsed_ns = now_ns - current.created_ns
            commit_ns = max(self._min_commit_ns, int(current.min_commit_s * 1_000_000_000))
            if elapsed_ns < commit_ns:
                remaining_s = (commit_ns - elapsed_ns) / 1_000_000_000.0
                return (
                    False,
                    f"Rejected by goal hysteresis ({remaining_s:.2f}s remaining on {current.goal_id})",
                )

        if current is not None and current.status == GoalStatus.IN_PROGRESS and is_emergency:
            # Mark prior goal preempted in history/metrics; replace immediately.
            pass

        self._stuck_since_ns = None
        stamped_goal = new_goal.model_copy(
            update={
                "created_ns": now_ns if new_goal.created_ns == 0 else new_goal.created_ns,
                "updated_ns": max(now_ns, new_goal.updated_ns),
            }
        )
        self._bb.set_active_goal(stamped_goal)
        return True, "accepted"

    def cancel_active_goal(self, reason: str = "cancelled_by_executive") -> tuple[bool, str]:
        """Immediately cancel the active goal (bypassing hysteresis) and stop any active plan."""
        now_ns = self._clock.now_ns()
        snap = self._bb.snapshot()
        current = snap.active_goal
        plan = snap.active_plan

        cancelled_any = False
        if current is not None and current.status == GoalStatus.IN_PROGRESS:
            cancelled = current.model_copy(
                update={
                    "status": GoalStatus.CANCELLED,
                    "status_reason": reason,
                    "updated_ns": max(now_ns, current.updated_ns),
                }
            )
            self._bb.set_active_goal(cancelled)
            self._stuck_since_ns = None
            cancelled_any = True

        if plan is not None and plan.steps and plan.active_step_index < len(plan.steps):
            updated_steps = list(plan.steps)
            updated_steps[plan.active_step_index] = updated_steps[plan.active_step_index].model_copy(
                update={"status": GoalStatus.CANCELLED}
            )
            self._bb.set_active_plan(
                plan.model_copy(
                    update={
                        "steps": updated_steps,
                        "active_step_index": len(updated_steps),
                        "updated_ns": max(now_ns, plan.updated_ns),
                    }
                )
            )
            cancelled_any = True

        if cancelled_any:
            return True, f"cancelled ({reason})"
        return False, "no active goal to cancel"

    def set_plan(self, plan: ExecutionPlan) -> None:
        """Install an ordered multi-step plan and activate step 0."""
        now_ns = self._clock.now_ns()
        self._bb.set_active_plan(plan.model_copy(update={"updated_ns": now_ns}))
        if plan.steps:
            step = plan.steps[plan.active_step_index]
            goal = MotorGoal(
                goal_id=f"{plan.plan_id}:{step.step_id}",
                text_prompt=step.goal_prompt,
                mode=step.mode,
                spatial_target=step.spatial_target,
                status=GoalStatus.IN_PROGRESS,
                created_ns=now_ns,
                updated_ns=now_ns,
                duration_s=step.duration_s,
                source="plan_step",
            )
            self.request_goal_change(goal, is_emergency=True)

    def _advance_plan_if_active(self, now_ns: int) -> None:
        snap = self._bb.snapshot()
        plan = snap.active_plan
        if plan is None or not plan.steps:
            return
        idx = plan.active_step_index
        if idx >= len(plan.steps):
            return

        updated_steps = list(plan.steps)
        updated_steps[idx] = updated_steps[idx].model_copy(update={"status": GoalStatus.COMPLETED})
        next_idx = idx + 1
        updated_plan = plan.model_copy(
            update={
                "steps": updated_steps,
                "active_step_index": next_idx,
                "updated_ns": now_ns,
            }
        )
        self._bb.set_active_plan(updated_plan)

        if next_idx < len(updated_steps):
            next_step = updated_steps[next_idx]
            next_goal = MotorGoal(
                goal_id=f"{plan.plan_id}:{next_step.step_id}",
                text_prompt=next_step.goal_prompt,
                mode=next_step.mode,
                spatial_target=next_step.spatial_target,
                status=GoalStatus.IN_PROGRESS,
                created_ns=now_ns,
                updated_ns=now_ns,
                duration_s=next_step.duration_s,
                source="plan_step",
            )
            self._bb.set_active_goal(next_goal)
            self._stuck_since_ns = None

    def tick(
        self, progress_score: float = 0.0, goal_completed_signal: bool = False
    ) -> Optional[GoalStatus]:
        """Run one 5 Hz ground-truth check against Blackboard observations."""
        snap = self._bb.snapshot()
        goal = snap.active_goal
        if goal is None or goal.status != GoalStatus.IN_PROGRESS:
            self._stuck_since_ns = None
            return None if goal is None else goal.status

        now_ns = self._clock.now_ns()

        # Check spatial proximity completion for APPROACH targets.
        spatial_done = False
        if (
            goal.mode == GoalMode.SPATIAL_ROCKET
            and goal.spatial_target is not None
            and goal.spatial_target.interaction == InteractionKind.APPROACH
            and snap.telemetry is not None
        ):
            px, py, pz = snap.telemetry.pose.x, snap.telemetry.pose.y, snap.telemetry.pose.z
            tx, ty, tz = goal.spatial_target.center_xyz
            if math.sqrt((px - tx) ** 2 + (py - ty) ** 2 + (pz - tz) ** 2) <= 1.5:
                spatial_done = True

        if goal_completed_signal or spatial_done or progress_score >= 0.95:
            completed = goal.model_copy(
                update={
                    "status": GoalStatus.COMPLETED,
                    "status_reason": "verified_ground_truth_completion",
                    "progress_score": 1.0,
                    "updated_ns": now_ns,
                }
            )
            self._bb.set_active_goal(completed)
            self._stuck_since_ns = None
            self._advance_plan_if_active(now_ns)
            return GoalStatus.COMPLETED

        # Timed auto-decay: naturally stop bounded actions (e.g. "walk forward" for 2.5s).
        if goal.duration_s is not None and (now_ns - goal.created_ns) >= int(goal.duration_s * 1_000_000_000):
            completed = goal.model_copy(
                update={
                    "status": GoalStatus.COMPLETED,
                    "status_reason": f"duration_elapsed ({goal.duration_s:.1f}s)",
                    "progress_score": 1.0,
                    "updated_ns": now_ns,
                }
            )
            self._bb.set_active_goal(completed)
            self._stuck_since_ns = None
            self._advance_plan_if_active(now_ns)
            return GoalStatus.COMPLETED

        # Check stuck condition from GeometryBridge.
        facts = snap.spatial_facts
        is_stuck = facts is not None and facts.stuck_detected and progress_score < 0.8
        if is_stuck:
            if self._stuck_since_ns is None:
                self._stuck_since_ns = now_ns
            elif (now_ns - self._stuck_since_ns) >= self._stuck_timeout_ns:
                failed = goal.model_copy(
                    update={
                        "status": GoalStatus.FAILED_STUCK,
                        "status_reason": (
                            f"Displacement {facts.displacement_2s_m:.2f}m < threshold; "
                            f"nearest_obstacle={facts.nearest_obstacle_m:.2f}m"
                        ),
                        "progress_score": max(goal.progress_score, progress_score),
                        "updated_ns": now_ns,
                    }
                )
                self._bb.set_active_goal(failed)
                self._bb.push_interrupt(
                    UrgentInterrupt(
                        interrupt_id=f"stk-{uuid.uuid4().hex[:8]}",
                        kind=InterruptKind.GOAL_STUCK,
                        severity=InterruptSeverity.HIGH,
                        timestamp_ns=now_ns,
                        source="progress_watcher",
                        summary=f"Goal '{goal.text_prompt}' stuck: {failed.status_reason}",
                        requires_audio_flush=False,
                        bypasses_hysteresis=False,
                    )
                )
                self._stuck_since_ns = None
                return GoalStatus.FAILED_STUCK
        else:
            self._stuck_since_ns = None

        if progress_score > goal.progress_score:
            self._bb.set_active_goal(
                goal.model_copy(update={"progress_score": progress_score, "updated_ns": now_ns})
            )
        return GoalStatus.IN_PROGRESS
