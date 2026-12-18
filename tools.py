"""NON_BLOCKING tool declarations and SILENT/WHEN_IDLE response routing for Gemini Live."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

from contracts.clock import MonotonicClock
from contracts.goals import ExecutionPlan, GoalMode, GoalStatus, MotorGoal, PlanStep
from contracts.memory import EpisodeRecord
from contracts.spatial import InteractionKind, SpatialFacts, VoxelTarget

SchedulingMode = Literal["SILENT", "WHEN_IDLE", "INTERRUPT"]

EXECUTIVE_TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "set_motor_goal",
        "description": "Set an organic motor goal for the 20 Hz body without stopping speech.",
        "behavior": "NON_BLOCKING",
        "parameters": {
            "type": "object",
            "properties": {
                "text_prompt": {"type": "string"},
                "mode": {"type": "string", "enum": ["spatial_rocket", "semantic_steve", "social_idle"]},
                "target_label": {"type": "string"},
                "target_xyz": {"type": "array", "items": {"type": "number"}},
                "interaction": {
                    "type": "string",
                    "enum": ["approach", "break", "interact", "use", "mine", "place", "hunt"],
                },
            },
            "required": ["text_prompt", "mode"],
        },
    },
    {
        "name": "set_plan",
        "description": "Set an ordered multi-step plan advanced deterministically at 5 Hz.",
        "behavior": "NON_BLOCKING",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "steps": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string"},
                            "goal_prompt": {"type": "string"},
                            "mode": {"type": "string"},
                        },
                        "required": ["description", "goal_prompt"],
                    },
                },
            },
            "required": ["title", "steps"],
        },
    },
    {
        "name": "search_memory",
        "description": "Search Drive-backed episodic memory and past failure lessons.",
        "behavior": "NON_BLOCKING",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
            "required": ["query"],
        },
    },
    {
        "name": "save_memory",
        "description": "Save an important observation, mistake, or player note to episodic memory.",
        "behavior": "NON_BLOCKING",
        "parameters": {
            "type": "object",
            "properties": {
                "kind": {"type": "string"},
                "summary": {"type": "string"},
                "outcome": {"type": "string"},
            },
            "required": ["kind", "summary"],
        },
    },
    {
        "name": "query_3d_map",
        "description": "Read deterministic 3D Geometry Bridge facts (enclosure, wall/roof gaps, obstacles).",
        "behavior": "NON_BLOCKING",
        "parameters": {"type": "object", "properties": {}},
    },
]


@dataclass(frozen=True, slots=True)
class ToolResponsePacket:
    """Instant non-blocking ACK packet returned to Gemini Live."""

    call_id: str
    name: str
    response: dict[str, Any]
    scheduling: SchedulingMode


class ExecutiveToolRouter:
    """Executes tool calls in <10 ms via injected Blackboard/Memory callbacks."""

    def __init__(
        self,
        clock: MonotonicClock,
        *,
        on_set_goal: Optional[Callable[[MotorGoal], tuple[bool, str]]] = None,
        on_set_plan: Optional[Callable[[ExecutionPlan], None]] = None,
        on_search_memory: Optional[Callable[[str, int], list[dict[str, Any]]]] = None,
        on_save_memory: Optional[Callable[[EpisodeRecord], None]] = None,
        on_query_3d_map: Optional[Callable[[], Optional[SpatialFacts]]] = None,
    ) -> None:
        self._clock = clock
        self._on_set_goal = on_set_goal
        self._on_set_plan = on_set_plan
        self._on_search_memory = on_search_memory
        self._on_save_memory = on_save_memory
        self._on_query_3d_map = on_query_3d_map

    def handle_call(self, call_id: str, name: str, args: dict[str, Any]) -> ToolResponsePacket:
        """Handle a Gemini Live tool call instantaneously without blocking speech."""
        now_ns = self._clock.now_ns()

        print(f"[MiniAGI] [TOOL] call={name} args={args}", flush=True)

        if name == "set_motor_goal":
            raw_mode = str(args.get("mode", GoalMode.SEMANTIC_STEVE.value)).strip().lower()
            try:
                mode = GoalMode(raw_mode)
            except ValueError:
                mode = GoalMode.SEMANTIC_STEVE

            target: Optional[VoxelTarget] = None
            raw_xyz = args.get("target_xyz")
            if isinstance(raw_xyz, (list, tuple)) and len(raw_xyz) == 3:
                raw_inter = str(args.get("interaction", InteractionKind.APPROACH.value)).strip().lower()
                try:
                    interaction = InteractionKind(raw_inter)
                except ValueError:
                    interaction = InteractionKind.MINE if raw_inter in ("chop", "dig", "cut") else InteractionKind.APPROACH
                target = VoxelTarget(
                    target_id=f"tgt-{uuid.uuid4().hex[:6]}",
                    label=str(args.get("target_label", "target")),
                    center_xyz=(float(raw_xyz[0]), float(raw_xyz[1]), float(raw_xyz[2])),
                    interaction=interaction,
                )

            # Prevent dead branch: spatial_rocket requires a 3D VoxelTarget; otherwise route to STEVE-1.
            if mode == GoalMode.SPATIAL_ROCKET and target is None:
                print("[MiniAGI] [TOOL] spatial_rocket missing target_xyz -> routing to semantic_steve", flush=True)
                mode = GoalMode.SEMANTIC_STEVE

            goal = MotorGoal(
                goal_id=f"goal-{uuid.uuid4().hex[:8]}",
                text_prompt=str(args.get("text_prompt", "")),
                mode=mode,
                spatial_target=target,
                status=GoalStatus.IN_PROGRESS,
                created_ns=now_ns,
                updated_ns=now_ns,
            )
            accepted, reason = (
                self._on_set_goal(goal) if self._on_set_goal is not None else (True, "accepted")
            )
            print(
                f"[MiniAGI] [TOOL] set_motor_goal -> mode={goal.mode.value} "
                f"prompt={goal.text_prompt!r} accepted={accepted} ({reason})",
                flush=True,
            )
            return ToolResponsePacket(
                call_id=call_id,
                name=name,
                response={"accepted": accepted, "goal_id": goal.goal_id, "reason": reason},
                scheduling="SILENT",
            )

        if name == "set_plan":
            raw_steps = args.get("steps", [])
            steps = [
                PlanStep(
                    step_id=f"s{i}",
                    description=str(s.get("description", "")),
                    goal_prompt=str(s.get("goal_prompt", "")),
                    mode=GoalMode.SEMANTIC_STEVE,
                )
                for i, s in enumerate(raw_steps)
            ]
            plan = ExecutionPlan(
                plan_id=f"plan-{uuid.uuid4().hex[:8]}",
                title=str(args.get("title", "Plan")),
                steps=steps,
                updated_ns=now_ns,
            )
            if self._on_set_plan is not None:
                self._on_set_plan(plan)
            return ToolResponsePacket(
                call_id=call_id,
                name=name,
                response={"accepted": True, "plan_id": plan.plan_id, "step_count": len(steps)},
                scheduling="SILENT",
            )

        if name == "save_memory":
            record = EpisodeRecord(
                episode_id=f"ep-{uuid.uuid4().hex[:8]}",
                timestamp_ns=now_ns,
                kind=str(args.get("kind", "note")),
                summary=str(args.get("summary", "")),
                outcome=str(args.get("outcome", "neutral")),
            )
            if self._on_save_memory is not None:
                self._on_save_memory(record)
            return ToolResponsePacket(
                call_id=call_id,
                name=name,
                response={"saved": True, "episode_id": record.episode_id},
                scheduling="SILENT",
            )

        if name == "search_memory":
            query = str(args.get("query", ""))
            limit = int(args.get("limit", 5))
            hits = (
                self._on_search_memory(query, limit) if self._on_search_memory is not None else []
            )
            return ToolResponsePacket(
                call_id=call_id,
                name=name,
                response={"query": query, "results": hits},
                scheduling="WHEN_IDLE",
            )

        if name == "query_3d_map":
            facts = self._on_query_3d_map() if self._on_query_3d_map is not None else None
            return ToolResponsePacket(
                call_id=call_id,
                name=name,
                response=facts.model_dump(mode="json") if facts is not None else {"status": "unavailable"},
                scheduling="WHEN_IDLE",
            )

        return ToolResponsePacket(
            call_id=call_id,
            name=name,
            response={"error": f"Unknown tool: {name}"},
            scheduling="SILENT",
        )
