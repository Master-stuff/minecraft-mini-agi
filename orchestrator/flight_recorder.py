"""Lightweight rolling flight recorder for goals, tool calls, active tiers, and sampled frames."""

from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from contracts.body import ActionTier, HidAction
from contracts.goals import MotorGoal


class FlightRecorder:
    """Thread-safe bounded rolling log for post-run debugging without stalling the 20 Hz loop."""

    def __init__(
        self,
        *,
        max_events: int = 2000,
        log_path: Optional[Path] = None,
        frame_dir: Optional[Path] = None,
        action_sample_every_n: int = 5,
        frame_sample_every_n: int = 20,
    ) -> None:
        self._lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=max(1, int(max_events)))
        self._log_path = Path(log_path) if log_path is not None else None
        self._frame_dir = Path(frame_dir) if frame_dir is not None else None
        self._action_sample_every_n = max(1, int(action_sample_every_n))
        self._frame_sample_every_n = max(1, int(frame_sample_every_n))
        self._tick_count: int = 0
        self._last_tier: Optional[ActionTier] = None
        self._last_goal_key: Optional[tuple[str, str]] = None
        self._log_file: Any = None

        if self._log_path is not None:
            try:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                self._log_file = self._log_path.open("a", encoding="utf-8")
            except Exception:
                self._log_file = None

        if self._frame_dir is not None:
            try:
                self._frame_dir.mkdir(parents=True, exist_ok=True)
            except Exception:
                self._frame_dir = None

    def _append_event(self, event: dict[str, Any]) -> None:
        self._events.append(event)
        if self._log_file is not None:
            try:
                self._log_file.write(json.dumps(event, separators=(",", ":")) + "\n")
                self._log_file.flush()
            except Exception:
                pass

    def record_tool_call(
        self,
        timestamp_ns: int,
        name: str,
        args: dict[str, Any],
        response: dict[str, Any],
    ) -> None:
        event = {
            "event": "tool_call",
            "ts_ns": int(timestamp_ns),
            "name": name,
            "args": args,
            "response": response,
        }
        with self._lock:
            self._append_event(event)

    def record_goal_change(self, timestamp_ns: int, goal: Optional[MotorGoal]) -> None:
        payload: Optional[dict[str, Any]] = None
        if goal is not None:
            payload = {
                "goal_id": goal.goal_id,
                "mode": goal.mode.value,
                "status": goal.status.value,
                "prompt": goal.text_prompt,
                "duration_s": goal.duration_s,
                "progress_score": round(float(goal.progress_score), 4),
                "status_reason": goal.status_reason,
            }
        event = {
            "event": "goal_change",
            "ts_ns": int(timestamp_ns),
            "goal": payload,
        }
        with self._lock:
            self._last_goal_key = (goal.goal_id, goal.status.value) if goal is not None else None
            self._append_event(event)

    def record_tick(
        self,
        timestamp_ns: int,
        action: HidAction,
        goal: Optional[MotorGoal],
        *,
        rgb: Optional[np.ndarray] = None,
        progress_score: float = 0.0,
    ) -> None:
        with self._lock:
            self._tick_count += 1
            tick_idx = self._tick_count
            goal_key = (goal.goal_id, goal.status.value) if goal is not None else None
            tier_changed = action.tier != self._last_tier
            goal_changed = goal_key != self._last_goal_key

            if goal_changed:
                self._last_goal_key = goal_key
                self._append_event(
                    {
                        "event": "goal_change",
                        "ts_ns": int(timestamp_ns),
                        "tick": tick_idx,
                        "goal": (
                            {
                                "goal_id": goal.goal_id,
                                "mode": goal.mode.value,
                                "status": goal.status.value,
                                "prompt": goal.text_prompt,
                                "duration_s": goal.duration_s,
                                "progress_score": round(float(goal.progress_score), 4),
                                "status_reason": goal.status_reason,
                            }
                            if goal is not None
                            else None
                        ),
                    }
                )

            should_log_action = (
                tier_changed or goal_changed or (tick_idx % self._action_sample_every_n == 0)
            )
            self._last_tier = action.tier

            frame_file: Optional[str] = None
            if (
                rgb is not None
                and self._frame_dir is not None
                and (tick_idx % self._frame_sample_every_n == 0)
            ):
                try:
                    fname = f"frame_{tick_idx:06d}_{action.tier.value}.png"
                    fpath = self._frame_dir / fname
                    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(fpath)
                    frame_file = str(fpath)
                except Exception:
                    frame_file = None

            if should_log_action or frame_file is not None:
                event: dict[str, Any] = {
                    "event": "tick",
                    "ts_ns": int(timestamp_ns),
                    "tick": tick_idx,
                    "tier": action.tier.value,
                    "tier_changed": tier_changed,
                    "goal_id": goal.goal_id if goal is not None else None,
                    "goal_status": goal.status.value if goal is not None else None,
                    "progress_score": round(float(progress_score), 4),
                    "action": {
                        "dx": round(float(action.dx), 3),
                        "dy": round(float(action.dy), 3),
                        "forward": action.forward,
                        "back": action.back,
                        "left": action.left,
                        "right": action.right,
                        "jump": action.jump,
                        "sprint": action.sprint,
                        "sneak": action.sneak,
                        "attack": action.attack,
                        "use": action.use,
                        "escape": action.escape,
                        "hotbar_slot": action.hotbar_slot,
                        "reason": action.reason,
                    },
                }
                if frame_file is not None:
                    event["frame_path"] = frame_file
                self._append_event(event)

    def recent_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._events)
        if limit <= 0:
            return []
        return items[-limit:]

    def dump_json(self, path: Path) -> Path:
        out = Path(path)
        with self._lock:
            items = list(self._events)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(items, indent=2), encoding="utf-8")
        return out

    def close(self) -> None:
        with self._lock:
            if self._log_file is not None:
                try:
                    self._log_file.flush()
                    self._log_file.close()
                except Exception:
                    pass
                self._log_file = None
