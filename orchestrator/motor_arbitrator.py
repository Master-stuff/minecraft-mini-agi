"""20 Hz hierarchical Motor Arbitrator with organic human dynamics and GUI safety."""

from __future__ import annotations

import math
from typing import Callable, Optional

from contracts.blackboard import BlackboardSnapshot
from contracts.body import ActionTier, CameraPose, HidAction
from contracts.clock import MonotonicClock
from contracts.goals import GoalMode, GoalStatus
from contracts.interrupts import InterruptKind
from contracts.spatial import MaskPrompt, VoxelTarget

MaskProjectorFn = Callable[[VoxelTarget, CameraPose, int], tuple[object, MaskPrompt]]


def _clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


class MotorArbitrator:
    """Arbitrates Tier 0 Reflex > Tier 1 Spatial/Social > Tier 2 STEVE-1 without aimbot snaps."""

    def __init__(
        self,
        clock: MonotonicClock,
        mask_projector_fn: Optional[MaskProjectorFn] = None,
        max_yaw_deg_per_s: float = 320.0,
        max_pitch_deg_per_s: float = 220.0,
        social_deadzone_deg: float = 12.0,
        reflex_duration_s: float = 1.2,
    ) -> None:
        self._clock = clock
        self._mask_projector_fn = mask_projector_fn
        self._max_yaw_deg_per_s = max_yaw_deg_per_s
        self._max_pitch_deg_per_s = max_pitch_deg_per_s
        self._social_deadzone_deg = social_deadzone_deg
        self._reflex_duration_ns = int(reflex_duration_s * 1_000_000_000)

        self._reflex_until_ns: int = 0
        self._reflex_azimuth_deg: float = 0.0
        self._prev_dx: float = 0.0
        self._prev_dy: float = 0.0
        self._last_mask_prompt: Optional[MaskPrompt] = None

    @property
    def last_mask_prompt(self) -> Optional[MaskPrompt]:
        return self._last_mask_prompt

    def _apply_human_dynamics(
        self, raw_dx: float, raw_dy: float, dt_s: float, smoothing: float = 0.55
    ) -> tuple[float, float]:
        max_dx = self._max_yaw_deg_per_s * dt_s
        max_dy = self._max_pitch_deg_per_s * dt_s
        clamped_dx = _clamp(raw_dx, max_dx)
        clamped_dy = _clamp(raw_dy, max_dy)
        # Smooth velocity blend prevents discontinuous robotic snaps.
        dx = self._prev_dx + (clamped_dx - self._prev_dx) * smoothing
        dy = self._prev_dy + (clamped_dy - self._prev_dy) * smoothing
        self._prev_dx = dx
        self._prev_dy = dy
        return _clamp(dx, max_dx), _clamp(dy, max_dy)

    def _pd_turn(self, az_err_deg: float, el_err_deg: float, dt_s: float, gain: float = 0.25) -> tuple[float, float]:
        raw_dx = az_err_deg * gain
        raw_dy = -el_err_deg * gain  # MC pitch is +down/-up; positive elevation means pitch up (dy < 0).
        return self._apply_human_dynamics(raw_dx, raw_dy, dt_s, smoothing=0.5)

    def step(
        self,
        snapshot: BlackboardSnapshot,
        dt_s: float = 0.05,
        *,
        rocket_action: Optional[HidAction] = None,
        steve_action: Optional[HidAction] = None,
        gui_action: Optional[HidAction] = None,
    ) -> HidAction:
        """Select and filter the active 20 Hz HID action."""
        now_ns = self._clock.now_ns()
        telemetry = snapshot.telemetry
        in_gui = telemetry.in_gui if telemetry is not None else False

        # Activate Tier 0 reflex on any damage/ambush interrupt.
        for intr in snapshot.pending_interrupts:
            if intr.kind in (InterruptKind.DAMAGE_TAKEN, InterruptKind.MOB_AMBUSH):
                self._reflex_until_ns = now_ns + self._reflex_duration_ns
                self._reflex_azimuth_deg = intr.azimuth_deg if intr.azimuth_deg is not None else 180.0
                break

        # Tier 0: Emergency Reflex (with GUI-State Safety ESC exit).
        if now_ns < self._reflex_until_ns:
            if in_gui:
                self._prev_dx = 0.0
                self._prev_dy = 0.0
                return HidAction(
                    timestamp_ns=now_ns,
                    tier=ActionTier.TIER_0_REFLEX,
                    escape=True,
                    reason="emergency_exit_gui",
                )

            dx, dy = self._pd_turn(self._reflex_azimuth_deg, 0.0, dt_s, gain=0.35)
            strafe_right = self._reflex_azimuth_deg < 0.0
            return HidAction(
                timestamp_ns=now_ns,
                tier=ActionTier.TIER_0_REFLEX,
                dx=dx,
                dy=dy,
                back=abs(self._reflex_azimuth_deg) < 60.0,
                left=not strafe_right,
                right=strafe_right,
                jump=True,
                sprint=True,
                reason="tier_0_evade",
            )

        # Normal 2D GUI mode: bypass 3D angular clamping and social gaze.
        if in_gui:
            self._prev_dx = 0.0
            self._prev_dy = 0.0
            if gui_action is not None:
                return gui_action.model_copy(
                    update={"timestamp_ns": now_ns, "tier": ActionTier.GUI_PASSTHROUGH}
                )
            return HidAction(
                timestamp_ns=now_ns,
                tier=ActionTier.GUI_PASSTHROUGH,
                reason="in_gui_idle",
            )

        goal = snapshot.active_goal
        # Prevent overshoot between 5 Hz watcher ticks when a goal's duration_s expires.
        if (
            goal is not None
            and goal.status == GoalStatus.IN_PROGRESS
            and goal.duration_s is not None
            and (now_ns - goal.created_ns) >= int(goal.duration_s * 1_000_000_000)
        ):
            goal = None

        # Tier 1A: Spatial Target (ROCKET-1 + out-of-FOV organic orientation handoff).
        if (
            goal is not None
            and goal.status == GoalStatus.IN_PROGRESS
            and goal.mode == GoalMode.SPATIAL_ROCKET
            and goal.spatial_target is not None
            and telemetry is not None
        ):
            target = goal.spatial_target
            in_fov = True
            az_deg = 0.0
            el_deg = 0.0

            if self._mask_projector_fn is not None:
                _, prompt = self._mask_projector_fn(target, telemetry.pose, now_ns)
                self._last_mask_prompt = prompt
                in_fov = prompt.target_in_fov
                az_deg = prompt.bearing_azimuth_deg
                el_deg = prompt.bearing_elevation_deg
            else:
                dx_w = target.center_xyz[0] - telemetry.pose.x
                dz_w = target.center_xyz[2] - telemetry.pose.z
                dy_w = target.center_xyz[1] - telemetry.pose.y
                t_yaw = math.degrees(math.atan2(-dx_w, dz_w))
                az_deg = (t_yaw - telemetry.pose.yaw_deg + 180.0) % 360.0 - 180.0
                el_deg = math.degrees(math.atan2(dy_w, max(1e-5, math.hypot(dx_w, dz_w)))) + telemetry.pose.pitch_deg
                in_fov = abs(az_deg) <= 35.0 and abs(el_deg) <= 28.0

            if not in_fov or abs(az_deg) > 35.0:
                dx, dy = self._pd_turn(az_deg, el_deg, dt_s, gain=0.25)
                return HidAction(
                    timestamp_ns=now_ns,
                    tier=ActionTier.TIER_1_SPATIAL_ROCKET,
                    dx=dx,
                    dy=dy,
                    forward=abs(az_deg) < 45.0,
                    reason="spatial_organic_turn_to_target",
                )

            if rocket_action is not None:
                dx, dy = self._apply_human_dynamics(rocket_action.dx, rocket_action.dy, dt_s)
                return rocket_action.model_copy(
                    update={
                        "timestamp_ns": now_ns,
                        "tier": ActionTier.TIER_1_SPATIAL_ROCKET,
                        "dx": dx,
                        "dy": dy,
                    }
                )

            dx, dy = self._pd_turn(az_deg, el_deg, dt_s, gain=0.18)
            return HidAction(
                timestamp_ns=now_ns,
                tier=ActionTier.TIER_1_SPATIAL_ROCKET,
                dx=dx,
                dy=dy,
                forward=True,
                reason="spatial_approach_fallback",
            )

        # Tier 2: Open-ended semantic policy (STEVE-1) when an active semantic goal exists.
        if (
            goal is not None
            and goal.status == GoalStatus.IN_PROGRESS
            and goal.mode == GoalMode.SEMANTIC_STEVE
            and steve_action is not None
        ):
            dx, dy = self._apply_human_dynamics(steve_action.dx, steve_action.dy, dt_s)
            return steve_action.model_copy(
                update={
                    "timestamp_ns": now_ns,
                    "tier": ActionTier.TIER_2_SEMANTIC_STEVE,
                    "dx": dx,
                    "dy": dy,
                }
            )

        # Tier 1B: Organic Social Gaze Prior when a speaker is fresh (<4.0 s) and not executing a task.
        speaker = snapshot.active_speaker
        if speaker is not None and (now_ns - speaker.timestamp_ns) <= 4_000_000_000:
            if abs(speaker.azimuth_deg) <= self._social_deadzone_deg:
                dx, dy = self._apply_human_dynamics(0.0, 0.0, dt_s, smoothing=0.35)
                reason = "social_gaze_deadzone"
            else:
                # Track smoothly only outside the soft deadzone.
                excess = speaker.azimuth_deg - math.copysign(self._social_deadzone_deg, speaker.azimuth_deg)
                dx, dy = self._pd_turn(excess, speaker.elevation_deg, dt_s, gain=0.22)
                reason = "social_gaze_track"

            return HidAction(
                timestamp_ns=now_ns,
                tier=ActionTier.TIER_1_SOCIAL_GAZE,
                dx=dx,
                dy=dy,
                forward=speaker.distance_m > 5.0,
                back=speaker.distance_m < 2.0,
                reason=reason,
            )

        dx, dy = self._apply_human_dynamics(0.0, 0.0, dt_s, smoothing=0.4)
        return HidAction(
            timestamp_ns=now_ns,
            tier=ActionTier.IDLE,
            dx=dx,
            dy=dy,
            reason="idle",
        )
