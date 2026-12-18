"""Synthetic zero-GPU world simulator for testing spatial, motor, and crisis edge cases."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from contracts.body import BodyTelemetry, CameraPose, HidAction
from contracts.clock import MonotonicClock
from spatial_cortex.voxel_map import FREE, OCCUPIED, LocalVoxelMap


class SyntheticWorldSim:
    """Simulates a shelter with a 2-block roof gap, kinematics, GUI state, and combat hits."""

    def __init__(self, clock: MonotonicClock) -> None:
        self._clock = clock
        self.pose = CameraPose(x=0.5, y=65.62, z=0.5, yaw_deg=0.0, pitch_deg=0.0, fov_deg=70.0)
        self.health: float = 20.0
        self.hurt_time: int = 0
        self.pending_damage_azimuth_deg: Optional[float] = None
        self.in_gui: bool = False
        self.stuck_forced: bool = False
        self.hotbar_slot: int = 0
        self.action_history: list[HidAction] = []

    def populate_shelter_voxels(
        self, voxel_map: LocalVoxelMap, *, include_roof_gap: bool = True
    ) -> None:
        """Populate a 7x4x7 shelter around x=[-3..3], z=[-3..3], floor y=63, roof y=67."""
        voxel_map.recenter_if_needed((self.pose.x, self.pose.y, self.pose.z))
        # Clear interior first.
        for x in range(-2, 3):
            for z in range(-2, 3):
                for y in range(64, 67):
                    voxel_map.set_voxel_world(x, y, z, FREE)
        # Floor at y=63.
        for x in range(-3, 4):
            for z in range(-3, 4):
                voxel_map.set_voxel_world(x, 63, z, OCCUPIED)
        # Four closed walls at y=64..66.
        for y in range(64, 67):
            for x in range(-3, 4):
                voxel_map.set_voxel_world(x, y, -3, OCCUPIED)
                voxel_map.set_voxel_world(x, y, 3, OCCUPIED)
            for z in range(-3, 4):
                voxel_map.set_voxel_world(-3, y, z, OCCUPIED)
                voxel_map.set_voxel_world(3, y, z, OCCUPIED)
        # Roof at y=67 with optional 2-block gap at (1, 67, 0) and (2, 67, 0).
        for x in range(-3, 4):
            for z in range(-3, 4):
                if include_roof_gap and z == 0 and x in (1, 2):
                    voxel_map.set_voxel_world(x, 67, z, FREE)
                else:
                    voxel_map.set_voxel_world(x, 67, z, OCCUPIED)

    def set_stuck(self, stuck: bool) -> None:
        self.stuck_forced = stuck

    def set_in_gui(self, in_gui: bool) -> None:
        self.in_gui = in_gui

    def trigger_damage(self, amount: float = 4.0, azimuth_deg: float = -80.0) -> None:
        self.health = max(0.0, self.health - amount)
        self.hurt_time = 10
        self.pending_damage_azimuth_deg = azimuth_deg

    def apply_action(self, action: HidAction, dt_s: float = 0.05) -> BodyTelemetry:
        """Advance simple player kinematics and return updated ``BodyTelemetry``."""
        self.action_history.append(action)

        if action.escape and self.in_gui:
            self.in_gui = False

        new_yaw = (self.pose.yaw_deg + action.dx + 180.0) % 360.0 - 180.0
        new_pitch = max(-90.0, min(90.0, self.pose.pitch_deg + action.dy))

        x, y, z = self.pose.x, self.pose.y, self.pose.z
        if not self.stuck_forced and not self.in_gui:
            speed = 5.6 if action.sprint else 4.3
            fwd = (1.0 if action.forward else 0.0) - (1.0 if action.back else 0.0)
            strafe = (1.0 if action.right else 0.0) - (1.0 if action.left else 0.0)
            yaw_rad = math.radians(new_yaw)
            fx, fz = -math.sin(yaw_rad), math.cos(yaw_rad)
            rx, rz = -math.cos(yaw_rad), -math.sin(yaw_rad)
            vx = (fx * fwd + rx * strafe) * speed
            vz = (fz * fwd + rz * strafe) * speed
            x += vx * dt_s
            z += vz * dt_s

        if action.hotbar_slot is not None:
            self.hotbar_slot = action.hotbar_slot

        self.pose = self.pose.model_copy(
            update={"x": x, "y": y, "z": z, "yaw_deg": new_yaw, "pitch_deg": new_pitch}
        )
        telemetry = BodyTelemetry(
            timestamp_ns=self._clock.now_ns(),
            pose=self.pose,
            health=self.health,
            hurt_time=self.hurt_time,
            damage_source_azimuth_deg=self.pending_damage_azimuth_deg,
            in_gui=self.in_gui,
            hotbar_slot=self.hotbar_slot,
        )
        if self.hurt_time > 0:
            self.hurt_time -= 1
            if self.hurt_time == 0:
                self.pending_damage_azimuth_deg = None
        return telemetry

    def render_synthetic_frame(self, width: int = 640, height: int = 480) -> tuple[np.ndarray, np.ndarray]:
        """Return synthetic ``(RGB uint8, linear metric depth float32)`` buffers."""
        rgb = np.full((height, width, 3), 96, dtype=np.uint8)
        rgb[: height // 2, :, 2] = 180  # sky tint
        rgb[height // 2 :, :, 1] = 120  # ground tint
        depth = np.full((height, width), 4.0, dtype=np.float32)
        depth[: height // 3, :] = 3.0
        return rgb, depth
