"""Deterministic <2 ms CPU Geometry Bridge converting 3D voxels into SpatialFacts."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Sequence

import numpy as np

from contracts.body import CameraPose
from contracts.clock import MonotonicClock
from contracts.spatial import GapReport, InteractionKind, SpatialFacts, VoxelTarget
from spatial_cortex.voxel_map import OCCUPIED, LocalVoxelMap


class GeometryBridge:
    """Extracts exact shelter enclosure, roof/wall gaps, obstacle distance, and stuck status."""

    def __init__(
        self,
        clock: MonotonicClock,
        stuck_window_s: float = 2.0,
        stuck_min_disp_m: float = 0.25,
    ) -> None:
        self._clock = clock
        self._stuck_window_ns = int(stuck_window_s * 1_000_000_000)
        self._stuck_min_disp_m = stuck_min_disp_m
        self._pose_history: deque[tuple[int, float, float, float]] = deque(maxlen=128)

    def reset_history(self) -> None:
        """Clear stored pose history (e.g., on respawn or new scenario)."""
        self._pose_history.clear()

    def _update_stuck(self, now_ns: int, pose: CameraPose) -> tuple[float, bool]:
        self._pose_history.append((now_ns, pose.x, pose.y, pose.z))
        cutoff = now_ns - self._stuck_window_ns
        while len(self._pose_history) > 1 and self._pose_history[0][0] < cutoff:
            self._pose_history.popleft()

        oldest_ns, ox, oy, oz = self._pose_history[0]
        disp = math.sqrt((pose.x - ox) ** 2 + (pose.y - oy) ** 2 + (pose.z - oz) ** 2)
        window_filled = (now_ns - oldest_ns) >= int(self._stuck_window_ns * 0.85)
        return disp, bool(window_filled and disp < self._stuck_min_disp_m)

    def _detect_shelter_and_gaps(
        self, voxel_map: LocalVoxelMap, px: int, py: int, pz: int
    ) -> tuple[float, bool, float, list[GapReport], list[GapReport], list[VoxelTarget]]:
        ox, oy, oz = voxel_map.origin_xyz
        n = voxel_map.grid_size
        gx = px - ox
        gy = py - oy
        gz = pz - oz

        # Feet block is roughly one block below eye height (~1.62 blocks).
        feet_gy = max(1, min(n - 5, gy - 1))
        if not (2 <= gx < n - 2 and 2 <= gz < n - 2):
            return 0.0, False, 0.0, [], [], []

        # Floor support in 3x3 area at feet_gy - 1.
        occ_grid = voxel_map.grid == OCCUPIED
        floor_patch = occ_grid[gx - 1 : gx + 2, feet_gy - 1, gz - 1 : gz + 2]
        floor_support_ratio = int(np.count_nonzero(floor_patch)) / float(floor_patch.size)

        # Locate nearest enclosing walls within +/- 4 blocks on X/Z at torso height.
        wall_h_slice = slice(feet_gy, min(n, feet_gy + 3))
        max_r = 4

        def _find_wall_offset(axis: int, direction: int) -> int:
            for r in range(1, max_r + 1):
                if axis == 0:
                    ix = gx + direction * r
                    if 0 <= ix < n:
                        patch = occ_grid[ix, wall_h_slice, max(0, gz - 2) : min(n, gz + 3)]
                        if int(np.count_nonzero(patch)) >= 0.45 * patch.size:
                            return ix
                else:
                    iz = gz + direction * r
                    if 0 <= iz < n:
                        patch = occ_grid[max(0, gx - 2) : min(n, gx + 3), wall_h_slice, iz]
                        if int(np.count_nonzero(patch)) >= 0.45 * patch.size:
                            return iz
            return (gx + direction * 2) if axis == 0 else (gz + direction * 2)

        x_min = _find_wall_offset(0, -1)
        x_max = _find_wall_offset(0, +1)
        z_min = _find_wall_offset(1, -1)
        z_max = _find_wall_offset(1, +1)

        if x_min >= x_max or z_min >= z_max:
            return 0.0, False, floor_support_ratio, [], [], []

        # Detect roof height (search 2..4 blocks above feet) with highest occupancy.
        best_roof_gy = min(n - 1, feet_gy + 3)
        best_roof_cov = -1.0
        for candidate_dy in (2, 3, 4):
            ry = feet_gy + candidate_dy
            if ry >= n:
                continue
            roof_patch = occ_grid[x_min : x_max + 1, ry, z_min : z_max + 1]
            cov = int(np.count_nonzero(roof_patch)) / float(roof_patch.size)
            if cov > best_roof_cov:
                best_roof_cov = cov
                best_roof_gy = ry

        roof_height = max(1, best_roof_gy - feet_gy)
        wall_ys = slice(feet_gy, best_roof_gy)

        wall_gaps: list[GapReport] = []
        auto_targets: list[VoxelTarget] = []
        wall_occupied_sum = 0
        wall_total_cells = 0

        # Evaluate 4 cardinal walls inside [x_min..x_max, z_min..z_max] (excluding floor, including up to roof).
        wall_planes = [
            ("north", occ_grid[x_min + 1 : x_max, wall_ys, z_min], lambda a, b: (x_min + 1 + a, feet_gy + b, z_min)),
            ("south", occ_grid[x_min + 1 : x_max, wall_ys, z_max], lambda a, b: (x_min + 1 + a, feet_gy + b, z_max)),
            ("west", occ_grid[x_min, wall_ys, z_min + 1 : z_max], lambda a, b: (x_min, feet_gy + b, z_min + 1 + a)),
            ("east", occ_grid[x_max, wall_ys, z_min + 1 : z_max], lambda a, b: (x_max, feet_gy + b, z_min + 1 + a)),
        ]
        for wall_name, occ, to_grid_xyz in wall_planes:
            if occ.size == 0:
                continue
            occ_count = int(np.count_nonzero(occ))
            wall_occupied_sum += occ_count
            wall_total_cells += occ.size
            cov = occ_count / occ.size
            # Only report missing cells on walls that actually exist (>= 0.45 occupied).
            if cov >= 0.45 and occ_count < occ.size:
                gap_coords = np.argwhere(~occ)
                # plane axis 0 is horiz, axis 1 is y (except west/east: axis 0 is y, axis 1 is z!)
                if wall_name in ("north", "south"):
                    mean_h = float(np.mean(gap_coords[:, 0]))
                    mean_y = float(np.mean(gap_coords[:, 1]))
                    g_xyz = to_grid_xyz(mean_h, mean_y)
                else:
                    mean_y = float(np.mean(gap_coords[:, 0]))
                    mean_h = float(np.mean(gap_coords[:, 1]))
                    g_xyz = to_grid_xyz(mean_h, mean_y)
                w_xyz = (ox + g_xyz[0] + 0.5, oy + g_xyz[1] + 0.5, oz + g_xyz[2] + 0.5)
                wall_gaps.append(GapReport(kind="wall_gap", world_xyz=w_xyz, gap_cell_count=len(gap_coords)))
                auto_targets.append(
                    VoxelTarget(
                        target_id=f"wall_gap_{wall_name}",
                        label="wall_gap",
                        center_xyz=w_xyz,
                        half_extents_xyz=(0.5, 0.5, 0.5),
                        interaction=InteractionKind.PLACE,
                    )
                )

        # Evaluate roof plane interior/full footprint.
        roof_gaps: list[GapReport] = []
        roof_occ = occ_grid[x_min : x_max + 1, best_roof_gy, z_min : z_max + 1]
        roof_occ_count = int(np.count_nonzero(roof_occ))
        roof_total = roof_occ.size
        if best_roof_cov >= 0.40 and roof_occ_count < roof_total:
            gap_coords = np.argwhere(~roof_occ)
            mean_dx = float(np.mean(gap_coords[:, 0]))
            mean_dz = float(np.mean(gap_coords[:, 1]))
            w_xyz = (ox + x_min + mean_dx + 0.5, oy + best_roof_gy + 0.5, oz + z_min + mean_dz + 0.5)
            roof_gaps.append(GapReport(kind="roof_gap", world_xyz=w_xyz, gap_cell_count=len(gap_coords)))
            auto_targets.append(
                VoxelTarget(
                    target_id="roof_gap_0",
                    label="roof_gap",
                    center_xyz=w_xyz,
                    half_extents_xyz=(
                        max(0.5, (float(np.ptp(gap_coords[:, 0])) + 1.0) * 0.5),
                        0.5,
                        max(0.5, (float(np.ptp(gap_coords[:, 1])) + 1.0) * 0.5),
                    ),
                    interaction=InteractionKind.PLACE,
                )
            )

        total_cells = wall_total_cells + roof_total
        enclosure_ratio = float((wall_occupied_sum + roof_occ_count) / total_cells) if total_cells > 0 else 0.0
        is_enclosed = enclosure_ratio >= 0.85 and not roof_gaps and not wall_gaps and roof_height >= 2
        return enclosure_ratio, is_enclosed, floor_support_ratio, roof_gaps, wall_gaps, auto_targets

    def _nearest_forward_obstacle(self, voxel_map: LocalVoxelMap, pose: CameraPose) -> float:
        yaw = math.radians(pose.yaw_deg)
        fx, fz = -math.sin(yaw), math.cos(yaw)
        px, py, pz = pose.x, pose.y, pose.z
        min_dist = 16.0
        for step in range(1, 13):
            dist = step * 0.75
            bx = math.floor(px + fx * dist)
            bz = math.floor(pz + fz * dist)
            for by in (math.floor(py - 1.0), math.floor(py)):
                if voxel_map.get_voxel_world(bx, by, bz) == OCCUPIED:
                    return dist
        return min_dist

    def analyze(
        self,
        voxel_map: LocalVoxelMap,
        pose: CameraPose,
        tracked_targets: Sequence[VoxelTarget] = (),
    ) -> SpatialFacts:
        """Run deterministic <2 ms CPU analysis over the 32x32x32 local voxel grid."""
        t0 = time.perf_counter_ns()
        now_ns = self._clock.now_ns()

        px, py, pz = math.floor(pose.x), math.floor(pose.y), math.floor(pose.z)
        displacement_2s, stuck = self._update_stuck(now_ns, pose)
        enclosure_ratio, is_enclosed, floor_support, roof_gaps, wall_gaps, gap_targets = (
            self._detect_shelter_and_gaps(voxel_map, px, py, pz)
        )
        nearest_obstacle = self._nearest_forward_obstacle(voxel_map, pose)

        merged_targets = list(gap_targets)
        merged_targets.extend(tracked_targets)

        compute_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return SpatialFacts(
            timestamp_ns=now_ns,
            enclosure_ratio=enclosure_ratio,
            is_enclosed=is_enclosed,
            floor_support_ratio=floor_support,
            roof_gaps=roof_gaps,
            wall_gaps=wall_gaps,
            nearest_obstacle_m=nearest_obstacle,
            displacement_2s_m=displacement_2s,
            stuck_detected=stuck,
            tracked_targets=merged_targets,
            compute_ms=compute_ms,
        )
