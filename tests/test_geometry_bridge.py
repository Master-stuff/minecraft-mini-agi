"""GeometryBridge accuracy + <2.0 ms CPU and mask_projector <0.5 ms CPU benchmarks."""

from __future__ import annotations

import time

import numpy as np

from contracts import CameraPose, InteractionKind, ManualClock, VoxelTarget
from mock_env import SyntheticWorldSim
from motor_policy import project_target_to_mask
from spatial_cortex import OCCUPIED, GeometryBridge, LocalVoxelMap, linearize_gl_depth, unproject_depth_to_voxels


def test_shelter_enclosure_and_two_block_roof_gap_detection() -> None:
    clock = ManualClock()
    world = SyntheticWorldSim(clock)
    voxel_map = LocalVoxelMap()
    bridge = GeometryBridge(clock)

    world.populate_shelter_voxels(voxel_map, include_roof_gap=True)
    facts = bridge.analyze(voxel_map, world.pose)

    assert facts.is_enclosed is False
    assert 0.80 < facts.enclosure_ratio < 1.0
    assert len(facts.roof_gaps) == 1
    assert facts.roof_gaps[0].gap_cell_count == 2
    assert facts.wall_gaps == []
    assert any(
        t.label == "roof_gap" and t.interaction == InteractionKind.PLACE
        for t in facts.tracked_targets
    )

    # Patch the 2 missing roof blocks -> shelter becomes 100% enclosed.
    voxel_map.set_voxel_world(1, 67, 0, OCCUPIED)
    voxel_map.set_voxel_world(2, 67, 0, OCCUPIED)
    clock.advance_ms(200)
    closed_facts = bridge.analyze(voxel_map, world.pose)
    assert closed_facts.is_enclosed is True
    assert closed_facts.enclosure_ratio == 1.0
    assert closed_facts.roof_gaps == []


def test_depth_unprojection_marks_wall_voxels() -> None:
    clock = ManualClock()
    voxel_map = LocalVoxelMap()
    pose = CameraPose(
        x=0.5, y=65.62, z=0.5, yaw_deg=0.0, pitch_deg=0.0, fov_deg=70.0, near_plane=0.05, far_plane=128.0
    )
    depth = np.full((240, 320), 4.0, dtype=np.float32)

    hits = unproject_depth_to_voxels(depth, pose, voxel_map, stride=4)
    assert hits > 0
    # Center ray looks along +Z; 4.0 m ahead of z=0.5 hits z=4.5 -> block z=4.
    assert voxel_map.get_voxel_world(0, 65, 4) == OCCUPIED


def test_raw_gl_depth_linearization_and_unprojection() -> None:
    near, far = 0.05, 128.0
    assert np.isclose(linearize_gl_depth(np.array([0.0], dtype=np.float32), near, far)[0], near, atol=1e-5)
    assert np.isclose(linearize_gl_depth(np.array([1.0], dtype=np.float32), near, far)[0], far, atol=1e-3)

    # Inverse OpenGL depth buffer formula for metric distance d = 4.0 m:
    d_metric = 4.0
    z_ndc = (far + near - (2.0 * near * far) / d_metric) / (far - near)
    raw_z = np.float32(0.5 * (z_ndc + 1.0))
    recovered = float(linearize_gl_depth(np.array([raw_z], dtype=np.float32), near, far)[0])
    assert np.isclose(recovered, d_metric, atol=1e-3)

    voxel_map = LocalVoxelMap()
    pose = CameraPose(
        x=0.5, y=65.62, z=0.5, yaw_deg=0.0, pitch_deg=0.0, fov_deg=70.0, near_plane=near, far_plane=far
    )
    raw_depth_buf = np.full((480, 640), raw_z, dtype=np.float32)
    # Warmup once, then benchmark production stride=8 (2x2 subsampled to eff_stride=16 on 640x480).
    unproject_depth_to_voxels(raw_depth_buf, pose, voxel_map, stride=8, is_raw_gl_depth=True)
    t_unproj = []
    for _ in range(50):
        t0 = time.perf_counter_ns()
        hits = unproject_depth_to_voxels(raw_depth_buf, pose, voxel_map, stride=8, is_raw_gl_depth=True)
        t_unproj.append((time.perf_counter_ns() - t0) / 1_000_000.0)
        assert hits > 0
    assert float(np.percentile(t_unproj, 99)) < 2.0
    assert voxel_map.get_voxel_world(0, 65, 4) == OCCUPIED


def test_geometry_bridge_and_mask_projector_cpu_latency_p99() -> None:
    clock = ManualClock()
    world = SyntheticWorldSim(clock)
    voxel_map = LocalVoxelMap()
    world.populate_shelter_voxels(voxel_map, include_roof_gap=True)
    bridge = GeometryBridge(clock)

    for _ in range(5):
        clock.advance_ms(50)
        bridge.analyze(voxel_map, world.pose)

    geo_times: list[float] = []
    for _ in range(200):
        clock.advance_ms(50)
        facts = bridge.analyze(voxel_map, world.pose)
        geo_times.append(facts.compute_ms)

    geo_p99 = float(np.percentile(geo_times, 99))
    assert geo_p99 < 2.0, f"GeometryBridge p99={geo_p99:.3f} ms exceeded 2.0 ms budget"

    target = VoxelTarget(
        target_id="roof_gap_0",
        label="roof_gap",
        center_xyz=(1.5, 67.5, 4.5),
        half_extents_xyz=(0.5, 0.5, 0.5),
        interaction=InteractionKind.PLACE,
    )
    mask_times: list[float] = []
    for _ in range(200):
        clock.advance_ms(50)
        mask, prompt = project_target_to_mask(target, world.pose, clock.now_ns())
        assert mask.shape == (224, 224)
        assert prompt.target_in_fov is True
        mask_times.append(prompt.compute_ms)

    mask_p99 = float(np.percentile(mask_times, 99))
    assert mask_p99 < 0.5, f"mask_projector p99={mask_p99:.3f} ms exceeded 0.5 ms budget"
