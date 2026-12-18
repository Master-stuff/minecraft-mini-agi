"""Reusable scenario builders for all 5 mandatory v1.0-alpha edge cases."""

from __future__ import annotations

from dataclasses import dataclass

from contracts.clock import ManualClock
from mock_env.audio_sim import MockSvcAudioEngine
from mock_env.mock_executive import MockExecutive
from mock_env.world_sim import SyntheticWorldSim
from motor_policy.mask_projector import project_target_to_mask
from orchestrator.attention_gate import AttentionGate
from orchestrator.blackboard import Blackboard
from orchestrator.bypass_lane import PriorityBypassLane
from orchestrator.motor_arbitrator import MotorArbitrator
from orchestrator.progress_watcher import ProgressWatcher
from orchestrator.runtime import OrchestratorRuntime
from spatial_cortex.geometry_bridge import GeometryBridge
from spatial_cortex.voxel_map import LocalVoxelMap


@dataclass
class MockRig:
    """Wired zero-GPU test rig combining mock world, SVC audio, Executive, and Orchestrator."""

    clock: ManualClock
    world: SyntheticWorldSim
    audio: MockSvcAudioEngine
    voxel_map: LocalVoxelMap
    geometry_bridge: GeometryBridge
    blackboard: Blackboard
    watcher: ProgressWatcher
    bypass: PriorityBypassLane
    arbitrator: MotorArbitrator
    runtime: OrchestratorRuntime
    executive: MockExecutive


def build_mock_rig() -> MockRig:
    """Construct a deterministic zero-GPU Mini-AGI harness for automated tests."""
    clock = ManualClock(start_ns=10_000_000_000)
    world = SyntheticWorldSim(clock)
    audio = MockSvcAudioEngine(clock)
    voxel_map = LocalVoxelMap()
    geometry_bridge = GeometryBridge(clock)
    blackboard = Blackboard(clock)
    watcher = ProgressWatcher(blackboard, clock, min_commit_s=6.0, stuck_timeout_s=3.0)
    executive = MockExecutive(clock, blackboard, watcher, audio)
    bypass = PriorityBypassLane(
        blackboard,
        clock,
        on_audio_flush=audio.flush,
        on_executive_interrupt=executive.on_interrupt,
    )
    arbitrator = MotorArbitrator(clock, mask_projector_fn=project_target_to_mask)
    gate = AttentionGate(clock)
    runtime = OrchestratorRuntime(
        clock=clock,
        blackboard=blackboard,
        bypass_lane=bypass,
        progress_watcher=watcher,
        attention_gate=gate,
        motor_arbitrator=arbitrator,
    )
    return MockRig(
        clock=clock,
        world=world,
        audio=audio,
        voxel_map=voxel_map,
        geometry_bridge=geometry_bridge,
        blackboard=blackboard,
        watcher=watcher,
        bypass=bypass,
        arbitrator=arbitrator,
        runtime=runtime,
        executive=executive,
    )
