"""Contract validation, binary IPC round-trips, and import isolation tests."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from contracts import (
    ActionTier,
    AudioFlushCmd,
    BlackboardSnapshot,
    BodyTelemetry,
    CameraPose,
    EpisodeRecord,
    ExecutionPlan,
    FailureLesson,
    FrameMeta,
    GapReport,
    GoalMode,
    GoalStatus,
    HidAction,
    InteractionKind,
    InterruptKind,
    InterruptSeverity,
    IpcMsgType,
    LoopLatencyMetrics,
    ManualClock,
    MaskPrompt,
    MotorGoal,
    PlanStep,
    PlayerProfile,
    SLOT_HEADER_SIZE,
    SlotHeader,
    SpatialFacts,
    SpeakerBearing,
    UrgentInterrupt,
    VoiceActivityEvent,
    VoicePcmChunk,
    VoxelTarget,
    pack_ipc_message,
    pack_slot_header,
    unpack_ipc_header,
    unpack_slot_header,
)

FORBIDDEN_CONTRACT_IMPORTS = {
    "orchestrator",
    "spatial_cortex",
    "motor_policy",
    "mock_env",
    "dashboard",
    "executive",
    "body_client",
    "memory",
    "torch",
    "fcntl",
}


def test_contracts_import_isolation() -> None:
    """contracts/ must not import sibling packages, torch, or Linux-only fcntl."""
    contracts_dir = Path(__file__).resolve().parent.parent / "contracts"
    for py_file in contracts_dir.glob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_CONTRACT_IMPORTS, (
                        f"{py_file.name} imports forbidden module {top}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in FORBIDDEN_CONTRACT_IMPORTS, (
                    f"{py_file.name} imports forbidden module {top}"
                )


def test_manual_clock_monotonic() -> None:
    clock = ManualClock(start_ns=1_000)
    assert clock.now_ns() == 1_000
    assert clock.advance_ms(50) == 50_001_000
    assert clock.advance_s(1.5) == 1_550_001_000
    with pytest.raises(ValueError):
        clock.advance_ns(-1)


def test_pydantic_models_roundtrip_and_gui_fields() -> None:
    pose = CameraPose(x=1.0, y=65.62, z=-2.0, yaw_deg=45.0, pitch_deg=-10.0)
    telemetry = BodyTelemetry(
        timestamp_ns=100,
        pose=pose,
        health=18.5,
        hurt_time=5,
        damage_source_azimuth_deg=-75.0,
        in_gui=True,
        hotbar_slot=3,
    )
    assert telemetry.in_gui is True

    action = HidAction(
        timestamp_ns=120,
        tier=ActionTier.TIER_0_REFLEX,
        escape=True,
        reason="emergency_exit_gui",
    )
    assert action.escape is True

    target = VoxelTarget(
        target_id="roof_gap_1",
        label="roof_gap",
        center_xyz=(1.5, 67.5, 0.5),
        interaction=InteractionKind.PLACE,
    )
    goal = MotorGoal(
        goal_id="g1",
        text_prompt="patch roof gap",
        mode=GoalMode.SPATIAL_ROCKET,
        spatial_target=target,
        status=GoalStatus.IN_PROGRESS,
        created_ns=100,
        updated_ns=100,
    )
    plan = ExecutionPlan(
        plan_id="p1",
        title="Build shelter",
        steps=[PlanStep(step_id="s1", description="Patch roof", goal_prompt="patch roof")],
        updated_ns=100,
    )
    bearing = SpeakerBearing(speaker_uuid="player-1", speaker_name="User", azimuth_deg=30.0, timestamp_ns=100)
    vad = VoiceActivityEvent(timestamp_ns=100, speaker_uuid="player-1", active=True, bearing=bearing)
    pcm = VoicePcmChunk(timestamp_ns=100, speaker_uuid="player-1", pcm_bytes=b"\x00\x01" * 960, bearing=bearing)
    flush = AudioFlushCmd(timestamp_ns=105, reason="damage", interrupt_id="int-1")
    interrupt = UrgentInterrupt(
        interrupt_id="int-1",
        kind=InterruptKind.DAMAGE_TAKEN,
        severity=InterruptSeverity.CRITICAL,
        timestamp_ns=105,
        source="bypass_lane",
        summary="Attacked from left",
        azimuth_deg=-75.0,
        requires_audio_flush=True,
        bypasses_hysteresis=True,
    )
    facts = SpatialFacts(
        timestamp_ns=100,
        enclosure_ratio=0.92,
        roof_gaps=[GapReport(kind="roof_gap", world_xyz=(1.5, 67.5, 0.5), gap_cell_count=2)],
        tracked_targets=[target],
    )
    mask_prompt = MaskPrompt(
        timestamp_ns=100,
        target_id="roof_gap_1",
        interaction=InteractionKind.PLACE,
        target_in_fov=True,
        bbox_xyxy=(80, 40, 140, 100),
        mask_coverage_ratio=0.07,
    )
    frame_meta = FrameMeta(frame_id=1, timestamp_ns=100, pose=pose)
    ep = EpisodeRecord(episode_id="e1", timestamp_ns=100, kind="failure", summary="fell in pit")
    lesson = FailureLesson(
        lesson_id="l1",
        timestamp_ns=100,
        failed_goal_prompt="chop tree",
        reason="stuck on fence",
        suggested_adaptation="jump over fence first",
    )
    profile = PlayerProfile(player_uuid="player-1", display_name="User")
    snap = BlackboardSnapshot(
        snapshot_ns=120,
        telemetry=telemetry,
        spatial_facts=facts,
        active_goal=goal,
        active_plan=plan,
        active_speaker=bearing,
        pending_interrupts=[interrupt],
        metrics=LoopLatencyMetrics(timestamp_ns=120, active_tier=ActionTier.TIER_0_REFLEX),
    )

    reloaded = BlackboardSnapshot.model_validate_json(snap.model_dump_json())
    assert reloaded.telemetry is not None and reloaded.telemetry.in_gui is True
    assert reloaded.active_goal is not None and reloaded.active_goal.mode == GoalMode.SPATIAL_ROCKET
    assert frame_meta.width == 640 and frame_meta.height == 480 and vad.active and len(pcm.pcm_bytes) == 1920
    assert flush.interrupt_id == "int-1" and mask_prompt.target_in_fov
    assert ep.episode_id == "e1" and lesson.lesson_id == "l1" and profile.display_name == "User"


def test_portable_ipc_framing_roundtrip() -> None:
    hdr = SlotHeader(
        seq=42,
        timestamp_ns=987654321,
        x=-10.5,
        y=64.0,
        z=22.25,
        yaw_deg=-90.0,
        pitch_deg=15.0,
        fov_deg=70.0,
        near_plane=0.05,
        far_plane=160.0,
        health=19.5,
        hurt_time=3,
        in_gui=True,
        hotbar_slot=4,
        on_ground=False,
    )
    raw = pack_slot_header(hdr)
    assert len(raw) == SLOT_HEADER_SIZE == 64
    unpacked = unpack_slot_header(raw)
    assert unpacked.seq == 42
    assert unpacked.timestamp_ns == 987654321
    assert unpacked.in_gui is True
    assert unpacked.hotbar_slot == 4
    assert unpacked.on_ground is False
    assert pytest.approx(unpacked.near_plane, rel=1e-6) == 0.05
    assert pytest.approx(unpacked.far_plane, rel=1e-6) == 160.0
    assert pytest.approx(unpacked.x, rel=1e-6) == -10.5

    msg = pack_ipc_message(IpcMsgType.CMD_FLUSH_AUDIO, 123456, b"flush")
    msg_type, length, ts = unpack_ipc_header(msg)
    assert msg_type == IpcMsgType.CMD_FLUSH_AUDIO
    assert length == 5
    assert ts == 123456
    assert msg[13:] == b"flush"
