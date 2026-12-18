"""Automated tests for all 5 mandatory edge cases + GUI-state safety refinement."""

from __future__ import annotations

from contracts import (
    ActionTier,
    BodyTelemetry,
    CameraPose,
    ExecutionPlan,
    GoalMode,
    GoalStatus,
    HidAction,
    InteractionKind,
    InterruptKind,
    MotorGoal,
    PlanStep,
    SpatialFacts,
    SpeakerBearing,
    VoxelTarget,
)
from mock_env import build_mock_rig
from spatial_cortex import unproject_depth_to_voxels


def test_edge_case_1_mid_sentence_barge_in_under_100ms() -> None:
    """Mid-sentence damage triggers Tier 0 reflex, flushes SVC <100 ms, and notifies Executive."""
    rig = build_mock_rig()
    accepted, _ = rig.executive.speak_and_set_goal_mid_sentence(
        utterance="I am walking over to chop that oak tree right now...",
        goal_id="g-chop",
        prompt="chop oak tree",
        mode=GoalMode.SEMANTIC_STEVE,
    )
    assert accepted
    assert rig.audio.is_playing is True
    assert rig.audio.buffered_chunk_count == 25

    # Run 2 normal ticks while speaking & acting simultaneously.
    steve_cmd = HidAction(timestamp_ns=rig.clock.now_ns(), dx=2.0, forward=True, attack=True)
    for _ in range(2):
        rig.clock.advance_ms(50)
        telemetry = rig.world.apply_action(HidAction(timestamp_ns=rig.clock.now_ns()))
        action, _ = rig.runtime.step_tick(telemetry, steve_action=steve_cmd, run_watcher=False)
        assert action.tier == ActionTier.TIER_2_SEMANTIC_STEVE
        assert rig.audio.is_playing is True

    # Damage strikes mid-sentence!
    rig.clock.advance_ms(50)
    rig.world.trigger_damage(amount=4.0, azimuth_deg=-75.0)
    telemetry = rig.world.apply_action(HidAction(timestamp_ns=rig.clock.now_ns()))
    action, decision = rig.runtime.step_tick(telemetry, steve_action=steve_cmd, run_watcher=False)

    assert rig.audio.is_playing is False
    assert rig.audio.buffered_chunk_count == 0
    assert len(rig.audio.flush_history) == 1
    _, flush_ms = rig.audio.flush_history[0]
    assert flush_ms < 100.0

    assert action.tier == ActionTier.TIER_0_REFLEX
    assert action.sprint is True and action.jump is True
    assert decision.should_wake_executive is True
    assert decision.attach_pov_frame is True
    assert any(i.kind == InterruptKind.DAMAGE_TAKEN for i in rig.executive.received_interrupts)


def test_gui_state_safety_emergency_esc_and_2d_passthrough() -> None:
    """Refinement #1: Tier 0 in GUI injects ESC; normal GUI bypasses 3D clamp & social gaze."""
    rig = build_mock_rig()
    rig.world.set_in_gui(True)

    # Normal GUI mode: large 2D pointer delta passed through without 3D clamping; social gaze suppressed.
    rig.clock.advance_ms(50)
    vad = rig.audio.make_player_vad_event(azimuth_deg=85.0, active=True)
    telemetry = rig.world.apply_action(HidAction(timestamp_ns=rig.clock.now_ns()))
    raw_gui = HidAction(timestamp_ns=rig.clock.now_ns(), dx=120.0, dy=-90.0, attack=True)
    action, _ = rig.runtime.step_tick(telemetry, voice_event=vad, gui_action=raw_gui, run_watcher=False)
    assert action.tier == ActionTier.GUI_PASSTHROUGH
    assert action.dx == 120.0 and action.dy == -90.0
    assert action.escape is False

    # Emergency while in_gui=True: must inject ESC immediately!
    rig.clock.advance_ms(50)
    rig.world.trigger_damage(amount=5.0, azimuth_deg=90.0)
    telemetry = rig.world.apply_action(HidAction(timestamp_ns=rig.clock.now_ns()))
    assert telemetry.in_gui is True
    action, _ = rig.runtime.step_tick(telemetry, gui_action=raw_gui, run_watcher=False)
    assert action.tier == ActionTier.TIER_0_REFLEX
    assert action.escape is True
    assert action.reason == "emergency_exit_gui"

    # World applies ESC -> exits GUI -> subsequent reflex tick evades physically.
    rig.clock.advance_ms(50)
    telemetry_after_esc = rig.world.apply_action(action)
    assert telemetry_after_esc.in_gui is False
    evade_action, _ = rig.runtime.step_tick(telemetry_after_esc, run_watcher=False)
    assert evade_action.tier == ActionTier.TIER_0_REFLEX
    assert evade_action.escape is False
    assert evade_action.sprint is True


def test_edge_case_2_belief_vs_reality_stuck_and_plan_advance() -> None:
    """Progress Watcher reports ground-truth FAILED_STUCK and advances plans without interrupting voice."""
    rig = build_mock_rig()
    rig.world.populate_shelter_voxels(rig.voxel_map, include_roof_gap=True)
    rig.world.set_stuck(True)

    rig.executive.speak_and_set_goal_mid_sentence(
        utterance="Walking to the corner",
        goal_id="g-stuck",
        prompt="walk forward",
        mode=GoalMode.SEMANTIC_STEVE,
    )

    # Simulate 25 ticks (5.0 s at 5 Hz watcher / 200 ms steps) while stuck.
    woke_on_stuck = False
    for _ in range(28):
        rig.clock.advance_ms(200)
        telemetry = rig.world.apply_action(HidAction(timestamp_ns=rig.clock.now_ns()))
        facts = rig.geometry_bridge.analyze(rig.voxel_map, telemetry.pose)
        _, decision = rig.runtime.step_tick(telemetry, spatial_facts=facts, progress_score=0.1, run_watcher=True)
        if "goal_stuck" in decision.reasons or "goal_failed_stuck" in decision.reasons:
            woke_on_stuck = True

    assert rig.executive.ground_truth_goal_status() == GoalStatus.FAILED_STUCK
    assert woke_on_stuck is True

    # Plan progression test: step 1 completes -> advances to step 2 without flushing bot voice.
    rig.world.set_stuck(False)
    rig.audio.start_speaking("Still chatting while finishing step 1...")
    rig.blackboard.set_bot_speaking(True, timestamp_ns=rig.clock.now_ns())
    plan = ExecutionPlan(
        plan_id="plan-1",
        title="Gather and build",
        steps=[
            PlanStep(step_id="s1", description="Step 1", goal_prompt="collect wood"),
            PlanStep(step_id="s2", description="Step 2", goal_prompt="craft planks"),
        ],
        updated_ns=rig.clock.now_ns(),
    )
    rig.watcher.set_plan(plan)
    rig.clock.advance_ms(200)
    telemetry = rig.world.apply_action(HidAction(timestamp_ns=rig.clock.now_ns()))
    rig.runtime.step_tick(telemetry, progress_score=0.98, run_watcher=True)

    snap = rig.blackboard.snapshot()
    assert snap.active_plan is not None
    assert snap.active_plan.active_step_index == 1
    assert snap.active_goal is not None
    assert snap.active_goal.text_prompt == "craft planks"
    assert rig.audio.is_playing is True  # Speech was NOT interrupted!


def test_edge_case_3_goal_hysteresis() -> None:
    """Non-emergency goal changes are blocked inside 6 s commitment; emergencies bypass."""
    rig = build_mock_rig()
    g1 = MotorGoal(
        goal_id="g1",
        text_prompt="chop birch",
        created_ns=rig.clock.now_ns(),
        updated_ns=rig.clock.now_ns(),
    )
    ok, _ = rig.watcher.request_goal_change(g1, is_emergency=False)
    assert ok

    rig.clock.advance_s(2.0)
    g2 = MotorGoal(
        goal_id="g2",
        text_prompt="mine stone",
        created_ns=rig.clock.now_ns(),
        updated_ns=rig.clock.now_ns(),
    )
    ok, reason = rig.watcher.request_goal_change(g2, is_emergency=False)
    assert not ok and "hysteresis" in reason

    # Advance past 6.0 s window -> allowed.
    rig.clock.advance_s(4.5)
    ok, _ = rig.watcher.request_goal_change(g2, is_emergency=False)
    assert ok
    assert rig.blackboard.snapshot().active_goal.goal_id == "g2"

    # Emergency bypasses immediately at +0.5 s.
    rig.clock.advance_s(0.5)
    g_emg = MotorGoal(
        goal_id="g-emg",
        text_prompt="evade creeper",
        mode=GoalMode.REFLEX_EVADE,
        created_ns=rig.clock.now_ns(),
        updated_ns=rig.clock.now_ns(),
    )
    ok, _ = rig.watcher.request_goal_change(g_emg, is_emergency=True)
    assert ok
    assert rig.blackboard.snapshot().active_goal.goal_id == "g-emg"


def test_edge_case_4_stale_blackboard_rejection_and_bypass() -> None:
    """Stale monotonic writes are rejected; urgent interrupts bypass async summaries."""
    rig = build_mock_rig()
    pose = CameraPose(x=0.0, y=64.0, z=0.0, yaw_deg=0.0, pitch_deg=0.0)

    assert rig.blackboard.update_telemetry(BodyTelemetry(timestamp_ns=2_000, pose=pose)) is True
    assert rig.blackboard.update_telemetry(BodyTelemetry(timestamp_ns=1_500, pose=pose)) is False

    assert rig.blackboard.update_spatial_facts(SpatialFacts(timestamp_ns=2_000)) is True
    assert rig.blackboard.update_spatial_facts(SpatialFacts(timestamp_ns=1_999)) is False

    assert rig.blackboard.update_speaker(
        SpeakerBearing(speaker_uuid="p1", azimuth_deg=10.0, timestamp_ns=2_000)
    ) is True
    assert rig.blackboard.update_speaker(
        SpeakerBearing(speaker_uuid="p1", azimuth_deg=90.0, timestamp_ns=1_000)
    ) is False
    assert rig.blackboard.stale_writes_rejected == 3

    intr = rig.bypass.inject_ambush(azimuth_deg=120.0, summary="Skeleton behind")
    snap = rig.blackboard.snapshot()
    assert len(snap.pending_interrupts) == 1
    assert snap.pending_interrupts[0].interrupt_id == intr.interrupt_id


def test_edge_case_5_social_gaze_deadzone_and_organic_no_snap() -> None:
    """Social gaze respects +/-12 deg deadzone and clamps angular speed; ROCKET-1 hands off smoothly."""
    rig = build_mock_rig()
    dt_s = 0.05
    max_dx_per_tick = 320.0 * dt_s  # 16.0 deg/tick

    # Inside +/-12 deg deadzone -> zero sudden turn.
    vad_center = rig.audio.make_player_vad_event(azimuth_deg=8.0, distance_m=3.5, active=True)
    telemetry = rig.world.apply_action(HidAction(timestamp_ns=rig.clock.now_ns()))
    action, _ = rig.runtime.step_tick(telemetry, voice_event=vad_center, run_watcher=False)
    assert action.tier == ActionTier.TIER_1_SOCIAL_GAZE
    assert action.dx == 0.0
    assert not action.forward and not action.back

    # Far off-axis speaker (+135 deg) -> organic velocity-clamped turn (never snaps 135 deg in 1 tick!).
    rig.clock.advance_ms(50)
    vad_side = rig.audio.make_player_vad_event(azimuth_deg=135.0, distance_m=7.0, active=True)
    telemetry = rig.world.apply_action(action)
    turn_action, _ = rig.runtime.step_tick(telemetry, voice_event=vad_side, run_watcher=False)
    assert turn_action.tier == ActionTier.TIER_1_SOCIAL_GAZE
    assert 0.0 < turn_action.dx <= max_dx_per_tick
    assert turn_action.forward is True  # distance 7.0 > 5.0 comfort range

    # ROCKET-1 spatial target behind player (z=-6, camera facing +Z) -> organic turn, then mask in FOV.
    target = VoxelTarget(
        target_id="gap-1",
        label="roof_gap",
        center_xyz=(0.5, 66.5, -5.5),
        interaction=InteractionKind.PLACE,
    )
    rig.watcher.request_goal_change(
        MotorGoal(
            goal_id="g-rocket",
            text_prompt="patch roof gap",
            mode=GoalMode.SPATIAL_ROCKET,
            spatial_target=target,
            created_ns=rig.clock.now_ns(),
            updated_ns=rig.clock.now_ns(),
        ),
        is_emergency=True,
    )

    rocket_cmd = HidAction(timestamp_ns=rig.clock.now_ns(), dx=1.5, forward=True, use=True)
    saw_organic_turn = False
    saw_fov_mask = False
    for _ in range(45):
        rig.clock.advance_ms(50)
        telemetry = rig.world.apply_action(turn_action)
        turn_action, _ = rig.runtime.step_tick(
            telemetry, rocket_action=rocket_cmd, run_watcher=False
        )
        assert abs(turn_action.dx) <= max_dx_per_tick + 1e-6
        if turn_action.reason == "spatial_organic_turn_to_target":
            saw_organic_turn = True
        if rig.arbitrator.last_mask_prompt and rig.arbitrator.last_mask_prompt.target_in_fov:
            saw_fov_mask = True
            break

    assert saw_organic_turn is True
    assert saw_fov_mask is True

    # Verify depth unprojector runs cleanly with synthetic 640x480 frame.
    _, depth = rig.world.render_synthetic_frame()
    updated = unproject_depth_to_voxels(depth, telemetry.pose, rig.voxel_map)
    assert updated > 0


def test_vad_sustained_barge_in_ignores_single_click_allows_60ms() -> None:
    """1-2 noisy VAD frames must not interrupt bot; 3 consecutive (60 ms) frames or damage do."""
    from orchestrator import PriorityBypassLane

    rig = build_mock_rig()
    strict_bypass = PriorityBypassLane(
        rig.blackboard,
        rig.clock,
        on_audio_flush=rig.audio.flush,
        on_executive_interrupt=rig.executive.on_interrupt,
        vad_min_consecutive_chunks=3,
    )
    rig.audio.start_speaking("Holding position and explaining.")
    rig.blackboard.set_bot_speaking(True, timestamp_ns=rig.clock.now_ns())

    # 2 noisy spikes -> ignored!
    for _ in range(2):
        rig.clock.advance_ms(20)
        assert strict_bypass.ingest_voice_activity(rig.audio.make_player_vad_event(active=True)) is None
        assert rig.audio.is_playing is True

    # Reset on silence, then 3 sustained active frames (60 ms) -> barge-in flush!
    rig.clock.advance_ms(20)
    assert strict_bypass.ingest_voice_activity(rig.audio.make_player_vad_event(active=False)) is None
    for idx in range(3):
        rig.clock.advance_ms(20)
        res = strict_bypass.ingest_voice_activity(rig.audio.make_player_vad_event(active=True))
        if idx < 2:
            assert res is None
        else:
            assert res is not None and res.kind == InterruptKind.PLAYER_SPEECH_START
    assert rig.audio.is_playing is False
