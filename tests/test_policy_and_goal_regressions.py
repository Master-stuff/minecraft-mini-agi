"""Regression tests for MineStudio state_in, VPT decoding, MineCLIP scoring, stop_action/duration_s,
SafetensorError recovery on policy loaders, and FlightRecorder."""

from __future__ import annotations

import json
import struct
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from body_client import degrees_to_mc_mouse_delta, mc_mouse_delta_to_degrees
from contracts import (
    ActionTier,
    CameraPose,
    GoalMode,
    GoalStatus,
    HidAction,
    InteractionKind,
    ManualClock,
    VoxelTarget,
    is_valid_safetensors_file,
    load_with_safetensor_recovery,
    purge_corrupted_safetensors,
)
from executive.tools import EXECUTIVE_TOOL_DECLARATIONS, ExecutiveToolRouter
from mock_env import SyntheticWorldSim
from motor_policy import Rocket1Policy, Steve1Policy, T4GpuScheduler, preprocess_steve1_frame
from motor_policy.rocket1_policy import (
    _get_buttons_combinations,
    _undiscretize_camera_idx,
    _undiscretize_mu_law_bin,
    decode_minestudio_action,
)
from orchestrator import Blackboard, FlightRecorder, ProgressWatcher
from orchestrator.main import build_app


def test_steve1_minestudio_forward_state_in_writable_copy_and_cond_scale() -> None:
    """Real MineStudio SteveOnePolicy forward path passes state_in, copies read-only frames, and respects cond_scale."""
    combos = _get_buttons_combinations()
    btn_fwd_atk = combos.index(
        ("none", "forward", "none", "none", "none", "none", "attack", "none", "none")
    )

    class _FakePiHead:
        def sample(self, pi_logits: dict[str, torch.Tensor], deterministic: bool = False) -> dict[str, torch.Tensor]:
            assert torch.isfinite(pi_logits["buttons"]).all()
            assert torch.isfinite(pi_logits["camera"]).all()
            return {
                "buttons": torch.tensor([[btn_fwd_atk]], dtype=torch.long),
                "camera": torch.tensor([[60]], dtype=torch.long),
            }

    class _FakeSteveOneModel:
        def __init__(self) -> None:
            self.pi_head = _FakePiHead()
            self.seen_conditions: list[dict[str, Any]] = []
            self.seen_states: list[Any] = []
            self.step = 0

        def prepare_condition(self, cond_dict: dict[str, Any]) -> dict[str, Any]:
            self.seen_conditions.append(dict(cond_dict))
            return {"prepared": cond_dict["text"], "scale": cond_dict["cond_scale"]}

        def initial_state(self, condition: dict[str, Any], batch_size: int = 1) -> str:
            return f"init:{condition['prepared']}:b{batch_size}"

        def forward(
            self,
            condition: dict[str, Any],
            input: dict[str, torch.Tensor],
            state_in: Any,
        ) -> tuple[dict[str, dict[str, torch.Tensor]], str]:
            assert state_in is not None, "MineStudio forward requires non-None state_in"
            assert input["image"].shape == (1, 1, 128, 128, 3)
            self.seen_states.append(state_in)
            self.step += 1
            logits = {
                "buttons": torch.zeros((1, 1, 8641), dtype=torch.float32),
                "camera": torch.zeros((1, 1, 121), dtype=torch.float32),
            }
            return {"pi_logits": logits}, f"mem-{self.step}"

    fake_model = _FakeSteveOneModel()
    policy = Steve1Policy(
        scheduler=T4GpuScheduler(force_cpu=True),
        cond_scale=6.0,
        model=fake_model,
    )

    readonly_rgb = np.full((128, 128, 3), 90, dtype=np.uint8)
    readonly_rgb.setflags(write=False)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a1 = policy.predict_action(readonly_rgb, "walk forward", timestamp_ns=1_000)
        a2 = policy.predict_action(readonly_rgb, "walk forward", timestamp_ns=2_000)
        a3 = policy.predict_action(readonly_rgb, "chop oak tree", timestamp_ns=3_000)

    non_writable = [w for w in caught if "not writable" in str(w.message).lower()]
    assert non_writable == []

    assert fake_model.seen_conditions == [
        {"text": "walk forward", "cond_scale": 6.0},
        {"text": "chop oak tree", "cond_scale": 6.0},
    ]
    assert fake_model.seen_states == [
        "init:walk forward:b1",
        "mem-1",
        "init:chop oak tree:b1",
    ]
    assert a1.forward is True and a1.attack is True
    assert a2.forward is True and a3.forward is True


def test_compressed_vpt_action_decoding_matrix() -> None:
    """Verify factored MineStudio button/camera decoding across keys, hotbar, inventory, and tensors."""
    combos = _get_buttons_combinations()
    assert len(combos) == 8641

    # Center camera bin (bin_y=5, bin_x=5 -> index 60) must be exact zero.
    assert _undiscretize_camera_idx(60) == (0.0, 0.0)
    # Symmetric mu-law around center bin.
    dy_neg, dx_neg = _undiscretize_camera_idx(0)
    dy_pos, dx_pos = _undiscretize_camera_idx(120)
    assert pytest.approx(dy_neg, rel=1e-6) == -dy_pos
    assert pytest.approx(dx_neg, rel=1e-6) == -dx_pos
    assert dy_pos > 0.0 and dx_pos > 0.0

    # Torch tensor compressed output with hotbar.9, back, right, sprint, drop, camera active.
    btn_idx = combos.index(
        ("hotbar.9", "back", "right", "sprint", "none", "drop", "none", "none", "camera")
    )
    act = decode_minestudio_action(
        {
            "buttons": torch.tensor([btn_idx], dtype=torch.long),
            "camera": torch.tensor([4 * 11 + 7], dtype=torch.long),
        },
        timestamp_ns=123,
        tier=ActionTier.TIER_2_SEMANTIC_STEVE,
        reason="vpt-test",
    )
    assert act.hotbar_slot == 8
    assert act.back is True and act.right is True and act.sprint is True and act.drop is True
    assert act.forward is False and act.left is False and act.sneak is False
    assert act.dy < 0.0 and act.dx > 0.0

    # Camera meta-action disabled -> dx/dy zeroed even with extreme camera bin.
    btn_no_cam = combos.index(
        ("hotbar.1", "forward", "left", "none", "use", "none", "attack", "jump", "none")
    )
    act_no_cam = decode_minestudio_action(
        {"buttons": torch.tensor([btn_no_cam]), "camera": torch.tensor([120])},
        timestamp_ns=124,
        tier=ActionTier.TIER_1_SPATIAL_ROCKET,
        reason="vpt-no-cam",
    )
    assert act_no_cam.hotbar_slot == 0
    assert act_no_cam.forward is True and act_no_cam.left is True
    assert act_no_cam.use is True and act_no_cam.attack is True and act_no_cam.jump is True
    assert act_no_cam.dx == 0.0 and act_no_cam.dy == 0.0

    # Inventory special token.
    btn_inv = combos.index("inventory")
    act_inv = decode_minestudio_action(
        {"buttons": np.array([btn_inv]), "camera": np.array([120])},
        timestamp_ns=125,
        tier=ActionTier.TIER_2_SEMANTIC_STEVE,
        reason="vpt-inv",
    )
    assert act_inv.inventory is True and act_inv.dx == 0.0 and act_inv.dy == 0.0


def test_spatial_rocket_without_target_xyz_falls_back_to_semantic_steve() -> None:
    """spatial_rocket without valid 3D target_xyz must route cleanly to semantic_steve."""
    clock = ManualClock(start_ns=10_000_000_000)
    bb = Blackboard(clock)
    watcher = ProgressWatcher(bb, clock, min_commit_s=6.0)
    router = ExecutiveToolRouter(
        clock,
        on_set_goal=lambda g: watcher.request_goal_change(g, is_emergency=True),
    )

    pkt = router.handle_call(
        "c-1",
        "set_motor_goal",
        {"text_prompt": "walk to the tree", "mode": "spatial_rocket"},
    )
    assert pkt.response["accepted"] is True
    assert pkt.response["mode"] == "semantic_steve"
    assert pkt.response["fallback_from"] == "spatial_rocket"
    goal = bb.snapshot().active_goal
    assert goal is not None
    assert goal.mode == GoalMode.SEMANTIC_STEVE
    assert goal.spatial_target is None

    # With valid 3D target_xyz, SPATIAL_ROCKET is preserved.
    pkt2 = router.handle_call(
        "c-2",
        "set_motor_goal",
        {
            "text_prompt": "patch gap",
            "mode": "spatial_rocket",
            "target_label": "gap",
            "target_xyz": [1.0, 65.0, 4.0],
            "interaction": "place",
        },
    )
    assert pkt2.response["mode"] == "spatial_rocket"
    assert "fallback_from" not in pkt2.response
    goal2 = bb.snapshot().active_goal
    assert goal2 is not None and goal2.mode == GoalMode.SPATIAL_ROCKET
    assert goal2.spatial_target is not None


def test_score_visual_progress_fallback_chain_and_non_fatal_in_app(tmp_path: Path) -> None:
    """MineCLIP scoring falls back encode_image -> forward_image_features -> 16-frame encode_video and never degrades STEVE-1."""
    rgb = np.full((240, 320, 3), 128, dtype=np.uint8)
    rgb.setflags(write=False)

    class _BaseMineClip:
        def encode_text(self, texts: list[str]) -> torch.Tensor:
            assert len(texts) == 1
            return torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    class _OnlyForwardImage(_BaseMineClip):
        def __init__(self) -> None:
            self.called = False

        def encode_image(self, frame: torch.Tensor) -> torch.Tensor:
            raise AttributeError("broken encode_image")

        def forward_image_features(self, frame: torch.Tensor) -> torch.Tensor:
            self.called = True
            assert frame.shape == (1, 3, 160, 256)
            return torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    class _OnlyEncodeVideo(_BaseMineClip):
        def __init__(self) -> None:
            self.video_shape: tuple[int, ...] = ()

        def forward_image_features(self, frame: torch.Tensor) -> torch.Tensor:
            # Wrong dim forces fallback to encode_video.
            return torch.tensor([[1.0, 0.0]], dtype=torch.float32)

        def encode_video(self, video: torch.Tensor) -> torch.Tensor:
            self.video_shape = tuple(video.shape)
            return torch.tensor([[0.0, 1.0, 0.0, 0.0]], dtype=torch.float32)

    class _CompletelyBroken(_BaseMineClip):
        def encode_image(self, frame: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("boom")

        def encode_video(self, video: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("video boom")

    class _WrapModel:
        def __init__(self, mc: Any) -> None:
            self.mineclip = mc

    sched = T4GpuScheduler(force_cpu=True)

    mc_fwd = _OnlyForwardImage()
    s_fwd = Steve1Policy(scheduler=sched, model=_WrapModel(mc_fwd))
    score_fwd = s_fwd.score_visual_progress(rgb, "tree")
    assert mc_fwd.called is True
    assert score_fwd == pytest.approx(1.0, abs=1e-5)

    mc_vid = _OnlyEncodeVideo()
    s_vid = Steve1Policy(scheduler=sched, model=_WrapModel(mc_vid))
    score_vid = s_vid.score_visual_progress(rgb, "tree")
    assert mc_vid.video_shape == (1, 16, 3, 160, 256)
    # Cosine similarity = 0.0 -> (0.0 + 0.1) / 0.5 = 0.2.
    assert score_vid == pytest.approx(0.2, abs=1e-5)

    mc_bad = _CompletelyBroken()
    s_bad = Steve1Policy(scheduler=sched, model=_WrapModel(mc_bad))
    assert s_bad.score_visual_progress(rgb, "tree") == 0.0

    # Inside MiniAgiApp(mode='full'), a raising progress_backend MUST NOT degrade steve1!
    clock = ManualClock(start_ns=20_000_000_000)

    def _ok_steve(rgb_128: np.ndarray, prompt: str) -> dict[str, Any]:
        return {"camera": (0.0, 0.0), "forward": 1}

    def _broken_progress(rgb_in: np.ndarray, prompt: str) -> float:
        raise AttributeError("MineCLIP.encode_image missing")

    app = build_app(
        mode="full",
        clock=clock,
        db_path=tmp_path / "prog.db",
        force_cpu_gpu_scheduler=True,
        steve_backend=_ok_steve,
        progress_backend=_broken_progress,
    )
    try:
        assert app.executive is not None
        app.executive.tool_router.handle_call(
            "c-prog",
            "set_motor_goal",
            {"text_prompt": "walk forward", "mode": "semantic_steve"},
        )
        world = SyntheticWorldSim(clock)
        clock.advance_ms(50)
        telemetry = world.apply_action(HidAction(timestamp_ns=clock.now_ns()))
        frame, depth = world.render_synthetic_frame()
        action, _ = app.step_once(frame, depth, telemetry)

        assert action.tier == ActionTier.TIER_2_SEMANTIC_STEVE
        assert action.forward is True
        assert "steve1" not in app._degraded_ml
    finally:
        app.close()


def test_stop_action_duration_auto_decay_and_policy_tuning(tmp_path: Path) -> None:
    """stop_action cancels mid-hysteresis, duration_s auto-stops movement, and policy_hz/cond_scale apply."""
    tool_names = {d["name"] for d in EXECUTIVE_TOOL_DECLARATIONS}
    assert "stop_action" in tool_names
    set_goal_decl = next(d for d in EXECUTIVE_TOOL_DECLARATIONS if d["name"] == "set_motor_goal")
    assert "duration_s" in set_goal_decl["parameters"]["properties"]

    clock = ManualClock(start_ns=30_000_000_000)
    steve_calls = 0

    def _steve(rgb_128: np.ndarray, prompt: str) -> dict[str, Any]:
        nonlocal steve_calls
        steve_calls += 1
        return {"camera": (0.0, 0.0), "forward": 1}

    recorder = FlightRecorder(
        log_path=tmp_path / "flight.jsonl",
        frame_dir=tmp_path / "frames",
        action_sample_every_n=2,
        frame_sample_every_n=3,
    )
    app = build_app(
        mode="full",
        clock=clock,
        db_path=tmp_path / "stop_dur.db",
        force_cpu_gpu_scheduler=True,
        steve_backend=_steve,
        steve_cond_scale=5.5,
        policy_hz=5.0,  # 200 ms interval -> 1 call per 4 ticks at 20 Hz
        flight_recorder=recorder,
    )
    try:
        assert app.steve1 is not None
        assert app.steve1.cond_scale == 5.5
        assert app.executive is not None
        world = SyntheticWorldSim(clock)

        # 1. Brief "walk forward" with duration_s=0.4s
        pkt = app.executive.tool_router.handle_call(
            "g-walk",
            "set_motor_goal",
            {"text_prompt": "walk forward", "mode": "semantic_steve", "duration_s": 0.4},
        )
        assert pkt.response["accepted"] is True
        assert pkt.response["duration_s"] == 0.4

        # Step 4 ticks (0.2s): active, policy_hz=5.0 should only invoke backend once.
        last_action = None
        for _ in range(4):
            telemetry = world.apply_action(HidAction(timestamp_ns=clock.now_ns()))
            rgb, depth = world.render_synthetic_frame()
            last_action, _ = app.step_once(rgb, depth, telemetry)
            clock.advance_ms(50)
        assert last_action is not None
        assert last_action.tier == ActionTier.TIER_2_SEMANTIC_STEVE
        assert last_action.forward is True
        assert steve_calls == 1

        # Advance past duration_s=0.4s -> auto-completes and returns to IDLE.
        clock.advance_ms(250)
        telemetry = world.apply_action(HidAction(timestamp_ns=clock.now_ns()))
        rgb, depth = world.render_synthetic_frame()
        idle_action, _ = app.step_once(rgb, depth, telemetry)
        assert idle_action.tier == ActionTier.IDLE
        assert idle_action.forward is False
        assert app.blackboard.snapshot().active_goal is not None
        assert app.blackboard.snapshot().active_goal.status == GoalStatus.COMPLETED

        # 2. Start a long goal and immediately stop it inside the 6.0 s hysteresis window.
        clock.advance_ms(50)
        app.executive.tool_router.handle_call(
            "g-long",
            "set_motor_goal",
            {"text_prompt": "mine stone forever", "mode": "semantic_steve", "duration_s": 60.0},
        )
        telemetry = world.apply_action(HidAction(timestamp_ns=clock.now_ns()))
        rgb, depth = world.render_synthetic_frame()
        active_action, _ = app.step_once(rgb, depth, telemetry)
        assert active_action.tier == ActionTier.TIER_2_SEMANTIC_STEVE

        clock.advance_ms(100)
        stop_pkt = app.executive.tool_router.handle_call(
            "s-1",
            "stop_action",
            {"reason": "player asked to stop"},
        )
        assert stop_pkt.scheduling == "SILENT"
        assert stop_pkt.response["stopped"] is True
        assert app.blackboard.snapshot().active_goal.status == GoalStatus.CANCELLED

        clock.advance_ms(50)
        telemetry = world.apply_action(HidAction(timestamp_ns=clock.now_ns()))
        rgb, depth = world.render_synthetic_frame()
        stopped_action, _ = app.step_once(rgb, depth, telemetry)
        assert stopped_action.tier == ActionTier.IDLE
        assert stopped_action.forward is False

        # Verify FlightRecorder captured tool calls, goal transitions, JSONL, and frames.
        events = recorder.recent_events(limit=50)
        assert any(e["event"] == "tool_call" and e["name"] == "stop_action" for e in events)
        assert any(e["event"] == "goal_change" for e in events)
        assert (tmp_path / "flight.jsonl").exists()
        assert len(list((tmp_path / "frames").glob("*.png"))) >= 1

        dump_path = recorder.dump_json(tmp_path / "dump.json")
        loaded = json.loads(dump_path.read_text(encoding="utf-8"))
        assert isinstance(loaded, list) and len(loaded) == len(recorder.recent_events(limit=2000))
    finally:
        app.close()


def test_policy_loaders_recover_from_safetensor_error(tmp_path: Path, monkeypatch: Any) -> None:
    """Rocket1Policy.load() and Steve1Policy.load() purge corrupted HF_HOME cache and retry once."""
    hf_home = tmp_path / "hf_cache"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)

    class SafetensorError(Exception):
        pass

    class _DummyPolicy:
        def eval(self) -> None:
            return None

    for policy_cls, checkpoint, folder_name in (
        (
            Rocket1Policy,
            "CraftJarvis/MineStudio_ROCKET-1.12w_EMA",
            "models--CraftJarvis--MineStudio_ROCKET-1.12w_EMA",
        ),
        (
            Steve1Policy,
            "CraftJarvis/MineStudio_STEVE-1.official",
            "models--CraftJarvis--MineStudio_STEVE-1.official",
        ),
    ):
        corrupt_dir = hf_home / "hub" / folder_name
        (corrupt_dir / "snapshots" / "abc").mkdir(parents=True)
        (corrupt_dir / "snapshots" / "abc" / "model.safetensors").write_bytes(b"bad")

        attempts = 0

        def _flaky_loader(_ckpt: str) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise SafetensorError("Error while deserializing header: header too large")
            assert not corrupt_dir.exists()
            return _DummyPolicy()

        policy = policy_cls(
            checkpoint=checkpoint,
            scheduler=T4GpuScheduler(force_cpu=True),
            model_loader=_flaky_loader,
        )
        policy.load()
        assert attempts == 2
        assert not corrupt_dir.exists()


def test_rocket1_readonly_rgb_and_state_in() -> None:
    """Rocket1Policy copies read-only RGB frames and preserves mandatory state_in."""
    calls: list[Any] = []

    class _FakeRocket:
        def get_action(self, obs: dict[str, Any], state_in: Any, input_shape: str = "*") -> tuple[dict[str, Any], str]:
            assert obs["image"].flags.writeable is True
            assert obs["segment"]["obj_mask"].dtype == np.float32
            assert input_shape == "*"
            calls.append(state_in)
            return {"camera": (0.0, 0.5), "forward": 1}, f"r-{len(calls)}"

    policy = Rocket1Policy(scheduler=T4GpuScheduler(force_cpu=True), model=_FakeRocket())
    rgb = np.full((224, 224, 3), 100, dtype=np.uint8)
    rgb.setflags(write=False)
    target = VoxelTarget(
        target_id="t1",
        label="oak_log",
        center_xyz=(0.5, 65.5, 4.5),
        interaction=InteractionKind.MINE,
    )
    pose = CameraPose(timestamp_ns=1_000, x=0.5, y=65.62, z=0.5, yaw_deg=0.0, pitch_deg=0.0)

    a1, _ = policy.predict_action(rgb, target, pose, timestamp_ns=1_000)
    a2, _ = policy.predict_action(rgb, target, pose, timestamp_ns=2_000)
    assert calls == [None, "r-1"]
    assert a1.forward is True and a2.forward is True


def test_camera_degree_conversion_mu10_signs_and_options_parity() -> None:
    """Verify VPT mu=10 undiscretization, sign convention, 1:1 MC mouse delta round-trip, and options.txt."""
    # Exact MineStudio/VPT camera_mu=10, camera_maxval=10, camera_binsize=2 curve.
    assert _undiscretize_mu_law_bin(5) == 0.0
    assert _undiscretize_mu_law_bin(10) == pytest.approx(10.0, abs=1e-6)
    assert _undiscretize_mu_law_bin(0) == pytest.approx(-10.0, abs=1e-6)
    assert _undiscretize_mu_law_bin(6) == pytest.approx((11.0 ** 0.2 - 1.0), abs=1e-6)

    # MineStudio camera=[pitch_deg, yaw_deg] -> HidAction(dy=pitch_deg, dx=yaw_deg).
    act = decode_minestudio_action(
        {"camera": [3.5, -7.25], "forward": 1},
        timestamp_ns=1_000,
        tier=ActionTier.TIER_2_SEMANTIC_STEVE,
        reason="cam-sign",
    )
    assert act.dy == pytest.approx(3.5)   # +pitch = look down
    assert act.dx == pytest.approx(-7.25) # -yaw = turn left

    # Exact 1 deg == 1 deg in-game across sensitivities and invert_y.
    acc_dx, acc_dy = degrees_to_mc_mouse_delta(1.0, 2.0, mouse_sensitivity=0.5, invert_y=False)
    assert acc_dx == pytest.approx(1.0 / 0.15, rel=1e-6)
    assert acc_dy == pytest.approx(2.0 / 0.15, rel=1e-6)

    for sens in (0.25, 0.5, 0.8):
        for inv_y in (False, True):
            dx_in, dy_in = 4.25, -3.75
            adx, ady = degrees_to_mc_mouse_delta(dx_in, dy_in, mouse_sensitivity=sens, invert_y=inv_y)
            dx_out, dy_out = mc_mouse_delta_to_degrees(adx, ady, mouse_sensitivity=sens, invert_y=inv_y)
            assert dx_out == pytest.approx(dx_in, rel=1e-6)
            assert dy_out == pytest.approx(dy_in, rel=1e-6)

    opts_path = Path(__file__).resolve().parent.parent / "body_client" / "resource_pack" / "options_headless_1_21_11.txt"
    opts_text = opts_path.read_text(encoding="utf-8")
    assert "fov:0.0" in opts_text
    assert "mouseSensitivity:0.5" in opts_text
    assert "invertYMouse:false" in opts_text


def test_steve1_16_9_center_crop_and_resize_parity() -> None:
    """640x480 must be center-cropped to 640x360 (removing 60px top/bottom) before 128x128 resize."""
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:60, :, :] = (255, 0, 0)    # Top crop margin (red)
    frame[60:420, :, :] = (0, 255, 0) # Active 16:9 band (green)
    frame[420:, :, :] = (0, 0, 255)   # Bottom crop margin (blue)
    frame.setflags(write=False)

    out = preprocess_steve1_frame(frame, crop_16_9=True)
    assert out.shape == (128, 128, 3)
    assert out.dtype == np.uint8
    assert out.flags.writeable is True
    # Must be purely green (no red/blue bleed from top/bottom 60px bars).
    assert int(out[:, :, 0].max()) == 0
    assert int(out[:, :, 1].min()) == 255
    assert int(out[:, :, 2].max()) == 0

    # 128x128 passthrough stays writable and intact.
    small = np.full((128, 128, 3), 42, dtype=np.uint8)
    small.setflags(write=False)
    small_out = preprocess_steve1_frame(small, crop_16_9=True)
    assert small_out.flags.writeable is True and int(small_out[0, 0, 0]) == 42


def _write_valid_safetensors(path: Path) -> None:
    payload = b"\x00" * 16
    header = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)


def test_transitive_safetensor_recovery_and_corrupt_scan(tmp_path: Path, monkeypatch: Any) -> None:
    """extra_repo_ids + corrupt .safetensors scan purge nested broken cache while sparing valid files."""
    hf_home = tmp_path / "hf_cache"
    hub_dir = hf_home / "hub"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)

    nested_dir = hub_dir / "models--timm--vit_base_patch16_224.dino"
    _write_valid_safetensors(nested_dir / "snapshots" / "v1" / "model.safetensors")

    corrupt_dir = hub_dir / "models--unknown--broken_submodel"
    corrupt_file = corrupt_dir / "snapshots" / "v1" / "model.safetensors"
    corrupt_file.parent.mkdir(parents=True, exist_ok=True)
    corrupt_file.write_bytes(b"\xff\xff\xff\xff\xff\xff\xff\xffbad-header")

    good_dir = hub_dir / "models--timm--valid_model"
    good_file = good_dir / "snapshots" / "v1" / "model.safetensors"
    _write_valid_safetensors(good_file)

    assert is_valid_safetensors_file(good_file) is True
    assert is_valid_safetensors_file(corrupt_file) is False

    class SafetensorError(Exception):
        pass

    attempts = 0

    def _loader() -> str:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise SafetensorError("Error while deserializing header: HeaderTooLarge")
        return "ok"

    res = load_with_safetensor_recovery(
        "CraftJarvis/MineStudio_ROCKET-1.12w_EMA",
        _loader,
        extra_repo_ids=("timm/vit_base_patch16_224.dino",),
    )
    assert res == "ok"
    assert attempts == 2
    assert not nested_dir.exists()   # Purged via extra_repo_ids even though error had no repo name
    assert not corrupt_dir.exists()  # Purged via corrupt .safetensors header scan
    assert good_dir.exists() and good_file.exists()  # Valid cache untouched

    # Direct purge_corrupted_safetensors() check on an empty/clean cache returns [].
    assert purge_corrupted_safetensors([hub_dir]) == []


def test_steve1_warmup_async_prompt_and_non_blocking_progress_scorer(tmp_path: Path) -> None:
    """STEVE-1 pre-warms on load, prepares novel prompts asynchronously, and scores at <=1 Hz off-loop."""
    combos = _get_buttons_combinations()
    btn_fwd = combos.index(("none", "forward", "none", "none", "none", "none", "none", "none", "none"))

    class _FakePiHead:
        def sample(self, pi_logits: dict[str, torch.Tensor], deterministic: bool = False) -> dict[str, torch.Tensor]:
            return {
                "buttons": torch.tensor([[btn_fwd]], dtype=torch.long),
                "camera": torch.tensor([[60]], dtype=torch.long),
            }

    class _WarmupModel:
        def __init__(self) -> None:
            self.pi_head = _FakePiHead()
            self.prepared: list[str] = []
            self.forward_calls = 0

        def eval(self) -> None:
            return None

        def prepare_condition(self, cond_dict: dict[str, Any]) -> dict[str, Any]:
            text = cond_dict["text"]
            if text == "novel slow prompt":
                time.sleep(0.08)
            self.prepared.append(text)
            return {"text": text}

        def initial_state(self, condition: dict[str, Any], batch_size: int = 1) -> str:
            return f"s0:{condition['text']}"

        def forward(self, condition: dict[str, Any], input: dict[str, torch.Tensor], state_in: Any):
            self.forward_calls += 1
            return {
                "pi_logits": {
                    "buttons": torch.zeros((1, 1, 8641), dtype=torch.float32),
                    "camera": torch.zeros((1, 1, 121), dtype=torch.float32),
                }
            }, f"mem-{self.forward_calls}"

    wm = _WarmupModel()
    steve = Steve1Policy(
        scheduler=T4GpuScheduler(force_cpu=True),
        model_loader=lambda _ckpt: wm,
        warmup_on_load=True,
        prewarm_prompts=("look around", "walk forward"),
        async_prompt_prep=True,
    )
    try:
        steve.load()
        assert wm.forward_calls == 1
        assert steve._state_in is None  # Reset cleanly after warmup dummy step
        assert "look around" in wm.prepared and "walk forward" in wm.prepared

        # Novel slow prompt returns immediate neutral action without blocking the 20 Hz tick.
        frame = np.zeros((128, 128, 3), dtype=np.uint8)
        t0 = time.perf_counter()
        warm_act = steve.predict_action(frame, "novel slow prompt", timestamp_ns=1_000)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert elapsed_ms < 40.0
        assert warm_act.forward is False and warm_act.dx == 0.0 and warm_act.dy == 0.0

        # Once background thread finishes, the next tick uses the prepared condition.
        time.sleep(0.15)
        ready_act = steve.predict_action(frame, "novel slow prompt", timestamp_ns=2_000)
        assert ready_act.forward is True
    finally:
        steve.close()

    # Inside MiniAgiApp, a 120ms progress_backend MUST NOT block step_once and runs <= 1 Hz.
    score_calls = 0

    def _slow_progress(_rgb: np.ndarray, _prompt: str) -> float:
        nonlocal score_calls
        score_calls += 1
        time.sleep(0.12)
        return 0.65

    clock = ManualClock(start_ns=50_000_000_000)
    app = build_app(
        mode="full",
        clock=clock,
        db_path=tmp_path / "async_score.db",
        force_cpu_gpu_scheduler=True,
        steve_backend=lambda _rgb, _p: {"camera": (0.0, 0.0), "forward": 1},
        progress_backend=_slow_progress,
        progress_score_hz=1.0,
    )
    try:
        assert app.executive is not None
        app.executive.tool_router.handle_call(
            "g-1", "set_motor_goal", {"text_prompt": "walk forward", "mode": "semantic_steve"}
        )
        world = SyntheticWorldSim(clock)
        # Run 5 ticks across 200ms (each must return way under 120ms, only 1 score job submitted).
        for _ in range(5):
            telemetry = world.apply_action(HidAction(timestamp_ns=clock.now_ns()))
            rgb, depth = world.render_synthetic_frame()
            t0 = time.perf_counter()
            app.step_once(rgb, depth, telemetry)
            assert (time.perf_counter() - t0) < 0.05
            clock.advance_ms(50)

        time.sleep(0.2)
        assert score_calls == 1

        # Next tick harvests the completed async score (0.65).
        telemetry = world.apply_action(HidAction(timestamp_ns=clock.now_ns()))
        rgb, depth = world.render_synthetic_frame()
        app.step_once(rgb, depth, telemetry)
        snap = app.blackboard.snapshot()
        assert snap.active_goal is not None
        assert snap.active_goal.progress_score == pytest.approx(0.65, abs=1e-5)
    finally:
        app.close()
