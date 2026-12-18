"""End-to-end integration tests for --mode full, T4GpuScheduler backpressure, and CLI."""

from __future__ import annotations

import asyncio
import contextlib
import struct
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import numpy as np

from body_client import DecodedFrame, header_to_telemetry
from contracts import (
    ActionTier,
    AudioFlushCmd,
    BodyTelemetry,
    CameraPose,
    GoalMode,
    GoalStatus,
    HidAction,
    InteractionKind,
    ManualClock,
    SlotHeader,
    VoxelTarget,
)
from mock_env import SyntheticWorldSim
from motor_policy import Rocket1Policy, Steve1Policy, T4GpuScheduler
from motor_policy.rocket1_policy import _get_buttons_combinations
from orchestrator.main import build_app, main as cli_main
from spatial_cortex import OCCUPIED, DinoV2SpatialEncoder


def test_t4_gpu_scheduler_non_blocking_spatial_backpressure() -> None:
    sched = T4GpuScheduler(force_cpu=True)
    # Normal dispatch runs motor and spatial cleanly.
    motor_val = sched.run_motor(lambda x: x + 1, 41)
    assert motor_val == 42

    ran, val = sched.try_run_spatial(lambda: "features")
    assert ran is True and val == "features"

    # When spatial stream is still busy, frame is dropped immediately without stalling motor.
    sched.set_mock_spatial_busy(True)
    ran_busy, val_busy = sched.try_run_spatial(lambda: "should_drop")
    assert ran_busy is False and val_busy is None
    assert sched.spatial_frames_dropped == 1
    assert sched.within_vram_budget() is True


def test_e2e_full_mode_pipeline_with_mock_backends(tmp_path: Path) -> None:
    clock = ManualClock(start_ns=20_000_000_000)

    def fake_rocket(rgb_224: np.ndarray, mask_224: np.ndarray, obj_id: int) -> dict[str, Any]:
        assert rgb_224.shape == (224, 224, 3)
        assert mask_224.shape == (224, 224)
        assert obj_id == 5  # InteractionKind.PLACE -> 5
        return {"camera": (0.0, 1.5), "forward": 1, "use": 1}

    def fake_steve(rgb_128: np.ndarray, prompt: str) -> dict[str, Any]:
        assert rgb_128.shape == (128, 128, 3)
        return {"camera": (-0.5, 2.0), "forward": 1, "attack": 1}

    def fake_progress(rgb: np.ndarray, prompt: str) -> float:
        return 0.25

    def fake_dino(rgb_224: np.ndarray) -> np.ndarray:
        assert rgb_224.shape == (224, 224, 3)
        return np.ones((16, 16, 384), dtype=np.float16)

    app = build_app(
        mode="full",
        clock=clock,
        db_path=tmp_path / "nvme" / "memory.db",
        drive_dir=tmp_path / "drive",
        force_cpu_gpu_scheduler=True,
        rocket_backend=fake_rocket,
        steve_backend=fake_steve,
        progress_backend=fake_progress,
        dino_backend=fake_dino,
    )
    try:
        world = SyntheticWorldSim(clock)
        world.populate_shelter_voxels(app.voxel_map, include_roof_gap=True)

        # 1. Assign a spatial ROCKET-1 goal straight ahead in FOV -> invokes fake_rocket + DINOv2 fusion.
        target = VoxelTarget(
            target_id="wall-gap-front",
            label="wall_gap",
            center_xyz=(0.5, 65.5, 4.5),
            interaction=InteractionKind.PLACE,
        )
        assert app.executive is not None
        pkt = app.executive.tool_router.handle_call(
            "call-1",
            "set_motor_goal",
            {
                "text_prompt": "patch front gap",
                "mode": "spatial_rocket",
                "target_label": "wall_gap",
                "target_xyz": list(target.center_xyz),
                "interaction": "place",
            },
        )
        assert pkt.scheduling == "SILENT"
        assert pkt.response["accepted"] is True

        clock.advance_ms(50)
        telemetry = world.apply_action(HidAction(timestamp_ns=clock.now_ns()))
        rgb, depth = world.render_synthetic_frame()
        action, _ = app.step_once(rgb, depth, telemetry)

        assert action.tier == ActionTier.TIER_1_SPATIAL_ROCKET
        assert action.use is True
        assert app.voxel_map.featured_voxel_count > 0

        # 2. Switch to STEVE-1 goal after hysteresis window, force stuck -> TrialAndErrorAdapter saves lesson.
        clock.advance_s(6.5)
        app.executive.tool_router.handle_call(
            "call-2",
            "set_motor_goal",
            {"text_prompt": "chop oak trees", "mode": "semantic_steve"},
        )
        world.set_stuck(True)
        for _ in range(35):
            clock.advance_ms(200)
            telemetry = world.apply_action(HidAction(timestamp_ns=clock.now_ns()))
            action, _ = app.step_once(rgb, depth, telemetry)

        snap = app.blackboard.snapshot()
        assert snap.active_goal is not None
        assert snap.active_goal.status == GoalStatus.FAILED_STUCK
        assert app.adapter is not None
        hints = app.adapter.get_adaptation_hints("chop oak trees")
        assert len(hints) >= 1

        # 3. Verify lazy dashboard exposes VRAM fields when connected.
        assert app.drive_sync is not None
        synced = app.drive_sync.sync_now(app.memory_store)
        assert synced.exists()
        assert snap.metrics.vram_allocated_mb == 0.0
    finally:
        app.close()


def test_cli_mock_mode_exits_cleanly(tmp_path: Path) -> None:
    rc = cli_main(
        ["--mode", "mock", "--ticks", "10", "--db-path", str(tmp_path / "cli_mem.db")]
    )
    assert rc == 0


class _FakeLiveIpcAdapter:
    """In-memory IPC adapter simulating /dev/shm frames + Unix socket audio & HID."""

    def __init__(self, frames: list[DecodedFrame], rx_pcm_events: list[tuple[int, bytes]]) -> None:
        self._frames = frames
        self._frame_idx = 0
        self._rx_events = rx_pcm_events
        self.shm_opened = False
        self.socket_connected = False
        self.closed = False
        self.sent_hid: list[HidAction] = []
        self.sent_tx_pcm: list[bytes] = []
        self.sent_flushes: list[AudioFlushCmd] = []

    def open_shm(self) -> None:
        self.shm_opened = True

    def read_latest_slot(self) -> DecodedFrame | None:
        if self._frame_idx >= len(self._frames):
            return self._frames[-1] if self._frames else None
        f = self._frames[self._frame_idx]
        self._frame_idx += 1
        return f

    async def connect_socket(self) -> None:
        self.socket_connected = True

    async def read_loop(self, on_frame_ready=None, on_svc_rx_pcm=None) -> None:
        for ts_ns, payload in self._rx_events:
            if on_svc_rx_pcm is not None:
                on_svc_rx_pcm(ts_ns, payload)
        await asyncio.sleep(0.5)

    async def send_hid_action(self, action: HidAction) -> None:
        self.sent_hid.append(action)

    async def send_outgoing_pcm_48k(self, timestamp_ns: int, pcm_bytes: bytes) -> None:
        self.sent_tx_pcm.append(pcm_bytes)

    async def send_audio_flush(self, cmd: AudioFlushCmd) -> None:
        self.sent_flushes.append(cmd)

    async def close(self) -> None:
        self.closed = True


class _FakeSessionTransport:
    """Mock LiveTransport simulating Gemini Live audio/tool turns and image/audio ingest."""

    def __init__(self) -> None:
        self.rx_16k_audio: list[bytes] = []
        self.rx_images: list[bytes] = []
        self.rx_context: list[str] = []
        self.tx_tool_resps: list[Any] = []

    async def send_realtime_audio(self, pcm16_bytes: bytes, sample_rate_hz: int = 16000) -> None:
        self.rx_16k_audio.append(pcm16_bytes)

    async def send_realtime_image(self, jpeg_bytes: bytes) -> None:
        self.rx_images.append(jpeg_bytes)

    async def send_context_update(self, text: str) -> None:
        self.rx_context.append(text)

    async def send_tool_response(self, packet: Any) -> None:
        self.tx_tool_resps.append(packet)

    async def receive_messages(self) -> AsyncIterator[dict[str, Any]]:
        # Emit one 24 kHz audio reply + tool call, then stay idle until cancelled.
        pcm24 = (np.ones(480, dtype=np.int16) * 500).tobytes()
        yield {
            "server_content": {
                "model_turn": {"parts": [{"inline_data": {"mime_type": "audio/pcm", "data": pcm24}}]},
                "turn_complete": True,
            }
        }
        yield {
            "tool_call": {
                "function_calls": [
                    {
                        "id": "live-call-1",
                        "name": "set_motor_goal",
                        "args": {"text_prompt": "gather oak", "mode": "semantic_steve"},
                    }
                ]
            }
        }
        while True:
            await asyncio.sleep(0.1)


def _make_decoded_frame(seq: int, ts_ns: int, *, hurt_time: int = 0, health: float = 20.0) -> DecodedFrame:
    hdr = SlotHeader(
        seq=seq,
        timestamp_ns=ts_ns,
        x=0.5,
        y=65.62,
        z=0.5,
        yaw_deg=0.0,
        pitch_deg=0.0,
        fov_deg=70.0,
        near_plane=0.05,
        far_plane=128.0,
        health=health,
        hurt_time=hurt_time,
        in_gui=False,
        hotbar_slot=0,
        on_ground=True,
    )
    rgb = np.full((480, 640, 3), 120, dtype=np.uint8)
    raw_depth = np.full((480, 640), 0.9, dtype=np.float32)
    return DecodedFrame(header=hdr, telemetry=header_to_telemetry(hdr), rgb=rgb, raw_gl_depth=raw_depth)


def _make_svc_rx_payload(azimuth_deg: float = 45.0) -> bytes:
    speaker = uuid.UUID("12345678-1234-5678-1234-567812345678")
    msb = (speaker.int >> 64) & 0xFFFFFFFFFFFFFFFF
    lsb = speaker.int & 0xFFFFFFFFFFFFFFFF
    hdr = struct.pack("<QQf", msb, lsb, azimuth_deg)
    pcm48 = (np.ones(960, dtype=np.int16) * 4000).tobytes()
    return hdr + pcm48


class _ReconnectFlakyIpcAdapter(_FakeLiveIpcAdapter):
    """Simulates a socket disconnect on first read_loop followed by clean reconnect."""

    def __init__(self, frames: list[DecodedFrame], rx_pcm_events: list[tuple[int, bytes]]) -> None:
        super().__init__(frames=frames, rx_pcm_events=rx_pcm_events)
        self.connect_attempts = 0

    async def connect_socket(self) -> None:
        self.connect_attempts += 1
        self.socket_connected = True

    async def read_loop(self, on_frame_ready=None, on_svc_rx_pcm=None) -> None:
        if self.connect_attempts == 1:
            raise ConnectionResetError("Simulated socket drop on Cell 7 restart")
        await super().read_loop(on_frame_ready=on_frame_ready, on_svc_rx_pcm=on_svc_rx_pcm)


def test_live_loop_socket_reconnect_and_full_mode_graceful_degradation(tmp_path: Path) -> None:
    """Pre-flight audit: socket reconnects cleanly & failing HF model degrades to beta safely."""
    clock = ManualClock(start_ns=70_000_000_000)
    frames = [
        _make_decoded_frame(1, 70_000_000_000),
        _make_decoded_frame(2, 70_050_000_000),
    ]
    ipc = _ReconnectFlakyIpcAdapter(
        frames=frames,
        rx_pcm_events=[(70_010_000_000, _make_svc_rx_payload())] * 4,
    )
    transport = _FakeSessionTransport()

    @asynccontextmanager
    async def _transport_factory(_exec: Any) -> AsyncIterator[_FakeSessionTransport]:
        yield transport

    def _failing_backend(*_args: Any) -> Any:
        raise OSError("Simulated HuggingFace offline error")

    app = build_app(
        mode="full",
        clock=clock,
        db_path=tmp_path / "deg_nvme" / "memory.db",
        drive_dir=tmp_path / "deg_drive",
        force_cpu_gpu_scheduler=True,
        rocket_backend=_failing_backend,
        steve_backend=_failing_backend,
        dino_backend=_failing_backend,
    )
    assert app.executive is not None
    app.executive.tool_router.handle_call(
        "call-fail",
        "set_motor_goal",
        {"text_prompt": "chop oak", "mode": "semantic_steve"},
    )

    stop = threading.Event()
    timer = threading.Timer(1.35, stop.set)
    timer.start()
    try:
        rc = app.run_live_loop(
            start_dashboard=False,
            heartbeat_interval_s=0.2,
            stop_event=stop,
            ipc_adapter=ipc,
            live_transport_factory=_transport_factory,
        )
        assert rc == 0
        assert ipc.connect_attempts >= 2
        assert "dino" in app._degraded_ml
        assert "steve1" in app._degraded_ml
        assert app.live_ticks_executed >= 2
        assert len(ipc.sent_hid) >= 2
    finally:
        timer.cancel()
        app.close()


def test_run_live_loop_beta_and_full_modes_clean_shutdown(tmp_path: Path) -> None:
    for mode in ("beta", "full"):
        clock = ManualClock(start_ns=50_000_000_000)
        frames = [
            _make_decoded_frame(1, 50_000_000_000, health=20.0, hurt_time=0),
            _make_decoded_frame(2, 50_050_000_000, health=20.0, hurt_time=0),
            _make_decoded_frame(3, 50_100_000_000, health=16.0, hurt_time=10),  # Damage barge-in!
        ]
        ipc = _FakeLiveIpcAdapter(frames=frames, rx_pcm_events=[(50_010_000_000, _make_svc_rx_payload())])
        transport = _FakeSessionTransport()

        @asynccontextmanager
        async def _transport_factory(_exec: Any) -> AsyncIterator[_FakeSessionTransport]:
            yield transport

        app = build_app(
            mode=mode,  # type: ignore[arg-type]
            clock=clock,
            db_path=tmp_path / f"{mode}_nvme" / "memory.db",
            drive_dir=tmp_path / f"{mode}_drive",
            force_cpu_gpu_scheduler=True,
            steve_backend=(lambda rgb128, prompt: {"camera": (0.0, 1.0), "forward": 1}) if mode == "full" else None,
            progress_backend=(lambda rgb, prompt: 0.3) if mode == "full" else None,
            dino_backend=(lambda rgb224: np.ones((16, 16, 384), dtype=np.float16)) if mode == "full" else None,
        )

        stop = threading.Event()
        timer = threading.Timer(0.35, stop.set)
        timer.start()
        try:
            rc = app.run_live_loop(
                start_dashboard=False,
                heartbeat_interval_s=0.1,
                stop_event=stop,
                ipc_adapter=ipc,
                live_transport_factory=_transport_factory,
            )
            assert rc == 0
            assert ipc.shm_opened is True
            assert ipc.socket_connected is True
            assert ipc.closed is True
            assert app.live_ticks_executed >= 3
            assert len(ipc.sent_hid) >= 3
            assert len(ipc.sent_flushes) >= 1  # hurt_time damage fired <100ms audio flush!
            assert len(transport.rx_images) >= 1
            assert len(transport.tx_tool_resps) >= 1
            assert len(ipc.sent_tx_pcm) >= 1
        finally:
            timer.cancel()
            app.close()


def test_minestudio_policies_pass_mandatory_state_in_and_decode_factored_actions() -> None:
    combos = _get_buttons_combinations()
    assert len(combos) == 8641

    btn_cam_on = combos.index(
        ("hotbar.3", "forward", "none", "none", "use", "none", "none", "none", "camera")
    )
    btn_cam_off = combos.index(
        ("none", "back", "none", "sneak", "none", "none", "attack", "jump", "none")
    )
    btn_inventory = combos.index("inventory")

    class _StrictSteveOneModel:
        def __init__(self) -> None:
            self.calls: list[tuple[dict[str, Any], Any, str]] = []
            self._step = 0

        def get_action(
            self, input: dict[str, Any], state_in: Any, input_shape: str = "*"
        ) -> tuple[dict[str, Any], str]:
            self.calls.append((input, state_in, input_shape))
            self._step += 1
            if self._step == 1:
                # Factored MineStudio output with non-zero camera meta-action (bin_y=6, bin_x=8 -> +dy, +dx).
                return {"camera": np.array([6 * 11 + 8]), "buttons": np.array([btn_cam_on])}, "s1"
            if self._step == 2:
                # Factored output with camera meta-action 'none' -> dx/dy must be zeroed.
                return {"camera": np.array([10 * 11 + 10]), "buttons": np.array([btn_cam_off])}, "s2"
            return {"camera": np.array([1.2, -2.5]), "forward": np.array([1]), "attack": np.array([1])}, "s3"

    strict_steve = _StrictSteveOneModel()
    steve = Steve1Policy(scheduler=T4GpuScheduler(force_cpu=True), model=strict_steve)
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)

    a1 = steve.predict_action(rgb, "chop oak wood", timestamp_ns=1_000)
    a2 = steve.predict_action(rgb, "chop oak wood", timestamp_ns=2_000)
    steve.reset_memory()
    a3 = steve.predict_action(rgb, "chop oak wood", timestamp_ns=3_000)

    assert len(strict_steve.calls) == 3
    assert strict_steve.calls[0][0]["condition"] == {"text": "chop oak wood", "cond_scale": 4.0}
    assert strict_steve.calls[0][0]["image"].shape == (128, 128, 3)
    assert [c[1] for c in strict_steve.calls] == [None, "s1", None]
    assert [c[2] for c in strict_steve.calls] == ["*", "*", "*"]

    assert a1.forward is True and a1.use is True and a1.hotbar_slot == 2
    assert a1.dx > 0.0 and a1.dy > 0.0
    assert a2.back is True and a2.sneak is True and a2.attack is True and a2.jump is True
    assert a2.dx == 0.0 and a2.dy == 0.0
    assert a3.forward is True and a3.attack is True and a3.dy == 1.2 and a3.dx == -2.5

    class _StrictRocketModel:
        def __init__(self) -> None:
            self.calls: list[tuple[dict[str, Any], Any, str]] = []
            self._step = 0

        def get_action(
            self, input: dict[str, Any], state_in: Any, input_shape: str = "*"
        ) -> tuple[dict[str, Any], str]:
            self.calls.append((input, state_in, input_shape))
            self._step += 1
            if self._step == 1:
                return {"camera": np.array([6 * 11 + 8]), "buttons": np.array([btn_cam_on])}, "r1"
            if self._step == 2:
                return {"camera": np.array([0]), "buttons": np.array([btn_inventory])}, "r2"
            return {"camera": np.array([0.0, 0.5]), "forward": np.array([1]), "use": np.array([1])}, "r3"

    strict_rocket = _StrictRocketModel()
    rocket = Rocket1Policy(scheduler=T4GpuScheduler(force_cpu=True), model=strict_rocket)
    target = VoxelTarget(
        target_id="oak-trunk",
        label="oak_log",
        center_xyz=(0.5, 65.5, 4.5),
        interaction=InteractionKind.MINE,
    )
    pose = CameraPose(timestamp_ns=1_000, x=0.5, y=65.62, z=0.5, yaw_deg=0.0, pitch_deg=0.0)

    r1, _ = rocket.predict_action(rgb, target, pose, timestamp_ns=1_000)
    r2, _ = rocket.predict_action(rgb, target, pose, timestamp_ns=2_000)
    rocket.reset_memory()
    r3, _ = rocket.predict_action(rgb, target, pose, timestamp_ns=3_000)

    assert len(strict_rocket.calls) == 3
    assert strict_rocket.calls[0][0]["image"].shape == (224, 224, 3)
    assert strict_rocket.calls[0][0]["segment"]["obj_id"] == 4
    assert strict_rocket.calls[0][0]["segment"]["obj_mask"].dtype == np.float32
    assert [c[1] for c in strict_rocket.calls] == [None, "r1", None]
    assert [c[2] for c in strict_rocket.calls] == ["*", "*", "*"]

    assert r1.forward is True and r1.use is True and r1.hotbar_slot == 2
    assert r1.dx > 0.0 and r1.dy > 0.0
    assert r2.inventory is True and r2.dx == 0.0 and r2.dy == 0.0
    assert r3.forward is True and r3.use is True and r3.dx == 0.5


def test_dino_encoder_purges_corrupted_hf_cache_on_safetensor_error_and_retries(
    tmp_path: Path, monkeypatch: Any
) -> None:
    hf_home = tmp_path / "hf_cache"
    corrupt_dir = hf_home / "hub" / "models--timm--vit_small_patch14_dinov2.lvd142m"
    snap_dir = corrupt_dir / "snapshots" / "abc"
    snap_dir.mkdir(parents=True)
    (snap_dir / "model.safetensors").write_bytes(b"corrupted-partial-header")
    lock_dir = hf_home / "hub" / ".locks" / "models--timm--vit_small_patch14_dinov2.lvd142m"
    lock_dir.mkdir(parents=True)
    (lock_dir / "lock").write_text("stale", encoding="utf-8")

    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)

    class SafetensorError(Exception):
        pass

    class _DummyModel:
        def parameters(self) -> list[Any]:
            return []

        def eval(self) -> None:
            return None

    attempts = 0
    seen_corrupt_on_retry: list[bool] = []

    def _flaky_loader(model_name: str, *, pretrained: bool, num_classes: int) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise SafetensorError("Error while deserializing header: header too large")
        seen_corrupt_on_retry.append(corrupt_dir.exists())
        return _DummyModel()

    encoder = DinoV2SpatialEncoder(
        clock=ManualClock(start_ns=1_000),
        model_loader=_flaky_loader,
    )
    encoder.load()

    assert attempts == 2
    assert seen_corrupt_on_retry == [False]
    assert not corrupt_dir.exists()
    assert not lock_dir.exists()

