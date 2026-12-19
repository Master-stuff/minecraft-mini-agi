"""Unified Mini-AGI composition root and CLI entrypoint (--mode mock|beta|full)."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import signal
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import numpy as np

from body_client import DecodedFrame, ShmBodyIpcClient, decode_svc_rx_payload
from contracts import (
    AudioFlushCmd,
    BlackboardSnapshot,
    BodyTelemetry,
    GoalMode,
    GoalStatus,
    HidAction,
    ManualClock,
    MonotonicClock,
    SpeakerBearing,
    SystemMonotonicClock,
    VoiceActivityEvent,
)
from dashboard import LazyDashboardServer
from executive import ExecutiveToolRouter, GeminiLiveConfig, GeminiLiveExecutive, LiveTransport
from memory import AsyncMemoryCurator, AtomicDriveSync, EpisodicMemoryStore, TrialAndErrorAdapter
from mock_env import MockExecutive, MockSvcAudioEngine, SyntheticWorldSim
from motor_policy import Rocket1Policy, Steve1Policy, T4GpuScheduler, project_target_to_mask
from orchestrator.attention_gate import AttentionDecision, AttentionGate
from orchestrator.blackboard import Blackboard
from orchestrator.bypass_lane import PriorityBypassLane
from orchestrator.flight_recorder import FlightRecorder
from orchestrator.motor_arbitrator import MotorArbitrator
from orchestrator.progress_watcher import ProgressWatcher
from orchestrator.runtime import OrchestratorRuntime
from spatial_cortex import (
    DinoV2SpatialEncoder,
    GeometryBridge,
    LocalVoxelMap,
    unproject_depth_to_voxels,
)

RunMode = Literal["mock", "beta", "full"]


@dataclass
class MiniAgiApp:
    """Wired Mini-AGI runtime container supporting mock, beta, and full modes."""

    mode: RunMode
    clock: MonotonicClock
    blackboard: Blackboard
    bypass_lane: PriorityBypassLane
    progress_watcher: ProgressWatcher
    attention_gate: AttentionGate
    motor_arbitrator: MotorArbitrator
    runtime: OrchestratorRuntime
    voxel_map: LocalVoxelMap
    geometry_bridge: GeometryBridge
    dashboard: LazyDashboardServer

    memory_store: Optional[EpisodicMemoryStore] = None
    drive_sync: Optional[AtomicDriveSync] = None
    curator: Optional[AsyncMemoryCurator] = None
    adapter: Optional[TrialAndErrorAdapter] = None
    gpu_scheduler: Optional[T4GpuScheduler] = None
    rocket1: Optional[Rocket1Policy] = None
    steve1: Optional[Steve1Policy] = None
    dino: Optional[DinoV2SpatialEncoder] = None
    executive: Optional[GeminiLiveExecutive] = None
    ipc_client: Optional[ShmBodyIpcClient] = None
    mock_world: Optional[SyntheticWorldSim] = None
    mock_audio: Optional[MockSvcAudioEngine] = None
    mock_executive: Optional[MockExecutive] = None
    flight_recorder: Optional[FlightRecorder] = None
    steve_cond_scale: float = 4.0
    policy_hz: float = 20.0
    progress_score_hz: float = 1.0
    default_goal_duration_s: Optional[float] = 20.0
    live_ticks_executed: int = field(default=0, init=False)
    _degraded_ml: set[str] = field(default_factory=set, init=False)
    _last_policy_ns: int = field(default=-10_000_000_000, init=False)
    _last_policy_goal_id: Optional[str] = field(default=None, init=False)
    _cached_rocket_action: Optional[HidAction] = field(default=None, init=False)
    _cached_steve_action: Optional[HidAction] = field(default=None, init=False)

    def clear_policy_cache(self) -> None:
        self._last_policy_ns = -10_000_000_000
        self._last_policy_goal_id = None
        self._cached_rocket_action = None
        self._cached_steve_action = None

    def _degrade_ml_component(self, name: str, exc: Exception) -> None:
        if name not in self._degraded_ml:
            self._degraded_ml.add(name)
            print(
                f"[MiniAGI] Degrading '{name}' to beta fallback ({type(exc).__name__}: {exc})",
                flush=True,
            )

    def step_once(
        self,
        rgb: np.ndarray,
        depth_map: np.ndarray,
        telemetry: BodyTelemetry,
        *,
        is_raw_gl_depth: bool = False,
        voice_event: Optional[VoiceActivityEvent] = None,
    ) -> tuple[HidAction, AttentionDecision]:
        """Execute one complete 20 Hz perception -> arbitration -> adaptation tick."""
        unproject_depth_to_voxels(
            depth_map,
            telemetry.pose,
            self.voxel_map,
            stride=8,
            is_raw_gl_depth=is_raw_gl_depth,
        )
        facts = self.geometry_bridge.analyze(self.voxel_map, telemetry.pose)

        if (
            self.mode == "full"
            and self.dino is not None
            and self.gpu_scheduler is not None
            and "dino" not in self._degraded_ml
        ):
            if self.gpu_scheduler.within_vram_budget():
                try:
                    self.dino.fuse_into_voxels(
                        rgb,
                        depth_map,
                        telemetry.pose,
                        self.voxel_map,
                        is_raw_gl_depth=is_raw_gl_depth,
                        try_schedule_fn=self.gpu_scheduler.try_run_spatial,
                    )
                except Exception as exc:
                    self._degrade_ml_component("dino", exc)
            elif "vram_warn" not in self._degraded_ml:
                self._degraded_ml.add("vram_warn")
                print("[MiniAGI] VRAM ceiling approached; pausing DINOv2 fusion.", flush=True)

        snap = self.blackboard.snapshot()
        rocket_action: Optional[HidAction] = None
        steve_action: Optional[HidAction] = None
        progress_score = 0.0

        goal = snap.active_goal
        min_policy_interval_ns = (
            0 if self.policy_hz >= 20.0 else int(1_000_000_000 / max(1.0, self.policy_hz))
        )
        now_ns = telemetry.timestamp_ns
        if (
            self.mode == "full"
            and goal is not None
            and goal.status == GoalStatus.IN_PROGRESS
        ):
            same_goal = goal.goal_id == self._last_policy_goal_id
            reuse_cached = (
                same_goal
                and min_policy_interval_ns > 0
                and (now_ns - self._last_policy_ns) < min_policy_interval_ns
            )
            if (
                goal.mode == GoalMode.SPATIAL_ROCKET
                and goal.spatial_target is not None
                and self.rocket1 is not None
                and "rocket1" not in self._degraded_ml
            ):
                if reuse_cached and self._cached_rocket_action is not None:
                    rocket_action = self._cached_rocket_action.model_copy(
                        update={"timestamp_ns": now_ns}
                    )
                else:
                    try:
                        rocket_action, _ = self.rocket1.predict_action(
                            rgb, goal.spatial_target, telemetry.pose, now_ns
                        )
                        self._cached_rocket_action = rocket_action
                        self._cached_steve_action = None
                        self._last_policy_goal_id = goal.goal_id
                        self._last_policy_ns = now_ns
                    except Exception as exc:
                        self._degrade_ml_component("rocket1", exc)
            elif (
                goal.mode == GoalMode.SEMANTIC_STEVE
                and self.steve1 is not None
                and "steve1" not in self._degraded_ml
            ):
                if reuse_cached and self._cached_steve_action is not None:
                    steve_action = self._cached_steve_action.model_copy(
                        update={"timestamp_ns": now_ns}
                    )
                else:
                    try:
                        steve_action = self.steve1.predict_action(
                            rgb, goal.text_prompt, now_ns
                        )
                        self._cached_steve_action = steve_action
                        self._cached_rocket_action = None
                        self._last_policy_goal_id = goal.goal_id
                        self._last_policy_ns = now_ns
                    except Exception as exc:
                        self._degrade_ml_component("steve1", exc)
                # Visual progress scoring runs asynchronously at <= 1 Hz so 20 Hz ticks never block.
                if "steve1" not in self._degraded_ml:
                    try:
                        min_score_interval_s = max(1.0, 1.0 / max(0.1, self.progress_score_hz))
                        progress_score = float(
                            self.steve1.request_visual_progress_async(
                                rgb,
                                goal.text_prompt,
                                now_ns=now_ns,
                                min_interval_s=min_score_interval_s,
                            )
                        )
                        if self.adapter is not None and progress_score > 0.0:
                            self.adapter.record_progress(goal.goal_id, progress_score)
                    except Exception:
                        progress_score = 0.0
        else:
            self.clear_policy_cache()

        action, decision = self.runtime.step_tick(
            telemetry,
            spatial_facts=facts,
            voice_event=voice_event,
            progress_score=progress_score,
            rocket_action=rocket_action,
            steve_action=steve_action,
        )

        if self.gpu_scheduler is not None:
            alloc_mb, resv_mb = self.gpu_scheduler.vram_stats_mb()
            self.blackboard.update_metrics(
                vram_allocated_mb=alloc_mb, vram_reserved_mb=resv_mb
            )

        post_goal = self.blackboard.snapshot().active_goal
        if post_goal is None or post_goal.status != GoalStatus.IN_PROGRESS:
            self.clear_policy_cache()

        if self.flight_recorder is not None:
            self.flight_recorder.record_tick(
                telemetry.timestamp_ns,
                action,
                post_goal,
                rgb=rgb,
                progress_score=progress_score,
            )

        if self.adapter is not None:
            if post_goal is not None and post_goal.status == GoalStatus.FAILED_STUCK:
                self.adapter.handle_goal_outcome(
                    post_goal,
                    world_xyz=(telemetry.pose.x, telemetry.pose.y, telemetry.pose.z),
                    spatial_facts=facts,
                )

        return action, decision

    def run_mock_loop(self, ticks: int = 20) -> int:
        """Run deterministic zero-GPU mock ticks (returns number of executed ticks)."""
        if self.mock_world is None:
            raise RuntimeError("run_mock_loop requires mode='mock'")
        self.mock_world.populate_shelter_voxels(self.voxel_map, include_roof_gap=True)
        last_action = HidAction(timestamp_ns=self.clock.now_ns())
        for _ in range(ticks):
            if isinstance(self.clock, ManualClock):
                self.clock.advance_ms(50)
            telemetry = self.mock_world.apply_action(last_action)
            rgb, depth = self.mock_world.render_synthetic_frame()
            last_action, _ = self.step_once(rgb, depth, telemetry)
        return ticks

    def run_live_loop(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8765,
        connect_timeout_s: float = 120.0,
        heartbeat_interval_s: float = 10.0,
        pov_idle_interval_s: float = 4.0,
        pov_fps: Optional[float] = None,
        start_dashboard: bool = True,
        stop_event: Optional[threading.Event] = None,
        ipc_adapter: Optional[Any] = None,
        live_transport_factory: Optional[Callable[..., Any]] = None,
    ) -> int:
        """Run the live 20 Hz Fabric IPC + lazy dashboard + async Gemini Live loop."""
        ipc = ipc_adapter if ipc_adapter is not None else self.ipc_client
        if ipc is None or self.executive is None:
            raise RuntimeError("run_live_loop requires mode='beta' or mode='full'")

        stop = stop_event or threading.Event()
        frame_lock = threading.Lock()
        latest_frame: Optional[DecodedFrame] = None
        pending_vad_lock = threading.Lock()
        pending_vad: Optional[VoiceActivityEvent] = None
        speech_pov_trigger = False
        speech_was_active = False
        consecutive_speech_chunks = 0
        live_status = "disabled (no GEMINI_API_KEY)"
        ipc_status = "waiting"

        # Cap idle POV rate to 3-5s interval (default 4.0s) to prevent flooding live session.
        if pov_fps is not None and pov_fps > 0:
            effective_idle_pov_s = max(3.0, 1.0 / pov_fps)
        else:
            effective_idle_pov_s = max(3.0, pov_idle_interval_s)

        # Wait for /dev/shm and Unix domain socket when running against real Fabric IPC.
        if ipc_adapter is None:
            shm_file = Path(ipc.shm_path)
            sock_file = Path(ipc.sock_path)
            deadline = time.monotonic() + connect_timeout_s
            last_wait_log = 0.0
            while not stop.is_set() and not (shm_file.exists() and sock_file.exists()):
                now_m = time.monotonic()
                if now_m - last_wait_log >= 2.0:
                    print(
                        f"[MiniAGI] Waiting for Fabric IPC ({ipc.shm_path}, {ipc.sock_path})...",
                        flush=True,
                    )
                    last_wait_log = now_m
                if now_m >= deadline:
                    raise TimeoutError(
                        f"Timed out after {connect_timeout_s:.1f}s waiting for Fabric IPC "
                        f"({ipc.shm_path}, {ipc.sock_path})"
                    )
                stop.wait(0.25)

        if stop.is_set():
            return 0

        ipc.open_shm()
        ipc_status = "shm_open"

        # Pre-load & warm up GPU models once before the 20 Hz tick loop so the first command has zero stall.
        if self.mode == "full":
            for ml_name, ml_obj in (
                ("dino", self.dino),
                ("rocket1", self.rocket1),
                ("steve1", self.steve1),
            ):
                if ml_obj is None or ml_name in self._degraded_ml:
                    continue
                if getattr(ml_obj, "_backend", None) is not None:
                    continue
                try:
                    ml_obj.load()
                except Exception as exc:
                    self._degrade_ml_component(ml_name, exc)

        # Start lazy telemetry dashboard in a daemon thread (non-fatal if port is busy).
        uv_server: Any = None
        if start_dashboard:
            try:
                import uvicorn

                uv_cfg = uvicorn.Config(
                    self.dashboard.app, host=host, port=port, log_level="warning"
                )
                uv_server = uvicorn.Server(uv_cfg)

                def _run_dash() -> None:
                    try:
                        uv_server.run()
                    except Exception as exc:
                        print(f"[MiniAGI] Dashboard stopped ({exc})", flush=True)

                threading.Thread(target=_run_dash, name="mc-agi-dashboard", daemon=True).start()
            except Exception as exc:
                print(f"[MiniAGI] Dashboard startup skipped ({exc})", flush=True)

        # Bounded drop-oldest async queues bridged between 20 Hz motor thread and asyncio thread.
        bg_loop_ready = threading.Event()
        bg_loop_holder: list[asyncio.AbstractEventLoop] = []
        hid_queue: Optional[asyncio.Queue[HidAction]] = None
        tx_pcm_queue: Optional[asyncio.Queue[bytes]] = None
        flush_queue: Optional[asyncio.Queue[AudioFlushCmd]] = None
        exec_audio_in_q: Optional[asyncio.Queue[tuple[bytes, bool]]] = None
        exec_image_in_q: Optional[asyncio.Queue[np.ndarray]] = None
        exec_ctx_in_q: Optional[asyncio.Queue[BlackboardSnapshot]] = None

        def _put_drop_oldest(q: Optional[asyncio.Queue[Any]], item: Any) -> None:
            if q is None or not bg_loop_holder:
                return
            loop = bg_loop_holder[0]
            if loop.is_closed():
                return

            def _enqueue() -> None:
                if q.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        q.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    q.put_nowait(item)

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_enqueue)

        def _put_if_not_busy(q: Optional[asyncio.Queue[Any]], item: Any) -> None:
            if q is None or not bg_loop_holder:
                return
            loop = bg_loop_holder[0]
            if loop.is_closed():
                return

            def _enqueue() -> None:
                if not q.full():
                    with contextlib.suppress(asyncio.QueueFull):
                        q.put_nowait(item)

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_enqueue)

        def _clear_and_flush(cmd: AudioFlushCmd) -> None:
            if not bg_loop_holder:
                return
            loop = bg_loop_holder[0]
            if loop.is_closed():
                return

            def _do_flush() -> None:
                if tx_pcm_queue is not None:
                    with contextlib.suppress(asyncio.QueueEmpty):
                        while True:
                            tx_pcm_queue.get_nowait()
                if flush_queue is not None:
                    with contextlib.suppress(asyncio.QueueFull):
                        flush_queue.put_nowait(cmd)

            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(_do_flush)

        def _on_outgoing_pcm(pcm48: bytes) -> None:
            self.blackboard.set_bot_speaking(True, timestamp_ns=self.clock.now_ns())
            _put_drop_oldest(tx_pcm_queue, pcm48)

        # Bind live callbacks onto executive.
        self.executive._on_outgoing_48k_pcm = _on_outgoing_pcm
        self.executive._on_audio_flush = _clear_and_flush

        def _on_frame_ready(_ts_ns: int, decoded: DecodedFrame) -> None:
            nonlocal latest_frame
            with frame_lock:
                latest_frame = decoded

        def _on_svc_rx_pcm(ts_ns: int, payload: bytes) -> None:
            nonlocal pending_vad, consecutive_speech_chunks, speech_was_active, speech_pov_trigger
            try:
                speaker_uuid, azimuth_deg, pcm48_le, rms = decode_svc_rx_payload(payload)
            except Exception:
                return
            active = rms >= 0.015
            if active:
                consecutive_speech_chunks += 1
                if consecutive_speech_chunks == 3:
                    speech_pov_trigger = True
                    speech_was_active = True
                    self.executive.speech_guard.mark_user_turn_or_interrupt()
            else:
                if speech_was_active:
                    speech_pov_trigger = True
                    speech_was_active = False
                consecutive_speech_chunks = 0

            bearing = SpeakerBearing(
                speaker_uuid=speaker_uuid,
                azimuth_deg=azimuth_deg,
                timestamp_ns=ts_ns,
            )
            vad = VoiceActivityEvent(
                timestamp_ns=ts_ns,
                speaker_uuid=speaker_uuid,
                active=active,
                rms_level=rms,
                bearing=bearing,
            )
            with pending_vad_lock:
                pending_vad = vad
            _put_drop_oldest(exec_audio_in_q, (pcm48_le, active))

        async def _ipc_io_coro() -> None:
            nonlocal ipc_status
            while not stop.is_set():
                try:
                    await ipc.connect_socket()
                    ipc_status = "connected"

                    async def _writer_loop() -> None:
                        while not stop.is_set():
                            sent = False
                            if flush_queue is not None:
                                with contextlib.suppress(asyncio.QueueEmpty):
                                    while True:
                                        cmd = flush_queue.get_nowait()
                                        await ipc.send_audio_flush(cmd)
                                        sent = True
                            if tx_pcm_queue is not None:
                                with contextlib.suppress(asyncio.QueueEmpty):
                                    while True:
                                        pcm48 = tx_pcm_queue.get_nowait()
                                        await ipc.send_outgoing_pcm_48k(self.clock.now_ns(), pcm48)
                                        sent = True
                            if hid_queue is not None:
                                with contextlib.suppress(asyncio.QueueEmpty):
                                    while True:
                                        act = hid_queue.get_nowait()
                                        await ipc.send_hid_action(act)
                                        sent = True
                            if not sent:
                                await asyncio.sleep(0.005)

                    read_task = asyncio.create_task(
                        ipc.read_loop(
                            on_frame_ready=_on_frame_ready,
                            on_svc_rx_pcm=_on_svc_rx_pcm,
                        )
                    )
                    write_task = asyncio.create_task(_writer_loop())
                    done, pending = await asyncio.wait(
                        [read_task, write_task], return_when=asyncio.FIRST_COMPLETED
                    )
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    for t in done:
                        exc = t.exception()
                        if exc is not None and not stop.is_set():
                            raise exc
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    ipc_status = f"reconnecting ({type(exc).__name__})"
                    await asyncio.sleep(1.0)

        async def _bg_async_main() -> None:
            nonlocal hid_queue, tx_pcm_queue, flush_queue
            nonlocal exec_audio_in_q, exec_image_in_q, exec_ctx_in_q, live_status

            loop = asyncio.get_running_loop()
            bg_loop_holder.append(loop)
            hid_queue = asyncio.Queue(maxsize=2)
            tx_pcm_queue = asyncio.Queue(maxsize=32)
            flush_queue = asyncio.Queue(maxsize=16)
            exec_audio_in_q = asyncio.Queue(maxsize=10)
            exec_image_in_q = asyncio.Queue(maxsize=1)
            exec_ctx_in_q = asyncio.Queue(maxsize=2)
            bg_loop_ready.set()

            async_stop = asyncio.Event()
            tasks: list[asyncio.Task[Any]] = [asyncio.create_task(_ipc_io_coro())]

            api_key = os.getenv("GEMINI_API_KEY", "").strip()
            if api_key or live_transport_factory is not None:
                def _on_live_status(msg: str) -> None:
                    nonlocal live_status
                    live_status = msg

                live_status = "connecting"
                tasks.append(
                    asyncio.create_task(
                        self.executive.run_session_loop(
                            stop,
                            api_key=api_key or "mock-key",
                            audio_in_queue=exec_audio_in_q,
                            image_in_queue=exec_image_in_q,
                            context_in_queue=exec_ctx_in_q,
                            status_cb=_on_live_status,
                            transport_factory=live_transport_factory,
                        )
                    )
                )
            else:
                print(
                    "[MiniAGI] GEMINI_API_KEY not set — running body without cloud voice.",
                    flush=True,
                )

            if self.mode == "full":
                if self.drive_sync is not None:
                    tasks.append(asyncio.create_task(self.drive_sync.run_periodic_sync(async_stop)))
                if self.curator is not None:
                    tasks.append(asyncio.create_task(self.curator.run_periodic(async_stop)))

            while not stop.is_set():
                await asyncio.sleep(0.05)

            async_stop.set()
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await ipc.close()

        bg_thread = threading.Thread(
            target=lambda: asyncio.run(_bg_async_main()),
            name="mc-agi-async-io",
            daemon=True,
        )
        bg_thread.start()
        bg_loop_ready.wait(timeout=5.0)

        # Install clean SIGINT/SIGTERM handling when running on the main thread.
        prev_handlers: dict[int, Any] = {}
        if threading.current_thread() is threading.main_thread():
            for sig_name in ("SIGINT", "SIGTERM"):
                sig = getattr(signal, sig_name, None)
                if sig is not None:
                    with contextlib.suppress(ValueError, OSError):
                        prev_handlers[sig] = signal.getsignal(sig)
                        signal.signal(sig, lambda *_args: stop.set())

        last_seq = -1
        last_pov_m = 0.0
        last_heartbeat_m = time.monotonic()
        hb_ticks_start = 0
        next_tick_m = time.monotonic()

        try:
            while not stop.is_set():
                frame: Optional[DecodedFrame]
                with frame_lock:
                    frame = latest_frame
                if frame is None and hasattr(ipc, "read_latest_slot"):
                    with contextlib.suppress(Exception):
                        frame = ipc.read_latest_slot()

                if frame is not None and frame.header.seq != last_seq:
                    last_seq = frame.header.seq
                    vad_to_apply: Optional[VoiceActivityEvent] = None
                    with pending_vad_lock:
                        vad_to_apply = pending_vad
                        pending_vad = None

                    if self.blackboard.bot_speaking and not self.executive.is_speaking and (
                        tx_pcm_queue is None or tx_pcm_queue.empty()
                    ):
                        self.blackboard.set_bot_speaking(False, timestamp_ns=self.clock.now_ns())

                    action, decision = self.step_once(
                        frame.rgb,
                        frame.raw_gl_depth,
                        frame.telemetry,
                        is_raw_gl_depth=True,
                        voice_event=vad_to_apply,
                    )
                    self.live_ticks_executed += 1
                    _put_drop_oldest(hid_queue, action)

                    now_m = time.monotonic()
                    wants_speech_pov = speech_pov_trigger
                    speech_pov_trigger = False
                    if decision.attach_pov_frame or wants_speech_pov:
                        _put_drop_oldest(exec_image_in_q, frame.rgb.copy())
                        last_pov_m = now_m
                    elif (now_m - last_pov_m) >= effective_idle_pov_s:
                        _put_if_not_busy(exec_image_in_q, frame.rgb.copy())
                        last_pov_m = now_m

                    if decision.should_wake_executive and not self.executive.is_speaking:
                        _put_drop_oldest(exec_ctx_in_q, self.blackboard.snapshot())

                now_m = time.monotonic()
                if (now_m - last_heartbeat_m) >= heartbeat_interval_s:
                    dt_hb = max(1e-3, now_m - last_heartbeat_m)
                    hz = (self.live_ticks_executed - hb_ticks_start) / dt_hb
                    hb_ticks_start = self.live_ticks_executed
                    last_heartbeat_m = now_m
                    snap = self.blackboard.snapshot()
                    in_q_sz = exec_audio_in_q.qsize() if exec_audio_in_q is not None else 0
                    out_q_sz = tx_pcm_queue.qsize() if tx_pcm_queue is not None else 0
                    img_q_sz = exec_image_in_q.qsize() if exec_image_in_q is not None else 0
                    print(
                        f"[MiniAGI] mode={self.mode} | ipc={ipc_status} | "
                        f"ticks={self.live_ticks_executed} ({hz:.1f} Hz, tick={snap.metrics.motor_tick_ms:.2f}ms) | "
                        f"tier={snap.metrics.active_tier.value} | live={live_status} | "
                        f"in_q={in_q_sz} out_q={out_q_sz} img_q={img_q_sz} | "
                        f"vram={snap.metrics.vram_allocated_mb:.0f}/{snap.metrics.vram_reserved_mb:.0f} MB",
                        flush=True,
                    )

                next_tick_m += 0.05
                sleep_s = next_tick_m - time.monotonic()
                if sleep_s > 0:
                    stop.wait(sleep_s)
                else:
                    next_tick_m = time.monotonic()
        except KeyboardInterrupt:
            stop.set()
        finally:
            stop.set()
            if uv_server is not None:
                uv_server.should_exit = True
            bg_thread.join(timeout=3.0)
            for sig, prev in prev_handlers.items():
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(sig, prev)

        return 0

    def close(self) -> None:
        if self.drive_sync is not None and self.memory_store is not None:
            try:
                self.drive_sync.sync_now(self.memory_store)
            except Exception:
                pass
        if self.flight_recorder is not None:
            self.flight_recorder.close()
        if self.steve1 is not None:
            self.steve1.close()
        if self.memory_store is not None:
            self.memory_store.close()


def build_app(
    mode: RunMode = "mock",
    *,
    clock: Optional[MonotonicClock] = None,
    db_path: Optional[Path] = None,
    drive_dir: Optional[Path] = None,
    shm_path: str = "/dev/shm/mc_agi_frames",
    sock_path: str = "/tmp/mc_agi_ctrl.sock",
    force_cpu_gpu_scheduler: bool = False,
    rocket_backend: Optional[Callable[..., dict[str, Any]]] = None,
    steve_backend: Optional[Callable[..., dict[str, Any]]] = None,
    progress_backend: Optional[Callable[..., float]] = None,
    dino_backend: Optional[Callable[..., np.ndarray]] = None,
    steve_cond_scale: float = 4.0,
    policy_hz: float = 20.0,
    progress_score_hz: float = 1.0,
    default_goal_duration_s: Optional[float] = 20.0,
    flight_recorder: Optional[FlightRecorder] = None,
    flight_log_path: Optional[Path] = None,
    flight_frames_dir: Optional[Path] = None,
) -> MiniAgiApp:
    """Construct and wire all Mini-AGI subsystems for ``mock``, ``beta``, or ``full`` mode."""
    clamped_policy_hz = max(1.0, min(20.0, float(policy_hz)))
    effective_default_dur = (
        float(default_goal_duration_s)
        if default_goal_duration_s is not None and default_goal_duration_s > 0.0
        else None
    )
    recorder = flight_recorder
    if recorder is None and (flight_log_path is not None or flight_frames_dir is not None):
        recorder = FlightRecorder(log_path=flight_log_path, frame_dir=flight_frames_dir)
    clk: MonotonicClock = clock or (
        ManualClock(start_ns=10_000_000_000) if mode == "mock" else SystemMonotonicClock()
    )
    bb = Blackboard(clk)
    voxel_map = LocalVoxelMap()
    geo_bridge = GeometryBridge(clk)
    watcher = ProgressWatcher(bb, clk, min_commit_s=6.0, stuck_timeout_s=4.0)
    gate = AttentionGate(clk)
    arbitrator = MotorArbitrator(clk, mask_projector_fn=project_target_to_mask)

    local_db = db_path or (Path(tempfile.gettempdir()) / "mc_agi" / f"memory_{mode}.db")
    drive_sync: Optional[AtomicDriveSync] = None
    if drive_dir is not None:
        drive_sync = AtomicDriveSync(local_db, drive_dir)
        drive_sync.restore_on_startup()

    store = EpisodicMemoryStore(local_db)
    if drive_sync is not None:
        drive_sync.attach_store(store)
        drive_sync.register_shutdown_hooks()
    curator = AsyncMemoryCurator(store, clk)
    adapter = TrialAndErrorAdapter(store, clk)

    mock_world: Optional[SyntheticWorldSim] = None
    mock_audio: Optional[MockSvcAudioEngine] = None
    mock_exec: Optional[MockExecutive] = None
    executive: Optional[GeminiLiveExecutive] = None
    ipc_client: Optional[ShmBodyIpcClient] = None
    gpu_scheduler: Optional[T4GpuScheduler] = None
    rocket1: Optional[Rocket1Policy] = None
    steve1: Optional[Steve1Policy] = None
    dino: Optional[DinoV2SpatialEncoder] = None

    app_ref: list[MiniAgiApp] = []

    if mode == "full":
        gpu_scheduler = T4GpuScheduler(force_cpu=force_cpu_gpu_scheduler)
        rocket1 = Rocket1Policy(scheduler=gpu_scheduler, backend=rocket_backend)
        steve1 = Steve1Policy(
            scheduler=gpu_scheduler,
            backend=steve_backend,
            progress_backend=progress_backend,
            cond_scale=steve_cond_scale,
        )
        dino = DinoV2SpatialEncoder(clk, backend=dino_backend)

    def _handle_stop_action(reason: str) -> tuple[bool, str]:
        stopped, detail = watcher.cancel_active_goal(reason)
        if rocket1 is not None:
            rocket1.reset_memory()
        if steve1 is not None:
            steve1.reset_memory()
        if app_ref:
            app_ref[0].clear_policy_cache()
        if recorder is not None:
            recorder.record_goal_change(clk.now_ns(), bb.snapshot().active_goal)
        return stopped, detail

    def _handle_set_goal(goal: Any) -> tuple[bool, str]:
        accepted, reason = watcher.request_goal_change(goal, is_emergency=False)
        if accepted and goal.mode == GoalMode.SEMANTIC_STEVE and steve1 is not None:
            steve1.prewarm_prompt(goal.text_prompt)
        return accepted, reason

    if mode == "mock":
        mock_world = SyntheticWorldSim(clk)
        mock_audio = MockSvcAudioEngine(clk)
        mock_exec = MockExecutive(clk, bb, watcher, mock_audio)
        bypass = PriorityBypassLane(
            bb,
            clk,
            on_audio_flush=mock_audio.flush,
            on_executive_interrupt=mock_exec.on_interrupt,
        )
    else:
        tool_router = ExecutiveToolRouter(
            clk,
            on_set_goal=_handle_set_goal,
            on_stop_action=_handle_stop_action,
            on_set_plan=watcher.set_plan,
            on_search_memory=lambda q, lim: [
                ep.model_dump(mode="json") for ep in store.search_episodes_text(q, limit=lim)
            ],
            on_save_memory=store.save_episode,
            on_query_3d_map=lambda: bb.snapshot().spatial_facts,
            on_tool_event=recorder.record_tool_call if recorder is not None else None,
            default_goal_duration_s=effective_default_dur,
        )
        executive = GeminiLiveExecutive(
            clk,
            config=GeminiLiveConfig(),
            tool_router=tool_router,
        )
        ipc_client = ShmBodyIpcClient(shm_path=shm_path, sock_path=sock_path)
        bypass = PriorityBypassLane(
            bb,
            clk,
            on_audio_flush=executive.flush_on_crisis,
            vad_min_consecutive_chunks=3,
        )

    runtime = OrchestratorRuntime(
        clock=clk,
        blackboard=bb,
        bypass_lane=bypass,
        progress_watcher=watcher,
        attention_gate=gate,
        motor_arbitrator=arbitrator,
    )
    dashboard = LazyDashboardServer(
        bb,
        clock=clk,
        voxel_slice_provider=lambda: voxel_map.get_slice_2d(64),
        max_hz=2.0,
    )

    app = MiniAgiApp(
        mode=mode,
        clock=clk,
        blackboard=bb,
        bypass_lane=bypass,
        progress_watcher=watcher,
        attention_gate=gate,
        motor_arbitrator=arbitrator,
        runtime=runtime,
        voxel_map=voxel_map,
        geometry_bridge=geo_bridge,
        dashboard=dashboard,
        memory_store=store,
        drive_sync=drive_sync,
        curator=curator,
        adapter=adapter,
        gpu_scheduler=gpu_scheduler,
        rocket1=rocket1,
        steve1=steve1,
        dino=dino,
        executive=executive,
        ipc_client=ipc_client,
        mock_world=mock_world,
        mock_audio=mock_audio,
        mock_executive=mock_exec,
        flight_recorder=recorder,
        steve_cond_scale=float(steve_cond_scale),
        policy_hz=clamped_policy_hz,
        progress_score_hz=min(1.0, max(0.1, float(progress_score_hz))),
        default_goal_duration_s=effective_default_dur,
    )
    app_ref.append(app)
    return app


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minecraft Mini-AGI Unified Runtime")
    parser.add_argument("--mode", choices=["mock", "beta", "full"], default="mock")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--ticks", type=int, default=20, help="Number of ticks to run in mock mode")
    parser.add_argument("--connect-timeout", type=float, default=120.0)
    parser.add_argument("--pov-fps", type=float, default=None)
    parser.add_argument("--pov-idle-interval", type=float, default=4.0)
    parser.add_argument("--no-dashboard", action="store_true")
    parser.add_argument("--db-path", type=Path, default=None)
    parser.add_argument("--drive-dir", type=Path, default=None)
    parser.add_argument("--shm-path", default=os.getenv("MC_AGI_SHM_PATH", "/dev/shm/mc_agi_frames"))
    parser.add_argument("--sock-path", default=os.getenv("MC_AGI_SOCK_PATH", "/tmp/mc_agi_ctrl.sock"))
    parser.add_argument(
        "--steve-cond-scale",
        type=float,
        default=float(os.getenv("MC_AGI_STEVE_COND_SCALE", "4.0")),
        help="STEVE-1 MineCLIP CFG conditioning scale (tune jump/sprint bias cleanly).",
    )
    parser.add_argument(
        "--policy-hz",
        type=float,
        default=float(os.getenv("MC_AGI_POLICY_HZ", "20.0")),
        help="Target STEVE-1/ROCKET-1 inference rate (1.0..20.0 Hz); arbitration always runs at 20 Hz.",
    )
    parser.add_argument(
        "--default-goal-duration",
        type=float,
        default=float(os.getenv("MC_AGI_DEFAULT_GOAL_DURATION_S", "20.0")),
        help="Default auto-stop duration in seconds for unbounded motor goals (<=0 disables).",
    )
    parser.add_argument("--flight-log", type=Path, default=None, help="Optional JSONL path for FlightRecorder.")
    parser.add_argument(
        "--flight-frames-dir",
        type=Path,
        default=None,
        help="Optional directory for sampled FlightRecorder PNG frames.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    app = build_app(
        mode=args.mode,
        db_path=args.db_path,
        drive_dir=args.drive_dir,
        shm_path=args.shm_path,
        sock_path=args.sock_path,
        steve_cond_scale=args.steve_cond_scale,
        policy_hz=args.policy_hz,
        default_goal_duration_s=args.default_goal_duration if args.default_goal_duration > 0 else None,
        flight_log_path=args.flight_log,
        flight_frames_dir=args.flight_frames_dir,
    )
    try:
        if args.mode == "mock":
            executed = app.run_mock_loop(ticks=args.ticks)
            snap = app.blackboard.snapshot()
            print(
                f"Mini-AGI mock run complete: ticks={executed} "
                f"tier={snap.metrics.active_tier.value} "
                f"geo_ms={snap.metrics.geometry_bridge_ms:.3f}"
            )
            return 0
        print(
            f"[MiniAGI] Starting live loop in '{args.mode}' mode "
            f"(dashboard={args.host}:{args.port}, shm={args.shm_path}, sock={args.sock_path}).",
            flush=True,
        )
        return app.run_live_loop(
            host=args.host,
            port=args.port,
            connect_timeout_s=args.connect_timeout,
            pov_idle_interval_s=args.pov_idle_interval,
            pov_fps=args.pov_fps,
            start_dashboard=not args.no_dashboard,
        )
    finally:
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
