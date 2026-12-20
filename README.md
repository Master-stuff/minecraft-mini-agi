# Minecraft Mini-AGI

Embodied Minecraft **1.21.11** AI player built around **organic, learned motor control** under strict human-like I/O boundaries—no x-ray chunk reads, no hidden entity sweeps, no scripted motor primitives or Baritone-style pathfinding, and no aimbot camera snaps.

## Core Design Principles

- **Single Conscious Executive:** Cloud Gemini Live (`gemini-4-live`, `v1beta`, `thinking_level="MINIMAL"`) is the sole authority for high-level visual meaning, spoken dialogue, planning, and tool selection. Local deterministic and learned subsystems run the 20 Hz perception, reflex, arbitration, and spatial loops without chaining small LLMs inline.
- **Strict Human-Like I/O Boundary:** The Fabric client mod exposes only rendered `640×480` RGB, linearized OpenGL depth, player pose/health/hotbar/`in_gui` telemetry, and isolated per-player Simple Voice Chat (SVC) audio. Actuation is pure virtual HID input (`dx/dy`, keys, clicks, `ESC`, hotbar slot) plus outgoing SVC PCM.
- **Contract-First Isolation:** [`contracts/`](contracts/) is the only shared cross-package dependency. Only [`orchestrator/main.py`](orchestrator/main.py) may wire sibling packages together, enforced by the AST check in [`tests/test_import_hygiene.py`](tests/test_import_hygiene.py).
- **Local Dev → GitHub → Colab T4 Split:** Code edits, unit tests, and commits live locally; Google Colab Free Tier (NVIDIA Tesla T4, `15 GB` VRAM, Turing `sm_75` FP16/INT8 only, `< 11 GB` budget, `2 vCPUs`) pulls from `main` onto `/content/minecraft_agi`. Google Drive (`/content/drive/MyDrive/mc_agi/`) holds persistent runtime state only (`hf_cache`, `mc_agi_mods`, `memory.db`, `logs`).

---

## System Architecture & Communication Topology

```mermaid
flowchart LR
    subgraph MC["Minecraft 1.21.11 JVM (body_client/fabric_mod)"]
        GR["GameRendererMixin\n+ PboFrameCapturer"]
        HID["VirtualHidController\n+ MouseHandlerMixin"]
        SVC["SvcAudioBridge\n(EntitySound / MergeClientSoundEvent)"]
        JVMIPC["ShmSocketBridge"]
        GR -->|"20 Hz PBO readback"| JVMIPC
        JVMIPC -->|"HID JSON"| HID
        SVC <-->|"48 kHz mono PCM\n+ flush"| JVMIPC
    end

    SHM[("/dev/shm/mc_agi_frames\n3-slot ring, ~6.45 MB")]
    SOCK[("/tmp/mc_agi_ctrl.sock\n13B binary framing")]

    JVMIPC -->|"RGB + float32 depth\n+ 64B SlotHeader"| SHM
    JVMIPC <-->|"FRAME_READY, SVC_RX_PCM,\nHID_ACTION, SVC_TX_PCM, FLUSH"| SOCK

    subgraph BRAIN["Python Brain (orchestrator/main.py)"]
        subgraph MAIN["20 Hz Main Thread"]
            IPCCLI["ShmBodyIpcClient"]
            VOX["depth_unprojector\n+ LocalVoxelMap (32^3)"]
            GEO["GeometryBridge\n(<2 ms CPU)"]
            DINO["DinoV2SpatialEncoder\n(<=4 Hz, spatial_stream)"]
            POL["Rocket1Policy / Steve1Policy\n(motor_stream, priority=-1)"]
            RT["OrchestratorRuntime\n(Blackboard, BypassLane,\nProgressWatcher, AttentionGate,\nMotorArbitrator)"]
            REC["FlightRecorder\n+ TrialAndErrorAdapter"]

            IPCCLI --> VOX --> GEO
            IPCCLI --> DINO
            DINO -.->|"EMA FP16 features"| VOX
            GEO --> RT
            RT <-->|"goal / HidAction"| POL
            RT --> REC
        end

        subgraph ASYNC["Background Async Thread (mc-agi-async-io)"]
            Q["Bounded drop-oldest\nasyncio.Queues"]
            EXEC["GeminiLiveExecutive\n(48<->16/24 kHz FIR,\nExecutiveToolRouter)"]
            SYNC["AtomicDriveSync (180 s)\n+ AsyncMemoryCurator (240 s)"]
            DB[("EpisodicMemoryStore\nNVMe SQLite WAL")]
            Q <--> EXEC
            SYNC --> DB
            EXEC -.->|"search/save_memory"| DB
        end

        DASH["LazyDashboardServer\n(/ws/telemetry, <=2 Hz,\n0% overhead when idle)"]
    end

    CLOUD["Gemini Live API\n(gemini-4-live, v1beta)"]
    DRIVE[("Google Drive\nmemory.db / hf_cache / logs")]

    SHM -->|"zero-copy mmap"| IPCCLI
    SOCK <-->|"async AF_UNIX"| Q
    Q <-->|"latest frame, VAD,\nHidAction, TX PCM, flush"| IPCCLI
    EXEC <-->|"bidirectional WebSocket\n(audio, JPEG POV, JSON ctx, tools)"| CLOUD
    SYNC -->|"backup + integrity_check\n+ os.replace"| DRIVE
    RT -->|"snapshot"| DASH
```

### Loop & Rate Budget

| Subsystem | Cadence / Budget | Execution Context | Backpressure & Safety Rule |
| --- | --- | --- | --- |
| Frame & depth capture (`PboFrameCapturer`) | `20 Hz` (`50 ms` cap) | MC render thread | Double-buffered PBOs (1-frame async pipeline); GL state restored after readback |
| Depth unprojection + `GeometryBridge` | `20 Hz`, `< 2 ms` CPU | Main thread | Auto `2×` stride subsample on `640×480` frames (`eff_stride = stride * 2`) |
| `PriorityBypassLane` + `MotorArbitrator` | `20 Hz` (`50 ms` tick) | Main thread | `< 100 ms` crisis barge-in SLA; `< 10 ms` local ring flush; human dynamics clamp |
| Motor inference (`STEVE-1` / `ROCKET-1`) | Up to `20 Hz` (`--policy-hz`) | CUDA `motor_stream` (`priority=-1`) | FP16 autocast; `STEVE-1` permanently drops to FP32 if non-finite logits occur |
| `ProgressWatcher` | `5 Hz` logical contract (invoked per tick in `step_tick`) | Main thread | `6.0 s` default goal hysteresis (`5–8 s` enforced); bypassed only by emergencies/`stop_action` |
| `DinoV2SpatialEncoder` | `<= 4 Hz` | CUDA `spatial_stream` (`priority=0`) | Non-blocking `Event.query()`; frame dropped if stream busy or reserved VRAM `>= 11,264 MB` |
| MineCLIP visual progress scoring | `<= 1 Hz` | Worker thread (`steve1-score`) | Non-blocking async submit; cached score returned on 20 Hz ticks; non-fatal errors |
| Gemini Live POV & context updates | Event-driven + `4.0 s` idle floor (`>= 3.0 s`) | `mc-agi-async-io` thread | `maxsize=1` image queue (drop-oldest); context deferred while bot is speaking; `20 s` slow heartbeat |
| `AtomicDriveSync` / `AsyncMemoryCurator` | `180 s` / `240 s` | `mc-agi-async-io` thread | Off-GPU, zero Blackboard locks; SQLite backup never runs directly on Drive FUSE |
| `LazyDashboardServer` | `0 Hz` idle, `<= 2 Hz` active | Optional `uvicorn` daemon thread | Zero snapshot or JSON work when `client_count == 0` |

---

## Run Modes

| Mode | Body / IPC | Executive | GPU Policies & Spatial ML | Persistence |
| --- | --- | --- | --- | --- |
| `--mode mock` | `SyntheticWorldSim` + `MockSvcAudioEngine` (`ManualClock`) | `MockExecutive` (deterministic) | None | Local temp SQLite |
| `--mode beta` | Real Fabric IPC (`/dev/shm` + `AF_UNIX`) | `GeminiLiveExecutive` (`GEMINI_API_KEY`) | None (deterministic depth/geometry/reflex/social gaze) | Local SQLite + Drive sync configured |
| `--mode full` | Real Fabric IPC (`/dev/shm` + `AF_UNIX`) | `GeminiLiveExecutive` (`GEMINI_API_KEY`) | `T4GpuScheduler` + `DinoV2SpatialEncoder` + `Rocket1Policy` + `Steve1Policy` | Local SQLite + periodic `AtomicDriveSync` + `AsyncMemoryCurator` |

---

## Component Reference

### 1. [`contracts/`](contracts/) — Immutable Schemas, Clocks, Wire Framing & HF Recovery

Pure portable contracts with zero Linux-specific side effects on import (verified on Windows Python 3.13+).

- **Domain Models (Pydantic v2 frozen):** [`body.py`](contracts/body.py) (`CameraPose`, `BodyTelemetry`, `ActionTier`, `HidAction`), [`blackboard.py`](contracts/blackboard.py) (`BlackboardSnapshot`, `LoopLatencyMetrics`), [`goals.py`](contracts/goals.py) (`GoalMode`, `GoalStatus`, `MotorGoal`, `PlanStep`, `ExecutionPlan`), [`interrupts.py`](contracts/interrupts.py) (`InterruptKind`, `InterruptSeverity`, `UrgentInterrupt`), [`spatial.py`](contracts/spatial.py) (`InteractionKind`, `VoxelTarget`, `GapReport`, `SpatialFacts`, `MaskPrompt`), [`voice.py`](contracts/voice.py) (`SpeakerBearing`, `VoicePcmChunk`, `VoiceActivityEvent`, `AudioFlushCmd`), [`memory.py`](contracts/memory.py) (`EpisodeRecord`, `FailureLesson`, `PlayerProfile`).
- **Monotonic Time ([`clock.py`](contracts/clock.py)):** `SystemMonotonicClock` for live runs and `ManualClock` for deterministic zero-GPU tests.
- **Binary IPC Layout ([`ipc.py`](contracts/ipc.py)):**
  - Shared-memory ring: `SHM_SLOT_COUNT = 3`, `640×480` frames. Each slot is `2,150,464 B` (`~6.45 MB` total across 3 slots):
    - `64 B` header (`<QQ8ffHBBB7x`): `seq`, `timestamp_ns`, `x, y, z, yaw_deg, pitch_deg, fov_deg, near_plane, far_plane`, `health`, `hurt_time`, `in_gui`, `hotbar_slot`, `on_ground`, `7` reserved bytes.
    - `921,600 B` top-down `uint8` RGB (`640 × 480 × 3`).
    - `1,228,800 B` top-down little-endian `float32` raw OpenGL depth (`640 × 480 × 4`).
  - Unix socket prefix: `13 B` header (`<BIQ`): `msg_type (u8)`, `payload_len (u32)`, `timestamp_ns (u64)`.
  - `IpcMsgType`: `FRAME_READY (1)`, `SVC_RX_PCM (2)`, `HID_ACTION (3)`, `SVC_TX_PCM (4)`, `CMD_FLUSH_AUDIO (5)`, `HEARTBEAT (6)`.
- **Safetensors Cache Recovery ([`hf_cache.py`](contracts/hf_cache.py)):** Stdlib header/offset validator (`is_valid_safetensors_file`) plus `load_with_safetensor_recovery()`. On `SafetensorError` or header corruption, purges the primary repo, any `extra_repo_ids` (e.g., transitive `timm/vit_base_patch16_224.dino`), and any corrupt `.safetensors` found under HF cache roots, then retries loading once.

### 2. [`body_client/`](body_client/) — MC 1.21.11 Fabric Mod, IPC Protocol & Visual Parity

**Java Fabric Bridge ([`body_client/fabric_mod/`](body_client/fabric_mod/), Java 21, `mc-agi-bridge-0.1.0.jar`):**

- **[`McAgiBridgeMod.java`](body_client/fabric_mod/src/main/java/com/mcagi/bridge/McAgiBridgeMod.java):** Initializes `ShmSocketBridge`, `VirtualHidController` (applied on `ClientTickEvents.END_CLIENT_TICK`), and `PboFrameCapturer`.
- **[`GameRendererMixin.java`](body_client/fabric_mod/src/main/java/com/mcagi/bridge/mixin/GameRendererMixin.java) & [`PboFrameCapturer.java`](body_client/fabric_mod/src/main/java/com/mcagi/bridge/gl/PboFrameCapturer.java):** Hooks `GameRenderer.renderLevel` at `TAIL`, binds the main `RenderTarget` color/depth textures to an internal read FBO, verifies `GL_FRAMEBUFFER_COMPLETE`, runs async double-buffered `GL_PIXEL_PACK_BUFFER` readback (20 Hz cap), flips rows from bottom-up OpenGL order to top-down RGB/depth, restores prior GL state to avoid `id=1286` spam, writes the slot, and emits `FRAME_READY`.
- **[`ShmSocketBridge.java`](body_client/fabric_mod/src/main/java/com/mcagi/bridge/ipc/ShmSocketBridge.java):** Maps `/dev/shm/mc_agi_frames` (`MC_AGI_SHM_PATH`) and hosts the Unix domain socket server on `/tmp/mc_agi_ctrl.sock` (`MC_AGI_SOCK_PATH`):
  - `MC → Python`: `FRAME_READY` (`1 B` slot index) and `SVC_RX_PCM` (`<QQf` = 16 B speaker UUID + 4 B `azimuth_deg`, followed by 48 kHz mono `int16` LE PCM).
  - `Python → MC`: `HID_ACTION` (JSON-serialized `HidAction`), `SVC_TX_PCM` (raw 48 kHz mono `int16` LE PCM), and `CMD_FLUSH_AUDIO` (JSON flush command).
- **[`VirtualHidController.java`](body_client/fabric_mod/src/main/java/com/mcagi/bridge/input/VirtualHidController.java), [`MouseHandlerMixin.java`](body_client/fabric_mod/src/main/java/com/mcagi/bridge/mixin/MouseHandlerMixin.java) & Invokers:** Injects movement `KeyMapping`s, edge-triggered `ESC` via `KeyEvent(GLFW_KEY_ESCAPE)`, left/right mouse buttons via `MouseButtonInfo`, and hotbar slot selection. `MouseHandlerMixin` intercepts `MouseHandler.turnPlayer` (`HEAD`) and applies the exact inverse of Minecraft's sensitivity curve (`1.0 / (0.15 * sensScale)`, where `sens = sensitivity * 0.6 + 0.2`, `sensScale = sens³ * 8.0`) plus `invertYMouse` sign inversion so `1°` requested equals `1°` in-game.
- **[`SvcAudioBridge.java`](body_client/fabric_mod/src/main/java/com/mcagi/bridge/voice/SvcAudioBridge.java):** Simple Voice Chat `VoicechatPlugin`. Captures isolated per-player audio via `ClientReceiveSoundEvent.EntitySound` (never game SFX). Injects outgoing voice via `MergeClientSoundEvent` from a 4-second `short[]` ring buffer (`960` samples = `20 ms` @ `48 kHz`); `flushOutgoing()` resets ring indices under lock in `< 1 ms`.

**Python Client ([`body_client/ipc_client.py`](body_client/ipc_client.py)):**
- `ShmBodyIpcClient` opens `/dev/shm` read-only via `mmap`, scans the latest slot (`read_latest_slot`), and multiplexes async `AF_UNIX` read/write streams.
- `InMemoryShmFrameReader` provides a portable backing buffer reader for Windows/unit tests.
- `decode_svc_rx_payload` parses speaker UUID, azimuth, raw PCM bytes, and RMS energy.
- `degrees_to_mc_mouse_delta` / `mc_mouse_delta_to_degrees` mirror the Java `MouseHandlerMixin` math for regression tests.

**Visual Parity ([`body_client/resource_pack/`](body_client/resource_pack/)):**
- [`options_headless_1_21_11.txt`](body_client/resource_pack/options_headless_1_21_11.txt) locks `640×480`, `fov:0.0` (70° Normal FOV), `mouseSensitivity:0.5`, `invertYMouse:false`, `guiScale:2`, `bobView:false`, `fovEffectScale:0.0`, `screenEffectScale:0.0`, `maxFps:30`, `renderDistance:5`, `graphicsMode:0`, `soundCategory_master:0.0`, and `resourcePacks:["vanilla","programmer_art","file/mc_agi_parity"]`.

### 3. [`orchestrator/`](orchestrator/) — Blackboard, Control Spine & Composition Root

- **[`Blackboard`](orchestrator/blackboard.py):** `RLock`-protected single source of truth across `telemetry`, `spatial_facts`, `active_goal`, `active_plan`, `active_speaker`, `bot_speaking`, `pending_interrupts`, and `metrics`. Enforces monotonic `timestamp_ns` freshness per domain (incrementing `stale_writes_rejected` on older writes) and returns immutable `BlackboardSnapshot`s.
- **[`PriorityBypassLane`](orchestrator/bypass_lane.py):** Runs ahead of async summaries:
  - `ingest_telemetry`: detects health drop or `hurt_time` rising edge → `DAMAGE_TAKEN` (`CRITICAL`, `requires_audio_flush=True`, `bypasses_hysteresis=True`).
  - `inject_ambush`: emits `MOB_AMBUSH` (`CRITICAL`, same bypass flags).
  - `ingest_voice_activity`: updates `active_speaker` bearing; in live mode requires `>= 3` consecutive active chunks (`rms >= 0.015`) before firing `PLAYER_SPEECH_START` (`HIGH`, flushes outgoing speech if `bot_speaking=True`).
- **[`ProgressWatcher`](orchestrator/progress_watcher.py):** Enforces `5–8 s` goal hysteresis (`min_commit_s=6.0`, `stuck_timeout_s=4.0` in `build_app`). Only emergencies or `cancel_active_goal()` (`stop_action`) bypass hysteresis. Verifies completion from ground truth (`APPROACH` within `1.5 m`, `progress_score >= 0.95`, or `duration_s` auto-decay), advances `ExecutionPlan` steps deterministically, and marks `FAILED_STUCK` + pushes `GOAL_STUCK` when `GeometryBridge.stuck_detected` persists past `stuck_timeout_s`.
- **[`AttentionGate`](orchestrator/attention_gate.py):** Deterministic wake and POV-frame router (no LLM). `CRITICAL`, `HIGH`, `FAILED_STUCK`, or explicit inspection wake the Executive immediately. POV frames enforce a `1.0 s` cooldown (bypassed on `CRITICAL`). Idle sessions receive a context-only heartbeat wake every `20.0 s`.
- **[`MotorArbitrator`](orchestrator/motor_arbitrator.py):** Hierarchical 20 Hz subsumption with human-like velocity clamping (`320°/s` yaw, `220°/s` pitch) and exponential velocity smoothing (`0.55`):
  1. **`TIER_0_REFLEX`** (`1.2 s` window on `DAMAGE_TAKEN`/`MOB_AMBUSH`): emits `escape=True` first if `in_gui=True`, otherwise PD-turns toward threat while strafing, backing away if frontal (`|az| < 60°`), jumping, and sprinting.
  2. **`GUI_PASSTHROUGH`** (`in_gui=True`): bypasses 3D clamping and social gaze.
  3. **`TIER_1_SPATIAL_ROCKET`** (`SPATIAL_ROCKET` with `spatial_target`): if target is outside FOV or `|az| > 35°`, executes smooth PD orientation turn; otherwise filters `rocket_action` through human dynamics (falls back to smooth approach if no policy action).
  4. **`TIER_2_SEMANTIC_STEVE`** (`SEMANTIC_STEVE`): filters `steve_action` through human dynamics. Stops immediately if `duration_s` has elapsed (prevents overshoot between watcher checks).
  5. **`TIER_1_SOCIAL_GAZE`** (idle with speaker bearing `< 4.0 s` fresh): smooth head tracking outside a `12°` soft deadzone, maintaining a `2.0–5.0 m` distance comfort band.
  6. **`IDLE`**: smoothly decays angular velocity to zero.
- **[`OrchestratorRuntime`](orchestrator/runtime.py):** Executes one deterministic tick: update telemetry → `bypass_lane.ingest_telemetry` → update `spatial_facts` → `bypass_lane.ingest_voice_activity` → `progress_watcher.tick` → `attention_gate.evaluate` → `motor_arbitrator.step` → pop interrupts → update latency metrics.
- **[`MiniAgiApp`](orchestrator/main.py):** Composition root owning the 20 Hz main loop, `mc-agi-async-io` background thread with bounded drop-oldest queues (`hid_queue=2`, `tx_pcm_queue=32`, `flush_queue=16`, `exec_audio_in_q=10`, `exec_image_in_q=1`, `exec_ctx_in_q=2`), model pre-loading/warmup, and per-component graceful degradation (`_degraded_ml`).
- **[`FlightRecorder`](orchestrator/flight_recorder.py):** Thread-safe rolling logger writing JSONL `tool_call`, `goal_change`, and sampled `tick` events (`action_sample_every_n=5`, always recording tier/goal changes) plus optional sampled PNG frames (`frame_sample_every_n=20`).

### 4. [`spatial_cortex/`](spatial_cortex/) — 3D Voxel Permanence, Geometry Bridge & DINOv2

- **[`LocalVoxelMap`](spatial_cortex/voxel_map.py):** Rolling `32×32×32` world-anchored integer grid (`UNKNOWN=0`, `FREE=1`, `OCCUPIED=2`). Recenters when the player drifts `>= 4` blocks while shifting overlapping occupancy and pruning out-of-bounds feature vectors. Per-voxel semantic descriptors update via exponential moving average (`0.7 * old + 0.3 * new` in FP16).
- **[`depth_unprojector.py`](spatial_cortex/depth_unprojector.py):** Linearizes raw `[0, 1]` OpenGL depth via cancellation-free `n * f / (n + (1 - d) * (f - n))`, auto-subsamples `640×480+` frames by `2×`, carves mid-ray `FREE` space at `60%` of hit distance, and marks occupied hits up to `14.0 m`.
- **[`GeometryBridge`](spatial_cortex/geometry_bridge.py):** `< 2 ms` CPU analyzer computing `floor_support_ratio` (`3×3` patch under feet), enclosing walls within `±4` blocks, roof height (`2..4` blocks above feet), `enclosure_ratio` / `is_enclosed` (`>= 0.85` with no gaps and roof height `>= 2`), `roof_gaps` / `wall_gaps` (auto-emitting `PLACE` `VoxelTarget`s), forward obstacle raycast (up to `9.0 m` in `0.75 m` steps), and `2.0 s` displacement stuck detection (`< 0.25 m`).
- **[`DinoV2SpatialEncoder`](spatial_cortex/dino_encoder.py):** Frozen `vit_small_patch14_dinov2.lvd142m` (`dynamic_img_size=True`, FP16 on CUDA). Outputs `(16, 16, 384)` patch descriptors at `<= 4 Hz` (`~20 ms`, `~78 MB` peak VRAM on T4) and fuses them into occupied depth-projected voxels.

### 5. [`motor_policy/`](motor_policy/) — Learned Policies, Mask Projection & T4 Scheduler

- **[`T4GpuScheduler`](motor_policy/gpu_scheduler.py):** Configures CUDA for Turing `sm_75` (disables Flash SDP, FP16 autocast), enforces an `11,264 MB` (`11 GB`) reserved VRAM ceiling, and separates `motor_stream` (`priority=-1`) from `spatial_stream` (`priority=0`). `try_run_spatial()` checks `Event.query()` and drops the frame rather than blocking the motor loop.
- **[`mask_projector.py`](motor_policy/mask_projector.py):** `< 0.3 ms` CPU projector mapping a 3D `VoxelTarget` AABB into a `224×224` binary `obj_mask` and `MaskPrompt` (`target_in_fov`, `bbox_xyxy`, `mask_coverage_ratio`, bearing azimuth/elevation).
- **[`Rocket1Policy`](motor_policy/rocket1_policy.py):** Wraps `CraftJarvis/MineStudio_ROCKET-1.12w_EMA` (with `timm/vit_base_patch16_224.dino` compatibility shim and transitive safetensors recovery). Verified on T4 at `~27 ms` steady latency and `~1.17 GB` VRAM. Maps `InteractionKind` → `obj_id` (`0..6`) and exposes `decode_minestudio_action()` to decode MineStudio's factored `CameraHierarchicalMapping` (`8641` button combinations + `121` camera bins inverted via `_undiscretize_mu_law_bin(..., mu=10.0, camera_maxval=10.0, camera_binsize=2.0)`).
- **[`Steve1Policy`](motor_policy/steve1_policy.py):** Wraps `CraftJarvis/MineStudio_STEVE-1.official` (`cond_scale=4.0`). Verified on T4 at `~28 ms` steady latency (`~2.92 GB` cumulative peak VRAM across DINOv2 + ROCKET-1 + STEVE-1).
  - `preprocess_steve1_frame()` center-crops taller frames to 16:9 (`640×480` → `640×360`) and bilinearly resizes to writable `128×128` `uint8`.
  - `warmup()` pre-warms MineCLIP, VPT prior, CUDA kernels, and 8 common prompts on load; `prewarm_prompt()` prepares new prompts off the 20 Hz loop on a background worker (`steve1-cond`), returning neutral actions while warming.
  - Detects FP16 TransformerXL overflow (`NaN`/non-finite logits) and transparently switches forward inference to FP32.
  - `request_visual_progress_async()` dispatches MineCLIP scoring at `<= 1 Hz` on `steve1-score` (`encode_image` → `forward_image_features` → 16-frame `encode_video` fallback), never stalling or crashing the motor loop.

### 6. [`executive/`](executive/) — Cloud Gemini Live Executive & Audio Pipeline

- **[`GeminiLiveExecutive` & `GeminiLiveConfig`](executive/live_client.py):** Connects to `gemini-4-live` (`GEMINI_LIVE_MODEL` override) over `v1beta` with `response_modalities=["AUDIO"]`, `output_audio_transcription`, `thinking_level="MINIMAL"` (validated—non-`MINIMAL` levels raise `ValueError`), `context_window_compression`, `session_resumption`, and server-side barge-in (`START_OF_ACTIVITY_INTERRUPTS`, `END_SENSITIVITY_HIGH`, `300 ms` silence). The 3-task session pump runs:
  - `_recv`: normalizes server events, updates resumption handles, dispatches tool calls, transcribes output, applies duplicate-speech suppression, and upsamples `24→48 kHz` audio.
  - `_audio_send`: downsamples `48→16 kHz` PCM, batches up to `3200 B`, and sends `audio_stream_end` after `0.35 s` of silence.
  - `_vision_ctx_send`: sends latest queued JPEG POV frame and defers JSON Blackboard context updates while `is_speaking=True`.
- **[`audio_resampler.py`](executive/audio_resampler.py):** 63-tap Hann-windowed stateful FIR filters (`StatefulDownsampler48To16`, `StatefulUpsampler24To48`) preserving delay lines across chunks with zero clicks; filter state resets on crisis/interrupt flush.
- **[`context_manager.py`](executive/context_manager.py):** `encode_pov_jpeg(quality=82)`, compact JSON `format_context_update()`, and `DuplicateSpeechGuard` (`1.2 s` suppression window after `SILENT` tool ACKs, cleared on genuine user speech or crisis interrupt).
- **[`ExecutiveToolRouter`](executive/tools.py):** Executes `NON_BLOCKING` tools in `< 10 ms`:
  - `set_motor_goal` (`SILENT`): auto-routes `spatial_rocket` → `semantic_steve` when `target_xyz` is omitted; clamps `duration_s` to `[0.25, 300.0]` or applies `--default-goal-duration`.
  - `stop_action` (`SILENT`): cancels active goal/plan immediately (bypassing hysteresis), resets policy hidden state, and clears cached policy actions.
  - `set_plan` (`SILENT`), `save_memory` (`SILENT`), `search_memory` (`WHEN_IDLE`), `query_3d_map` (`WHEN_IDLE`).

### 7. [`memory/`](memory/) — Crash-Safe Episodic Store & Trial-and-Error

- **[`EpisodicMemoryStore`](memory/store.py):** Local NVMe SQLite (`WAL`, `synchronous=NORMAL`) with tables `episodes`, `failure_lessons`, and `player_profiles`. Uses `sqlite-vec` (`vec0`, 512-dim float embeddings) when installed, falling back seamlessly to pure-NumPy cosine-KNN (`numpy-cosine`).
- **[`AtomicDriveSync`](memory/drive_sync.py):** Never opens live SQLite on Drive FUSE. On startup restores `memory.db` (or falls back to `memory.db.prev`) after `PRAGMA integrity_check`. Every `180 s` and on shutdown hooks (`atexit`, `SIGTERM`, `SIGINT`), runs `sqlite3.Connection.backup()` → local snapshot → copy to Drive `.tmp` → integrity check → preserve previous valid copy as `.prev` → atomic `os.replace()`.
- **[`TrialAndErrorAdapter`](memory/adaptation.py):** Tracks MineCLIP progress trend (`improving | stalled | regressing`), records `FAILED_STUCK` outcomes as paired `EpisodeRecord` + `FailureLesson` entries with spatial context, and retrieves adaptation hints for goal prompts.
- **[`AsyncMemoryCurator`](memory/curator.py):** Single off-GPU background loop (`240 s`) consolidating repeated (`>= 2×`) failure episodes into deterministic `FailureLesson`s without locking the live Blackboard.

### 8. [`dashboard/`](dashboard/), [`mock_env/`](mock_env/), [`scripts/`](scripts/) & [`tests/`](tests/)

- **[`LazyDashboardServer`](dashboard/server.py) ([`index.html`](dashboard/static/index.html)):** FastAPI app exposing `/`, `/health`, and `/ws/telemetry`. Skips Blackboard snapshots, voxel slice reads, and JSON encoding entirely when zero WebSocket clients are connected; caps push rate at `<= 2 Hz`.
- **[`mock_env/`](mock_env/) & [`tests/`](tests/):** Zero-GPU deterministic test harness (`SyntheticWorldSim`, `MockSvcAudioEngine`, `MockExecutive`, `build_mock_rig`). `45` pytest tests cover contracts, AST import hygiene, geometry bridge, lazy dashboard, Drive sync atomicity, policy/goal regressions, full-mode E2E, and all 5 mandatory edge cases (mid-sentence crisis barge-in, belief-vs-reality verification, goal hysteresis, monotonic freshness rejection, and social gaze / context hygiene).
- **[`scripts/smoke_test_policies.py`](scripts/smoke_test_policies.py):** Standalone CUDA/CPU verifier for DINOv2, ROCKET-1, and STEVE-1 using read-only RGB arrays (simulating `/dev/shm` views and catching non-writable NumPy warnings). Saves `dino_rocket_input_224x224.png`, `steve1_input_128x128.png`, `rocket1_mask_224x224.png`, and `smoke_summary.json`.

---

## End-to-End Interaction Walkthroughs

### Flow A — Spoken Player Command → Organic Action + Voice Reply

1. **Isolated audio ingress:** Player speaks in proximity chat → `SvcAudioBridge.onEntitySound` captures raw 48 kHz mono PCM (zero game SFX) → `ShmSocketBridge` sends `SVC_RX_PCM` over `/tmp/mc_agi_ctrl.sock`.
2. **VAD & Executive audio path:** `MiniAgiApp._on_svc_rx_pcm` decodes PCM + RMS, flags speech onset (`>= 3` chunks at `rms >= 0.015`) to attach a fresh POV frame and reset `DuplicateSpeechGuard`, and pushes audio into `exec_audio_in_q`. `GeminiLiveExecutive` downsamples `48→16 kHz` (FIR) and streams to `gemini-4-live`.
3. **Non-blocking tool execution:** Gemini responds with spoken audio *and* calls `set_motor_goal(text_prompt=..., mode=..., duration_s=...)` while speaking. `ExecutiveToolRouter` validates/routes (`spatial_rocket` without `target_xyz` → `semantic_steve`), registers the goal via `ProgressWatcher` (respecting 6 s hysteresis), triggers `steve1.prewarm_prompt()`, and immediately replies with a `SILENT` ACK.
4. **20 Hz motor execution:** Main thread pulls latest `/dev/shm` slot → updates `LocalVoxelMap` + `GeometryBridge` → runs `Steve1Policy.predict_action()` (16:9 crop → `128×128`) on `motor_stream` → `MotorArbitrator` applies human velocity clamping/smoothing → `HidAction` goes over `AF_UNIX` → `VirtualHidController` presses keys on `END_CLIENT_TICK` and `MouseHandlerMixin` applies sensitivity-invariant `dx/dy` turns.
5. **Parallel voice egress:** Gemini's 24 kHz PCM is upsampled (`24→48 kHz` FIR), queued onto `tx_pcm_queue`, sent as `SVC_TX_PCM`, buffered in `SvcAudioBridge`'s ring, and merged into SVC via `MergeClientSoundEvent`.

### Flow B — Mid-Sentence Crisis Barge-In (Including GUI Safety)

1. **Telemetry edge detection:** Bot takes damage while speaking (possibly inside an inventory/crafting GUI) → `PboFrameCapturer` writes updated `health`, `hurt_time`, and `in_gui=True` into the `/dev/shm` `SlotHeader`.
2. **Immediate bypass (< 100 ms SLA):** `PriorityBypassLane.ingest_telemetry` fires a `CRITICAL` `DAMAGE_TAKEN` interrupt (`requires_audio_flush=True`, `bypasses_hysteresis=True`).
3. **Audio hard-cancel (< 10 ms local):** `GeminiLiveExecutive.flush_on_crisis` resets the FIR upsampler and speech guard, clears `tx_pcm_queue`, and queues `CMD_FLUSH_AUDIO` → `SvcAudioBridge.flushOutgoing()` zeroes ring pointers under lock.
4. **Tier 0 reflex & GUI exit:** `MotorArbitrator` preempts any active goal/policy/social gaze. Because `in_gui=True`, it emits `escape=True` (`VirtualHidController` injects `GLFW_KEY_ESCAPE` press+release), then executes smoothed turn + evade (`strafe`/`back`/`jump`/`sprint`) for `1.2 s`.
5. **Urgent Executive wake:** `AttentionGate` bypasses POV cooldown on `CRITICAL` and wakes Gemini Live with a fresh POV JPEG and Blackboard snapshot.

---

## Running, Configuration & Colab T4 Workflow

### Local Development & Zero-GPU Tests

```powershell
# Install core + dev dependencies
pip install -e ".[dev]"

# Run full zero-GPU test suite (45 tests)
pytest -q
# (Windows alternative if pytest is not on PATH: py -m pytest -q)

# Run deterministic mock loop
python -m orchestrator.main --mode mock --ticks 20

# Smoke-test policy pipelines on CPU (add GPU without --cpu on CUDA hosts)
python scripts/smoke_test_policies.py --cpu --output-dir ./smoke_out
```

### Google Colab T4 Execution ([`notebooks/colab_runner.ipynb`](notebooks/colab_runner.ipynb))

Persistent Drive layout: `/content/drive/MyDrive/mc_agi/{hf_cache, mc_agi_mods, logs, memory.db}`. Source code is always cloned/pulled (`git pull --ff-only`) onto local NVMe at `/content/minecraft_agi`.

1. **Cell 0:** Mount Drive (state only) and clone/pull `Master-stuff/minecraft-mini-agi` onto `/content/minecraft_agi`.
2. **Cell 1 (Hardware Gate):** Register NVIDIA EGL ICD (`10_nvidia.json`), start `Xvfb :99` at `640×480×24`, install VirtualGL `3.1.3`, and assert hardware OpenGL `>= 4.5` via `vglrun -d egl glxinfo -B` (fails loudly on `llvmpipe`).
3. **Cell 2 (Echo-Free Audio):** Clear stale `/root/.config/pulse/client.conf`, start PulseAudio with dual null sinks (`SVC_Speaker_Sink` + `SVC_Silent_Mic` at 48 kHz mono), and verify OpenAL capture.
4. **Cell 3:** Create isolated Python `3.11` venv (`/content/mc_agi_venv`) via `uv` and install `.[colab]`.
5. **Cell 4:** Reuse or Gradle-build `mc-agi-bridge-0.1.0.jar` and cache it under `MODS_DIR`. *(Rebuild Cell 4 if changing `mouseSensitivity` away from `0.5` or `invertYMouse` away from `false`.)*
6. **Cell 5B:** Load Colab Secrets (`GEMINI_API_KEY`, `MC_SERVER_ADDR`, `SVC_UDP_HOST`, `SVC_UDP_PORT`, `MC_BOT_USERNAME`), set `BOT_MODE` (`"beta"` or `"full"`), policy tuning env vars, and probe outbound UDP (`playit.gg` TCP + UDP).
7. **Cell 6:** Stage `options.txt`, `mc_agi_parity` resource pack, mods, and `voicechat-client.properties`, then launch `fabric:1.21.11` via `vglrun -d egl portablemc` (`--jvm-arg=...` syntax for `portablemc` v5) and wait for `/dev/shm/mc_agi_frames` + `/tmp/mc_agi_ctrl.sock`.
8. **Cell 7:** Run `python -u -m orchestrator.main` with Drive backup, `FlightRecorder` JSONL logging, and tuning flags. Optional pre-flight check: `scripts/smoke_test_policies.py --output-dir "$LOGS_DIR/smoke"`.

### Key CLI Flags & Environment Variables

| CLI Flag | Env Variable | Default | Purpose |
| --- | --- | --- | --- |
| `--mode` | `BOT_MODE` (Colab) | `mock` | `mock`, `beta`, or `full` |
| `--steve-cond-scale` | `MC_AGI_STEVE_COND_SCALE` | `4.0` | STEVE-1 MineCLIP CFG conditioning scale |
| `--policy-hz` | `MC_AGI_POLICY_HZ` | `20.0` | Target policy inference rate (`1.0–20.0 Hz`); arbitration stays 20 Hz |
| `--default-goal-duration` | `MC_AGI_DEFAULT_GOAL_DURATION_S` | `20.0` | Auto-stop duration (s) for unbounded non-idle goals (`<= 0` disables) |
| `--shm-path` | `MC_AGI_SHM_PATH` | `/dev/shm/mc_agi_frames` | Shared-memory 3-slot frame ring path |
| `--sock-path` | `MC_AGI_SOCK_PATH` | `/tmp/mc_agi_ctrl.sock` | Unix domain control/audio socket path |
| `--db-path` | — | temp dir / `/content/runtime_state/memory.db` | Local NVMe SQLite path (never on Drive FUSE) |
| `--drive-dir` | `DRIVE_ROOT` (Colab) | `None` | Remote directory for atomic `memory.db` sync |
| `--flight-log` / `--flight-frames-dir` | — | `None` | Optional JSONL log & sampled PNG output paths |
| `--pov-idle-interval` / `--pov-fps` | — | `4.0 s` | Idle POV frame cadence (clamped `>= 3.0 s`) |
| `--no-dashboard` | — | `False` | Disable lazy FastAPI/WebSocket dashboard |
| — | `GEMINI_API_KEY` | required in `beta`/`full` | Cloud Gemini Live API key |
| — | `GEMINI_LIVE_MODEL` | `gemini-4-live` | Gemini Live model identifier |
| — | `HF_HOME` | system default | HuggingFace model cache path (set to Drive on Colab) |

---

## Current Verified State & Known Limitations

**Verified baseline (commit `58687f7`, `45 passed` in `pytest`):**
- Headless MC 1.21.11 joins a private Fabric + SVC server over `playit.gg` (TCP + UDP) on Colab T4.
- `ShmBodyIpcClient` delivers clean right-side-up `640×480` RGB frames; `non_writable_warnings=0` in `smoke_test_policies.py`.
- All 3 CUDA models load and run within `~2.92 GB` cumulative peak VRAM on T4 (`DINOv2 ~20 ms / 78 MB`, `ROCKET-1 ~27 ms / 1.17 GB`, `STEVE-1 ~28 ms`).
- Gemini Live receives player voice over SVC, emits non-blocking `set_motor_goal` / `stop_action` / `duration_s` auto-completion, and STEVE-1 has executed physical actions (e.g., chopping down a log in daylight).

**Known limitations (honest current gaps):**
- **ROCKET-1 unused during live voice runs:** ROCKET-1 is verified on T4, but `ExecutiveToolRouter` falls back from `spatial_rocket` to `semantic_steve` whenever `target_xyz` is omitted. Gemini Live does not yet output 3D coordinates or 2D pointing masks.
- **Speaker azimuth stubbed in Java:** `SvcAudioBridge.java` currently sends `0.0f` for `azimuthDeg` on `ClientReceiveSoundEvent.EntitySound`; relative bearing extraction from player entity positions is not yet wired.
- **`inventory` and `drop` keys not yet injected:** `HidAction` includes `inventory` and `drop` fields, but `VirtualHidController.java` currently applies only movement, `jump`, `sneak`, `sprint`, `attack`, `use`, `escape`, `hotbar_slot`, and mouse deltas.
- **Pretrained STEVE-1 ceiling:** Even with 20 Hz timing, 16:9 crop parity, `mu=10.0` camera decoding, and startup warmup, pretrained STEVE-1 remains imprecise and twitchy due to fuzzy text conditioning, short visual memory (~6 s), and ungrounded Gemini→STEVE-1 handoff. Next phase chooses between unlocking **ROCKET-1 2D visual pointing** or pivoting to a **cohesive trainable VLA / imitation-learning system**.
