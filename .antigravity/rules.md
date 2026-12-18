# Minecraft Mini-AGI — Architectural Rules & Invariants

## 1. Cognitive Authority (Anti-Split-Brain)
- **Single Conscious Executive:** Only the Cloud Executive (Gemini Live API) may interpret high-level visual meaning, form plans, manage social intent, or generate spoken dialogue.
- **Executive Model & Thinking Guardrail:** Use `gemini-4-live` (config-swappable via `GEMINI_LIVE_MODEL`, fallback `gemini-2.5-flash-native-audio-preview-12-2025`) over `v1beta`. Pin `thinking_level="MINIMAL"` (or omit if unsupported by fallback) in the live control loop—**never** enable `LOW`, `MEDIUM`, or `HIGH` thinking levels in live audio turns so `behavior="NON_BLOCKING"` + `scheduling="SILENT"` tool responses stay low-latency across Free and Paid tiers. Use `send_context_update` for non-interrupting Blackboard state updates and enforce a Duplicate-Speech Guard after `SILENT` tool responses.
- **No Serial SLM Chaining:** Never chain small LLMs sequentially between perception, routing, memory, and action in the live control loop. All intra-loop bridges must be deterministic code, learned embeddings, or lightweight typed classifiers.
- **Single Source of Truth:** All cross-module communication flows through the in-memory `Blackboard` using versioned Pydantic contracts. Direct ad-hoc module-to-module state mutation is forbidden.

## 2. Strict Human-Like I/O & Fabric Bridge Boundaries
- **Approved Minimal Fabric Sensory-Motor Bridge (MC 1.21.11 Primary, 1.20.1 Fallback Only):**
  - *Allowed Inputs:* `320x240` rendered POV RGB, rendered line-of-sight OpenGL depth buffer, player camera pose (`x, y, z, yaw, pitch, fov`), self health/damage/hotbar/`in_gui` telemetry, and direct Simple Voice Chat (`de.maxhenkel.voicechat`) client API per-player PCM + relative speaker bearing.
  - *Allowed Outputs:* Pure virtual HID injection (`dx/dy`, `WASD`, `Space`, `Shift`, clicks, `ESC`, hotbar keys) directly into `MouseHandler`/`KeyboardHandler`, and `<10 ms` flushable outgoing PCM into SVC.
  - *Strict Anti-Cheat Boundary:* Zero x-ray/chunk block queries, zero hidden/world entity sweeps, zero pathfinding/teleport/packet-spoofing APIs.
- **Audio Isolation & Headless Keepalive:** Feed strictly per-player SVC voice streams (`ClientReceiveSoundEvent.EntitySound`) to Gemini Live—never raw game SFX (rain, mobs, footsteps)—to prevent false VAD triggers and echo loops. Colab launcher provides a lightweight null-input keepalive so SVC's `MicThread` fires `MergeClientSoundEvent` (`960` shorts @ `48 kHz` mono every `20 ms`), with actual voice transport strictly over the Fabric SVC API socket (zero PulseAudio game-audio routing).
- **Filtered PCM Resampling:** Audio conversion (`48 kHz <-> 16 kHz/24 kHz`) must use proper polyphase/FIR anti-aliasing (`scipy.signal.resample_poly` or stateful FIR)—never naive sample decimation or duplication.
- **Visual Parity:** Keep multiplayer server on MC `1.21.11`; apply a bot-only classic 1.16.5 visual/UI parity resource pack + fixed `fov=70`, `guiScale=2`, `soundCategory_master=0.0` on the headless client.

## 3. Organic Motor Arbitration, GUI Safety & Trial-and-Error Scope
- **Hierarchical Subsumption:** Arbitrate 20 Hz actions strictly as `Tier 0: Emergency Reflex > Tier 1: Spatial Steering (ROCKET-1 3D->2D Mask) / Social Gaze Prior > Tier 2: Open-Ended Learned Policy (STEVE-1)`.
- **No Aimbot Snapping:** Every spatial turn, reflex turn, and social gaze adjustment must enforce human-like motion dynamics (velocity-clamped, acceleration-smoothed, deadzoned social gaze). Never teleport camera yaw/pitch to a target pixel.
- **GUI-State Safety (`in_gui`):** `BodyTelemetry` tracks `in_gui: bool`. If a Tier 0 emergency interrupt fires while `in_gui=True`, `MotorArbitrator` automatically injects an `ESC` press to exit the menu before executing evasion. During normal `in_gui=True` mode, 3D angular-velocity clamping and social gaze are bypassed (`GUI_PASSTHROUGH`).
- **v1 Trial-and-Error Scope:** No live online backpropagation/RL weight updates during 20 Hz gameplay on T4. Scope v1 learning to live episodic failure-to-adaptation + visual/MineCLIP progress scoring + goal-embedding refinement.

## 4. Hard Hardware & Real-Time Performance Budgets (Colab T4, 2 vCPUs)
- **Early Colab Hardware Gate:** Validate NVIDIA EGL ICD (`10_nvidia.json`), `Xvfb`, `vglrun -d egl`, `__GL_THREADED_OPTIMIZATIONS=0`, and `>=20 FPS` hardware OpenGL 4.6 (never `llvmpipe`) via `notebooks/colab_gl_smoke_test.ipynb` before full integration.
- **VRAM Ceiling:** Total GPU allocation (Minecraft EGL + Motor Policies + Spatial Cortex + caches) MUST stay **< 11.0 GB** on NVIDIA T4 (15 GB, Turing `sm_75`, FP16/INT8 only — no `bfloat16` or FlashAttention-2).
- **Non-Blocking 20 Hz Motor Loop:** The fast motor loop (`50 ms` tick; `20–50 ms` AI budget) must NEVER await cloud APIs, spatial cortex inference, disk I/O, or Drive syncs. Use higher-priority CUDA stream (`priority=-1`) and phase-staggered spatial inference.
- **Deterministic Geometry Bridge:** 3D voxel-to-fact extraction and 3D->2D mask projection must run on CPU in **< 2 ms** with zero language generation.
- **Barge-In Latency:** Urgent threats must trigger motor reflexes immediately and hard-cancel outgoing SVC audio playback in **< 100 ms** (`< 10 ms` local ring-buffer flush).
- **2-vCPU & Lazy Dashboard Hygiene:** Use zero-copy `/dev/shm` frames + Unix domain sockets. The telemetry dashboard MUST be lazy: **0% serialization/push overhead** when no browser client is connected, and **max 2 Hz** push when connected.

## 5. Mandatory Edge-Case Invariants
1. **Mid-Sentence Crisis (Barge-In):** Damage/threat interrupts enter via the Priority Bypass Lane, override motor arbitration immediately, flush SVC playback in `< 100 ms`, and push an urgent interrupt to the Executive.
2. **Belief-vs-Reality Verification:** The Executive may never assume a tool call or goal succeeded. Progress is determined solely by ground-truth `goal_status` (`in_progress | completed | failed_stuck`) computed by the 5 Hz Progress Watcher from Blackboard observations.
3. **Goal Hysteresis:** Non-emergency motor goals enforce a **5–8 s minimum commitment window** before normal replanning can preempt them. Only emergency interrupts bypass hysteresis.
4. **Monotonic Timestamps & Freshness:** Every Blackboard record carries `timestamp_ns` (`time.monotonic_ns()`) and `source`. Consumers must reject or flag stale readings; urgent raw events bypass async summaries.
5. **Social Prior & Context Hygiene:** During active conversation (non-combat), default idle motor prior tracks speaker bearing organically with a soft deadzone. Executive uses `context_window_compression`, `session_resumption`, on-demand POV frames (no continuous video spam), and Drive-backed episodic truth.

## 6. Engineering & Repository Discipline
- **Contract-First Modularity:** Keep packages strictly decoupled (`contracts/`, `body_client/`, `motor_policy/`, `spatial_cortex/`, `executive/`, `memory/`, `orchestrator/`, `dashboard/`, `mock_env/`, `notebooks/`). Cross-package imports may only depend on `contracts/`.
- **Windows 3.13 & Path Portability:** Keep `contracts/` (including `contracts/ipc.py`) purely portable with zero Linux-only `/dev/shm` or `AF_UNIX` side effects at import time. Provide a pure-NumPy cosine-KNN fallback in `memory/store.py` when `sqlite-vec` is unavailable. Always quote workspace paths containing spaces (`"Minecraft AGI"`).
- **Zero-GPU Testability:** Every orchestrator invariant and all 5 mandatory edge cases must have deterministic automated tests passing under `mock_env/` before deploying to Colab.
- **Crash-Safe Persistence:** Never open live SQLite/vector DBs on mounted Google Drive FUSE. Run SQLite WAL + `sqlite-vec` on local Colab NVMe (`/content/`) and sync atomically (`sqlite3.Connection.backup()` -> temp file -> `os.replace`) to Drive on a 3-min timer and shutdown hooks.
- **Off-GPU Async Memory Curation:** At most one async memory curator runs periodically (every 3–5 min or when idle) off-GPU; it must never hold locks on the live Blackboard.
