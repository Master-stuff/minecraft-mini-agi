"""20 Hz STEVE-1 open-ended MineCLIP-conditioned policy & async progress scorer (T4 FP16)."""

from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from contracts.body import ActionTier, HidAction
from contracts.hf_cache import load_with_safetensor_recovery
from motor_policy.gpu_scheduler import T4GpuScheduler
from motor_policy.rocket1_policy import decode_minestudio_action

SteveBackendFn = Callable[[np.ndarray, str], dict[str, Any]]
ProgressScoreFn = Callable[[np.ndarray, str], float]

DEFAULT_PREWARM_PROMPTS: tuple[str, ...] = (
    "look around",
    "walk forward",
    "chop down an oak tree",
    "mine stone",
    "follow the player",
    "gather wood",
    "dig dirt",
    "build shelter",
)


def preprocess_steve1_frame(rgb: np.ndarray, *, crop_16_9: bool = True) -> np.ndarray:
    """Center-crop taller frames (e.g. 640x480 -> 640x360) to 16:9 and resize to writable 128x128 uint8."""
    h, w = rgb.shape[:2]
    if (h, w) == (128, 128):
        return np.array(rgb, dtype=np.uint8, copy=True)

    frame = rgb
    if crop_16_9:
        target_h = int(round(w * 9.0 / 16.0))
        if 0 < target_h < h:
            y0 = (h - target_h) // 2
            frame = rgb[y0 : y0 + target_h, :, :]

    resized = Image.fromarray(frame).resize((128, 128), resample=Image.Resampling.BILINEAR)
    return np.array(resized, dtype=np.uint8, copy=True)


class Steve1Policy:
    """Open-ended language-conditioned VPT-2x STEVE-1 policy with MineCLIP progress scoring."""

    def __init__(
        self,
        checkpoint: str = "CraftJarvis/MineStudio_STEVE-1.official",
        scheduler: Optional[T4GpuScheduler] = None,
        backend: Optional[SteveBackendFn] = None,
        progress_backend: Optional[ProgressScoreFn] = None,
        cond_scale: float = 4.0,
        model: Any = None,
        model_loader: Optional[Callable[[str], Any]] = None,
        warmup_on_load: bool = True,
        prewarm_prompts: tuple[str, ...] = DEFAULT_PREWARM_PROMPTS,
        async_prompt_prep: Optional[bool] = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.scheduler = scheduler or T4GpuScheduler()
        self._backend = backend
        self._progress_backend = progress_backend
        self.cond_scale = float(cond_scale)
        self._model_loader = model_loader
        self._model: Any = model
        self._mineclip: Any = getattr(model, "mineclip", None) if model is not None else None
        self._state_in: Any = None
        self._last_prompt: Optional[str] = None
        self._use_fp16: bool = True
        self._warmup_on_load = bool(warmup_on_load)
        self._prewarm_prompts = tuple(prewarm_prompts)
        self._async_prompt_prep = (
            bool(self.scheduler.cuda_active) if async_prompt_prep is None else bool(async_prompt_prep)
        )

        self._cache_lock = threading.Lock()
        self._prompt_cache: dict[Any, Any] = {}
        self._pending_conds: dict[Any, Future[Any]] = {}
        self._cond_executor: Optional[ThreadPoolExecutor] = None

        self._score_lock = threading.Lock()
        self._score_executor: Optional[ThreadPoolExecutor] = None
        self._score_future: Optional[Future[float]] = None
        self._score_future_prompt: Optional[str] = None
        self._last_score_prompt: Optional[str] = None
        self._last_score_value: float = 0.0
        self._last_score_submit_ns: int = -10_000_000_000

    @property
    def _memory(self) -> Any:
        return self._state_in

    @_memory.setter
    def _memory(self, value: Any) -> None:
        self._state_in = value

    def _has_minestudio_forward(self) -> bool:
        return (
            self._model is not None
            and hasattr(self._model, "prepare_condition")
            and hasattr(self._model, "initial_state")
            and hasattr(self._model, "pi_head")
        )

    def _get_cond_executor(self) -> ThreadPoolExecutor:
        with self._cache_lock:
            if self._cond_executor is None:
                self._cond_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="steve1-cond"
                )
            return self._cond_executor

    def _get_score_executor(self) -> ThreadPoolExecutor:
        with self._score_lock:
            if self._score_executor is None:
                self._score_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="steve1-score"
                )
            return self._score_executor

    def _prepare_condition_sync(self, prompt: str) -> Any:
        import torch

        cache_key = ("cond", prompt, self.cond_scale)
        with self._cache_lock:
            cached = self._prompt_cache.get(cache_key)
        if cached is not None:
            return cached

        with torch.inference_mode():
            cond = self._model.prepare_condition(
                {"text": prompt, "cond_scale": self.cond_scale}
            )
        with self._cache_lock:
            self._prompt_cache[cache_key] = cond
        return cond

    def prewarm_prompt(self, prompt: str) -> None:
        """Schedule non-blocking background preparation of a MineCLIP/VPT-prior prompt condition."""
        if not prompt or not self._has_minestudio_forward():
            return
        cache_key = ("cond", prompt, self.cond_scale)
        with self._cache_lock:
            if cache_key in self._prompt_cache:
                return
            existing = self._pending_conds.get(cache_key)
            if existing is not None and not existing.done():
                return
        executor = self._get_cond_executor()
        fut = executor.submit(self._prepare_condition_sync, prompt)
        with self._cache_lock:
            self._pending_conds[cache_key] = fut

    def warmup(self) -> None:
        """Pre-warm MineCLIP, VPT prior, CUDA kernels, and common short prompts."""
        if not self._has_minestudio_forward():
            return
        import torch

        warmup_prompt = self._prewarm_prompts[0] if self._prewarm_prompts else "look around"
        cond = self._prepare_condition_sync(warmup_prompt)
        dummy_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        state = self._model.initial_state(condition=cond, batch_size=1)
        img = torch.from_numpy(dummy_rgb).unsqueeze(0).unsqueeze(0)
        if self.scheduler.cuda_active:
            img = img.to(device="cuda", dtype=torch.uint8)

        use_fp16 = self.scheduler.cuda_active and self._use_fp16
        with torch.inference_mode(), torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=use_fp16
        ):
            latents, _next_mem = self._model.forward(
                condition=cond,
                input={"image": img},
                state_in=state,
            )
        pi_logits = {
            k: v.float() if torch.is_tensor(v) else v
            for k, v in latents["pi_logits"].items()
        }
        has_nan = any(
            torch.is_tensor(v) and not torch.isfinite(v).all() for v in pi_logits.values()
        )
        if has_nan and use_fp16:
            self._use_fp16 = False
            with torch.inference_mode():
                self._model.forward(
                    condition=cond,
                    input={"image": img},
                    state_in=state,
                )

        # Reset hidden state so the first live command starts cleanly.
        self.reset_memory()

        # Pre-cache remaining common prompts so command switches never stall the 20 Hz loop.
        for prompt in self._prewarm_prompts:
            if prompt == warmup_prompt:
                continue
            try:
                self._prepare_condition_sync(prompt)
            except Exception:
                break

    def load(self) -> None:
        """Lazily load STEVE-1 policy on CUDA (uses FP16 autocast with FP32 NaN fallback)."""
        if self._backend is not None or self._model is not None:
            return

        def _do_load() -> Any:
            if self._model_loader is not None:
                return self._model_loader(self.checkpoint)
            from minestudio.models import SteveOnePolicy

            return SteveOnePolicy.from_pretrained(self.checkpoint)

        model = load_with_safetensor_recovery(self.checkpoint, _do_load)
        if self.scheduler.cuda_active and hasattr(model, "to"):
            model = model.to(device="cuda")
        if hasattr(model, "eval"):
            model.eval()
        self._model = model
        self._mineclip = getattr(model, "mineclip", None)
        self._state_in = None
        self._last_prompt = None
        if self._warmup_on_load:
            self.warmup()

    def reset_memory(self) -> None:
        self._state_in = None
        self._last_prompt = None

    def close(self) -> None:
        """Shutdown background prompt-prep and progress-scoring threads without blocking."""
        with self._cache_lock:
            cond_exec = self._cond_executor
            self._cond_executor = None
            self._pending_conds.clear()
        if cond_exec is not None:
            cond_exec.shutdown(wait=False, cancel_futures=True)

        with self._score_lock:
            score_exec = self._score_executor
            self._score_executor = None
            self._score_future = None
            self._score_future_prompt = None
        if score_exec is not None:
            score_exec.shutdown(wait=False, cancel_futures=True)

    def predict_action(self, rgb: np.ndarray, prompt: str, timestamp_ns: int) -> HidAction:
        """Infer 20 Hz organic HID action from 16:9 center-cropped 128x128 POV frame and text goal prompt."""
        rgb_128 = preprocess_steve1_frame(rgb, crop_16_9=True)

        if self._backend is not None:
            raw = self.scheduler.run_motor(self._backend, rgb_128, prompt)
        else:
            self.load()
            raw = self.scheduler.run_motor(self._infer_model, rgb_128, prompt)

        return decode_minestudio_action(
            raw,
            timestamp_ns=timestamp_ns,
            tier=ActionTier.TIER_2_SEMANTIC_STEVE,
            reason=f"steve1:{prompt[:32]}",
        )

    def _resolve_condition_for_tick(self, prompt: str) -> Any:
        """Return cached condition or trigger non-blocking background prep (returns None while warming)."""
        cache_key = ("cond", prompt, self.cond_scale)
        with self._cache_lock:
            cached = self._prompt_cache.get(cache_key)
            if cached is not None:
                return cached
            fut = self._pending_conds.get(cache_key)
            if fut is not None and fut.done():
                self._pending_conds.pop(cache_key, None)
                try:
                    cond = fut.result()
                    self._prompt_cache[cache_key] = cond
                    return cond
                except Exception:
                    return None

        if self._async_prompt_prep:
            self.prewarm_prompt(prompt)
            return None

        return self._prepare_condition_sync(prompt)

    def _infer_model(self, rgb_128: np.ndarray, prompt: str) -> dict[str, Any]:
        rgb_copy = np.array(rgb_128, dtype=np.uint8, copy=True)

        # Real MineStudio SteveOnePolicy exposes prepare_condition/initial_state/forward/pi_head.
        if self._has_minestudio_forward():
            import torch

            cond = self._resolve_condition_for_tick(prompt)
            if cond is None:
                # Non-blocking warm-up tick: neutral camera bin 60 (0 deg) and no buttons.
                return {"buttons": 0, "camera": 60}

            if self._state_in is None or self._last_prompt != prompt:
                self._state_in = self._model.initial_state(condition=cond, batch_size=1)
                self._last_prompt = prompt

            img = torch.from_numpy(rgb_copy).unsqueeze(0).unsqueeze(0)
            if self.scheduler.cuda_active:
                img = img.to(device="cuda", dtype=torch.uint8)

            use_fp16 = self.scheduler.cuda_active and self._use_fp16
            with torch.inference_mode(), torch.amp.autocast(
                "cuda", dtype=torch.float16, enabled=use_fp16
            ):
                latents, next_mem = self._model.forward(
                    condition=cond,
                    input={"image": img},
                    state_in=self._state_in,
                )
            pi_logits = {
                k: v.float() if torch.is_tensor(v) else v
                for k, v in latents["pi_logits"].items()
            }
            has_nan = any(
                torch.is_tensor(v) and not torch.isfinite(v).all() for v in pi_logits.values()
            )
            if has_nan and use_fp16:
                # VPT TransformerXL overflowed FP16; switch STEVE-1 forward to FP32.
                self._use_fp16 = False
                with torch.inference_mode():
                    latents, next_mem = self._model.forward(
                        condition=cond,
                        input={"image": img},
                        state_in=self._state_in,
                    )
                pi_logits = {
                    k: v.float() if torch.is_tensor(v) else v
                    for k, v in latents["pi_logits"].items()
                }
            self._state_in = next_mem
            action = self._model.pi_head.sample(pi_logits, deterministic=False)
            return {
                "buttons": int(action["buttons"].reshape(-1)[0].item()),
                "camera": int(action["camera"].reshape(-1)[0].item()),
            }

        # Standard get_action interface (and test mocks).
        obs = {
            "image": rgb_copy,
            "condition": {
                "text": prompt,
                "cond_scale": self.cond_scale,
            },
        }
        result = self._model.get_action(obs, self._state_in, input_shape="*")
        if isinstance(result, tuple) and len(result) == 2:
            action, self._state_in = result
        else:
            action = result
        return action

    def request_visual_progress_async(
        self,
        rgb: np.ndarray,
        prompt: str,
        *,
        now_ns: int,
        min_interval_s: float = 1.0,
    ) -> float:
        """Non-blocking <= 1 Hz visual progress scorer returning the latest cached score."""
        if self._progress_backend is None and self._mineclip is None:
            return 0.0

        min_interval_ns = int(max(1.0, float(min_interval_s)) * 1_000_000_000)

        with self._score_lock:
            if prompt != self._last_score_prompt:
                self._last_score_prompt = prompt
                self._last_score_value = 0.0

            fut = self._score_future
            if fut is not None and fut.done():
                fut_prompt = self._score_future_prompt
                self._score_future = None
                self._score_future_prompt = None
                try:
                    val = float(np.clip(fut.result(), 0.0, 1.0))
                except Exception:
                    val = 0.0
                if fut_prompt == self._last_score_prompt:
                    self._last_score_value = val

            in_flight = self._score_future is not None
            due = (now_ns - self._last_score_submit_ns) >= min_interval_ns
            cached_val = self._last_score_value

        if not in_flight and due:
            rgb_copy = np.array(rgb, dtype=np.uint8, copy=True)
            executor = self._get_score_executor()
            new_fut = executor.submit(self.score_visual_progress, rgb_copy, prompt)
            with self._score_lock:
                self._score_future = new_fut
                self._score_future_prompt = prompt
                self._last_score_submit_ns = now_ns

        return cached_val

    def score_visual_progress(self, rgb: np.ndarray, prompt: str) -> float:
        """Score visual-goal alignment in [0.0, 1.0] without ever breaking STEVE-1."""
        if self._progress_backend is not None:
            try:
                ok, val = self.scheduler.try_run_spatial(self._progress_backend, rgb, prompt)
                return float(np.clip(val, 0.0, 1.0)) if ok and val is not None else 0.0
            except Exception:
                return 0.0

        if self._mineclip is None:
            return 0.0

        def _compute_clip() -> float:
            try:
                import torch

                resized = np.array(
                    Image.fromarray(rgb).resize((256, 160)), dtype=np.float32, copy=True
                )
                frame = torch.from_numpy(resized).permute(2, 0, 1).unsqueeze(0)  # (1, 3, 160, 256)
                if self.scheduler.cuda_active:
                    frame = frame.to(device="cuda", dtype=torch.float32)

                with torch.inference_mode(), torch.amp.autocast(
                    "cuda", dtype=torch.float16, enabled=self.scheduler.cuda_active
                ):
                    mc = self._mineclip
                    cache_key = f"clip:{prompt}"
                    with self._cache_lock:
                        txt_feat = self._prompt_cache.get(cache_key)
                    if txt_feat is None:
                        txt_feat = mc.encode_text([prompt])
                        with self._cache_lock:
                            self._prompt_cache[cache_key] = txt_feat

                    img_feat = None
                    if hasattr(mc, "encode_image"):
                        try:
                            img_feat = mc.encode_image(frame)
                        except Exception:
                            img_feat = None
                    if img_feat is None and hasattr(mc, "forward_image_features"):
                        try:
                            cand = mc.forward_image_features(frame)
                            if cand is not None and cand.numel() == txt_feat.numel():
                                img_feat = cand
                        except Exception:
                            img_feat = None
                    if img_feat is None and hasattr(mc, "encode_video"):
                        try:
                            vid = frame.unsqueeze(1).expand(1, 16, 3, 160, 256).contiguous()
                            img_feat = mc.encode_video(vid)
                        except Exception:
                            img_feat = None
                    if img_feat is None:
                        return 0.0

                    sim = torch.nn.functional.cosine_similarity(
                        img_feat.float().reshape(1, -1),
                        txt_feat.float().reshape(1, -1),
                    ).item()
                return float(np.clip((sim + 0.1) / 0.5, 0.0, 1.0))
            except Exception:
                return 0.0

        try:
            ok, val = self.scheduler.try_run_spatial(_compute_clip)
            return float(val) if ok and val is not None else 0.0
        except Exception:
            return 0.0
