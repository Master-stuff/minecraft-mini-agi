"""20 Hz STEVE-1 open-ended MineCLIP-conditioned policy & progress scorer (T4 FP16)."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from contracts.body import ActionTier, HidAction
from contracts.hf_cache import load_with_safetensor_recovery
from motor_policy.gpu_scheduler import T4GpuScheduler
from motor_policy.rocket1_policy import decode_minestudio_action

SteveBackendFn = Callable[[np.ndarray, str], dict[str, Any]]
ProgressScoreFn = Callable[[np.ndarray, str], float]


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
        self._prompt_cache: dict[Any, Any] = {}

    @property
    def _memory(self) -> Any:
        return self._state_in

    @_memory.setter
    def _memory(self, value: Any) -> None:
        self._state_in = value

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

    def reset_memory(self) -> None:
        self._state_in = None
        self._last_prompt = None

    def predict_action(self, rgb: np.ndarray, prompt: str, timestamp_ns: int) -> HidAction:
        """Infer 20 Hz organic HID action from 128x128 POV frame and text goal prompt."""
        if rgb.shape[:2] != (128, 128):
            rgb_128 = np.array(Image.fromarray(rgb).resize((128, 128)), dtype=np.uint8, copy=True)
        else:
            rgb_128 = np.array(rgb, dtype=np.uint8, copy=True)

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

    def _infer_model(self, rgb_128: np.ndarray, prompt: str) -> dict[str, Any]:
        rgb_copy = np.array(rgb_128, dtype=np.uint8, copy=True)

        # Real MineStudio SteveOnePolicy exposes prepare_condition/initial_state/forward/pi_head.
        if (
            hasattr(self._model, "prepare_condition")
            and hasattr(self._model, "initial_state")
            and hasattr(self._model, "pi_head")
        ):
            import torch

            cache_key = ("cond", prompt, self.cond_scale)
            cond = self._prompt_cache.get(cache_key)
            if cond is None:
                with torch.inference_mode():
                    cond = self._model.prepare_condition(
                        {"text": prompt, "cond_scale": self.cond_scale}
                    )
                self._prompt_cache[cache_key] = cond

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
                    txt_feat = self._prompt_cache.get(f"clip:{prompt}")
                    if txt_feat is None:
                        txt_feat = mc.encode_text([prompt])
                        self._prompt_cache[f"clip:{prompt}"] = txt_feat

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
