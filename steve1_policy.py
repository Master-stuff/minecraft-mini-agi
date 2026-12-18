"""20 Hz STEVE-1 open-ended MineCLIP-conditioned policy & progress scorer (T4 FP16)."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from contracts.body import ActionTier, HidAction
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
    ) -> None:
        self.checkpoint = checkpoint
        self.scheduler = scheduler or T4GpuScheduler()
        self._backend = backend
        self._progress_backend = progress_backend
        self._model: Any = None
        self._mineclip: Any = None
        self._memory: Any = None
        self._last_prompt: Optional[str] = None
        self._prompt_cache: dict[str, Any] = {}

    def load(self) -> None:
        """Lazily load STEVE-1 policy on CUDA (uses FP16 autocast for T4 sm_75)."""
        if self._backend is not None or self._model is not None:
            return
        from minestudio.models import SteveOnePolicy

        model = SteveOnePolicy.from_pretrained(self.checkpoint)
        if self.scheduler.cuda_active:
            model = model.to(device="cuda")
        model.eval()
        self._model = model
        self._mineclip = getattr(model, "mineclip", None)
        self._memory = None
        self._last_prompt = None

    def reset_memory(self) -> None:
        self._memory = None
        self._last_prompt = None

    def predict_action(self, rgb: np.ndarray, prompt: str, timestamp_ns: int) -> HidAction:
        """Infer 20 Hz organic HID action from 128x128 POV frame and text goal prompt."""
        if rgb.shape[:2] != (128, 128):
            rgb_128 = np.asarray(Image.fromarray(rgb).resize((128, 128)), dtype=np.uint8)
        else:
            rgb_128 = rgb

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
        import torch

        cond = self._prompt_cache.get(prompt)
        if cond is None:
            with torch.inference_mode():
                cond = self._model.prepare_condition({"text": prompt, "cond_scale": 6.0})
            self._prompt_cache[prompt] = cond

        if self._memory is None or self._last_prompt != prompt:
            self._memory = self._model.initial_state(condition=cond, batch_size=1)
            self._last_prompt = prompt

        img = torch.from_numpy(np.array(rgb_128, dtype=np.uint8, copy=True)).unsqueeze(0).unsqueeze(0)
        if self.scheduler.cuda_active:
            img = img.to(device="cuda", dtype=torch.uint8)

        use_fp16 = self.scheduler.cuda_active and getattr(self, "_use_fp16", True)
        with torch.inference_mode(), torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=use_fp16
        ):
            latents, next_mem = self._model.forward(
                condition=cond,
                input={"image": img},
                state_in=self._memory,
            )
        pi_logits = {
            k: v.float() if torch.is_tensor(v) else v
            for k, v in latents["pi_logits"].items()
        }
        has_nan = any(torch.is_tensor(v) and not torch.isfinite(v).all() for v in pi_logits.values())
        if has_nan and use_fp16:
            # VPT TransformerXL overflowed FP16; permanently switch STEVE-1 forward to FP32 (1.64 GB VRAM)
            self._use_fp16 = False
            with torch.inference_mode():
                latents, next_mem = self._model.forward(
                    condition=cond,
                    input={"image": img},
                    state_in=self._memory,
                )
            pi_logits = {
                k: v.float() if torch.is_tensor(v) else v
                for k, v in latents["pi_logits"].items()
            }
        self._memory = next_mem
        action = self._model.pi_head.sample(pi_logits, deterministic=False)
        # Extract plain Python ints inside motor_stream so there is zero cross-stream race
        return {
            "buttons": int(action["buttons"].reshape(-1)[0].item()),
            "camera": int(action["camera"].reshape(-1)[0].item()),
        }

    def score_visual_progress(self, rgb: np.ndarray, prompt: str) -> float:
        """Score visual-goal alignment in [0.0, 1.0] for v1 trial-and-error."""
        if self._progress_backend is not None:
            ok, val = self.scheduler.try_run_spatial(self._progress_backend, rgb, prompt)
            return float(np.clip(val, 0.0, 1.0)) if ok and val is not None else 0.0

        if self._mineclip is None:
            return 0.0

        def _compute_clip() -> float:
            import torch

            try:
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
                        img_feat = mc.encode_image(frame)
                    elif hasattr(mc, "forward_image_features"):
                        cand = mc.forward_image_features(frame)
                        if cand.numel() == txt_feat.numel():
                            img_feat = cand
                    if img_feat is None and hasattr(mc, "encode_video"):
                        vid = frame.unsqueeze(1).expand(1, 16, 3, 160, 256).contiguous()
                        img_feat = mc.encode_video(vid)
                    if img_feat is None:
                        return 0.0

                    sim = torch.nn.functional.cosine_similarity(
                        img_feat.float().reshape(1, -1),
                        txt_feat.float().reshape(1, -1),
                    ).item()
                return float(np.clip((sim + 0.1) / 0.5, 0.0, 1.0))
            except Exception:
                return 0.0

        ok, val = self.scheduler.try_run_spatial(_compute_clip)
        return float(val) if ok and val is not None else 0.0
