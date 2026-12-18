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
        cond_scale: float = 4.0,
        model: Any = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.scheduler = scheduler or T4GpuScheduler()
        self._backend = backend
        self._progress_backend = progress_backend
        self.cond_scale = float(cond_scale)
        self._model: Any = model
        self._mineclip: Any = getattr(model, "mineclip", None) if model is not None else None
        self._state_in: Any = None
        self._prompt_cache: dict[str, Any] = {}

    @property
    def _memory(self) -> Any:
        return self._state_in

    @_memory.setter
    def _memory(self, value: Any) -> None:
        self._state_in = value

    def load(self) -> None:
        """Lazily load STEVE-1 policy in FP16 on CUDA."""
        if self._backend is not None or self._model is not None:
            return
        import torch
        from minestudio.models import SteveOnePolicy

        model = SteveOnePolicy.from_pretrained(self.checkpoint)
        if self.scheduler.cuda_active:
            model = model.to(device="cuda", dtype=torch.float16)
        model.eval()
        self._model = model
        self._mineclip = getattr(model, "mineclip", None)
        self._state_in = None

    def reset_memory(self) -> None:
        self._state_in = None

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
        obs = {
            "image": rgb_128,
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
        """Score visual-goal alignment in [0.0, 1.0] for v1 trial-and-error."""
        if self._progress_backend is not None:
            ok, val = self.scheduler.try_run_spatial(self._progress_backend, rgb, prompt)
            return float(np.clip(val, 0.0, 1.0)) if ok and val is not None else 0.0

        if self._mineclip is None:
            return 0.0

        def _compute_clip() -> float:
            import torch

            resized = np.asarray(Image.fromarray(rgb).resize((256, 160)), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(resized).permute(2, 0, 1)[None, None]
            if self.scheduler.cuda_active:
                tensor = tensor.to(device="cuda", dtype=torch.float16)
            img_feat = self._mineclip.encode_image(tensor[:, 0])
            txt_feat = self._prompt_cache.get(f"clip:{prompt}")
            if txt_feat is None:
                txt_feat = self._mineclip.encode_text([prompt])
                self._prompt_cache[f"clip:{prompt}"] = txt_feat
            sim = torch.nn.functional.cosine_similarity(img_feat, txt_feat).item()
            return float(np.clip((sim + 0.1) / 0.5, 0.0, 1.0))

        ok, val = self.scheduler.try_run_spatial(_compute_clip)
        return float(val) if ok and val is not None else 0.0
