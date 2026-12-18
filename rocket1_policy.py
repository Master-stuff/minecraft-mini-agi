"""20 Hz ROCKET-1 spatial-mask organic policy wrapper (T4 FP16 / MineStudio)."""

from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from contracts.body import ActionTier, CameraPose, HidAction
from contracts.spatial import InteractionKind, MaskPrompt, VoxelTarget
from motor_policy.gpu_scheduler import T4GpuScheduler
from motor_policy.mask_projector import project_target_to_mask

INTERACTION_TO_OBJ_ID: dict[InteractionKind, int] = {
    InteractionKind.APPROACH: 0,
    InteractionKind.BREAK: 1,
    InteractionKind.INTERACT: 2,
    InteractionKind.USE: 3,
    InteractionKind.MINE: 4,
    InteractionKind.PLACE: 5,
    InteractionKind.HUNT: 6,
}

RocketBackendFn = Callable[[np.ndarray, np.ndarray, int], dict[str, Any]]

_VPT_MAPPER: Any = None
_VPT_TRANSFORMER: Any = None


def _get_vpt_converters() -> tuple[Any, Any]:
    global _VPT_MAPPER, _VPT_TRANSFORMER
    if _VPT_MAPPER is None or _VPT_TRANSFORMER is None:
        from minestudio.simulator.entry import ActionTransformer, CameraConfig, CameraHierarchicalMapping

        _VPT_MAPPER = CameraHierarchicalMapping(n_camera_bins=11)
        cfg = CameraConfig()
        kwargs = getattr(cfg, "action_transformer_kwargs", None)
        if isinstance(kwargs, dict):
            _VPT_TRANSFORMER = ActionTransformer(**kwargs)
        else:
            _VPT_TRANSFORMER = ActionTransformer(
                camera_binsize=getattr(cfg, "camera_binsize", 2),
                camera_maxval=getattr(cfg, "camera_maxval", 10),
                camera_mu=getattr(cfg, "camera_mu", 10),
                camera_quantization_scheme=getattr(cfg, "camera_quantization_scheme", "mu_law"),
            )
    return _VPT_MAPPER, _VPT_TRANSFORMER


def _to_scalar_int(val: Any) -> int:
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    arr = np.asarray(val).reshape(-1)
    return int(arr[0]) if arr.size > 0 else 0


def _maybe_expand_vpt_action(raw: dict[str, Any]) -> dict[str, Any]:
    """Expand MineStudio compressed {'buttons', 'camera'} indices into named env actions."""
    if "buttons" not in raw or "forward" in raw:
        return raw
    mapper, transformer = _get_vpt_converters()
    agent_act = {
        "buttons": np.array([_to_scalar_int(raw["buttons"])], dtype=np.int64),
        "camera": np.array([_to_scalar_int(raw.get("camera", 0))], dtype=np.int64),
    }
    factored = mapper.to_factored(agent_act)
    return transformer.policy2env(factored)


def decode_minestudio_action(
    raw: dict[str, Any], *, timestamp_ns: int, tier: ActionTier, reason: str
) -> HidAction:
    """Convert MineStudio/VPT action dict into typed ``HidAction``."""
    raw = _maybe_expand_vpt_action(raw)

    cam = raw.get("camera", (0.0, 0.0))
    if hasattr(cam, "detach"):
        cam = cam.detach().cpu().numpy()
    cam_arr = np.asarray(cam, dtype=np.float64).reshape(-1)
    if cam_arr.size >= 2:
        dy = float(cam_arr[0])
        dx = float(cam_arr[1])
    else:
        dx, dy = 0.0, 0.0

    hotbar_slot: Optional[int] = None
    for idx in range(9):
        if _to_scalar_int(raw.get(f"hotbar.{idx + 1}", 0)) > 0:
            hotbar_slot = idx
            break

    return HidAction(
        timestamp_ns=timestamp_ns,
        tier=tier,
        dx=dx,
        dy=dy,
        forward=bool(_to_scalar_int(raw.get("forward", 0))),
        back=bool(_to_scalar_int(raw.get("back", 0))),
        left=bool(_to_scalar_int(raw.get("left", 0))),
        right=bool(_to_scalar_int(raw.get("right", 0))),
        jump=bool(_to_scalar_int(raw.get("jump", 0))),
        sneak=bool(_to_scalar_int(raw.get("sneak", 0))),
        sprint=bool(_to_scalar_int(raw.get("sprint", 0))),
        attack=bool(_to_scalar_int(raw.get("attack", 0))),
        use=bool(_to_scalar_int(raw.get("use", 0))),
        inventory=bool(_to_scalar_int(raw.get("inventory", 0))),
        drop=bool(_to_scalar_int(raw.get("drop", 0))),
        hotbar_slot=hotbar_slot,
        reason=reason,
    )


class Rocket1Policy:
    """Spatial-mask conditioned ROCKET-1 policy fed by CPU 3D->2D ``mask_projector``."""

    def __init__(
        self,
        checkpoint: str = "CraftJarvis/MineStudio_ROCKET-1.12w_EMA",
        scheduler: Optional[T4GpuScheduler] = None,
        backend: Optional[RocketBackendFn] = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.scheduler = scheduler or T4GpuScheduler()
        self._backend = backend
        self._model: Any = None
        self._memory: Any = None

    def load(self) -> None:
        """Lazily import MineStudio/Torch and load ROCKET-1 on CUDA (FP16 autocast)."""
        if self._backend is not None or self._model is not None:
            return
        import timm
        from minestudio.models import RocketPolicy

        orig_create = timm.create_model

        def _compat_create_model(model_name, *args, **kwargs):
            if isinstance(model_name, str) and model_name.startswith("timm/"):
                model_name = f"hf-hub:{model_name}"
            return orig_create(model_name, *args, **kwargs)

        timm.create_model = _compat_create_model
        try:
            model = RocketPolicy.from_pretrained(self.checkpoint)
        finally:
            timm.create_model = orig_create
        if self.scheduler.cuda_active:
            model = model.to(device="cuda")
        model.eval()
        self._model = model
        self._memory = None

    def reset_memory(self) -> None:
        self._memory = None

    def predict_action(
        self,
        rgb: np.ndarray,
        target: VoxelTarget,
        pose: CameraPose,
        timestamp_ns: int,
    ) -> tuple[HidAction, MaskPrompt]:
        """Project 3D target to 224x224 binary mask and infer organic HID action."""
        mask_224, prompt = project_target_to_mask(target, pose, timestamp_ns, width=224, height=224)
        obj_id = INTERACTION_TO_OBJ_ID.get(target.interaction, 0)

        if rgb.shape[:2] != (224, 224):
            rgb_224 = np.asarray(Image.fromarray(rgb).resize((224, 224)), dtype=np.uint8)
        else:
            rgb_224 = rgb

        if self._backend is not None:
            raw = self.scheduler.run_motor(self._backend, rgb_224, mask_224, obj_id)
        else:
            self.load()
            raw = self.scheduler.run_motor(self._infer_model, rgb_224, mask_224, obj_id)

        action = decode_minestudio_action(
            raw,
            timestamp_ns=timestamp_ns,
            tier=ActionTier.TIER_1_SPATIAL_ROCKET,
            reason=f"rocket1:{target.label}:{target.interaction.value}",
        )
        return action, prompt

    def _infer_model(self, rgb_224: np.ndarray, mask_224: np.ndarray, obj_id: int) -> dict[str, Any]:
        import torch

        obs = {
            "image": rgb_224,
            "segment": {"obj_id": obj_id, "obj_mask": mask_224},
        }
        with torch.inference_mode(), torch.amp.autocast(
            "cuda", dtype=torch.float16, enabled=self.scheduler.cuda_active
        ):
            action, self._memory = self._model.get_action(obs, state_in=self._memory, input_shape="*")
        return {
            k: (
                int(v.reshape(-1)[0].item())
                if torch.is_tensor(v) and v.numel() == 1
                else (v.detach().cpu().numpy() if torch.is_tensor(v) else v)
            )
            for k, v in action.items()
        }
