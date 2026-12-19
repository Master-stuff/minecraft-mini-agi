"""20 Hz ROCKET-1 spatial-mask organic policy wrapper (T4 FP16 / MineStudio)."""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Mapping, Optional

import numpy as np
from PIL import Image

from contracts.body import ActionTier, CameraPose, HidAction
from contracts.hf_cache import load_with_safetensor_recovery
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

_BUTTONS_GROUPS_ORDER: tuple[tuple[str, ...], ...] = (
    (
        "none",
        "hotbar.1",
        "hotbar.2",
        "hotbar.3",
        "hotbar.4",
        "hotbar.5",
        "hotbar.6",
        "hotbar.7",
        "hotbar.8",
        "hotbar.9",
    ),
    ("none", "forward", "back"),
    ("none", "left", "right"),
    ("none", "sprint", "sneak"),
    ("none", "use"),
    ("none", "drop"),
    ("none", "attack"),
    ("none", "jump"),
    ("none", "camera"),
)
_BUTTONS_COMBINATIONS_CACHE: Optional[list[Any]] = None


def _get_buttons_combinations() -> list[Any]:
    """Lazily build and cache MineStudio CameraHierarchicalMapping's 8641 button table."""
    global _BUTTONS_COMBINATIONS_CACHE
    if _BUTTONS_COMBINATIONS_CACHE is None:
        _BUTTONS_COMBINATIONS_CACHE = list(itertools.product(*_BUTTONS_GROUPS_ORDER)) + ["inventory"]
    return _BUTTONS_COMBINATIONS_CACHE


def _extract_first_scalar(val: Any) -> Any:
    if val is None:
        return None
    if hasattr(val, "detach"):
        val = val.detach()
    if hasattr(val, "cpu"):
        val = val.cpu()
    if hasattr(val, "numpy"):
        val = val.numpy()
    if isinstance(val, np.ndarray):
        if val.size == 0:
            return None
        return val.reshape(-1)[0].item()
    if isinstance(val, (list, tuple)):
        if not val:
            return None
        return val[0]
    return val


def _to_scalar_int(val: Any, default: int = 0) -> int:
    scalar = _extract_first_scalar(val)
    if scalar is None:
        return default
    return int(scalar)


def _to_scalar_float(val: Any, default: float = 0.0) -> float:
    scalar = _extract_first_scalar(val)
    if scalar is None:
        return default
    return float(scalar)


def _undiscretize_mu_law_bin(
    bin_idx: int,
    *,
    camera_maxval: float = 10.0,
    camera_binsize: float = 2.0,
    mu: float = 10.0,
) -> float:
    """Invert MineStudio/VPT CameraQuantizer mu-law quantization (camera_mu=10) for bin in [0..10]."""
    clipped = max(0, min(10, int(bin_idx)))
    xy = (float(clipped) * camera_binsize - camera_maxval) / camera_maxval
    if abs(xy) < 1e-12:
        return 0.0
    mag = (1.0 / mu) * ((1.0 + mu) ** abs(xy) - 1.0) * camera_maxval
    return math.copysign(mag, xy)


def _undiscretize_camera_idx(cam_idx: int) -> tuple[float, float]:
    """Decode MineStudio factored camera index [0..120] -> ``(dy, dx)`` degrees.

    Sign convention matches Minecraft: ``dy > 0`` looks down (+pitch), ``dx > 0`` turns right (+yaw).
    """
    clipped = max(0, min(120, int(cam_idx)))
    bin_y = clipped // 11
    bin_x = clipped % 11
    dy = _undiscretize_mu_law_bin(bin_y)
    dx = _undiscretize_mu_law_bin(bin_x)
    return dy, dx


def decode_minestudio_action(
    raw: Optional[Mapping[str, Any]], *, timestamp_ns: int, tier: ActionTier, reason: str
) -> HidAction:
    """Convert MineStudio factored or flat action dict into typed ``HidAction``.

    Camera convention: MineStudio/VPT ``camera`` is ``[pitch_deg, yaw_deg]`` ->
    ``HidAction(dy=pitch_deg, dx=yaw_deg)`` where ``dy > 0`` looks down and ``dx > 0`` turns right.
    """
    if not raw:
        return HidAction(timestamp_ns=timestamp_ns, tier=tier, reason=reason)

    # Factored CameraHierarchicalMapping output from MinePolicy.get_action:
    # {'camera': tensor([0..120]), 'buttons': tensor([0..8640])}
    if "buttons" in raw and "forward" not in raw:
        combos = _get_buttons_combinations()
        btn_idx = max(0, min(len(combos) - 1, _to_scalar_int(raw.get("buttons"), default=0)))
        comb = combos[btn_idx]

        hotbar_slot: Optional[int] = None
        forward = back = left = right = False
        sprint = sneak = use = drop = attack = jump = inventory = False
        camera_active = False

        if comb == "inventory":
            inventory = True
        else:
            hotbar_choice, fb, lr, ss, use_c, drop_c, atk_c, jmp_c, cam_c = comb
            if isinstance(hotbar_choice, str) and hotbar_choice.startswith("hotbar."):
                hotbar_slot = int(hotbar_choice.split(".", 1)[1]) - 1
            forward = fb == "forward"
            back = fb == "back"
            left = lr == "left"
            right = lr == "right"
            sprint = ss == "sprint"
            sneak = ss == "sneak"
            use = use_c == "use"
            drop = drop_c == "drop"
            attack = atk_c == "attack"
            jump = jmp_c == "jump"
            camera_active = cam_c == "camera"

        if camera_active and "camera" in raw:
            cam_idx = _to_scalar_int(raw.get("camera"), default=60)
            dy, dx = _undiscretize_camera_idx(cam_idx)
        else:
            dx, dy = 0.0, 0.0

        return HidAction(
            timestamp_ns=timestamp_ns,
            tier=tier,
            dx=dx,
            dy=dy,
            forward=forward,
            back=back,
            left=left,
            right=right,
            jump=jump,
            sneak=sneak,
            sprint=sprint,
            attack=attack,
            use=use,
            inventory=inventory,
            drop=drop,
            hotbar_slot=hotbar_slot,
            reason=reason,
        )

    cam = raw.get("camera", (0.0, 0.0))
    if hasattr(cam, "detach"):
        cam = cam.detach()
    if hasattr(cam, "cpu"):
        cam = cam.cpu()
    if hasattr(cam, "tolist"):
        cam = cam.tolist()
    while isinstance(cam, (list, tuple)) and len(cam) == 1 and isinstance(cam[0], (list, tuple)):
        cam = cam[0]
    if isinstance(cam, (list, tuple)) and len(cam) >= 2:
        dy = _to_scalar_float(cam[0])
        dx = _to_scalar_float(cam[1])
    else:
        dx, dy = 0.0, 0.0

    hotbar_slot = None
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
        model: Any = None,
        model_loader: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.checkpoint = checkpoint
        self.scheduler = scheduler or T4GpuScheduler()
        self._backend = backend
        self._model_loader = model_loader
        self._model: Any = model
        self._state_in: Any = None

    @property
    def _memory(self) -> Any:
        return self._state_in

    @_memory.setter
    def _memory(self, value: Any) -> None:
        self._state_in = value

    def load(self) -> None:
        """Lazily import MineStudio/Torch and load ROCKET-1 on CUDA (FP16 autocast)."""
        if self._backend is not None or self._model is not None:
            return

        def _do_load() -> Any:
            if self._model_loader is not None:
                return self._model_loader(self.checkpoint)
            import timm
            from minestudio.models import RocketPolicy

            orig_create = timm.create_model

            def _compat_create_model(model_name: Any, *args: Any, **kwargs: Any) -> Any:
                if isinstance(model_name, str) and model_name.startswith("timm/"):
                    model_name = f"hf-hub:{model_name}"
                return orig_create(model_name, *args, **kwargs)

            timm.create_model = _compat_create_model
            try:
                return RocketPolicy.from_pretrained(self.checkpoint)
            finally:
                timm.create_model = orig_create

        model = load_with_safetensor_recovery(
            self.checkpoint,
            _do_load,
            extra_repo_ids=("timm/vit_base_patch16_224.dino",),
        )
        if self.scheduler.cuda_active and hasattr(model, "to"):
            model = model.to(device="cuda")
        if hasattr(model, "eval"):
            model.eval()
        self._model = model
        self._state_in = None

    def reset_memory(self) -> None:
        self._state_in = None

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
            rgb_224 = np.array(Image.fromarray(rgb).resize((224, 224)), dtype=np.uint8, copy=True)
        else:
            rgb_224 = np.array(rgb, dtype=np.uint8, copy=True)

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
        obs = {
            "image": np.array(rgb_224, dtype=np.uint8, copy=True),
            "segment": {"obj_id": int(obj_id), "obj_mask": mask_224.astype(np.float32, copy=True)},
        }
        if self.scheduler.cuda_active:
            import torch

            with torch.inference_mode(), torch.amp.autocast(
                "cuda", dtype=torch.float16, enabled=True
            ):
                result = self._model.get_action(obs, self._state_in, input_shape="*")
            if isinstance(result, tuple) and len(result) == 2:
                action, self._state_in = result
            else:
                action = result
            return {
                k: (
                    int(v.reshape(-1)[0].item())
                    if torch.is_tensor(v) and v.numel() == 1
                    else (v.detach().cpu().numpy() if torch.is_tensor(v) else v)
                )
                for k, v in action.items()
            }

        result = self._model.get_action(obs, self._state_in, input_shape="*")
        if isinstance(result, tuple) and len(result) == 2:
            action, self._state_in = result
        else:
            action = result
        return action
