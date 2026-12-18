"""Frozen DINOv2 ViT-S/14 (21M, FP16, 2-5 Hz) spatial feature fusion into 3D voxels."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from contracts.body import CameraPose
from contracts.clock import MonotonicClock
from contracts.hf_cache import (
    is_safetensor_corruption_error as _is_safetensor_corruption_error,
    load_with_safetensor_recovery,
    purge_hf_model_cache as _purge_hf_model_cache,
)
from spatial_cortex.depth_unprojector import _camera_basis, linearize_gl_depth
from spatial_cortex.voxel_map import OCCUPIED, LocalVoxelMap

DinoBackendFn = Callable[[np.ndarray], np.ndarray]


class DinoV2SpatialEncoder:
    """Extracts 16x16x384 DINOv2 patch descriptors and anchors them into occupied voxels."""

    def __init__(
        self,
        clock: MonotonicClock,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        max_hz: float = 4.0,
        backend: Optional[DinoBackendFn] = None,
        model_loader: Optional[Callable[..., Any]] = None,
    ) -> None:
        self._clock = clock
        self.model_name = model_name
        self._min_interval_ns = int((1.0 / max_hz) * 1_000_000_000)
        self._last_run_ns: int = -10_000_000_000
        self._backend = backend
        self._model_loader = model_loader
        self._model: Any = None
        self._device: str = "cpu"

    def load(self) -> None:
        """Lazily load frozen DINOv2 ViT-S/14 in FP16 on CUDA when available."""
        if self._backend is not None or self._model is not None:
            return

        def _do_load() -> Any:
            if self._model_loader is None:
                import timm

                return timm.create_model(
                    self.model_name, pretrained=True, num_classes=0, dynamic_img_size=True
                )
            return self._model_loader(self.model_name, pretrained=True, num_classes=0)

        model = load_with_safetensor_recovery(self.model_name, _do_load)

        if hasattr(model, "parameters"):
            for p in model.parameters():
                p.requires_grad_(False)

        self._device = "cpu"
        try:
            import torch

            if torch.cuda.is_available():
                self._device = "cuda"
                model = model.to(device="cuda", dtype=torch.float16)
        except ImportError:
            pass

        if hasattr(model, "eval"):
            model.eval()
        self._model = model

    def extract_patch_features(self, rgb: np.ndarray) -> np.ndarray:
        """Return ``(16, 16, 384)`` float16 semantic patch descriptors for ``224x224`` RGB."""
        if rgb.shape[:2] != (224, 224):
            rgb_224 = np.array(Image.fromarray(rgb).resize((224, 224)), dtype=np.uint8, copy=True)
        else:
            rgb_224 = np.array(rgb, dtype=np.uint8, copy=True)

        if self._backend is not None:
            feats = self._backend(rgb_224)
            return feats.astype(np.float16, copy=False)

        self.load()
        import torch

        arr = rgb_224.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        norm = ((arr - mean) / std).transpose(2, 0, 1)[None, ...]
        tensor = torch.from_numpy(norm)
        if self._device == "cuda":
            tensor = tensor.to(device="cuda", dtype=torch.float16)

        with torch.inference_mode():
            tokens = self._model.forward_features(tensor)
            # Strip CLS (+ optional register) tokens to keep last 256 (16x16) patch tokens.
            patch_tokens = tokens[:, -256:, :].reshape(16, 16, -1)
            return patch_tokens.detach().cpu().numpy().astype(np.float16, copy=False)

    def fuse_into_voxels(
        self,
        rgb: np.ndarray,
        depth_map: np.ndarray,
        pose: CameraPose,
        voxel_map: LocalVoxelMap,
        *,
        is_raw_gl_depth: bool = False,
        max_range_m: float = 14.0,
        try_schedule_fn: Optional[Callable[..., tuple[bool, Any]]] = None,
    ) -> int:
        """Fuse DINOv2 patch descriptors into world-anchored voxels at <= max_hz."""
        now_ns = self._clock.now_ns()
        if (now_ns - self._last_run_ns) < self._min_interval_ns:
            return 0

        if try_schedule_fn is not None:
            ran, patch_grid = try_schedule_fn(self.extract_patch_features, rgb)
            if not ran or patch_grid is None:
                return 0
        else:
            patch_grid = self.extract_patch_features(rgb)

        self._last_run_ns = now_ns
        h, w = depth_map.shape[:2]
        d_map = (
            linearize_gl_depth(depth_map, pose.near_plane, pose.far_plane)
            if is_raw_gl_depth
            else depth_map
        )

        tan_half_fovy = math.tan(math.radians(pose.fov_deg) * 0.5)
        tan_half_fovx = tan_half_fovy * (w / float(h))
        forward, right, up = _camera_basis(pose.yaw_deg, pose.pitch_deg)
        origin = np.array([pose.x, pose.y, pose.z], dtype=np.float32)

        fused = 0
        for py_idx in range(16):
            sy = int((py_idx + 0.5) * h / 16.0)
            v = 1.0 - ((sy + 0.5) / h) * 2.0
            for px_idx in range(16):
                sx = int((px_idx + 0.5) * w / 16.0)
                dist = float(d_map[sy, sx])
                if not math.isfinite(dist) or dist <= 0.2 or dist >= max_range_m:
                    continue
                u = ((sx + 0.5) / w) * 2.0 - 1.0
                ray = forward + (u * tan_half_fovx) * right + (v * tan_half_fovy) * up
                wx, wy, wz = origin + ray * dist
                bx, by, bz = math.floor(wx), math.floor(wy), math.floor(wz)
                voxel_map.set_voxel_world(bx, by, bz, OCCUPIED)
                if voxel_map.update_voxel_feature_world(bx, by, bz, patch_grid[py_idx, px_idx]):
                    fused += 1
        return fused
