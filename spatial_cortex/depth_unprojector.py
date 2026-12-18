"""Vectorized OpenGL linear depth -> world voxel unprojection."""

from __future__ import annotations

import math

import numpy as np

from contracts.body import CameraPose
from spatial_cortex.voxel_map import FREE, OCCUPIED, LocalVoxelMap


def _camera_basis(yaw_deg: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return orthonormal ``(forward, right, up)`` unit vectors for Minecraft Euler angles.

    Minecraft convention:
      - ``yaw=0`` -> ``(0, 0, +1)``; ``yaw=90`` -> ``(-1, 0, 0)``
      - ``pitch=0`` -> horizon; ``pitch=+90`` -> straight down ``(0, -1, 0)``
    """
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    sin_y, cos_y = math.sin(yaw), math.cos(yaw)
    sin_p, cos_p = math.sin(pitch), math.cos(pitch)
    fx, fy, fz = -sin_y * cos_p, -sin_p, cos_y * cos_p
    forward = np.array([fx, fy, fz], dtype=np.float32)

    r_len = math.hypot(fz, fx)
    if r_len < 1e-5:
        rx, ry, rz = -cos_y, 0.0, -sin_y
    else:
        inv_r = 1.0 / r_len
        rx, ry, rz = -fz * inv_r, 0.0, fx * inv_r
    right = np.array([rx, ry, rz], dtype=np.float32)
    up = np.array(
        [ry * fz - rz * fy, rz * fx - rx * fz, rx * fy - ry * fx],
        dtype=np.float32,
    )
    return forward, right, up


def linearize_gl_depth(
    raw_depth: np.ndarray, near_plane: float, far_plane: float
) -> np.ndarray:
    """Convert non-linear OpenGL depth ``[0, 1]`` into linear metric eye-space depth."""
    d = np.clip(raw_depth.astype(np.float32, copy=False), 0.0, 1.0)
    # Cancellation-free form of 2*n*f / (f + n - (2*d - 1)*(f - n))
    denom = np.maximum(1e-6, near_plane + (1.0 - d) * (far_plane - near_plane))
    return (near_plane * far_plane) / denom


def unproject_depth_to_voxels(
    depth_map: np.ndarray,
    pose: CameraPose,
    voxel_map: LocalVoxelMap,
    stride: int = 4,
    max_range_m: float = 14.0,
    *,
    is_raw_gl_depth: bool = False,
) -> int:
    """Unproject linear metric depth (or raw ``[0, 1]`` GL depth) into ``LocalVoxelMap``.

    Returns the number of occupied voxels updated.
    """
    voxel_map.recenter_if_needed((pose.x, pose.y, pose.z))
    h, w = depth_map.shape[:2]
    # Apply 2x2 subsample automatically on 640x480+ frames to hold <2 ms CPU latency.
    eff_stride = stride * 2 if h >= 480 else stride

    tan_half_fovy = math.tan(math.radians(pose.fov_deg) * 0.5)
    tan_half_fovx = tan_half_fovy * (w / float(h))
    ys = np.arange(0, h, eff_stride, dtype=np.float32)
    xs = np.arange(0, w, eff_stride, dtype=np.float32)
    u_1d = (((xs + 0.5) / w) * 2.0 - 1.0) * tan_half_fovx
    v_1d = (1.0 - ((ys + 0.5) / h) * 2.0) * tan_half_fovy

    d = depth_map[::eff_stride, ::eff_stride]
    if is_raw_gl_depth:
        d = linearize_gl_depth(d, pose.near_plane, pose.far_plane)
    else:
        d = d.astype(np.float32, copy=False)

    valid = np.isfinite(d) & (d > 0.2) & (d < max_range_m)
    if not np.any(valid):
        return 0

    forward, right, up = _camera_basis(pose.yaw_deg, pose.pitch_deg)
    # Build (ny, nx, 3) grid via broadcasting, then boolean-mask valid rays once.
    rays_grid = (
        forward[None, None, :]
        + u_1d[None, :, None] * right[None, None, :]
        + v_1d[:, None, None] * up[None, None, :]
    )
    rays = rays_grid[valid]
    d_v = d[valid][:, None]
    origin = np.array([[pose.x, pose.y, pose.z]], dtype=np.float32)

    # Carve mid-ray free space at 60% of hit distance, then mark occupied hits.
    free_pts = np.floor(origin + rays * (d_v * np.float32(0.60))).astype(np.int32)
    voxel_map.set_voxels_world_batch(free_pts, FREE)

    hit_pts = np.floor(origin + rays * d_v).astype(np.int32)
    return voxel_map.set_voxels_world_batch(hit_pts, OCCUPIED)
