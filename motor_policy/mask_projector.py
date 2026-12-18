"""<0.3 ms CPU 3D-AABB -> 224x224 binary obj_mask projector for ROCKET-1."""

from __future__ import annotations

import math
import time

import numpy as np

from contracts.body import CameraPose
from contracts.spatial import MaskPrompt, VoxelTarget


def _wrap_deg(angle: float) -> float:
    """Wrap angle to ``[-180, 180]``."""
    return (angle + 180.0) % 360.0 - 180.0


def _camera_axes_tuples(
    yaw_deg: float, pitch_deg: float
) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    sin_y, cos_y = math.sin(yaw), math.cos(yaw)
    sin_p, cos_p = math.sin(pitch), math.cos(pitch)

    fx, fy, fz = -sin_y * cos_p, -sin_p, cos_y * cos_p
    # right = forward x (0, 1, 0) = (-fz, 0, fx) normalized
    r_len = math.hypot(fz, fx)
    if r_len < 1e-6:
        rx, ry, rz = -cos_y, 0.0, -sin_y
    else:
        inv_r = 1.0 / r_len
        rx, ry, rz = -fz * inv_r, 0.0, fx * inv_r
    # up = right x forward
    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    uz = rx * fy - ry * fx
    return (fx, fy, fz), (rx, ry, rz), (ux, uy, uz)


def project_target_to_mask(
    target: VoxelTarget,
    pose: CameraPose,
    timestamp_ns: int,
    width: int = 224,
    height: int = 224,
) -> tuple[np.ndarray, MaskPrompt]:
    """Project a 3D ``VoxelTarget`` AABB into a ``(height, width)`` uint8 binary mask."""
    t0 = time.perf_counter_ns()

    cx, cy, cz = target.center_xyz
    dx_w = cx - pose.x
    dy_w = cy - pose.y
    dz_w = cz - pose.z

    # Relative horizontal bearing: positive = target is to the right of camera forward.
    target_yaw = math.degrees(math.atan2(-dx_w, dz_w))
    bearing_azimuth = _wrap_deg(target_yaw - pose.yaw_deg)

    horiz_dist = math.hypot(dx_w, dz_w)
    # Minecraft pitch is +down/-up, so negate for standard elevation (+up/-down).
    target_elev = math.degrees(math.atan2(dy_w, max(1e-5, horiz_dist)))
    bearing_elevation = target_elev + pose.pitch_deg

    hx, hy, hz = target.half_extents_xyz
    (fx, fy, fz), (rx, ry, rz), (ux, uy, uz) = _camera_axes_tuples(pose.yaw_deg, pose.pitch_deg)

    # Project center and half-extent projection bounds directly (exact affine AABB projection).
    tan_half_fovy = math.tan(math.radians(pose.fov_deg) * 0.5)
    tan_half_fovx = tan_half_fovy * (width / float(height))
    inv_fx = 1.0 / tan_half_fovx
    inv_fy = 1.0 / tan_half_fovy
    near = pose.near_plane

    u_min = float(width)
    u_max = 0.0
    v_min = float(height)
    v_max = 0.0
    any_in_front = False

    for sx in (-hx, hx):
        rx_w = dx_w + sx
        for sy in (-hy, hy):
            ry_w = dy_w + sy
            for sz in (-hz, hz):
                rz_w = dz_w + sz
                zc = rx_w * fx + ry_w * fy + rz_w * fz
                if zc <= near:
                    continue
                any_in_front = True
                xc = rx_w * rx + ry_w * ry + rz_w * rz
                yc = rx_w * ux + ry_w * uy + rz_w * uz
                u = (xc / zc * inv_fx + 1.0) * 0.5 * width
                v = (1.0 - yc / zc * inv_fy) * 0.5 * height
                if u < u_min:
                    u_min = u
                if u > u_max:
                    u_max = u
                if v < v_min:
                    v_min = v
                if v > v_max:
                    v_max = v

    mask = np.zeros((height, width), dtype=np.uint8)
    if not any_in_front:
        compute_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return mask, MaskPrompt(
            timestamp_ns=timestamp_ns,
            target_id=target.target_id,
            interaction=target.interaction,
            target_in_fov=False,
            bearing_azimuth_deg=bearing_azimuth,
            bearing_elevation_deg=bearing_elevation,
            compute_ms=compute_ms,
        )

    x0 = max(0, int(math.floor(u_min)))
    y0 = max(0, int(math.floor(v_min)))
    x1 = min(width, int(math.ceil(u_max)))
    y1 = min(height, int(math.ceil(v_max)))

    if x1 <= x0 or y1 <= y0:
        compute_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return mask, MaskPrompt(
            timestamp_ns=timestamp_ns,
            target_id=target.target_id,
            interaction=target.interaction,
            target_in_fov=False,
            bearing_azimuth_deg=bearing_azimuth,
            bearing_elevation_deg=bearing_elevation,
            compute_ms=compute_ms,
        )

    mask[y0:y1, x0:x1] = 1
    coverage = float((x1 - x0) * (y1 - y0)) / float(width * height)
    compute_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
    return mask, MaskPrompt(
        timestamp_ns=timestamp_ns,
        target_id=target.target_id,
        interaction=target.interaction,
        target_in_fov=True,
        bbox_xyxy=(x0, y0, x1, y1),
        mask_coverage_ratio=coverage,
        bearing_azimuth_deg=bearing_azimuth,
        bearing_elevation_deg=bearing_elevation,
        compute_ms=compute_ms,
    )
