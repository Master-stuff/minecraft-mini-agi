"""World-anchored 32x32x32 local 3D voxel occupancy map for object permanence."""

from __future__ import annotations

import math

import numpy as np

UNKNOWN: int = 0
FREE: int = 1
OCCUPIED: int = 2


class LocalVoxelMap:
    """Rolling 32x32x32 integer-block grid anchored in world coordinates."""

    def __init__(self, grid_size: int = 32, resolution_m: float = 1.0) -> None:
        self.grid_size = grid_size
        self.resolution_m = resolution_m
        self.grid = np.zeros((grid_size, grid_size, grid_size), dtype=np.uint8)
        self.origin_xyz: tuple[int, int, int] = (
            -grid_size // 2,
            64 - grid_size // 2,
            -grid_size // 2,
        )
        self._initialized = False
        self._features: dict[tuple[int, int, int], np.ndarray] = {}

    def recenter_if_needed(self, player_xyz: tuple[float, float, float], recenter_threshold: int = 4) -> None:
        """Shift existing voxels when the player drifts away from grid center."""
        px, py, pz = (math.floor(player_xyz[0]), math.floor(player_xyz[1]), math.floor(player_xyz[2]))
        half = self.grid_size // 2
        target_origin = (px - half, py - half, pz - half)

        if not self._initialized:
            self.origin_xyz = target_origin
            self._initialized = True
            return

        dx = target_origin[0] - self.origin_xyz[0]
        dy = target_origin[1] - self.origin_xyz[1]
        dz = target_origin[2] - self.origin_xyz[2]
        if max(abs(dx), abs(dy), abs(dz)) < recenter_threshold:
            return

        if max(abs(dx), abs(dy), abs(dz)) >= self.grid_size:
            self.grid.fill(UNKNOWN)
            self.origin_xyz = target_origin
            return

        new_grid = np.zeros_like(self.grid)
        n = self.grid_size
        sx0, sx1 = max(0, dx), min(n, n + dx)
        sy0, sy1 = max(0, dy), min(n, n + dy)
        sz0, sz1 = max(0, dz), min(n, n + dz)

        dx0, dx1 = sx0 - dx, sx1 - dx
        dy0, dy1 = sy0 - dy, sy1 - dy
        dz0, dz1 = sz0 - dz, sz1 - dz

        if sx1 > sx0 and sy1 > sy0 and sz1 > sz0:
            new_grid[dx0:dx1, dy0:dy1, dz0:dz1] = self.grid[sx0:sx1, sy0:sy1, sz0:sz1]
        self.grid = new_grid
        self.origin_xyz = target_origin
        ox, oy, oz = target_origin
        self._features = {
            k: v
            for k, v in self._features.items()
            if ox <= k[0] < ox + n and oy <= k[1] < oy + n and oz <= k[2] < oz + n
        }

    def world_to_grid(self, x: int, y: int, z: int) -> tuple[int, int, int] | None:
        """Convert integer world block coordinates to local grid indices if inside bounds."""
        gx = x - self.origin_xyz[0]
        gy = y - self.origin_xyz[1]
        gz = z - self.origin_xyz[2]
        n = self.grid_size
        if 0 <= gx < n and 0 <= gy < n and 0 <= gz < n:
            return gx, gy, gz
        return None

    def set_voxel_world(self, x: int, y: int, z: int, value: int) -> bool:
        """Set a single world block occupancy value if inside bounds."""
        idx = self.world_to_grid(x, y, z)
        if idx is None:
            return False
        self.grid[idx] = value
        return True

    def set_voxels_world_batch(self, world_ijk: np.ndarray, value: int) -> int:
        """Vectorized batch update for ``(N, 3)`` integer world coordinates."""
        if world_ijk.size == 0:
            return 0
        ox, oy, oz = self.origin_xyz
        n = self.grid_size
        gx = world_ijk[:, 0] - ox
        gy = world_ijk[:, 1] - oy
        gz = world_ijk[:, 2] - oz
        mask = (gx >= 0) & (gx < n) & (gy >= 0) & (gy < n) & (gz >= 0) & (gz < n)
        if not np.any(mask):
            return 0
        self.grid[gx[mask], gy[mask], gz[mask]] = value
        return int(np.count_nonzero(mask))

    def get_voxel_world(self, x: int, y: int, z: int) -> int:
        """Read occupancy at world coordinates (returns UNKNOWN outside bounds)."""
        idx = self.world_to_grid(x, y, z)
        if idx is None:
            return UNKNOWN
        return int(self.grid[idx])

    def get_slice_2d(self, y_world: int) -> list[list[int]]:
        """Return a 32x32 horizontal slice ``[z][x]`` at ``y_world`` for dashboard display."""
        gy = y_world - self.origin_xyz[1]
        if gy < 0 or gy >= self.grid_size:
            return [[UNKNOWN] * self.grid_size for _ in range(self.grid_size)]
        return self.grid[:, gy, :].T.tolist()

    def update_voxel_feature_world(self, x: int, y: int, z: int, feature: np.ndarray) -> bool:
        """Fuse a float16 semantic feature descriptor into an in-bounds world voxel."""
        if self.world_to_grid(x, y, z) is None:
            return False
        key = (x, y, z)
        feat16 = feature.astype(np.float16, copy=False)
        existing = self._features.get(key)
        if existing is None:
            self._features[key] = feat16.copy()
        else:
            # Exponential moving average keeps per-voxel feature memory bounded.
            self._features[key] = (0.7 * existing.astype(np.float32) + 0.3 * feat16.astype(np.float32)).astype(
                np.float16
            )
        return True

    def get_voxel_feature_world(self, x: int, y: int, z: int) -> np.ndarray | None:
        """Return fused semantic feature vector for a world voxel if present."""
        return self._features.get((x, y, z))

    @property
    def featured_voxel_count(self) -> int:
        return len(self._features)
