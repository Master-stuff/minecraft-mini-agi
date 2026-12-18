"""3D spatial cortex, geometry bridge facts, and 2D mask prompt contracts."""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class InteractionKind(str, Enum):
    """ROCKET-1 discrete interaction prompt classes."""

    APPROACH = "approach"
    BREAK = "break"
    INTERACT = "interact"
    USE = "use"
    MINE = "mine"
    PLACE = "place"
    HUNT = "hunt"


class VoxelTarget(BaseModel):
    """3D bounding region in world coordinates for spatial-to-motor targeting."""

    model_config = ConfigDict(frozen=True)

    target_id: str
    label: str
    center_xyz: tuple[float, float, float]
    half_extents_xyz: tuple[float, float, float] = (0.5, 0.5, 0.5)
    interaction: InteractionKind = InteractionKind.APPROACH
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class GapReport(BaseModel):
    """Detected missing blocks in an enclosing shelter wall or roof."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["roof_gap", "wall_gap"]
    world_xyz: tuple[float, float, float]
    gap_cell_count: int = Field(ge=1)


class SpatialFacts(BaseModel):
    """Deterministic <2 ms CPU facts derived from the 32x32x32 local voxel grid."""

    model_config = ConfigDict(frozen=True)

    timestamp_ns: int = Field(ge=0)
    source: str = "geometry_bridge"
    enclosure_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    is_enclosed: bool = False
    floor_support_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    roof_gaps: list[GapReport] = Field(default_factory=list)
    wall_gaps: list[GapReport] = Field(default_factory=list)
    nearest_obstacle_m: float = Field(default=16.0, ge=0.0)
    displacement_2s_m: float = Field(default=0.0, ge=0.0)
    stuck_detected: bool = False
    tracked_targets: list[VoxelTarget] = Field(default_factory=list)
    compute_ms: float = Field(default=0.0, ge=0.0)


class MaskPrompt(BaseModel):
    """Metadata describing the CPU-projected 224x224 binary obj_mask for ROCKET-1."""

    model_config = ConfigDict(frozen=True)

    timestamp_ns: int = Field(ge=0)
    target_id: str
    interaction: InteractionKind
    target_in_fov: bool
    bbox_xyxy: Optional[tuple[int, int, int, int]] = None
    mask_coverage_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    bearing_azimuth_deg: float = 0.0
    bearing_elevation_deg: float = 0.0
    compute_ms: float = Field(default=0.0, ge=0.0)
