"""Body sensory telemetry, camera pose, and pure virtual HID action contracts."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class CameraPose(BaseModel):
    """Player camera world position and Minecraft-convention Euler angles."""

    model_config = ConfigDict(frozen=True)

    x: float
    y: float
    z: float
    yaw_deg: float = Field(description="Minecraft yaw in degrees (0=+Z, 90=-X, -90=+X, 180=-Z)")
    pitch_deg: float = Field(ge=-90.0, le=90.0, description="Minecraft pitch (-90=up, +90=down)")
    fov_deg: float = Field(default=70.0, gt=10.0, lt=160.0)
    near_plane: float = Field(default=0.05, gt=0.0)
    far_plane: float = Field(default=128.0, gt=1.0)


class FrameMeta(BaseModel):
    """Metadata describing a captured 640x480 RGB + metric depth frame."""

    model_config = ConfigDict(frozen=True)

    frame_id: int = Field(ge=0)
    timestamp_ns: int = Field(ge=0)
    width: int = Field(default=640, gt=0)
    height: int = Field(default=480, gt=0)
    pose: CameraPose


class BodyTelemetry(BaseModel):
    """Player-local body state permitted under strict human-like I/O boundaries."""

    model_config = ConfigDict(frozen=True)

    timestamp_ns: int = Field(ge=0)
    source: str = "body_client"
    pose: CameraPose
    health: float = Field(default=20.0, ge=0.0, le=20.0)
    max_health: float = Field(default=20.0, gt=0.0)
    hurt_time: int = Field(default=0, ge=0)
    damage_source_azimuth_deg: Optional[float] = Field(
        default=None,
        description="Relative horizontal angle [-180, 180] of incoming knockback/damage, if just hurt",
    )
    in_gui: bool = Field(
        default=False,
        description="True when a 2D menu/container/chat screen is open on the client",
    )
    hotbar_slot: int = Field(default=0, ge=0, le=8)
    on_ground: bool = True


class ActionTier(str, Enum):
    """Hierarchical motor arbitration tier that produced a HID command."""

    TIER_0_REFLEX = "tier_0_reflex"
    TIER_1_SPATIAL_ROCKET = "tier_1_spatial_rocket"
    TIER_1_SOCIAL_GAZE = "tier_1_social_gaze"
    TIER_2_SEMANTIC_STEVE = "tier_2_semantic_steve"
    GUI_PASSTHROUGH = "gui_passthrough"
    IDLE = "idle"


class HidAction(BaseModel):
    """Pure virtual mouse & keyboard action emitted at 20 Hz."""

    model_config = ConfigDict(frozen=True)

    timestamp_ns: int = Field(ge=0)
    tier: ActionTier = ActionTier.IDLE
    dx: float = Field(default=0.0, description="Relative yaw delta in degrees for this tick")
    dy: float = Field(default=0.0, description="Relative pitch delta in degrees for this tick")
    forward: bool = False
    back: bool = False
    left: bool = False
    right: bool = False
    jump: bool = False
    sneak: bool = False
    sprint: bool = False
    attack: bool = False
    use: bool = False
    escape: bool = Field(default=False, description="Inject ESC key press (e.g., emergency GUI exit)")
    inventory: bool = False
    drop: bool = False
    hotbar_slot: Optional[int] = Field(default=None, ge=0, le=8)
    reason: str = ""
