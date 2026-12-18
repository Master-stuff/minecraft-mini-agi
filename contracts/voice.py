"""Simple Voice Chat (SVC) isolated audio and speaker bearing contracts."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class SpeakerBearing(BaseModel):
    """Relative direction and distance of an actively speaking player in SVC."""

    model_config = ConfigDict(frozen=True)

    speaker_uuid: str
    speaker_name: str = ""
    azimuth_deg: float = Field(description="Relative horizontal angle [-180, 180] (positive=right)")
    elevation_deg: float = Field(default=0.0, ge=-90.0, le=90.0)
    distance_m: float = Field(default=4.0, ge=0.0)
    timestamp_ns: int = Field(ge=0)
    source: str = "svc_bridge"


class VoicePcmChunk(BaseModel):
    """20 ms frame of 48 kHz mono 16-bit PCM audio from an isolated SVC player."""

    model_config = ConfigDict(frozen=True)

    timestamp_ns: int = Field(ge=0)
    speaker_uuid: str
    sample_rate_hz: int = 48000
    num_samples: int = 960
    pcm_bytes: bytes
    bearing: SpeakerBearing


class VoiceActivityEvent(BaseModel):
    """VAD transition emitted strictly from per-player SVC streams (never game SFX)."""

    model_config = ConfigDict(frozen=True)

    timestamp_ns: int = Field(ge=0)
    source: str = "svc_vad"
    speaker_uuid: str
    active: bool
    rms_level: float = Field(default=0.0, ge=0.0)
    bearing: SpeakerBearing


class AudioFlushCmd(BaseModel):
    """Hard-cancel command for outgoing SVC speech playback (<100 ms barge-in SLA)."""

    model_config = ConfigDict(frozen=True)

    timestamp_ns: int = Field(ge=0)
    reason: str
    interrupt_id: str
