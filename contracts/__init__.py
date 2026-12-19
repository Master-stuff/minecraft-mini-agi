"""Typed contracts shared across all Minecraft Mini-AGI packages."""

from contracts.blackboard import BlackboardSnapshot, LoopLatencyMetrics
from contracts.body import ActionTier, BodyTelemetry, CameraPose, FrameMeta, HidAction
from contracts.clock import ManualClock, MonotonicClock, SystemMonotonicClock
from contracts.goals import ExecutionPlan, GoalMode, GoalStatus, MotorGoal, PlanStep
from contracts.hf_cache import (
    is_safetensor_corruption_error,
    is_valid_safetensors_file,
    load_with_safetensor_recovery,
    purge_corrupted_safetensors,
    purge_hf_model_cache,
)
from contracts.interrupts import InterruptKind, InterruptSeverity, UrgentInterrupt
from contracts.ipc import (
    DEPTH_BYTES,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    IPC_MSG_HEADER_SIZE,
    RGB_BYTES,
    SHM_SLOT_COUNT,
    SLOT_HEADER_SIZE,
    SLOT_STRIDE_BYTES,
    IpcMsgType,
    SlotHeader,
    pack_ipc_message,
    pack_slot_header,
    unpack_ipc_header,
    unpack_slot_header,
)
from contracts.memory import EpisodeRecord, FailureLesson, PlayerProfile
from contracts.spatial import GapReport, InteractionKind, MaskPrompt, SpatialFacts, VoxelTarget
from contracts.voice import AudioFlushCmd, SpeakerBearing, VoiceActivityEvent, VoicePcmChunk

__all__ = [
    "ActionTier",
    "AudioFlushCmd",
    "BlackboardSnapshot",
    "BodyTelemetry",
    "CameraPose",
    "DEPTH_BYTES",
    "EpisodeRecord",
    "ExecutionPlan",
    "FRAME_HEIGHT",
    "FRAME_WIDTH",
    "FailureLesson",
    "FrameMeta",
    "GapReport",
    "GoalMode",
    "GoalStatus",
    "HidAction",
    "IPC_MSG_HEADER_SIZE",
    "InteractionKind",
    "InterruptKind",
    "InterruptSeverity",
    "IpcMsgType",
    "LoopLatencyMetrics",
    "ManualClock",
    "MaskPrompt",
    "MonotonicClock",
    "MotorGoal",
    "PlanStep",
    "PlayerProfile",
    "RGB_BYTES",
    "SHM_SLOT_COUNT",
    "SLOT_HEADER_SIZE",
    "SLOT_STRIDE_BYTES",
    "SlotHeader",
    "SpatialFacts",
    "SpeakerBearing",
    "SystemMonotonicClock",
    "UrgentInterrupt",
    "VoiceActivityEvent",
    "VoicePcmChunk",
    "VoxelTarget",
    "is_safetensor_corruption_error",
    "is_valid_safetensors_file",
    "load_with_safetensor_recovery",
    "pack_ipc_message",
    "pack_slot_header",
    "purge_corrupted_safetensors",
    "purge_hf_model_cache",
    "unpack_ipc_header",
    "unpack_slot_header",
]
