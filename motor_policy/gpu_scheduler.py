"""CUDA stream priority scheduler & non-blocking backpressure for NVIDIA T4 (sm_75)."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Callable, Optional


class T4GpuScheduler:
    """Manages priority=-1 motor_stream vs priority=0 spatial_stream with zero global syncs."""

    def __init__(self, vram_ceiling_mb: float = 11264.0, force_cpu: bool = False) -> None:
        self.vram_ceiling_mb = vram_ceiling_mb
        self.force_cpu = force_cpu
        self._initialized = False
        self._torch: Any = None
        self._cuda_available = False
        self._motor_stream: Any = None
        self._spatial_stream: Any = None
        self._spatial_done_event: Any = None
        self._mock_spatial_busy: bool = False
        self.spatial_frames_dropped: int = 0

    def _ensure_init(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        if self.force_cpu:
            return
        try:
            import torch

            self._torch = torch
            self._cuda_available = bool(torch.cuda.is_available())
            if self._cuda_available:
                # Turing sm_75 lacks FlashAttention-2 (sm_80+) and native bfloat16.
                if hasattr(torch.backends.cuda, "enable_flash_sdp"):
                    torch.backends.cuda.enable_flash_sdp(False)
                self._motor_stream = torch.cuda.Stream(priority=-1)
                self._spatial_stream = torch.cuda.Stream(priority=0)
                self._spatial_done_event = torch.cuda.Event(enable_timing=False)
                self._spatial_done_event.record(self._spatial_stream)
        except ImportError:
            self._torch = None
            self._cuda_available = False

    @property
    def cuda_active(self) -> bool:
        self._ensure_init()
        return self._cuda_available

    @property
    def dtype_name(self) -> str:
        return "float16" if self.cuda_active else "float32"

    def set_mock_spatial_busy(self, busy: bool) -> None:
        """Test hook to simulate an in-flight GPU spatial kernel under zero-GPU unit tests."""
        self._mock_spatial_busy = busy

    def run_motor(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Execute a 20 Hz motor step on the highest-priority stream with zero global sync."""
        self._ensure_init()
        if self._torch is None:
            return fn(*args, **kwargs)
        stream_ctx = (
            self._torch.cuda.stream(self._motor_stream)
            if self._cuda_available and self._motor_stream is not None
            else nullcontext()
        )
        with self._torch.inference_mode(), stream_ctx:
            if self._cuda_available:
                with self._torch.amp.autocast("cuda", dtype=self._torch.float16):
                    return fn(*args, **kwargs)
            return fn(*args, **kwargs)

    def try_run_spatial(
        self, fn: Callable[..., Any], *args: Any, **kwargs: Any
    ) -> tuple[bool, Any]:
        """Dispatch spatial work ONLY if spatial_stream is idle; otherwise drop frame."""
        self._ensure_init()
        if self._mock_spatial_busy:
            self.spatial_frames_dropped += 1
            return False, None

        if self._cuda_available and self._spatial_done_event is not None:
            if not self._spatial_done_event.query():
                self.spatial_frames_dropped += 1
                return False, None
            with self._torch.inference_mode(), self._torch.cuda.stream(self._spatial_stream):
                result = fn(*args, **kwargs)
                self._spatial_done_event.record(self._spatial_stream)
                return True, result

        if self._torch is not None:
            with self._torch.inference_mode():
                return True, fn(*args, **kwargs)
        return True, fn(*args, **kwargs)

    def vram_stats_mb(self) -> tuple[float, float]:
        """Return ``(vram_allocated_mb, vram_reserved_mb)`` safely on GPU or CPU."""
        self._ensure_init()
        if not self._cuda_available or self._torch is None:
            return 0.0, 0.0
        alloc = self._torch.cuda.memory_allocated() / (1024.0 * 1024.0)
        resv = self._torch.cuda.memory_reserved() / (1024.0 * 1024.0)
        return float(alloc), float(resv)

    def within_vram_budget(self) -> bool:
        _, reserved_mb = self.vram_stats_mb()
        return reserved_mb < self.vram_ceiling_mb
