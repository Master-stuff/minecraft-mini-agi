"""Monotonic clock abstraction for real-time and deterministic mock execution."""

from __future__ import annotations

import threading
import time
from typing import Protocol, runtime_checkable


@runtime_checkable
class MonotonicClock(Protocol):
    """Protocol providing strictly non-decreasing monotonic nanosecond timestamps."""

    def now_ns(self) -> int:
        """Return current monotonic timestamp in nanoseconds."""
        ...


class SystemMonotonicClock:
    """Production clock backed by ``time.monotonic_ns()``."""

    def now_ns(self) -> int:
        return time.monotonic_ns()


class ManualClock:
    """Deterministic thread-safe clock for zero-GPU unit and edge-case tests."""

    def __init__(self, start_ns: int = 1_000_000_000) -> None:
        if start_ns < 0:
            raise ValueError("start_ns must be non-negative")
        self._now_ns = start_ns
        self._lock = threading.Lock()

    def now_ns(self) -> int:
        with self._lock:
            return self._now_ns

    def advance_ns(self, delta_ns: int) -> int:
        """Advance the clock forward by ``delta_ns`` nanoseconds."""
        if delta_ns < 0:
            raise ValueError("MonotonicClock cannot move backwards")
        with self._lock:
            self._now_ns += delta_ns
            return self._now_ns

    def advance_ms(self, delta_ms: float) -> int:
        """Advance the clock forward by ``delta_ms`` milliseconds."""
        return self.advance_ns(int(round(delta_ms * 1_000_000)))

    def advance_s(self, delta_s: float) -> int:
        """Advance the clock forward by ``delta_s`` seconds."""
        return self.advance_ns(int(round(delta_s * 1_000_000_000)))
