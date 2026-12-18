"""Stateful streaming FIR PCM resamplers (48 kHz <-> 16 kHz / 24 kHz) with zero chunk clicks."""

from __future__ import annotations

import numpy as np
from scipy.signal import firwin, lfilter


def _clip_int16(samples: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(samples), -32768, 32767).astype(np.int16)


class StatefulDownsampler48To16:
    """Anti-aliased 3:1 streaming downsampler (48 kHz -> 16 kHz) preserving FIR filter state."""

    def __init__(self, num_taps: int = 63, cutoff_norm: float = 0.30) -> None:
        self._h = firwin(num_taps, cutoff=cutoff_norm, window="hann").astype(np.float64)
        self._zi = np.zeros(num_taps - 1, dtype=np.float64)
        self._phase = 0

    def reset(self) -> None:
        """Clear filter delay line and decimation phase."""
        self._zi.fill(0.0)
        self._phase = 0

    def process(self, pcm48: np.ndarray) -> np.ndarray:
        """Resample a chunk of 48 kHz int16 mono samples to 16 kHz int16."""
        if pcm48.size == 0:
            return np.empty(0, dtype=np.int16)
        x = pcm48.astype(np.float64, copy=False)
        y, self._zi = lfilter(self._h, 1.0, x, zi=self._zi)
        out = y[self._phase :: 3]
        self._phase = (self._phase - len(y)) % 3
        return _clip_int16(out)

    def process_bytes(self, pcm48_bytes: bytes) -> bytes:
        samples = np.frombuffer(pcm48_bytes, dtype="<i2")
        return self.process(samples).tobytes()


class StatefulUpsampler24To48:
    """Anti-imaged 1:2 streaming upsampler (24 kHz -> 48 kHz) preserving FIR filter state."""

    def __init__(self, num_taps: int = 63, cutoff_norm: float = 0.45) -> None:
        # Factor-of-2 zero insertion halves amplitude; multiply taps by 2.0 for unity DC gain.
        self._h = (2.0 * firwin(num_taps, cutoff=cutoff_norm, window="hann")).astype(np.float64)
        self._zi = np.zeros(num_taps - 1, dtype=np.float64)

    def reset(self) -> None:
        """Clear filter delay line (e.g., on <100 ms barge-in audio flush)."""
        self._zi.fill(0.0)

    def process(self, pcm24: np.ndarray) -> np.ndarray:
        """Resample a chunk of 24 kHz int16 mono samples to 48 kHz int16."""
        if pcm24.size == 0:
            return np.empty(0, dtype=np.int16)
        up = np.zeros(pcm24.size * 2, dtype=np.float64)
        up[0::2] = pcm24.astype(np.float64, copy=False)
        y, self._zi = lfilter(self._h, 1.0, up, zi=self._zi)
        return _clip_int16(y)

    def process_bytes(self, pcm24_bytes: bytes) -> bytes:
        samples = np.frombuffer(pcm24_bytes, dtype="<i2")
        return self.process(samples).tobytes()
