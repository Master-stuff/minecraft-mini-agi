"""Mock Simple Voice Chat (SVC) 48 kHz audio engine with barge-in latency measurement."""

from __future__ import annotations

from collections import deque

from contracts.clock import MonotonicClock
from contracts.voice import AudioFlushCmd, SpeakerBearing, VoiceActivityEvent


class MockSvcAudioEngine:
    """Simulates headless 48 kHz SVC outgoing ring buffer & isolated per-player VAD."""

    def __init__(self, clock: MonotonicClock) -> None:
        self._clock = clock
        self._outgoing_chunks: deque[bytes] = deque()
        self.is_playing: bool = False
        self.active_utterance: str = ""
        self.flush_history: list[tuple[AudioFlushCmd, float]] = []

    @property
    def buffered_chunk_count(self) -> int:
        return len(self._outgoing_chunks)

    def start_speaking(self, utterance: str, num_chunks: int = 25) -> None:
        """Queue synthetic 20 ms 48 kHz mono chunks (25 chunks = 500 ms)."""
        self._outgoing_chunks.clear()
        for _ in range(num_chunks):
            self._outgoing_chunks.append(b"\x01\x00" * 960)
        self.is_playing = True
        self.active_utterance = utterance

    def flush(self, cmd: AudioFlushCmd) -> float:
        """Hard-cancel outgoing playback immediately and return measured flush latency in ms."""
        self._outgoing_chunks.clear()
        self.is_playing = False
        self.active_utterance = ""
        latency_ms = max(0.0, (self._clock.now_ns() - cmd.timestamp_ns) / 1_000_000.0)
        self.flush_history.append((cmd, latency_ms))
        return latency_ms

    def make_player_vad_event(
        self,
        *,
        speaker_uuid: str = "player-host",
        speaker_name: str = "Host",
        azimuth_deg: float = 45.0,
        elevation_deg: float = 0.0,
        distance_m: float = 4.0,
        active: bool = True,
    ) -> VoiceActivityEvent:
        now_ns = self._clock.now_ns()
        bearing = SpeakerBearing(
            speaker_uuid=speaker_uuid,
            speaker_name=speaker_name,
            azimuth_deg=azimuth_deg,
            elevation_deg=elevation_deg,
            distance_m=distance_m,
            timestamp_ns=now_ns,
        )
        return VoiceActivityEvent(
            timestamp_ns=now_ns,
            speaker_uuid=speaker_uuid,
            active=active,
            rms_level=0.35 if active else 0.0,
            bearing=bearing,
        )
