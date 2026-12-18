"""Lazy FastAPI + WebSocket telemetry dashboard (0% overhead when idle, <=2 Hz when active)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Callable, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from contracts.clock import MonotonicClock, SystemMonotonicClock
from orchestrator.blackboard import Blackboard

_STATIC_HTML = Path(__file__).resolve().parent / "static" / "index.html"


class LazyDashboardServer:
    """Publishes Blackboard JSON + 2D voxel slice only when >=1 browser client is connected."""

    def __init__(
        self,
        blackboard: Blackboard,
        clock: Optional[MonotonicClock] = None,
        voxel_slice_provider: Optional[Callable[[], list[list[int]]]] = None,
        max_hz: float = 2.0,
    ) -> None:
        if max_hz <= 0:
            raise ValueError("max_hz must be positive")
        self._bb = blackboard
        self._clock = clock or SystemMonotonicClock()
        self._voxel_slice_provider = voxel_slice_provider
        self._min_interval_ns = int((1.0 / max_hz) * 1_000_000_000)
        self._last_push_ns: int = -10_000_000_000
        self._clients: set[WebSocket] = set()

        self.serialization_count: int = 0
        self.push_count: int = 0
        self.app = self._build_app()

    @property
    def client_count(self) -> int:
        return len(self._clients)

    def build_payload_if_due(self) -> Optional[str]:
        """Serialize telemetry JSON ONLY when a client is connected and rate limit allows.

        Returns ``None`` immediately with zero Blackboard/JSON work when ``client_count == 0``.
        """
        if not self._clients:
            return None

        now_ns = self._clock.now_ns()
        if (now_ns - self._last_push_ns) < self._min_interval_ns:
            return None

        self._last_push_ns = now_ns
        snap = self._bb.snapshot()
        voxel_slice = (
            self._voxel_slice_provider() if self._voxel_slice_provider is not None else None
        )
        payload = {
            "blackboard": snap.model_dump(mode="json"),
            "voxel_slice": voxel_slice,
        }
        import json

        self.serialization_count += 1
        return json.dumps(payload)

    async def broadcast_if_due(self) -> bool:
        """Broadcast latest telemetry JSON to connected WebSocket clients at <= max_hz."""
        raw = self.build_payload_if_due()
        if raw is None:
            return False

        dead: list[WebSocket] = []
        for ws in list(self._clients):
            try:
                await ws.send_text(raw)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._clients.discard(ws)

        if self._clients:
            self.push_count += 1
            return True
        return False

    def _build_app(self) -> FastAPI:
        app = FastAPI(title="Minecraft Mini-AGI Telemetry", version="0.1.0-alpha")

        @app.get("/", response_class=HTMLResponse)
        async def index() -> HTMLResponse:
            if _STATIC_HTML.exists():
                return HTMLResponse(_STATIC_HTML.read_text(encoding="utf-8"))
            return HTMLResponse("<html><body><h1>Minecraft Mini-AGI Dashboard</h1></body></html>")

        @app.get("/health")
        async def health() -> dict[str, object]:
            return {
                "status": "ok",
                "connected_clients": len(self._clients),
                "serialization_count": self.serialization_count,
                "push_count": self.push_count,
            }

        @app.websocket("/ws/telemetry")
        async def ws_telemetry(websocket: WebSocket) -> None:
            await websocket.accept()
            self._clients.add(websocket)
            try:
                # Push initial frame immediately if due, then hold connection open at <= max_hz.
                await self.broadcast_if_due()
                while True:
                    try:
                        await asyncio.wait_for(websocket.receive_text(), timeout=0.5)
                    except asyncio.TimeoutError:
                        await self.broadcast_if_due()
            except WebSocketDisconnect:
                pass
            finally:
                self._clients.discard(websocket)

        return app
