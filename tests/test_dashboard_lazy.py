"""Tests verifying lazy dashboard 0% idle overhead and <=2 Hz connected push rate."""

from __future__ import annotations

from fastapi.testclient import TestClient

from contracts import ManualClock
from dashboard import LazyDashboardServer
from orchestrator import Blackboard
from spatial_cortex import LocalVoxelMap


def test_lazy_dashboard_zero_overhead_when_disconnected() -> None:
    clock = ManualClock()
    bb = Blackboard(clock)
    voxel_map = LocalVoxelMap()
    server = LazyDashboardServer(
        bb,
        clock=clock,
        voxel_slice_provider=lambda: voxel_map.get_slice_2d(64),
        max_hz=2.0,
    )

    for _ in range(100):
        clock.advance_ms(50)
        assert server.build_payload_if_due() is None

    assert server.client_count == 0
    assert server.serialization_count == 0
    assert server.push_count == 0


async def test_lazy_dashboard_rate_limited_and_serves_http_and_ws() -> None:
    clock = ManualClock(start_ns=10_000_000_000)
    bb = Blackboard(clock)
    voxel_map = LocalVoxelMap()
    server = LazyDashboardServer(
        bb,
        clock=clock,
        voxel_slice_provider=lambda: voxel_map.get_slice_2d(64),
        max_hz=2.0,
    )

    client = TestClient(server.app)
    resp_home = client.get("/")
    assert resp_home.status_code == 200
    assert "Minecraft Mini-AGI" in resp_home.text

    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["serialization_count"] == 0

    with client.websocket_connect("/ws/telemetry") as ws:
        initial = ws.receive_json()
        assert "blackboard" in initial
        assert len(initial["voxel_slice"]) == 32

        # Over 2.0 seconds of simulated 50 ms ticks (40 ticks) at max_hz=2.0,
        # at most 4 additional broadcasts should occur (total <= 5).
        baseline_ser = server.serialization_count
        sent_count = 0
        for _ in range(40):
            clock.advance_ms(50)
            if server.build_payload_if_due() is not None:
                sent_count += 1
        assert sent_count == 4
        assert server.serialization_count == baseline_ser + 4

    assert server.client_count == 0
