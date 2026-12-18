"""Tests for crash-safe Drive sync, KNN retrieval (NumPy fallback), curator, and adaptation."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from contracts import EpisodeRecord, GoalMode, GoalStatus, ManualClock, MotorGoal, PlayerProfile, SpatialFacts
from memory import AsyncMemoryCurator, AtomicDriveSync, EpisodicMemoryStore, TrialAndErrorAdapter


def _unit_vec(idx: int, dim: int = 512) -> list[float]:
    v = np.zeros(dim, dtype=np.float32)
    v[idx] = 1.0
    return v.tolist()


def test_memory_store_knn_text_and_player_profiles(tmp_path: Path) -> None:
    db_path = tmp_path / "local" / "memory.db"
    store = EpisodicMemoryStore(db_path, embedding_dim=512)
    try:
        store.save_episode(
            EpisodeRecord(
                episode_id="ep-tree",
                timestamp_ns=100,
                kind="success",
                summary="Chopped birch tree in forest",
                world_xyz=(10.0, 64.0, -4.0),
                outcome="completed",
                embedding=_unit_vec(3),
            )
        )
        store.save_episode(
            EpisodeRecord(
                episode_id="ep-lava",
                timestamp_ns=200,
                kind="failure",
                summary="Fell near lava cave",
                world_xyz=(-5.0, 12.0, 8.0),
                outcome="failed_stuck",
                embedding=_unit_vec(9),
            )
        )

        hits = store.search_episodes_vector(_unit_vec(9), limit=2)
        assert len(hits) == 2
        assert hits[0][0].episode_id == "ep-lava"
        assert hits[0][1] > 0.99

        text_hits = store.search_episodes_text("birch")
        assert len(text_hits) == 1 and text_hits[0].episode_id == "ep-tree"

        store.upsert_player(PlayerProfile(player_uuid="u-1", display_name="Owner", trust_score=0.95, notes=["builder"]))
        loaded = store.get_player("u-1")
        assert loaded is not None and loaded.display_name == "Owner" and loaded.trust_score == 0.95
    finally:
        store.close()


def test_atomic_drive_sync_rotation_and_corrupt_primary_recovery(tmp_path: Path) -> None:
    local_db = tmp_path / "nvme" / "memory.db"
    drive_dir = tmp_path / "drive"

    store = EpisodicMemoryStore(local_db)
    sync = AtomicDriveSync(local_db, drive_dir)
    sync.attach_store(store)

    store.save_episode(
        EpisodeRecord(episode_id="ep-1", timestamp_ns=100, kind="note", summary="First base")
    )
    sync.sync_now()
    assert sync.primary_remote.exists()

    # Second sync rotates v1 into .prev and writes v2 atomically.
    store.save_episode(
        EpisodeRecord(episode_id="ep-2", timestamp_ns=200, kind="note", summary="Added roof")
    )
    sync.sync_now()
    assert sync.prev_remote.exists()
    store.close()

    # Simulate catastrophic Drive FUSE corruption of primary memory.db + wipe local NVMe.
    sync.primary_remote.write_bytes(b"CORRUPTED_BYTES_NOT_SQLITE" * 20)
    local_db.unlink()

    restored_from = sync.restore_on_startup()
    assert restored_from == "backup_prev"

    recovered = EpisodicMemoryStore(local_db)
    try:
        assert recovered.episode_count() >= 1
        assert len(recovered.search_episodes_text("First base")) == 1
    finally:
        recovered.close()


def test_curator_and_trial_and_error_adaptation(tmp_path: Path) -> None:
    clock = ManualClock()
    store = EpisodicMemoryStore(tmp_path / "mem.db")
    try:
        adapter = TrialAndErrorAdapter(store, clock)
        assert adapter.record_progress("g1", 0.1) == "improving"
        for s in (0.12, 0.12, 0.11, 0.12):
            trend = adapter.record_progress("g1", s)
        assert trend == "stalled"

        stuck_goal = MotorGoal(
            goal_id="g-wall",
            text_prompt="walk to chest",
            mode=GoalMode.SEMANTIC_STEVE,
            status=GoalStatus.FAILED_STUCK,
            status_reason="Displacement 0.05m < threshold",
            created_ns=100,
            updated_ns=200,
        )
        facts = SpatialFacts(timestamp_ns=200, nearest_obstacle_m=0.8, stuck_detected=True)
        lesson = adapter.handle_goal_outcome(stuck_goal, world_xyz=(1.0, 64.0, 1.0), spatial_facts=facts)
        assert lesson is not None
        assert "Obstacle blocking path" in lesson.suggested_adaptation

        # Add duplicate failure episodes -> AsyncMemoryCurator consolidates into a curated lesson.
        for i in range(2):
            store.save_episode(
                EpisodeRecord(
                    episode_id=f"dup-{i}",
                    timestamp_ns=300 + i,
                    kind="failure",
                    summary="Stuck on pillar",
                    outcome="failed_stuck",
                    metadata={"goal_prompt": "patch roof gap", "reason": "too high"},
                )
            )
        curator = AsyncMemoryCurator(store, clock)
        created = curator.curate_once()
        assert created == 1
        hints = adapter.get_adaptation_hints("patch roof gap")
        assert len(hints) == 1 and "too high" in hints[0]
    finally:
        store.close()
