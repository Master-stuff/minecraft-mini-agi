"""Local NVMe SQLite WAL + sqlite-vec episodic store with pure-NumPy cosine-KNN fallback."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from contracts.memory import EpisodeRecord, FailureLesson, PlayerProfile


class EpisodicMemoryStore:
    """Crash-safe local SQLite episodic & vector store (never opened directly on Drive FUSE)."""

    def __init__(self, db_path: str | Path, embedding_dim: int = 512) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embedding_dim = embedding_dim
        self._lock = threading.RLock()

        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")

        self.backend_name = self._init_vector_backend()
        self._create_tables()

    def _init_vector_backend(self) -> str:
        try:
            import sqlite_vec

            self._conn.enable_load_extension(True)
            sqlite_vec.load(self._conn)
            self._conn.enable_load_extension(False)
            self._conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS episode_vecs USING vec0("
                f"episode_id TEXT PRIMARY KEY, embedding float[{self.embedding_dim}])"
            )
            return "sqlite-vec"
        except Exception:
            try:
                self._conn.enable_load_extension(False)
            except Exception:
                pass
            return "numpy-cosine"

    def _create_tables(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS episodes (
                    episode_id TEXT PRIMARY KEY,
                    timestamp_ns INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    world_xyz_json TEXT,
                    outcome TEXT NOT NULL,
                    embedding_blob BLOB,
                    metadata_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_episodes_kind ON episodes(kind);
                CREATE INDEX IF NOT EXISTS idx_episodes_ts ON episodes(timestamp_ns);

                CREATE TABLE IF NOT EXISTS failure_lessons (
                    lesson_id TEXT PRIMARY KEY,
                    timestamp_ns INTEGER NOT NULL,
                    failed_goal_prompt TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    suggested_adaptation TEXT NOT NULL,
                    spatial_context TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS player_profiles (
                    player_uuid TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    trust_score REAL NOT NULL,
                    last_seen_ns INTEGER NOT NULL,
                    notes_json TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def save_episode(self, record: EpisodeRecord) -> None:
        emb_blob: Optional[bytes] = None
        vec: Optional[np.ndarray] = None
        if record.embedding is not None:
            vec = np.asarray(record.embedding, dtype=np.float32)
            if vec.shape != (self.embedding_dim,):
                raise ValueError(
                    f"Expected embedding dim {self.embedding_dim}, got {vec.shape}"
                )
            emb_blob = vec.tobytes()

        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO episodes
                (episode_id, timestamp_ns, kind, summary, world_xyz_json, outcome, embedding_blob, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.episode_id,
                    record.timestamp_ns,
                    record.kind,
                    record.summary,
                    json.dumps(list(record.world_xyz)) if record.world_xyz is not None else None,
                    record.outcome,
                    emb_blob,
                    json.dumps(record.metadata),
                ),
            )
            if vec is not None and self.backend_name == "sqlite-vec":
                self._conn.execute(
                    "INSERT OR REPLACE INTO episode_vecs (episode_id, embedding) VALUES (?, ?)",
                    (record.episode_id, emb_blob),
                )
            self._conn.commit()

    def _row_to_episode(self, row: sqlite3.Row) -> EpisodeRecord:
        xyz_raw = json.loads(row["world_xyz_json"]) if row["world_xyz_json"] else None
        xyz = (float(xyz_raw[0]), float(xyz_raw[1]), float(xyz_raw[2])) if xyz_raw else None
        emb_blob = row["embedding_blob"]
        emb = np.frombuffer(emb_blob, dtype=np.float32).tolist() if emb_blob else None
        return EpisodeRecord(
            episode_id=row["episode_id"],
            timestamp_ns=int(row["timestamp_ns"]),
            kind=row["kind"],
            summary=row["summary"],
            world_xyz=xyz,
            outcome=row["outcome"],
            embedding=emb,
            metadata=json.loads(row["metadata_json"]),
        )

    def search_episodes_vector(
        self,
        query_embedding: list[float] | np.ndarray,
        *,
        limit: int = 5,
        kind: Optional[str] = None,
    ) -> list[tuple[EpisodeRecord, float]]:
        """Return top-k ``(EpisodeRecord, cosine_similarity)`` pairs."""
        q = np.asarray(query_embedding, dtype=np.float32)
        if q.shape != (self.embedding_dim,):
            raise ValueError(f"Expected query dim {self.embedding_dim}, got {q.shape}")
        q_norm = float(np.linalg.norm(q))
        if q_norm < 1e-8:
            return []
        q_unit = q / q_norm

        with self._lock:
            if kind is not None:
                rows = self._conn.execute(
                    "SELECT * FROM episodes WHERE embedding_blob IS NOT NULL AND kind = ?",
                    (kind,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM episodes WHERE embedding_blob IS NOT NULL"
                ).fetchall()

        if not rows:
            return []

        mat = np.stack([np.frombuffer(r["embedding_blob"], dtype=np.float32) for r in rows], axis=0)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        sims = (mat / norms) @ q_unit

        top_idx = np.argsort(-sims)[:limit]
        return [(self._row_to_episode(rows[int(i)]), float(sims[int(i)])) for i in top_idx]

    def search_episodes_text(self, query: str, limit: int = 5) -> list[EpisodeRecord]:
        like = f"%{query.strip()}%"
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT * FROM episodes
                WHERE summary LIKE ? OR kind LIKE ? OR outcome LIKE ?
                ORDER BY timestamp_ns DESC
                LIMIT ?
                """,
                (like, like, like, limit),
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def list_episodes(self, *, kind: Optional[str] = None, limit: int = 100) -> list[EpisodeRecord]:
        with self._lock:
            if kind is not None:
                rows = self._conn.execute(
                    "SELECT * FROM episodes WHERE kind = ? ORDER BY timestamp_ns DESC LIMIT ?",
                    (kind, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM episodes ORDER BY timestamp_ns DESC LIMIT ?", (limit,)
                ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def episode_count(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) AS c FROM episodes").fetchone()
            return int(row["c"]) if row else 0

    def save_failure_lesson(self, lesson: FailureLesson) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO failure_lessons
                (lesson_id, timestamp_ns, failed_goal_prompt, reason, suggested_adaptation, spatial_context)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    lesson.lesson_id,
                    lesson.timestamp_ns,
                    lesson.failed_goal_prompt,
                    lesson.reason,
                    lesson.suggested_adaptation,
                    lesson.spatial_context,
                ),
            )
            self._conn.commit()

    def find_lessons_for_goal(self, goal_prompt: str, limit: int = 3) -> list[FailureLesson]:
        tokens = [t.strip().lower() for t in goal_prompt.split() if len(t.strip()) >= 3]
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM failure_lessons ORDER BY timestamp_ns DESC LIMIT 50"
            ).fetchall()

        lessons: list[FailureLesson] = []
        for r in rows:
            haystack = f"{r['failed_goal_prompt']} {r['reason']}".lower()
            if not tokens or any(tok in haystack for tok in tokens):
                lessons.append(
                    FailureLesson(
                        lesson_id=r["lesson_id"],
                        timestamp_ns=int(r["timestamp_ns"]),
                        failed_goal_prompt=r["failed_goal_prompt"],
                        reason=r["reason"],
                        suggested_adaptation=r["suggested_adaptation"],
                        spatial_context=r["spatial_context"],
                    )
                )
            if len(lessons) >= limit:
                break
        return lessons

    def upsert_player(self, profile: PlayerProfile) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO player_profiles
                (player_uuid, display_name, trust_score, last_seen_ns, notes_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    profile.player_uuid,
                    profile.display_name,
                    profile.trust_score,
                    profile.last_seen_ns,
                    json.dumps(profile.notes),
                ),
            )
            self._conn.commit()

    def get_player(self, player_uuid: str) -> Optional[PlayerProfile]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM player_profiles WHERE player_uuid = ?", (player_uuid,)
            ).fetchone()
        if row is None:
            return None
        return PlayerProfile(
            player_uuid=row["player_uuid"],
            display_name=row["display_name"],
            trust_score=float(row["trust_score"]),
            last_seen_ns=int(row["last_seen_ns"]),
            notes=json.loads(row["notes_json"]),
        )

    def create_consistent_backup(self, dst_path: Path) -> None:
        """Create an online WAL-safe consistent snapshot using ``sqlite3.Connection.backup``."""
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            dst_conn = sqlite3.connect(str(dst_path))
            try:
                self._conn.backup(dst_conn)
            finally:
                dst_conn.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
