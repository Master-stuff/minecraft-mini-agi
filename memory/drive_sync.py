"""Crash-safe atomic Google Drive synchronization for local SQLite episodic memory."""

from __future__ import annotations

import asyncio
import atexit
import os
import shutil
import signal
import sqlite3
from pathlib import Path
from typing import Optional

from memory.store import EpisodicMemoryStore


class AtomicDriveSync:
    """Safely restores and snapshots local NVMe SQLite DBs to mounted Google Drive."""

    def __init__(
        self,
        local_db_path: str | Path,
        remote_dir: str | Path,
        *,
        interval_s: float = 180.0,
    ) -> None:
        self.local_db_path = Path(local_db_path)
        self.remote_dir = Path(remote_dir)
        self.interval_s = interval_s
        self.primary_remote = self.remote_dir / "memory.db"
        self.prev_remote = self.remote_dir / "memory.db.prev"
        self.tmp_remote = self.remote_dir / "memory.db.tmp"
        self._store_ref: Optional[EpisodicMemoryStore] = None
        self._hooks_registered = False

    def attach_store(self, store: EpisodicMemoryStore) -> None:
        self._store_ref = store

    @staticmethod
    def verify_sqlite_integrity(db_path: Path) -> bool:
        """Return True iff ``db_path`` exists, is non-empty, and passes ``PRAGMA integrity_check``."""
        if not db_path.exists() or db_path.stat().st_size == 0:
            return False
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            try:
                row = conn.execute("PRAGMA integrity_check;").fetchone()
                return bool(row is not None and str(row[0]).lower() == "ok")
            finally:
                conn.close()
        except sqlite3.DatabaseError:
            return False

    def restore_on_startup(self) -> str:
        """Restore local DB from primary Drive backup, falling back to ``.prev`` if corrupt."""
        self.local_db_path.parent.mkdir(parents=True, exist_ok=True)
        for source, label in ((self.primary_remote, "primary"), (self.prev_remote, "backup_prev")):
            if self.verify_sqlite_integrity(source):
                tmp_local = self.local_db_path.with_suffix(".restore.tmp")
                shutil.copy2(source, tmp_local)
                if self.verify_sqlite_integrity(tmp_local):
                    os.replace(tmp_local, self.local_db_path)
                    return label
                tmp_local.unlink(missing_ok=True)
        return "fresh"

    def sync_now(self, store: Optional[EpisodicMemoryStore] = None) -> Path:
        """Take an online WAL-safe snapshot and atomically replace remote ``memory.db``."""
        active_store = store or self._store_ref
        self.remote_dir.mkdir(parents=True, exist_ok=True)
        snapshot_local = self.local_db_path.with_suffix(".snapshot.db")

        if active_store is not None:
            active_store.create_consistent_backup(snapshot_local)
        else:
            src_conn = sqlite3.connect(str(self.local_db_path))
            dst_conn = sqlite3.connect(str(snapshot_local))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
                src_conn.close()

        if not self.verify_sqlite_integrity(snapshot_local):
            raise RuntimeError(f"Local snapshot failed integrity check: {snapshot_local}")

        shutil.copy2(snapshot_local, self.tmp_remote)
        if not self.verify_sqlite_integrity(self.tmp_remote):
            self.tmp_remote.unlink(missing_ok=True)
            raise RuntimeError(f"Remote temp snapshot failed integrity check: {self.tmp_remote}")

        if self.primary_remote.exists() and self.verify_sqlite_integrity(self.primary_remote):
            shutil.copy2(self.primary_remote, self.prev_remote)

        os.replace(self.tmp_remote, self.primary_remote)
        snapshot_local.unlink(missing_ok=True)
        return self.primary_remote

    def register_shutdown_hooks(self) -> None:
        """Register best-effort atomic Drive sync on clean exit / SIGTERM."""
        if self._hooks_registered:
            return
        self._hooks_registered = True

        def _flush() -> None:
            try:
                if self.local_db_path.exists():
                    self.sync_now()
            except Exception:
                pass

        atexit.register(_flush)
        for sig_name in ("SIGTERM", "SIGINT"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                prev_handler = signal.getsignal(sig)

                def _handler(signum: int, frame: object, prev=prev_handler) -> None:
                    _flush()
                    if callable(prev):
                        prev(signum, frame)

                try:
                    signal.signal(sig, _handler)
                except (ValueError, OSError):
                    pass

    async def run_periodic_sync(self, stop_event: asyncio.Event) -> None:
        """Background async loop syncing local DB to Drive every ``interval_s`` seconds."""
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                if self.local_db_path.exists():
                    self.sync_now()
