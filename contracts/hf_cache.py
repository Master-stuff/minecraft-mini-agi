"""Stdlib-only HuggingFace safetensors corruption detection & cache auto-recovery helpers."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import struct
from pathlib import Path
from typing import Callable, Optional, Sequence, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

_MODELS_DIR_RE = re.compile(r"models--[A-Za-z0-9._-]+")
_MAX_SAFETENSORS_HEADER_BYTES = 100_000_000  # Matches Rust safetensors HeaderTooLarge limit


def _iter_hf_cache_roots() -> list[Path]:
    """Return deduplicated HuggingFace cache roots from env vars and default home dir."""
    raw_roots: list[Path] = []
    hub_cache = os.getenv("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        raw_roots.append(Path(hub_cache))
    hf_home = os.getenv("HF_HOME")
    if hf_home:
        raw_roots.append(Path(hf_home) / "hub")
        raw_roots.append(Path(hf_home))
    raw_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    roots: list[Path] = []
    seen_roots: set[Path] = set()
    for r in raw_roots:
        resolved = r.expanduser().resolve(strict=False)
        if resolved not in seen_roots:
            seen_roots.add(resolved)
            roots.append(resolved)
    return roots


def is_safetensor_corruption_error(exc: BaseException) -> bool:
    """Detect SafetensorError or header corruption across exception cause/context chains."""
    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if type(cur).__name__ == "SafetensorError":
            return True
        msg = str(cur).lower()
        if (
            "safetensor" in msg
            or "header too large" in msg
            or "deserializing header" in msg
            or "incomplete metadata" in msg
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def is_valid_safetensors_file(path: Path) -> bool:
    """Validate a ``.safetensors`` file header and tensor byte offsets using stdlib only."""
    try:
        if not path.exists():
            return False
        size = path.stat().st_size
        if size < 8:
            return False
        with path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) != 8:
                return False
            (header_len,) = struct.unpack("<Q", raw_len)
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                return False
            if 8 + header_len > size:
                return False
            header_bytes = fh.read(header_len)
            if len(header_bytes) != header_len:
                return False
        header = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            return False
        data_len = size - 8 - header_len
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            if not isinstance(meta, dict):
                return False
            offsets = meta.get("data_offsets")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not isinstance(offsets[0], int)
                or not isinstance(offsets[1], int)
            ):
                return False
            start, end = offsets
            if start < 0 or end < start or end > data_len:
                return False
        return True
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, struct.error):
        return False


def purge_hf_model_cache(model_id: str, extra_error_text: str = "") -> list[Path]:
    """Delete potentially corrupted HuggingFace cache directories matching ``model_id``."""
    roots = _iter_hf_cache_roots()

    normalized_full = model_id.replace("/", "--").lower()
    base_token = model_id.split("/")[-1].split(".", 1)[0].lower()
    tokens: set[str] = {t for t in (normalized_full, base_token) if t}
    if extra_error_text:
        for match in _MODELS_DIR_RE.findall(extra_error_text):
            tokens.add(match.lower())

    purged: list[Path] = []
    for root in roots:
        if not root.is_dir():
            continue
        search_dirs = [root]
        locks_dir = root / ".locks"
        if locks_dir.is_dir():
            search_dirs.append(locks_dir)
        for parent in search_dirs:
            for entry in parent.iterdir():
                if not entry.is_dir() or not entry.name.startswith("models--"):
                    continue
                lname = entry.name.lower()
                if any(tok in lname for tok in tokens):
                    shutil.rmtree(entry, ignore_errors=True)
                    purged.append(entry)
    return purged


def _find_enclosing_models_dir(path: Path, root: Path) -> Optional[Path]:
    cur = path.parent
    while cur != root and cur != cur.parent:
        if cur.name.startswith("models--"):
            return cur
        cur = cur.parent
    return None


def purge_corrupted_safetensors(roots: Optional[Sequence[Path]] = None) -> list[Path]:
    """Scan HuggingFace cache roots for unreadable/corrupt ``.safetensors`` files and purge them."""
    scan_roots = list(roots) if roots is not None else _iter_hf_cache_roots()
    purged: list[Path] = []
    seen_purged: set[Path] = set()

    def _record_purge(target: Path) -> None:
        if target not in seen_purged:
            seen_purged.add(target)
            purged.append(target)

    for root in scan_roots:
        if not root.is_dir():
            continue
        try:
            candidates = list(root.rglob("*.safetensors"))
        except OSError:
            continue
        for sf_path in candidates:
            if not sf_path.exists() and not sf_path.is_symlink():
                continue
            if is_valid_safetensors_file(sf_path):
                continue
            models_dir = _find_enclosing_models_dir(sf_path, root)
            if models_dir is not None:
                shutil.rmtree(models_dir, ignore_errors=True)
                _record_purge(models_dir)
                lock_dir = root / ".locks" / models_dir.name
                if lock_dir.is_dir():
                    shutil.rmtree(lock_dir, ignore_errors=True)
                    _record_purge(lock_dir)
            else:
                if sf_path.is_symlink():
                    try:
                        target = sf_path.resolve(strict=False)
                        if target.is_file():
                            target.unlink(missing_ok=True)
                            _record_purge(target)
                    except OSError:
                        pass
                try:
                    sf_path.unlink(missing_ok=True)
                    _record_purge(sf_path)
                except OSError:
                    pass
    return purged


def load_with_safetensor_recovery(
    model_id: str,
    loader: Callable[[], T],
    *,
    extra_repo_ids: Sequence[str] = (),
) -> T:
    """Invoke ``loader()``; on SafetensorError, purge matching/corrupt HF cache and retry once."""
    try:
        return loader()
    except Exception as exc:
        if not is_safetensor_corruption_error(exc):
            raise
        purged: list[Path] = []
        seen: set[Path] = set()

        def _extend(paths: Sequence[Path]) -> None:
            for p in paths:
                if p not in seen:
                    seen.add(p)
                    purged.append(p)

        _extend(purge_hf_model_cache(model_id, extra_error_text=str(exc)))
        for repo_id in extra_repo_ids:
            _extend(purge_hf_model_cache(repo_id))
        _extend(purge_corrupted_safetensors())
        logger.warning(
            "Corrupted safetensors cache for %s (%s); purged %s and retrying load once.",
            model_id,
            exc,
            [str(p) for p in purged],
        )
        return loader()
