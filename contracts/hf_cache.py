"""Stdlib-only HuggingFace safetensors corruption detection & cache auto-recovery helpers."""

from __future__ import annotations

import logging
import os
import re
import shutil
from pathlib import Path
from typing import Callable, TypeVar

logger = logging.getLogger(__name__)

T = TypeVar("T")

_MODELS_DIR_RE = re.compile(r"models--[A-Za-z0-9._-]+")


def is_safetensor_corruption_error(exc: BaseException) -> bool:
    """Detect SafetensorError or header corruption across exception cause/context chains."""
    seen: set[int] = set()
    cur: BaseException | None = exc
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


def purge_hf_model_cache(model_id: str, extra_error_text: str = "") -> list[Path]:
    """Delete potentially corrupted HuggingFace cache directories matching ``model_id``."""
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


def load_with_safetensor_recovery(model_id: str, loader: Callable[[], T]) -> T:
    """Invoke ``loader()``; on SafetensorError, purge matching HF cache and retry once."""
    try:
        return loader()
    except Exception as exc:
        if not is_safetensor_corruption_error(exc):
            raise
        purged = purge_hf_model_cache(model_id, extra_error_text=str(exc))
        logger.warning(
            "Corrupted safetensors cache for %s (%s); purged %s and retrying load once.",
            model_id,
            exc,
            [str(p) for p in purged],
        )
        return loader()
