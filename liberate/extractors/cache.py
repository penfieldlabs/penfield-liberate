"""Per-conversation SHA256 disk cache for LLM extraction and Pass-2 linking.

Stores JSON entries under ``<out>/meta/.extract-cache/{sha256}.json`` using unique
``mkstemp`` atomic writes so concurrent threads never race and interrupted/repeated runs
never waste LLM spend.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from ..util import atomic_write_text

CACHE_SCHEMA_VERSION = "v5"


def compute_cache_key(
    namespace: str,
    model: str,
    content: str,
    *,
    prompt_hash: str = "",
    chunk_chars: int = 0,
    source: str = "",
    min_content_chars: int = 0,
    min_words: int = 0,
    min_importance: float = 0.0,
    min_confidence: float = 0.0,
) -> str:
    """Return a deterministic SHA256 hex digest covering all semantically relevant inputs."""
    h = hashlib.sha256()
    parts = (
        CACHE_SCHEMA_VERSION,
        namespace,
        model,
        prompt_hash,
        str(chunk_chars),
        source,
        str(min_content_chars),
        str(min_words),
        f"{min_importance:.3f}",
        f"{min_confidence:.3f}",
        content,
    )
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class ExtractCache:
    """Thread-safe atomic JSON file cache keyed by SHA256 digest."""

    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = Path(cache_dir)

    def _entry_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        path = self._entry_path(key)
        if not path.exists() or path.is_symlink():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except (OSError, json.JSONDecodeError):
            return None

    def set(self, key: str, payload: dict[str, Any]) -> None:
        try:
            path = self._entry_path(key)
            atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True), mode=0o600)
        except OSError:
            return

    def clear(self) -> int:
        if not self.cache_dir.exists():
            return 0
        removed = 0
        for entry in self.cache_dir.iterdir():
            if entry.is_file() and entry.suffix == ".json":
                try:
                    entry.unlink()
                    removed += 1
                except OSError:
                    continue
        return removed
