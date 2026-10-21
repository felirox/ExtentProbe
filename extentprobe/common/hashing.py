"""Content hashing helpers shared by every stage."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

_CHUNK = 1 << 20


def sha256_file(path: str | Path) -> str:
    """SHA-256 of a file's bytes."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def sha256_files(paths: Iterable[str | Path]) -> dict[str, str]:
    """Map each path (as given) to its SHA-256."""
    return {str(p): sha256_file(p) for p in paths}


def sha256_tree(root: str | Path, pattern: str = "**/*") -> str:
    """Order-independent digest of a directory: hash of sorted `relpath:sha256` lines."""
    root = Path(root)
    lines = []
    for p in sorted(root.glob(pattern)):
        if p.is_file():
            lines.append(f"{p.relative_to(root)}:{sha256_file(p)}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def sha256_obj(obj: Any) -> str:
    """Digest of any JSON-serialisable object, key order normalised."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()


def short(digest: str, n: int = 12) -> str:
    return digest[:n]
