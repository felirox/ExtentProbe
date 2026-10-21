"""Content-addressed cache under the outputs folder (`paths.OUTPUTS`).

Keys are digests of the (stage, inputs, params) triple, so a stage re-run with
identical inputs resolves to the same path and long jobs become resumable.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from extentprobe.common.hashing import sha256_obj, short

from extentprobe.paths import OUTPUTS as GEO_ROOT


def cache_key(stage: str, inputs: dict[str, Any], params: dict[str, Any]) -> str:
    return short(sha256_obj({"stage": stage, "inputs": inputs, "params": params}), 16)


def cache_path(project: str, subdir: str, name: str, ext: str = ".npz") -> Path:
    p = GEO_ROOT / project / subdir
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{name}{ext}"


def save_npz(path: str | Path, **arrays: Any) -> Path:
    """Atomic `.npz` write (write to `.tmp`, then rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # numpy appends ".npz" unless the name already ends in it, so the temporary
    # file is named ".tmp.npz" rather than ".npz.tmp".
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)
    return path


def load_npz(path: str | Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def save_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=_default))
    tmp.replace(path)
    return path


def _default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())
