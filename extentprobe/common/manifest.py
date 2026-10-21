"""Run manifests: every stage records git hash, command, seeds and input hashes.

A stage writes one manifest next to its outputs, so that any number reported
later can be traced back to the code and inputs that produced it.
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

from extentprobe.paths import OUTPUTS, ROOT as REPO, SCORES


def git_hash(repo: Path = REPO) -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=True,
        )
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        return out.stdout.strip() + ("-dirty" if dirty else "")
    except Exception:  # pragma: no cover - only if git is unavailable
        return "UNKNOWN"


def package_versions(names: tuple[str, ...] = ("torch", "transformers", "numpy",
                                               "pandas", "scipy", "PIL", "cv2")) -> dict[str, str]:
    vers: dict[str, str] = {}
    for n in names:
        try:
            mod = __import__(n)
            vers[n] = getattr(mod, "__version__", "unknown")
        except Exception:
            vers[n] = "absent"
    return vers


@dataclass
class RunManifest:
    """Provenance record for one stage invocation."""

    stage: str
    project: str
    out_dir: str
    started: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    command: list[str] = field(default_factory=lambda: list(sys.argv))
    git: str = field(default_factory=git_hash)
    python: str = field(default_factory=lambda: sys.version.split()[0])
    host: str = field(default_factory=platform.node)
    packages: dict[str, str] = field(default_factory=package_versions)
    seeds: dict[str, int] = field(default_factory=dict)
    inputs: dict[str, str] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    results: dict[str, Any] = field(default_factory=dict)
    wall_seconds: float | None = None
    notes: list[str] = field(default_factory=list)
    _t0: float = field(default_factory=time.time, repr=False)

    def add_input(self, label: str, path: str | Path) -> None:
        from extentprobe.common.hashing import sha256_file
        self.inputs[label] = f"{path}:sha256={sha256_file(path)}"

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    def write(self, path: str | Path | None = None) -> Path:
        self.wall_seconds = round(time.time() - self._t0, 3)
        d = asdict(self)
        d.pop("_t0", None)
        if path is None:
            path = Path(self.out_dir) / f"manifest_{self.stage}.json"
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(d, indent=2, default=str))
        return path


def proj_dir(project: str, *parts: str) -> Path:
    """Output folder of a stage, created: ``data/scores`` for "index", ``outputs/<parts>`` otherwise."""
    p = SCORES.joinpath(*parts[1:]) if parts[:1] == ("index",) else OUTPUTS.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
