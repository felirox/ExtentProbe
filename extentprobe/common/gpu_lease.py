"""Run a GPU job on one card and record the card's state when it starts."""
from __future__ import annotations

import contextlib
import os
import subprocess


def _snapshot() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total",
                               "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return "nvidia-smi unavailable"


@contextlib.contextmanager
def gpu_lease(label: str, **_):
    """Use the first visible GPU (or the one set in CUDA_VISIBLE_DEVICES) and yield an
    nvidia-smi snapshot for the run manifest. ``label`` names the job in that record."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
    yield _snapshot()
