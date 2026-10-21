"""Deterministic seeding, shared so that random draws are identical across compared conditions."""
from __future__ import annotations

import os
import random


def seed_everything(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except Exception:
        pass


def image_seed(base_seed: int, image_id: str) -> int:
    """A per-image seed that is stable across runs and across conditions."""
    import hashlib
    h = hashlib.sha256(f"{base_seed}:{image_id}".encode()).hexdigest()
    return int(h[:8], 16)
