"""Bridge to the MedCLIPSeg code.

Nothing here reimplements their model. The MedCLIPSeg checkout (with the ExtentSeg
patch) is put on `sys.path`; its config loader, dataset and transforms are used as
they are, and checkpoints are loaded as released.

What this module adds is what their `test.py` throws away: the 30 Monte-Carlo samples,
from which the mean logit, the mean probability and the predictive, aleatoric and
epistemic uncertainties are kept per image.
"""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from extentprobe.paths import MEDCLIPSEG_REPO

MCS_ROOT = MEDCLIPSEG_REPO


@contextmanager
def mcs_path():
    """Run a block with the MedCLIPSeg checkout importable and as the working directory.

    Their code resolves `checkpoints/`, `configs/` and `./data/...` relative to the
    working directory, so both are needed.
    """
    if not (MCS_ROOT / "trainers").is_dir():
        raise SystemExit(f"no MedCLIPSeg checkout at {MCS_ROOT}; run scripts/setup_medclipseg.sh "
                         "or set MEDCLIPSEG_REPO")
    old_cwd = os.getcwd()
    added = []
    for p in (str(MCS_ROOT), str(MCS_ROOT / "utils")):
        if p not in sys.path:
            sys.path.insert(0, p)
            added.append(p)
    os.chdir(MCS_ROOT)
    try:
        yield MCS_ROOT
    finally:
        os.chdir(old_cwd)
        for p in added:
            if p in sys.path:
                sys.path.remove(p)


def load_config(name: str, **overrides):
    """Their `CfgNode` for `configs/<name>.yaml`, plus the keys their scripts add from argv."""
    with mcs_path():
        from utils.main_utils import load_cfg_from_cfg_file
        cfg = load_cfg_from_cfg_file(str(MCS_ROOT / "configs" / f"{name}.yaml"))
    cfg.update(overrides)
    return cfg


def build_model(cfg, checkpoint_path: str | Path):
    """Build MedCLIPSeg (or ExtentSeg, from the config) and load a checkpoint, in eval mode."""
    with mcs_path():
        from trainers import build_medclipseg_unimedclip
        model = build_medclipseg_unimedclip(cfg)
        ckpt = torch.load(str(checkpoint_path), map_location=cfg.MODEL.DEVICE,
                          weights_only=False)
        model.load_state_dict(ckpt["model"])
        model.eval().to(cfg.MODEL.DEVICE)
    return model


def build_loader(cfg, rows: list[dict], batch_size: int = 32):
    """Their `DatasetSegmentation` and `ValGenerator` over caption rows we supply.

    `rows` use their schema (`Image`, `Ground Truth`, `Description`), so a caption
    condition changes `Description` and nothing else. The dataset sorts by file name,
    so batches are the same under every condition and the per-batch Monte-Carlo seeds
    give the same noise.
    """
    with mcs_path():
        from datasets.dataloader import DatasetSegmentation, ValGenerator
        from torch.utils.data import DataLoader
        tf = ValGenerator(output_size=[cfg.DATASET.SIZE, cfg.DATASET.SIZE])
        ds = DatasetSegmentation(cfg.DATASET.TEST_PATH, cfg.DATASET.NAME, rows, tf,
                                 image_size=cfg.DATASET.SIZE)
        return DataLoader(ds, batch_size=batch_size, shuffle=False)


@dataclass
class McOutputs:
    """Per-image Monte-Carlo summaries, float32 [H, W]."""

    mean_logit: np.ndarray      # mean logit over samples
    mean_prob: np.ndarray       # mean probability (what their test.py thresholds)
    u_total: np.ndarray         # U    = H(mean probability), in nats
    u_aleatoric: np.ndarray     # U_al = mean over samples of H(sigmoid(logit))
    u_epistemic: np.ndarray     # U_ep = U - U_al, >= 0 by Jensen


def _binary_entropy(p: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return -(p * torch.log(p + eps) + (1 - p) * torch.log(1 - p + eps))


@torch.no_grad()
def mc_forward(model, images: torch.Tensor, texts: list[str],
               num_samples: int = 30, seed: int | None = None, **model_kw) -> McOutputs:
    """One batch through the model with `num_samples` stochastic passes.

    `seed` fixes the variational noise, so conditions compared against each other see
    the same samples. `model_kw` goes to the model's forward (ExtentSeg: extent_bin,
    extent_mode).
    """
    if seed is not None:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    samples = model(image=images, text=texts, num_samples=num_samples, **model_kw)
    if samples.dim() == 5:            # [N, B, C, H, W] with C == 1
        samples = samples.squeeze(2)
    # samples: [N, B, H, W] of logits

    probs = torch.sigmoid(samples)
    mean_logit = samples.mean(dim=0)
    mean_prob = probs.mean(dim=0)
    u_total = _binary_entropy(mean_prob)
    u_al = _binary_entropy(probs).mean(dim=0)
    return McOutputs(
        mean_logit=mean_logit.float().cpu().numpy(),
        mean_prob=mean_prob.float().cpu().numpy(),
        u_total=u_total.float().cpu().numpy(),
        u_aleatoric=u_al.float().cpu().numpy(),
        u_epistemic=(u_total - u_al).clamp_min(0).float().cpu().numpy(),
    )
